"""Relative-value dip buying with a regime-controlled cash buffer.

The seven symbols share most of their movement, so this bot trades the
part that differs: each name's 6h and 18h return is measured against the
universe average, scaled by its own volatility, and the names that have
lagged the pack most are the buy candidates.  That is a mean-reversion
bet on the cross-section, not a bet that any single coin trends.

How much capital is deployed is decided separately from which names are
held.  Breadth (the share of symbols rising), realised market volatility
and the shape of any current fall set a target exposure: a fall that is
still accelerating raises cash, a deep fall that has stopped accelerating
is treated as a dip to deploy into, and an euphoric sprint trims back.
Exposure moves in bounded steps so one noisy bar cannot whipsaw the book.

Turnover is the enemy at 15bps a side plus pool impact, so the bot is
deliberately slow: an early replan once a few bars of history exist, then
reselection every 16 bars with a strong incumbency bonus, entries split
into two tranches, no dust top-ups, and exits only on a volatility-scaled
stop, a reached profit target, a trailing give-back, staleness, rotation
at a replan, or a genuine crash trim.  Even so, tranches plus rotation
clear the minimum trade count several times over in any market.

Deterministic: fixed symbol order, no clock, no environment, no random.
A decision on bar k uses only bars up to and including k.  Warm-up bars,
when present, build history and are never traded on.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
ORDER = {s: i for i, s in enumerate(SYMBOLS)}

# Prior hourly volatility by asset character: the memecoins swing about
# twice as hard as WETH.  Realised volatility takes over as bars arrive;
# the prior only fills the first hours, when nothing else is known.
PRIOR_VOL = {
    "FARTCOIN": 0.0105, "JITOSOL": 0.0064, "POPCAT": 0.0100, "RAY": 0.0095,
    "SOL": 0.0064, "WETH": 0.0055, "WIF": 0.0094,
}

PARAMS = {
    "top_k": 5,                # five names: exclude the two relative winners
    "first_replan": 6,         # reselect once early history exists
    "replan_every": 16,        # then hold the selection this long
    "base_exposure": 0.72,
    "min_exposure": 0.24,
    "max_exposure": 0.92,
    "weight_cap": 0.225,       # a margin under the 25% hard cap
    "sol_group_cap": 0.34,     # SOL + JITOSOL are one bet, not two
    "w_fast": 0.35,            # 6h residual weight in the score
    "w_slow": 0.45,            # 18h residual weight
    "w_mean": 0.20,            # distance-from-12-bar-mean weight
    "held_bonus": 0.7,        # incumbents are hard to displace (anti-churn)
    "stop_mult": 3.4,          # stop = max(stop_floor, stop_mult * hourly vol)
    "stop_floor": 0.042,
    "target_floor": 0.045,
    "target_mult": 3.2,        # target = max(target_floor, target_mult * hourly vol)
    "max_age": 40,             # refresh positions older than this at a replan
    "cooldown": 10,            # bars a stopped-out name stays benched
    "min_buy_w": 0.018,        # never buy a slice thinner than 1.8% of equity
    "topup_w": 0.08,          # topping up a held name needs a bigger gap
}

_hist = {}
_intra = {}
_last_seen = {}
_entry_r = {}
_peak = {}
_cooldown_until = {}
_plan = {}
_plan_r = -10 ** 9
_plan_exposure = 0.0
_next_replan = 0
_plans_made = 0
_plan_new = set()
_last_buy_r = -10 ** 9
_last_crash_trim = -10 ** 9
_fills_seen = 0
_orders_sent = 0


def _reset(state):
    global _plan, _plan_r, _plan_exposure, _next_replan, _plans_made
    global _last_buy_r, _last_crash_trim, _fills_seen, _orders_sent
    _hist.clear(); _intra.clear(); _last_seen.clear(); _entry_r.clear()
    _peak.clear(); _cooldown_until.clear()
    _plan = {}; _plan_r = -10 ** 9; _plan_exposure = 0.0
    _next_replan = 0; _plans_made = 0; _plan_new.clear()
    _last_buy_r = -10 ** 9; _last_crash_trim = -10 ** 9
    _fills_seen = 0; _orders_sent = 0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _stdev(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _logret(sym, h):
    hist = _hist.get(sym) or []
    if len(hist) <= h or hist[-1 - h] <= 0 or hist[-1] <= 0:
        return None
    return math.log(hist[-1] / hist[-1 - h])


def _vol(sym):
    hist = _hist.get(sym) or []
    rets = [math.log(hist[i] / hist[i - 1])
            for i in range(max(1, len(hist) - 24), len(hist))
            if hist[i] > 0 and hist[i - 1] > 0]
    prior = PRIOR_VOL.get(sym, 0.008)
    if len(rets) < 3:
        return prior
    w = len(rets) / (len(rets) + 12.0)
    return _clip(w * _stdev(rets) + (1.0 - w) * prior, 0.0035, 0.028)


def _market_stats(r):
    syms = [s for s in SYMBOLS if _last_seen.get(s, -99) >= r - 1]
    if not syms:
        syms = [s for s in SYMBOLS if s in _hist]
    stats = {"syms": syms,
             "n": min((len(_hist.get(s) or []) for s in syms), default=0)}
    for h in (1, 3, 6, 18):
        vals = [v for v in (_logret(s, h) for s in syms) if v is not None]
        stats["mkt%d" % h] = _mean(vals) if vals else None
        stats["breadth%d" % h] = (_mean([1.0 if v > 0 else 0.0 for v in vals])
                                  if vals else None)
    if stats["mkt6"] is None:
        vals = [_intra[s] for s in syms if s in _intra]
        stats["mkt6"] = _mean(vals) if vals else 0.0
        stats["breadth6"] = _mean([1.0 if v > 0 else 0.0 for v in vals]) if vals else 0.5
    series = []
    depth = min((len(_hist.get(s) or []) for s in syms), default=0)
    for i in range(max(1, depth - 24), depth):
        step = [math.log(_hist[s][i] / _hist[s][i - 1]) for s in syms
                if _hist[s][i] > 0 and _hist[s][i - 1] > 0]
        if step:
            series.append(_mean(step))
    stats["mkt_vol"] = _clip(_stdev(series) if len(series) >= 3 else 0.006,
                             0.002, 0.04)
    return stats


def _exposure(stats):
    p = PARAMS
    b6 = stats["breadth6"] if stats["breadth6"] is not None else 0.5
    b18 = stats["breadth18"] if stats["breadth18"] is not None else b6
    m6 = stats["mkt6"] or 0.0
    m3 = stats["mkt3"] if stats["mkt3"] is not None else m6
    m18 = stats["mkt18"] if stats["mkt18"] is not None else m6
    if stats["n"] < 3:
        return _clip(0.70 + 0.20 * (b6 - 0.5), 0.55, 0.82), False
    e = p["base_exposure"] + 0.20 * (b6 - 0.5) + 0.12 * (b18 - 0.5)
    e -= min(0.22, max(0.0, stats["mkt_vol"] - 0.008) * 16.0)
    crash = m6 < -0.025 and b6 <= 0.30
    if crash:
        stabilising = m18 < -0.07 and m3 > -0.008
        e = min(e, 0.60 if stabilising else 0.40)
        crash = not stabilising
    elif m18 < -0.05 and m3 > -0.010:
        e += 0.08
    if m18 < -0.03 and b18 < 0.35 and m3 < -0.004:
        e = min(e, 0.55)  # slow bleed, still bleeding: hold dry powder
    if m18 > 0.03 and b18 > 0.65 and m6 > -0.01:
        e = max(e, 0.88)  # broad, sustained rise: participate, do not hide
    if m6 > 0.04 and b6 > 0.85:
        e -= 0.10
    return _clip(e, p["min_exposure"], p["max_exposure"]), crash


def _scores(stats):
    syms = stats["syms"]
    raw = {}
    for h in (6, 18):
        vals = {s: _logret(s, h) for s in syms}
        present = [v for v in vals.values() if v is not None]
        raw[h] = (vals, _mean(present) if present else 0.0)
    dist = {}
    for s in syms:
        hist = _hist.get(s) or []
        if len(hist) >= 3:
            dist[s] = math.log(hist[-1] / _mean(hist[-12:]))
    dist_mean = _mean(list(dist.values())) if dist else 0.0
    last1 = {s: _logret(s, 1) for s in syms}
    last1_mean = _mean([v for v in last1.values() if v is not None])
    last3 = {s: _logret(s, 3) for s in syms}
    last3_mean = _mean([v for v in last3.values() if v is not None])

    scores = {}
    for s in syms:
        vol = _vol(s)
        if stats["n"] < 2:
            resid = _intra.get(s, 0.0) - (stats["mkt6"] or 0.0)
            scores[s] = -_clip(resid / vol, -2.5, 2.5)
            continue
        total = 0.0
        weight = 0.0
        for h, w in ((6, PARAMS["w_fast"]), (18, PARAMS["w_slow"])):
            v = raw[h][0].get(s)
            if v is not None:
                z = _clip((v - raw[h][1]) / (vol * math.sqrt(h)), -2.5, 2.5)
                total -= w * z
                weight += w
        if s in dist:
            z = _clip((dist[s] - dist_mean) / (vol * math.sqrt(6)), -2.5, 2.5)
            total -= PARAMS["w_mean"] * z
            weight += PARAMS["w_mean"]
        score = total / weight if weight else 0.0
        if last1.get(s) is not None and (last1[s] - last1_mean) < -1.2 * vol:
            score -= 0.35
        if last3.get(s) is not None and (last3[s] - last3_mean) < -0.035:
            score -= 0.30
        v18 = raw[18][0].get(s)
        if v18 is not None and (v18 - raw[18][1]) < -0.09:
            score = min(score, 0.2)
        scores[s] = score
    return scores


def _make_plan(state, stats, scores, exposure, r):
    p = PARAMS
    ranked = []
    for s in stats["syms"]:
        if r < _cooldown_until.get(s, -1):
            continue
        if s in state.positions and r - _entry_r.get(s, r) >= p["max_age"]:
            continue
        bonus = p["held_bonus"] if s in state.positions else 0.0
        ranked.append((-(scores.get(s, 0.0) + bonus), ORDER.get(s, 99), s))
    ranked.sort()
    chosen = [s for _, _, s in ranked[:p["top_k"]]]
    if not chosen:
        return {}
    raw = {s: (0.65 + 0.35 * max(0.0, scores.get(s, 0.0))) / _vol(s)
           for s in chosen}
    weights = {s: 0.0 for s in chosen}
    remaining = exposure
    pool = list(chosen)
    while pool and remaining > 1e-9:
        denom = sum(raw[s] for s in pool)
        capped = []
        for s in pool:
            share = remaining * raw[s] / denom
            if weights[s] + share >= p["weight_cap"]:
                remaining -= p["weight_cap"] - weights[s]
                weights[s] = p["weight_cap"]
                capped.append(s)
        if not capped:
            for s in pool:
                weights[s] += remaining * raw[s] / denom
            remaining = 0.0
        pool = [s for s in pool if s not in capped]
    pair = [s for s in ("SOL", "JITOSOL") if s in weights]
    if len(pair) == 2 and sum(weights[s] for s in pair) > p["sol_group_cap"]:
        pair_total = sum(weights[s] for s in pair)
        excess = pair_total - p["sol_group_cap"]
        for s in pair:
            weights[s] -= excess * weights[s] / pair_total
        others = [s for s in chosen if s not in pair]
        room = {s: p["weight_cap"] - weights[s] for s in others}
        room_total = sum(room.values())
        if room_total > 0:
            give = min(excess, room_total)
            for s in others:
                weights[s] += give * room[s] / room_total
    return {s: w for s, w in weights.items() if w >= 0.03}


def _sell_order(state, sym, fraction):
    held = state.positions.get(sym)
    if held is None or held.qty <= 0:
        return None
    qty = held.qty if fraction >= 0.999 else int(held.qty * fraction)
    if qty <= 0:
        return None
    if fraction < 0.999 and state.value(sym, qty) < 15_000_000:
        return None
    return {"side": "sell", "symbol": sym, "qty": qty, "max_slippage_bps": 380}


def on_batch(state, batch):
    global _plan, _plan_r, _plan_exposure, _next_replan, _plans_made
    global _last_buy_r, _last_crash_trim, _fills_seen, _orders_sent
    r = state.seq - state.warmup_bars
    for bar in batch.get("bars", []):
        sym = bar["symbol"]
        close = float(int(bar["c"]))
        open_ = float(int(bar["o"]))
        _hist.setdefault(sym, []).append(close)
        if open_ > 0 and close > 0:
            _intra[sym] = math.log(close / open_)
        _last_seen[sym] = r
    _fills_seen += sum(1 for f in batch.get("fills", [])
                       if f.get("status") == "filled")
    if state.warming_up:
        return []

    for sym in list(_entry_r):
        if sym not in state.positions:
            del _entry_r[sym]
            _peak.pop(sym, None)
    for sym in state.positions:
        _entry_r.setdefault(sym, r)

    stats = _market_stats(r)
    exposure, crash = _exposure(stats)
    scores = _scores(stats)
    equity = max(state.equity, 1)
    current_w = {s: state.value(s, state.positions[s].qty) / equity
                 for s in state.positions}
    invested = sum(current_w.values())
    orders = []
    sold = set()

    def add_sell(sym, fraction):
        if sym in sold or len(orders) >= 14:
            return False
        order = _sell_order(state, sym, fraction)
        if order is None:
            return False
        orders.append(order)
        sold.add(sym)
        return True

    # Risk exits, every bar.  No partial profit trims: they mostly bought
    # back later at a worse price and paid the spread twice for it.
    stopped = False
    for sym in sorted(state.positions, key=lambda s: ORDER.get(s, 99)):
        held = state.positions[sym]
        if held.cost <= 0:
            continue
        unreal = state.value(sym, held.qty) / held.cost - 1.0
        _peak[sym] = max(_peak.get(sym, unreal), unreal)
        age = r - _entry_r.get(sym, r)
        vol = _vol(sym)
        if unreal <= -max(PARAMS["stop_floor"], PARAMS["stop_mult"] * vol) and age >= 2:
            if add_sell(sym, 1.0):
                _cooldown_until[sym] = r + PARAMS["cooldown"]
                _plan.pop(sym, None)
                stopped = True
        elif _peak[sym] > 0.025 and unreal < _peak[sym] - 0.026 and age >= 3:
            if add_sell(sym, 1.0):
                _cooldown_until[sym] = r + 4
                _plan.pop(sym, None)
                stopped = True
        elif (unreal >= max(PARAMS["target_floor"], PARAMS["target_mult"] * vol)
              and age >= 4
              and (scores.get(sym, 0.0) < 0.25
                   or unreal >= 1.6 * max(PARAMS["target_floor"],
                                          PARAMS["target_mult"] * vol))):
            # The lag has closed and paid us; bank it rather than ride the
            # same name into relative strength.
            if add_sell(sym, 1.0):
                _cooldown_until[sym] = r + 4
                _plan.pop(sym, None)
                stopped = True
    if stopped:
        _next_replan = min(_next_replan, r + 2)

    # A rotation sell that was rejected (missing bar, slippage cap) is
    # retried on later bars until the name is actually gone.
    if _plan and r - _plan_r >= 1:
        for sym in sorted(current_w, key=lambda s: ORDER.get(s, 99)):
            if sym not in _plan and sym not in sold:
                add_sell(sym, 1.0)

    # Crash trim: pro-rata, at most half of any name, at most every 8 bars.
    if (crash and invested > exposure + 0.22 and current_w
            and r - _last_crash_trim >= 8):
        keep = (exposure + 0.08) / invested
        trimmed_any = False
        for sym in sorted(current_w, key=lambda s: ORDER.get(s, 99)):
            if sym not in sold and add_sell(sym, min(0.5, 1.0 - keep)):
                trimmed_any = True
        if trimmed_any:
            _last_crash_trim = r

    # Scheduled reselection.
    if r >= _next_replan:
        if _plan:
            step_down = 0.30 if crash else 0.22
            exposure = _clip(exposure, _plan_exposure - step_down,
                             _plan_exposure + 0.25)
        new_plan = _make_plan(state, stats, scores, exposure, r)
        if new_plan:
            _plan = new_plan
            _plan_new.clear()
            _plan_new.update(s for s in new_plan if s not in current_w)
            _plan_r = r
            _plan_exposure = sum(new_plan.values())
            _plans_made += 1
            _next_replan = r + (PARAMS["first_replan"] if _plans_made == 1
                                else PARAMS["replan_every"])
            for sym in sorted(current_w, key=lambda s: ORDER.get(s, 99)):
                if sym in sold:
                    continue
                if sym not in _plan:
                    add_sell(sym, 1.0)
                elif current_w[sym] > _plan[sym] + 0.09:
                    add_sell(sym, (current_w[sym] - _plan[sym]) / current_w[sym])

    # Trade-count insurance: rotation and tranches normally produce far
    # more fills than the minimum.  Only if fills are genuinely scarce
    # late on do we rotate the weakest holding into the next plan.
    if r >= 36 and r % 12 == 0 and _fills_seen + _orders_sent < 12 and current_w:
        weakest = min(current_w,
                      key=lambda s: (scores.get(s, 0.0), ORDER.get(s, 99)))
        if add_sell(weakest, 1.0):
            _next_replan = min(_next_replan, r + 1)

    # Staggered entries: two tranches per plan, plus a catch-up rule for
    # large gaps (post-crash redeployment, stop replacements).
    since_plan = r - _plan_r
    deficit = sum(max(0.0, w - current_w.get(s, 0.0))
                  for s, w in _plan.items())
    buy_now = False
    fraction = 0.0
    if _plan and not crash:
        if since_plan == 0:
            buy_now = True
            fraction = 0.45 if stats["n"] < 12 and r < 8 else 0.60
        elif since_plan == 3:
            buy_now, fraction = True, 1.0
        elif deficit > 0.18 and r - _last_buy_r >= 4:
            buy_now, fraction = True, 0.75
    if buy_now and deficit > 0.03:
        cash_left = int(state.cash * 0.985)
        bought = False
        for sym in sorted(_plan, key=lambda s: ORDER.get(s, 99)):
            if len(orders) >= 14:
                break
            if sym in sold or _last_seen.get(sym, -99) < r - 1:
                continue
            gap = _plan[sym] - current_w.get(sym, 0.0)
            if since_plan == 3 and sym not in _plan_new and gap < 0.06:
                continue  # second tranche is for fresh names, not top-ups
            floor = PARAMS["topup_w"] if sym in current_w else PARAMS["min_buy_w"]
            if gap < floor:
                continue
            want = equity * gap * fraction
            notional = int(min(want, cash_left, state.weight_room(sym) * 0.98))
            if notional < equity * PARAMS["min_buy_w"]:
                continue
            impact = state.impact_bps(sym, notional)
            if impact is not None and impact > 50:
                notional = int(notional * 50.0 / impact)
                if notional < equity * PARAMS["min_buy_w"]:
                    continue
            orders.append({"side": "buy", "symbol": sym,
                           "notional_quote_units": notional,
                           "max_slippage_bps": 260})
            cash_left -= notional
            bought = True
        if bought:
            _last_buy_r = r

    _orders_sent += len(orders)
    return orders[:14]


if __name__ == "__main__":
    makefun_bars.run(on_batch, on_hello=_reset)
