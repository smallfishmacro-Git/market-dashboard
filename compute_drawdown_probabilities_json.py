"""
compute_drawdown_probabilities_json.py - chances of a fall and what to do about them, for the Market Risk site (27 December 2026).

  CHANCES    P(the S&P 500 closes at least X% below today's close at some point in the next H sessions), X = 2 to 15%, H = 10 to 63 sessions.
             The mean of two forecasts, both refitted every January on days whose outcome was known by then:
               1 volatility only: past worst falls divided by the volatility expected on their day, rescaled to the volatility expected now
               2 logistic regression on volatility, trend and breadth (the inputs of the Market Risk Score)
             126 sessions were tested as well: no better than the historical frequency, so there is no forecast, only the frequency.
  STATE      one of six situations, first match wins. Only the first state after "Exhaustion" had protection that did not cost money on average
               Exhaustion   RSI (14) below 30, or VIX above VIX3M with the VIX in the top tenth of five years
               Attractive   a tactical hedge of the model is on (Hedge Opportunity Score or correlation alert)
               Rally        the rally hedge is on: a bounce below the 200-day average with high pressure (Short the Rally 2.0)
               Late stage   volatility brake above 15%, or below the 200-day average with the VIX above its five-year median
               Elevated     chance of a 5% fall within 21 sessions at least 1.25 times its usual frequency
               Normal       everything else
  TRADE      short Micro E-mini futures at the size of the model hedge. The put spread is priced from live SPY quotes if they arrive and are usable;
             otherwise it is estimated from the VIX and marked as an estimate.

Runs after compute_market_risk_model_json.py and uses its inputs and rules. drawdown_probabilities_study.json holds the fixed results of the study.
"""
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from sklearn.linear_model import LinearRegression

import compute_market_risk_model_json as M

OUT = os.environ.get("DRAWDOWN_OUT", os.path.join(M.DATA, "drawdown_probabilities.json"))
STUDY = os.path.join(M.DATA, "drawdown_probabilities_study.json")
FALLS, HORIZONS = (.02, .03, .05, .07, .10, .15), (10, 21, 42, 63)
SPANS = {"v5": 5, "v21": 21, "v63": 63, "v252": 252}
COLS = M.VOL + M.TREND + M.BREADTH
STATES = ["Normal", "Elevated", "Late stage", "Attractive", "Exhaustion", "Rally"]
rnd, iso, col = M.rnd, M.iso, M.col


# ---------- chances ----------
def worst(p, h):
    """Lowest close of the next h sessions against today's close; 0 if it never closes lower."""
    v = p.to_numpy(float)
    out = np.full(len(v), np.nan)
    out[:len(v) - h] = np.lib.stride_tricks.sliding_window_view(v, h + 1)[:, 1:].min(axis=1) / v[:len(v) - h] - 1
    return pd.Series(np.minimum(out, 0), p.index)


def years(ix, first):
    for y in range(first, ix[-1].year + 1):
        yield y, ix.searchsorted(pd.Timestamp(f"{y}-01-01")), ix.searchsorted(pd.Timestamp(f"{y + 1}-01-01"))


def realised(p, n):
    """Volatility of the last n sessions, in logs."""
    return np.log(((np.log(p).diff() ** 2).rolling(n).mean() * 252) ** .5)


def vol_inputs(p, vix):
    return pd.DataFrame({k: realised(p, n) for k, n in SPANS.items()}).assign(vix=np.log(vix / 100)).replace(-np.inf, np.nan)


def vol_model(Z, fut, i0, h):
    """The regression of a year that starts at row i0, on every third day whose outcome was known by then."""
    t = np.arange(252, i0 - h)[::3]
    A, b = Z.iloc[t], fut.iloc[t]
    ok = A.notna().all(axis=1) & b.notna()
    return LinearRegression().fit(A[ok], b[ok])


def volatility(p, vix, h):
    """Expected volatility over the next h sessions: regression in logs on the last 5, 21, 63 and 252 sessions, and on the VIX from 1996."""
    Z, fut, out = vol_inputs(p, vix), realised(p, h).shift(-h), pd.Series(np.nan, p.index)
    for y, i0, i1 in years(p.index, 1968):
        for cols in ([list(SPANS)] if y < 1996 else [list(SPANS), list(Z)]):
            now = Z[cols].iloc[i0:i1]
            has = now.notna().all(axis=1)
            q = pd.Series(np.nan, now.index)
            if has.any():
                q[has] = vol_model(Z[cols], fut, i0, h).predict(now[has])
            out.iloc[i0:i1] = q.fillna(out.iloc[i0:i1])
    return np.exp(out)


def scaled(low, S, h):
    """Forecast 1. Share of past days whose worst fall, in units of their own expected volatility, was as deep as X is now."""
    unit = S * np.sqrt(h / 252)
    z, out = np.log1p(low) / unit, {x: pd.Series(np.nan, low.index) for x in FALLS}
    for _, i0, i1 in years(low.index, 1980):
        a, s = np.sort(z.iloc[:i0 - h].dropna().to_numpy()), unit.iloc[i0:i1].to_numpy()
        for x in FALLS:
            out[x].iloc[i0:i1] = np.where(np.isfinite(s), np.searchsorted(a, np.log1p(-x) / s, side="right") / len(a), np.nan)
    return out


def logistic(low, X, h, x):
    """Forecast 2."""
    ix, y = low.index, (low <= -x).astype(float).where(low.notna())
    out, start = pd.Series(np.nan, ix), ix.searchsorted(pd.Timestamp("1966-01-01"))
    for _, i0, i1 in years(ix, 1980):
        t = np.arange(start, i0 - h)[::5]
        t = t[y.iloc[t].notna().to_numpy()]
        if y.iloc[t].sum() < 5:
            out.iloc[i0:i1] = y.iloc[:i0 - h].mean()
            continue
        chance, _ = M.fit(X, y, t)
        out.iloc[i0:i1] = chance(X.iloc[i0:i1])
    return out


def ordered(A):
    """A deeper fall is never likelier than a smaller one, a longer window never safer than a shorter one. A: days x horizons x falls."""
    A = np.maximum.accumulate(A, axis=1)
    return np.minimum.accumulate(A, axis=2)


def chances(p, vix, X):
    low = {h: worst(p, h) for h in HORIZONS}
    S = {h: volatility(p, vix, h) for h in HORIZONS}
    A = np.stack([np.stack([(a[x] + logistic(low[h], X, h, x)).to_numpy() / 2 for x in FALLS], axis=1) for h, a in ((h, scaled(low[h], S[h], h)) for h in HORIZONS)], axis=1)
    A = ordered(A)
    return low, S, {(h, x): pd.Series(A[:, i, j], p.index) for i, h in enumerate(HORIZONS) for j, x in enumerate(FALLS)}


def usual(low, x, h):
    """Frequency known at the time: all days since 1960 whose window has ended."""
    return (low <= -x).astype(float).where(low.notna()).expanding(1000).mean().shift(h)


# ---------- state ----------
def states(rsi, vix, vix3m, b200, brake, near_high, bounce, rel):
    top = vix.rolling(M.YEARS5, min_periods=252).rank(pct=True)
    s = pd.Series("Normal", rsi.index)
    s[rel >= 1.25] = "Elevated"
    s[(brake > .15) | ((b200 < 0) & (top > .5))] = "Late stage"
    s[bounce > 0] = "Rally"
    s[near_high > 0] = "Attractive"
    s[(rsi < 30) | ((vix > vix3m) & (top > .9))] = "Exhaustion"
    return s


# ---------- trades ----------
def black(F, K, T, s, D):
    """Put price and delta (Black 1976)."""
    v = s * np.sqrt(T)
    d1 = np.log(F / K) / v + v / 2
    return D * (K * ndtr(v - d1) - F * ndtr(-d1)), -ndtr(-d1)


def implied(price, F, K, T, D):
    lo, hi = np.full(len(K), .01), np.full(len(K), 4.)
    for _ in range(40):
        m = (lo + hi) / 2
        up = black(F, K, T, m, D)[0] > price
        hi, lo = np.where(up, m, hi), np.where(up, lo, m)
    return (lo + hi) / 2


def quotes_yahoo():
    import yfinance as yf
    t = yf.Ticker("SPY")
    bars = t.history(period="5d", auto_adjust=False)["Close"].dropna()
    when, rows = bars.index[-1].tz_localize(None).normalize(), []
    for e in t.options:
        if 30 <= (pd.Timestamp(e) - when).days <= 65:
            for k, x in zip("CP", t.option_chain(e)[:2]):
                rows.append(x[["strike", "bid", "ask"]].assign(exp=pd.Timestamp(e), type=k))
    return pd.concat(rows, ignore_index=True), float(bars.iloc[-1]), when, "Yahoo, delayed quotes"


def spread(q, S, when, rate, moves):
    """Buy the put with a delta of 0.40, sell the one with 0.15, about 45 days to expiry: the rule of the backtest. Pay the ask, receive the bid.
    moves: past log returns in units of the volatility expected on their day, times the volatility expected now, for a year."""
    q = q[(q.bid > 0) & (q.ask >= q.bid) & (q.ask - q.bid <= np.maximum(.35 * (q.ask + q.bid) / 2, .10))].copy()
    q["dte"], q["mid"] = (q.exp - when).dt.days, (q.bid + q.ask) / 2
    n = q[(q.type == "P") & q.dte.between(30, 65) & q.strike.between(.7 * S, 1.05 * S)].groupby("exp").agg(dte=("dte", "first"), n=("strike", "size"))
    n = n[n.n >= 15]
    if not len(n):
        raise RuntimeError("no expiry with enough usable quotes")
    e = (n.dte - 45).abs().idxmin()
    c, T = q[q.exp == e], n.dte[e] / 365
    D = np.exp(-rate * T)
    pair = c[(c.strike / S - 1).abs() < .02].pivot_table(index="strike", columns="type", values="mid").dropna()
    F = float((pair.index + (pair.C - pair.P) / D).median()) if {"C", "P"} <= set(pair.columns) and len(pair) else S * np.exp((rate - .012) * T)
    if abs(F / S - 1) > .03:
        raise RuntimeError("calls and puts do not fit together")
    u = c[(c.type == "P") & c.strike.between(.7 * S, 1.05 * S)].sort_values("strike").reset_index(drop=True)
    K = u.strike.to_numpy(float)
    u["iv"] = implied(u.mid.to_numpy(float), F, K, T, D)
    u["delta"] = black(F, K, T, u.iv.to_numpy(float), D)[1]
    a, b = u.loc[(u.delta + .40).abs().idxmin()], u.loc[(u.delta + .15).abs().idxmin()]
    cost, width = a.ask - b.bid, a.strike - b.strike
    if not 0 < cost < width:
        raise RuntimeError("the spread has no sensible price")
    return dict(kind="quote", quoted=iso(when), spy=rnd(S, 2), expiry=iso(e), days=int(n.dte[e]), legs=[dict(side=k, strike=rnd(o.strike, 2), bid=rnd(o.bid, 2), ask=rnd(o.ask, 2), iv=rnd(o.iv, 3), delta=rnd(o.delta, 2)) for k, o in (("Buy", a), ("Sell", b))],
                **result(a.strike, b.strike, cost, S, D, moves, n.dte[e]))


def estimate(S, vix, rate, moves, days=45):
    """The same spread priced from the VIX, for a day without usable quotes. Not a market price, and the file says so.
    From 2023 to 2025 the put with a delta of 0.40 had an implied volatility of 0.894 times the VIX, the one with 0.15 of 1.131 times.
    With the ratios of 2008 to 2022, the estimate missed the real cost by 8% of the premium on average in 2023 to 2025."""
    T, D = days / 365, np.exp(-rate * days / 365)
    F = S * np.exp((rate - .012) * T)
    legs = []
    for side, d, k in (("Buy", .40, .894), ("Sell", .15, 1.131)):
        s = k * vix / 100
        K = round(F * np.exp(s * np.sqrt(T) * ndtri(d) + s * s * T / 2))
        price, delta = black(F, K, T, s, D)
        legs.append(dict(side=side, strike=float(K), price=float(price), iv=rnd(s, 3), delta=rnd(delta, 2)))
    a, b = legs
    cost, width = a["price"] - b["price"], a["strike"] - b["strike"]
    return dict(kind="estimate", spy=rnd(S, 2), days=days, legs=[{**x, "price": rnd(x["price"], 2)} for x in legs], **result(a["strike"], b["strike"], cost, S, D, moves, days))


def result(high, low, cost, S, D, moves, days):
    """What a put spread can lose and make."""
    pay = lambda s: np.maximum(high - s, 0) - np.maximum(low - s, 0)
    end = S * np.exp(moves * np.sqrt(days / 365))
    return dict(cost=rnd(cost, 2), costPct=rnd(cost / S, 4), most=rnd(high - low - cost, 2), breakeven=rnd(high - cost, 2), breakevenPct=rnd((high - cost) / S - 1, 4), value=rnd(D * pay(end).mean() / cost, 2),
                payoff=[dict(fall=x, gain=rnd(pay(S * (1 - x)) - cost, 2)) for x in (0., .03, .05, .07, .10, .15)])


def option_trade(asof, spy, vix, rate, moves):
    """Live quotes if they are there, belong to this close and pass the checks. Otherwise the estimate, with the reason."""
    try:
        q, S, when, source = quotes_yahoo()
        if abs((when - asof).days) > 4:
            raise RuntimeError(f"quotes of {iso(when)} do not belong to the close of {iso(asof)}")
        return dict(source=source, **spread(q, S, when, rate, moves)), None
    except Exception as e:
        print(f"no option prices: {type(e).__name__} {str(e)[:160]}")
        return estimate(spy, vix, rate, moves), "No usable live quotes for SPY options at this update. Strikes and cost are estimated from the VIX."


def future(spx):
    """Micro E-mini S&P 500: $5 times the index. The front contract if Yahoo has it, else the index itself."""
    try:
        s = M.yahoo("ES=F", iso(pd.Timestamp.now() - pd.Timedelta(days=10)))
        if abs(s.iloc[-1] / spx - 1) < .04:
            return float(s.iloc[-1]), "E-mini future, last price"
    except Exception as e:
        print("no futures price:", e)
    return float(spx), "S&P 500 index, because no futures price arrived"


def advice(state, n):
    """The instrument for each state, as the study found it. Size is the hedge of the model; nothing here changes it."""
    t, b = max(n["tier"], n["alert"], n["rally"]), n["brake"]
    if t > 0:       # an open hedge ends by its own rules, also in exhaustion; an RSI below 30 has already closed it
        return dict(kind="Keep the open hedge" if state == "Exhaustion" else "Short index futures", size=max(t, b), tactical=max(t, b), cut=0.)
    if state == "Exhaustion":
        return dict(kind="No new hedge", size=b, tactical=0., cut=b)
    if b > .005:
        return dict(kind="Hold less stock", size=b, tactical=0., cut=b)
    return dict(kind="No hedge", size=0., tactical=0., cut=0.)


# ---------- past days with a similar chance ----------
def similar(p, prob, low, state, k=12, gap=63, width=.015):
    """Every past day with nearly the same chance of a 5% fall in a month, and the latest separate ones."""
    q, now = prob[(21, .05)], prob[(21, .05)].iloc[-1]
    near = (q - now).abs() <= width
    done = near & low[63].notna()
    pick = []
    for t in p.index[done][::-1]:
        i = p.index.get_loc(t)
        if all(abs(i - j) > gap for j in pick):
            pick.append(i)
        if len(pick) == k:
            break
    ret = lambda h: p.shift(-h) / p - 1
    share = lambda m: dict(days=int(m.sum()), hit21=rnd((low[21][m] <= -.05).mean(), 4), hit63=rnd((low[63][m] <= -.10).mean(), 4), r21=rnd(ret(21)[m].mean(), 4), r63=rnd(ret(63)[m].mean(), 4))
    return dict(width=width, all=share(done), same=share(done & (state == state.iloc[-1])),
                rows=[dict(date=iso(p.index[i]), prob=rnd(q.iloc[i], 3), state=state.iloc[i], low21=rnd(low[21].iloc[i], 4), low63=rnd(low[63].iloc[i], 4), r21=rnd(ret(21).iloc[i], 4), r63=rnd(ret(63).iloc[i], 4)) for i in pick])


def main():
    t0 = time.time()
    P, C, _ = M.panel()
    f, _, _, X = M.features(P, C)
    p, S0 = P.spx, M.signals(P, f, M.rally(P, f)[0])
    vix3m = M.bar("CBOE_3-Month_VIX_$VXV").reindex(P.index).ffill(limit=3)
    low, S, prob = chances(p, P.vix, X)
    if not all(np.isfinite(q.iloc[-1]) for q in prob.values()):
        raise SystemExit("no chance for the last session. The last good file stays.")
    base = usual(low[21], .05, 21)
    rel = prob[(21, .05)] / base
    st = states(f["rsi"], P.vix, vix3m, f["b200"], S0["brake"], S0["near_high"], S0["rally"], rel)
    since = slice("1966-01-01", None)
    freq = lambda h, x: float((low[h].loc[since].dropna() <= -x).mean())
    half = worst(p, 126).loc[since].dropna()
    matrix = [dict(fall=x, cells=[dict(h=h, prob=rnd(prob[(h, x)].iloc[-1], 4), base=rnd(freq(h, x), 4), week=rnd(prob[(h, x)].iloc[-6], 4)) for h in HORIZONS], base126=rnd((half <= -x).mean(), 4)) for x in FALLS]
    # range of outcomes, volatility forecast only
    lp, fan, moves = np.log(p), [], None
    for h in HORIZONS:
        unit = S[h] * np.sqrt(h / 252)
        i0 = p.index.searchsorted(pd.Timestamp(f"{p.index[-1].year}-01-01")) - h
        z = ((lp.shift(-h) - lp) / unit).iloc[:i0].dropna()
        e, w = np.exp(z * unit.iloc[-1]) - 1, np.expm1((np.log1p(low[h]) / unit).iloc[:i0].dropna() * unit.iloc[-1])
        fan.append(dict(h=h, vol=rnd(S[h].iloc[-1], 4), **{f"q{c}": rnd(np.quantile(e, c / 100), 4) for c in (5, 25, 50, 75, 95)}, end5=rnd((e <= -.05).mean(), 4), low5=rnd((w <= -.05).mean(), 4), lowMedian=rnd(np.median(w), 4), low5pct=rnd(np.quantile(w, .05), 4)))
        if h == 21:
            moves = (z * S[h].iloc[-1]).to_numpy()
    now = dict(tier=float(S0["tier"].iloc[-1]), alert=float(S0["alert"].iloc[-1]), rally=float(S0["rally"].iloc[-1]), brake=float(S0["brake"].iloc[-1]))
    act = advice(st.iloc[-1], now)
    es, esfrom = future(p.iloc[-1])
    option, why = option_trade(p.index[-1], float(P.spy.iloc[-1]), float(P.vix.iloc[-1]), float(P.rf.iloc[-1]) * 252, moves)
    run = int((st[::-1] == st.iloc[-1]).cumprod().sum())
    top = P.vix.rolling(M.YEARS5, min_periods=252).rank(pct=True)
    c = slice(M.CHART_FROM, None)
    doc = dict(computedAt=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), asOf=iso(p.index[-1]), spx=rnd(p.iloc[-1], 2), horizons=HORIZONS, matrix=matrix, fan=fan,
               state=dict(name=st.iloc[-1], days=run, before=st.iloc[-1 - run], rel=rnd(rel.iloc[-1], 2), rsi=rnd(f["rsi"].iloc[-1], 1), vix=rnd(P.vix.iloc[-1], 2), vix3m=rnd(vix3m.iloc[-1], 2), vixRank=rnd(top.iloc[-1], 2), b200=rnd(f["b200"].iloc[-1], 4), brake=rnd(now["brake"], 3), H=rnd(S0["H"].iloc[-1], 0), W=rnd(f["W"].iloc[-1], 2)),
               action={k: rnd(v, 3) if isinstance(v, float) else v for k, v in act.items()}, future=dict(price=rnd(es, 2), source=esfrom, micro=rnd(5 * es, 0)), option=option, optionNote=why, similar=similar(p, prob, low, st),
               series=dict(dates=[iso(d) for d in P.loc[c].index], spx=col(p.loc[c], 2), p5=col(prob[(21, .05)].loc[c], 3), base=col(base.loc[c], 3), p10=col(prob[(63, .10)].loc[c], 3), state=[STATES.index(v) for v in st.loc[c]]), states=STATES, study=json.load(open(STUDY, encoding="utf-8")))
    json.dump(doc, open(OUT + ".tmp", "w", encoding="utf-8"), separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    os.replace(OUT + ".tmp", OUT)
    print(f"{doc['asOf']}: 5% in 21 sessions {prob[(21, .05)].iloc[-1]:.1%} (usual {freq(21, .05):.1%}), {st.iloc[-1]}, {act['kind']} {act['size']:.0%}, option price: {option['kind']} ({time.time() - t0:.0f}s, {os.path.getsize(OUT) / 1e3:.0f} kB)")
    return P, prob, st, S


if __name__ == "__main__":
    main()
