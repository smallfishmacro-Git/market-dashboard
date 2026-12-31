"""
compute_short_the_rally_json.py - Short the Rally 2.0 for the Market Risk site (27 December 2026).

Version 1.0 is the score hedge, the correlation alert and the brake of compute_market_risk_model_json.py. Version 2.0 is 1.0 plus one rule. Since
27 December 2026 the Command center follows 2.0, and 1.0 is kept here for comparison. This script runs first: the other three read the rally hedge
from its file (M.rally).

  RALLY HEDGE  50% of the stocks held, when the S&P 500 is below its 200-day average, has bounced (RSI 14 above 40) and PRESSURE is 0.65 or more
               on two closes. Closed when the index is back above the average, pressure falls below 0.5, or selling is exhausted (RSI below 30)

  PRESSURE     the higher of two readings from 0 to 1, each a mean of 5-year percentile ranks:
    rates       change of the 2-year, the 10-year and a global 10-year yield over 10, 21, 63 and 126 sessions
    defensive   return of utilities, staples and health care minus consumer discretionary, industrials, materials, technology and financials
                over 5, 10, 21, 42, 63 and 126 sessions

Hedge 2.0 = the largest of 1.0 (score, alert, brake) and the rally hedge. Known at the close of t, traded at the close of t+1, 0.03% a side.

DOUBLE PRESSURE  both readings at 0.65 or more within 5% of the high. A warning on the page, not a rule: as a trade it added nothing to 1.0.

DATA  US yields from FRED, one session late. Ten foreign 10-year yields (OECD, monthly, on FRED), usable 47 days after the first of their month.
      Sector funds from Yahoo since December 1998. Before 21 June 2001 the defensive reading comes from the industry returns of Kenneth French, as a
      fixed file (short_the_rally_history.csv). short_the_rally_study.json holds the results of the study, which do not change from day to day.
If an input does not arrive, or is too old, the script stops and the last good JSON stays in place.
"""
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import compute_market_risk_model_json as M

OUT = os.environ.get("SHORT_THE_RALLY_OUT", os.path.join(M.DATA, "short_the_rally.json"))
HISTORY, STUDY = os.path.join(M.DATA, "short_the_rally_history.csv"), os.path.join(M.DATA, "short_the_rally_study.json")
FROZEN = "2026-12-24"                                              # last close seen while the rule was made
DEFENSIVE, CYCLICAL = ["XLU", "XLP", "XLV"], ["XLY", "XLI", "XLB", "XLK", "XLF"]
ABROAD = "DE GB JP CA FR IT AU CH SE NL".split()
RATE_DAYS, SECTOR_DAYS = (10, 21, 63, 126), (5, 10, 21, 42, 63, 126)
HIGH, LOW, BOUNCE, EXHAUSTED, SIZE = .65, .5, 40, 30, .5
START, CHART_FROM, MAX_AGE = "1968-01-01", "2000-01-03", 7
rnd, iso, col, rank5 = M.rnd, M.iso, M.col, M.rank5


# ---------- inputs ----------
def fred(key):
    """One series from the public download of FRED. It refuses requests that pose as a browser."""
    import requests
    err = None
    for i in range(4):
        try:
            r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": key}, timeout=40)
            r.raise_for_status()
            d = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True).iloc[:, 0]
            s = pd.to_numeric(d, errors="coerce").dropna()
            if len(s):
                return s
            err = "empty answer"
        except Exception as e:
            err = e
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"no data for {key}: {err}")


def inputs():
    names = ["DGS2", "DGS10", "DGS1"] + [f"IRLTLT01{c}M156N" for c in ABROAD]
    with ThreadPoolExecutor(4) as pool:
        y = dict(zip(names, pool.map(fred, names)))
    funds = pd.DataFrame({t: M.yahoo(t, "1998-12-01") for t in DEFENSIVE + CYCLICAL})
    return y, funds


# ---------- the two pressures ----------
def on_sessions(s, ix, fill, lag=0, days=0):
    s = s.copy()
    s.index = s.index + pd.Timedelta(days=days)
    return s.reindex(ix.union(s.index)).ffill(limit=fill).reindex(ix).shift(lag)


def pressure(changes):
    """Mean of the 5-year percentile ranks. Empty as long as one of them is missing."""
    return pd.concat([rank5(c) for c in changes], axis=1).mean(axis=1, skipna=False)


def rates(y, ix):
    two, ten = on_sessions(y["DGS2"], ix, 5, 1).fillna(on_sessions(y["DGS1"], ix, 5, 1)), on_sessions(y["DGS10"], ix, 5, 1)
    abroad = pd.DataFrame({c: on_sessions(y[f"IRLTLT01{c}M156N"], ix, 70, days=47) for c in ABROAD}).diff().mean(axis=1)
    world = (abroad * .6 + ten.diff() * .4).fillna(0).cumsum()           # built from changes, so that a new country causes no jump
    parts = {"US 2-year yield": two, "US 10-year yield": ten, "Global 10-year yield": world}
    each = {k: pressure([s.diff(n) for n in RATE_DAYS]) for k, s in parts.items()}
    return pd.concat(each.values(), axis=1).mean(axis=1, skipna=False), each, parts


def defensive(funds, early, ix):
    r = np.log(funds.reindex(ix).ffill(limit=3)).diff()
    gap = r[DEFENSIVE].mean(axis=1, skipna=False) - r[CYCLICAL].mean(axis=1, skipna=False)
    return pressure([gap.rolling(n).sum() for n in SECTOR_DAYS]).combine_first(early.reindex(ix)), gap


# ---------- the rule ----------
def rally_hedge(spx, rsi, push):
    below = spx < spx.rolling(200).mean()
    ready = below & (rsi > BOUNCE) & (push >= HIGH)
    return M.hold(ready & ready.shift(1, fill_value=False), ~below | (push < LOW) | (rsi < EXHAUSTED), len(spx)) * SIZE


# ---------- figures ----------
def stats(P, pos, a, b=None):
    x = (P.tr + (M.pnl(P, pos) if pos is not None else 0)).loc[a:b]
    rf, eq = P.rf.loc[a:b], (1 + x).cumprod()
    e, year, fall = x - rf, len(x) / 252, (eq / eq.cummax().clip(lower=1) - 1).min()
    month, base = ((1 + v).groupby(v.index.to_period("M")).prod() - 1 for v in (x, P.tr.loc[a:b]))
    cagr, down = eq.iloc[-1] ** (1 / year) - 1, np.sqrt((e.clip(upper=0) ** 2).mean() * 252)
    h = pos.shift(2).fillna(0).loc[a:b] if pos is not None else x * 0
    return dict(cagr=rnd(cagr * 100, 2), fall=rnd(fall * 100, 1), sharpe=rnd(e.mean() / e.std() * 252 ** .5, 2), sortino=rnd(e.mean() * 252 / down, 2), calmar=rnd(cagr / -fall, 2), vol=rnd(x.std() * 252 ** .5 * 100, 1),
                up=rnd(100 * month[base > 0].mean() / base[base > 0].mean(), 0), down=rnd(100 * month[base < 0].mean() / base[base < 0].mean(), 0), size=rnd(h.mean() * 100, 1),
                cost=None if pos is None else rnd(M.pnl(P, pos).loc[a:b].mean() * 25200, 2))


def falls(p, least=.10):
    """Every fall of the closing index from a peak by at least 10%, until the peak is passed again: (peak, low)."""
    out, top, low = [], p.index[0], p.index[0]
    for d, v in p.items():
        if v >= p[top]:
            if p[low] / p[top] - 1 <= -least:
                out.append((top, low))
            top = low = d
        elif v < p[low]:
            low = d
    if p[low] / p[top] - 1 <= -least:
        out.append((top, low))
    return out


def in_falls(P, one, two):
    x = {k: P.tr + (M.pnl(P, h) if h is not None else 0) for k, h in (("index", None), ("one", one), ("two", two))}
    rows = []
    for a, b in falls(P.spx.loc[START:]):
        i, j = P.index.get_loc(a), P.index.get_loc(b)
        rows.append(dict(peak=iso(a), low=iso(b), days=j - i, spx=rnd((P.spx.iloc[j] / P.spx.iloc[i] - 1) * 100, 1), hedgeOne=rnd(one.iloc[i:j + 1].mean() * 100, 0), hedgeTwo=rnd(two.iloc[i:j + 1].mean() * 100, 0),
                         **{k: rnd(((1 + v.iloc[i + 1:j + 1]).prod() - 1) * 100, 1) for k, v in x.items()}))
    return rows


def rallies(P, pos, rate, dfn):
    """Every rally hedge since 1968 and what it earned on its own."""
    on, x, ex, out = pos.loc[START:] > 0, M.pnl(P, pos), P.tr - P.rf, []
    for _, d in on[on].groupby((on & ~on.shift(1, fill_value=False)).cumsum()):
        a, b = P.index.get_loc(d.index[0]), P.index.get_loc(d.index[-1])
        seg = ex.iloc[a + 2:b + 3]
        out.append(dict(start=iso(d.index[0]), end=None if b == len(P) - 1 else iso(P.index[b + 1]), days=len(d), why="Rates" if rate.iloc[a] >= max(HIGH, dfn.iloc[a]) else "Defensive",
                        move=rnd(((1 + seg).prod() - 1) * 100, 1) if len(seg) else None, result=rnd(x.iloc[a + 2:b + 4].sum() * 100, 1)))
    return out


def next_steps(on, below, push, rsi):
    """What has to happen for the rally hedge to open or to close, as (text, met today)."""
    if on:
        return [("The S&P 500 closes above its 200-day average", not below), (f"Pressure falls below {LOW * 100:.0f}", push < LOW), (f"The RSI falls below {EXHAUSTED}: selling is exhausted", rsi < EXHAUSTED)]
    return [("The S&P 500 is below its 200-day average", below), (f"The RSI is above {BOUNCE}: the index has bounced", rsi > BOUNCE), (f"Pressure is {HIGH * 100:.0f} or more on two closes", push >= HIGH)]


cut = lambda v: np.floor(v * 1000 + 1e-7) / 10                        # one decimal, never rounded up: 64.96 must not read as 65


def main():
    t0 = time.time()
    P, C, _ = M.panel()
    f, *_ = M.features(P, C)
    S, ix, p, i = M.signals(P, f), P.index, P.spx, -1
    y, funds = inputs()
    late = {k: (ix[-1] - s.index[-1]).days for k, s in {"US yields": y["DGS10"], "2-year yield": y["DGS2"], "sector funds": funds.dropna()}.items()}
    if max(late.values()) > MAX_AGE:
        raise SystemExit(f"inputs too old, in days: {late}. The last good file stays.")
    rate, each, raw = rates(y, ix)
    dfn, gap = defensive(funds, pd.read_csv(HISTORY, index_col=0, parse_dates=True)["defensive"], ix)
    push = pd.concat([rate, dfn], axis=1).max(axis=1, skipna=False)
    if not np.isfinite(push.iloc[i]) or not np.isfinite(f["W"].iloc[i]):
        raise SystemExit("no pressure for the last session. The last good file stays.")
    rally, one = rally_hedge(p, f["rsi"], push), S["hedge"]
    two, ma = np.maximum(one, rally), p.rolling(200).mean()
    near, both = f["dd"] >= -.05, (rate >= HIGH) & (dfn >= HIGH)
    below, on = bool(p.iloc[i] < ma.iloc[i]), bool(rally.iloc[i] > 0)
    now = dict(date=iso(ix[i]), spx=rnd(p.iloc[i], 2), average=rnd(ma.iloc[i], 2), gap=rnd((p.iloc[i] / ma.iloc[i] - 1) * 100, 1), rsi=rnd(f["rsi"].iloc[i], 1), below=below,
               one=rnd(one.iloc[i], 3), two=rnd(two.iloc[i], 3), tactical=rnd(S["tactical"].iloc[i], 2), brake=rnd(S["brake"].iloc[i], 3), rally=rnd(rally.iloc[i], 2), before=rnd(rally.iloc[-2], 2),
               pressure=cut(push.iloc[i]), rates=cut(rate.iloc[i]), defensive=cut(dfn.iloc[i]), week=dict(rates=rnd(rate.iloc[-6] * 100, 0), defensive=rnd(dfn.iloc[-6] * 100, 0)),
               parts=[dict(name=k, value=rnd(v.iloc[i] * 100, 0), month=rnd(raw[k].diff(21).iloc[i] * 100, 0), half=rnd(raw[k].diff(126).iloc[i] * 100, 0)) for k, v in each.items()],
               sectors=[dict(days=n, gap=rnd(gap.rolling(n).sum().iloc[i] * 100, 1)) for n in SECTOR_DAYS],
               double=bool(near.iloc[i] and both.iloc[i]), ready=bool(below and f["rsi"].iloc[i] > BOUNCE and push.iloc[i] >= HIGH), steps=[dict(text=t, met=bool(m)) for t, m in next_steps(on, below, push.iloc[i], f["rsi"].iloc[i])])
    periods = [("all", "Since 1968", START, None), ("bear", "1968 to 2011", START, "2011-12-31"), ("recent", "Since 2012", "2012-01-01", None)]
    if (ix > FROZEN).sum() >= 21:
        periods.append(("live", "Live, after the rule was fixed", iso(ix[ix > FROZEN][0]), None))
    c, w = p.loc[CHART_FROM:].index, lambda s, d: col(s.loc[CHART_FROM:], d)
    eq = {k: (1 + (P.tr + (M.pnl(P, h) if h is not None else 0)).loc[START:]).cumprod().resample("W-FRI").last().dropna() for k, h in (("index", None), ("one", one), ("two", two))}
    doc = dict(computedAt=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), asOf=now["date"], frozen=FROZEN, liveDays=int((ix > FROZEN).sum()), now=now,
               series=dict(dates=[iso(d) for d in c], spx=w(p, 1), average=w(ma, 1), rates=w(cut(rate), 1), defensive=w(cut(dfn), 1), one=w(one, 2), two=w(two, 2), rally=w(rally, 1), double=w((near & both) * 1., 0)),
               curve=dict(dates=[iso(d) for d in eq["one"].index], **{k: col(v, 3) for k, v in eq.items()}),
               tables=[dict(key=k, name=n, start=a, end=b, rows=[dict(key=q, **stats(P, h, a, b)) for q, h in (("index", None), ("one", one), ("two", two))]) for k, n, a, b in periods],
               falls=in_falls(P, one, two), rallies=rallies(P, rally, rate, dfn), study=json.load(open(STUDY, encoding="utf-8")),
               inputs={"S&P 500": iso(ix[-1]), "US yields": iso(y["DGS10"].index[-1]), "Foreign yields, month": iso(max(y[f"IRLTLT01{k}M156N"].index[-1] for k in ABROAD)), "Sector funds": iso(funds.dropna().index[-1])})
    json.dump(doc, open(OUT + ".tmp", "w", encoding="utf-8"), separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    os.replace(OUT + ".tmp", OUT)
    print(f"{now['date']}: 1.0 {now['one']:.0%}, 2.0 {now['two']:.0%}, rates {now['rates']}, defensive {now['defensive']} ({time.time() - t0:.0f}s, {os.path.getsize(OUT) / 1e3:.0f} kB)")
    return P, one, two, rate, dfn, rally


if __name__ == "__main__":
    main()
