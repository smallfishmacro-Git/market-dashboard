"""
compute_market_risk_center_json.py - the command center of the Market Risk site (27 December 2026).

Four layers, each in its own file:
  scores       compute_market_risk_model_json.py          Market Risk Score, Hedge Opportunity Score, hedge rules
  forecasts    compute_drawdown_probabilities_json.py     chances of a fall, state of the market, price of the put spread
  decisions    market_risk_strategy.py                    what follows from the readings of today
  this file    puts the readings together, runs the backtests and the scenarios, and writes three files for the site
    market_risk_center.json     what to do now, what comes next, instruments, components, scenarios
    market_risk_evidence.json   backtests with their equity curves, periods, history of the indicators
    market_risk_parts.json      every reading behind the four signals for each session since 2000, and what the other models of the site did

BACKTESTS  known at the close of t, traded at the close of t+1, earning from t+2. Futures 0.03% a side, Treasuries 0.04%. With dividends and interest.
SCENARIOS  ten more sessions are added to the real history and the scores, chances and rules are computed again with the models of today. Nothing is
           forecast: a scenario answers "what would the model say if", not "what will happen".
VERSION    since 27 December 2026 the hedge is Short the Rally 2.0. "one" in the backtests is the Command center as it was before, without the rally hedge.
Runs after the other three. If prices are missing or a check fails, the script stops and the last good files stay in place.
"""
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import compute_drawdown_probabilities_json as D
import compute_market_risk_model_json as M
import compute_short_the_rally_json as R
import market_risk_strategy as T

OUT = os.environ.get("CENTER_OUT", os.path.join(M.DATA, "market_risk_center.json"))
EVIDENCE = os.environ.get("EVIDENCE_OUT", os.path.join(M.DATA, "market_risk_evidence.json"))
PARTS = os.environ.get("PARTS_OUT", os.path.join(M.DATA, "market_risk_parts.json"))
PARTS_FROM = "2000-01-03"
rnd, iso, col = M.rnd, M.iso, M.col
FALL_AT = {10: .03, 21: .05, 42: .07, 63: .10}                     # the fall that is watched at each horizon
VIXY_MODEL = "Fixed eVRP(5D)+MA30"                                 # the version of the VIXY model with the best return per risk
FUT, BOND = .0003, .0004


def load(name):
    try:
        return json.load(open(os.path.join(M.DATA, name), encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"without {name}: {e}")
        return None


# ---------- backtests ----------
def positions(P, S, MR, prob):
    """The size of each hedge as decided at the close: (part in short futures, part moved from stocks to Treasuries)."""
    two = lambda c: c & c.shift(1, fill_value=False)
    none, tact, one, b = P.spx * 0., S["tactical"], S["near_high"], S["brake"]
    split = lambda t: (t, (b - t).clip(lower=0).where(b >= .05, 0.))
    below = P.spx < P.spx.rolling(200).mean()
    return {"hold": (none, none), "trend": (two(below) * 1., none), "risk": (two(MR[21] >= 80) * .5, none), "opportunity": (S["tier"], none),
            "chance": (two(prob[(21, .05)] >= .25) * .5, none), "rally": (S["rally"], none), "system": (S["hedge"], none), "one": split(one), "dynamic": split(tact)}


def returns(P, ief, pos):
    """What the hedge adds to a portfolio of stocks each day."""
    f, c = (x.shift(2).fillna(0) for x in pos)
    x = -f * (P.tr - P.rf) - f.diff().abs().fillna(0) * FUT
    if c.any():
        x = x + (c * (ief - P.tr)).fillna(0) - c.diff().abs().fillna(0) * BOND
    return x


def stats(r, base, rf, add, size):
    """r: portfolio, base: stocks alone, add: result of the hedge, size: hedge that was on. All daily, same days."""
    n = len(r) / 252
    eq, be = (1 + r).cumprod(), (1 + base).cumprod()
    cagr, fall, bfall = eq.iloc[-1] ** (1 / n) - 1, (eq / eq.cummax() - 1).min(), (be / be.cummax() - 1).min()
    e, vol = r - rf, r.std() * 252 ** .5
    m = pd.concat([base, r], axis=1).groupby([r.index.year, r.index.month]).agg(lambda s: (1 + s).prod() - 1).to_numpy()
    up, c = m[:, 0] > 0, size.mean()
    on = size > .02
    k = (on & ~on.shift(1, fill_value=False)).cumsum().where(on)
    t, d = add[on].groupby(k[on]).sum(), on.groupby(k).sum()
    if on.iloc[-1]:
        t, d = t.iloc[:-1], d.iloc[:-1]                             # the open one is not finished
    q = lambda v, x=2: rnd(v, x) if len(t) else None
    fixed = base - c * e_base(base, rf)
    fx = (1 + fixed).cumprod()
    return dict(cagr=rnd(cagr * 100, 2), fall=rnd(fall * 100, 1), sharpe=rnd(e.mean() * 252 / vol, 2), sortino=rnd(e.mean() * 252 / np.sqrt((e.clip(upper=0) ** 2).mean() * 252), 2), calmar=rnd(cagr / -fall, 2), vol=rnd(vol * 100, 1),
                up=rnd(m[up, 1].mean() / m[up, 0].mean() * 100, 0), down=rnd(m[~up, 1].mean() / m[~up, 0].mean() * 100, 0), avoided=rnd((1 - fall / bfall) * 100, 0) if c > 0 else None, cost=rnd(add.mean() * 25200, 2) if c > 0 else None,
                fixed=rnd((fx.iloc[-1] ** (1 / n) - 1) * 100, 2) if c > 0 else None, fixedFall=rnd((fx / fx.cummax() - 1).min() * 100, 1) if c > 0 else None, size=rnd(c * 100, 1), trades=int(len(t)) if c > 0 else None, days=q(d.mean(), 0), win=q((t > 0).mean() * 100, 0),
                gain=q(t[t > 0].mean() * 100), loss=q(t[t <= 0].mean() * 100))


e_base = lambda base, rf: base - rf


PERIODS = [("2011", "2011-01-04", "Since 2011, all models"), ("2003", "2003-01-02", "Since 2003"), ("1980", "1981-01-02", "Since 1981"), ("2019", "2019-01-02", "Since 2019")]
STORMS = [("Black Monday", "1987-08-25", "1987-12-04"), ("Kuwait war", "1990-07-16", "1990-10-11"), ("Russia and LTCM", "1998-07-17", "1998-08-31"), ("End of the internet boom", "2000-03-24", "2002-10-09"), ("Financial crisis", "2007-10-09", "2009-03-09"), ("Flash crash and Greece", "2010-04-23", "2010-07-02"),
          ("US downgrade, euro crisis", "2011-04-29", "2011-10-03"), ("China and oil", "2015-07-20", "2016-02-11"), ("Volatility shock", "2018-01-26", "2018-02-08"), ("Rate fears", "2018-09-20", "2018-12-24"), ("Covid", "2020-02-19", "2020-03-23"), ("Inflation and rate rises", "2022-01-03", "2022-10-12"), ("Tariffs", "2025-02-19", "2025-04-08")]
SUNNY = [("Recovery of the 1980s", "1982-08-12", "1987-08-25"), ("The 1990s", "1990-10-11", "1998-07-17"), ("Housing boom", "2002-10-09", "2007-10-09"), ("After the crisis", "2009-03-09", "2011-04-29"), ("Calm 2012 to 2014", "2012-01-03", "2014-12-31"), ("Calm 2017", "2017-01-03", "2017-12-29"), ("After Covid", "2020-03-23", "2022-01-03"), ("2023 and 2024", "2022-10-12", "2024-12-31")]


def backtests(P, ief, pos, vixy, frozen):
    add = {k: returns(P, ief, v) for k, v in pos.items()}
    size = {k: (v[0] + v[1]).shift(2).fillna(0) for k, v in pos.items()}
    first = {k: "1981-01-02" for k in pos} | {"dynamic": "2003-01-02", "one": "2003-01-02"}
    if vixy is not None:                                            # published equity of the VIXY model, on the days of the index
        eq = vixy["equity"].reindex(P.index).ffill()
        add["vixy"], size["vixy"], first["vixy"] = (eq.pct_change(fill_method=None) - P.tr).fillna(0), vixy["weight"].reindex(P.index).ffill().fillna(0), "2011-01-04"
    order = [k for k in ("hold", "vixy", "trend", "risk", "opportunity", "chance", "rally", "system", "one", "dynamic") if k in add]
    table = []
    for key, a, name in PERIODS + [("live", iso(frozen + pd.Timedelta(days=1)), "New to the model")]:
        ix = P.index[P.index >= a]
        if len(ix) < 21:
            table.append(dict(key=key, name=name, start=a, days=len(ix), rows=None))
            continue
        table.append(dict(key=key, name=name, start=iso(ix[0]), end=iso(ix[-1]), days=len(ix), rows=[dict(key=k, **stats((P.tr + add[k])[ix], P.tr[ix], P.rf[ix], add[k][ix], size[k][ix])) for k in order if first[k] <= a or key == "live"]))
    # one path for each rule, weekly
    week = lambda s: s.groupby([s.index.isocalendar().year, s.index.isocalendar().week], sort=False).tail(1)
    ix = P.loc["2002-12-27":].index
    lines = {k: ((1 + (P.tr + add[k])[ix].where(ix >= first[k], np.nan)).cumprod()) for k in order}
    lines = {k: week(v) for k, v in lines.items()}
    curve = dict(dates=[iso(d) for d in lines["hold"].index], **{k: col(v, 3) for k, v in lines.items()})
    grow = lambda s: rnd(((1 + s).prod() - 1) * 100, 1)
    per = [dict(kind=kind, name=nm, start=a, end=b, spx=grow(P.tr.loc[a:b]), rows={k: grow((P.tr + add[k]).loc[a:b]) for k in order if first[k] <= a}, size={k: rnd(size[k].loc[a:b].mean() * 100, 0) for k in order if first[k] <= a and k != "hold"}) for kind, L in (("storm", STORMS), ("sun", SUNNY)) for nm, a, b in L]
    return table, curve, per, add, size


def patient(c, band):
    """The part cut from the stocks, changed only when the model has moved by the band or more since the last change."""
    v, cur = c.to_numpy(float).copy(), 0.
    for i, x in enumerate(v):
        cur = x if x == 0 or cur == 0 or abs(x - cur) >= band else cur
        v[i] = cur
    return pd.Series(v, c.index)


def rebalancing(P, ief, pos, since="2011-01-04"):
    """The same rule followed to the point, and with fewer trades."""
    out = []
    for band in (0., .05, .10, .20):
        p = (pos[0], patient(pos[1], band))
        x, h, ix = returns(P, ief, p), (p[0] + p[1]).shift(2).fillna(0), P.loc[since:].index
        q = stats((P.tr + x)[ix], P.tr[ix], P.rf[ix], x[ix], h[ix])
        out.append(dict(band=band, changes=rnd(((p[0].diff().abs() + p[1].diff().abs()).loc[since:] > 1e-9).mean() * 252, 0), **{k: q[k] for k in ("cagr", "fall", "sharpe")}))
    return out


def after_signal(P, pos, vixy):
    """What followed at each horizon while a signal was on, and after it had just come on. Hedge: a short future held for exactly that long."""
    out = []
    ex = np.log1p(P.tr - P.rf).cumsum()
    on = {k: (v[0] + v[1]) > .02 for k, v in pos.items() if k not in ("hold", "system", "one")}
    on["any"] = P.spx > 0
    if vixy is not None:
        on["vixy"] = vixy["weight"].reindex(P.index).ffill().fillna(0) > 0
    for key, a in (("2011", "2011-01-04"), ("1981", "1981-01-02")):
        for h in D.HORIZONS:
            fwd, low = np.expm1(ex.shift(-h - 1) - ex.shift(-1)).loc[a:], D.worst(P.spx, h).loc[a:]
            hedge = -fwd - 2 * FUT
            for k, s in on.items():
                if k in ("vixy", "dynamic") and key == "1981":
                    continue
                s = s.loc[a:] & hedge.notna()
                new = s & ~s.shift(1, fill_value=False)
                if s.sum():
                    out.append(dict(since=key, h=h, key=k, days=int(s.sum()), starts=int(new.sum()) if k != "any" else None, hedge=rnd(hedge[s].mean() * 100, 2), win=rnd((hedge[s] > 0).mean() * 100, 0), fall=rnd((low[s] <= -FALL_AT[h]).mean() * 100, 0), hedgeNew=rnd(hedge[new].mean() * 100, 2) if k != "any" else None, winNew=rnd((hedge[new] > 0).mean() * 100, 0) if k != "any" else None))
    return out


def joining_late(P, t, held):
    """The hedges that were still on after so many sessions: what a hedge opened only then added until the model closed it, at full size."""
    on, ex, rest = t > 0, P.tr - P.rf, []
    for _, d in t[on].groupby((on & ~on.shift(1, fill_value=False)).cumsum()):
        a, b = P.index.get_loc(d.index[0]), P.index.get_loc(d.index[-1])
        if len(d) > held and b + 3 <= len(P):
            rest.append((b - a - held, -((1 + ex.iloc[a + held + 1:b + 3]).prod() - 1) - 2 * FUT))
    if len(rest) < 10:
        return None
    n, r = np.array(rest).T
    return dict(start=iso(t.index[-held]), sessions=held, cases=len(r), mean=rnd(r.mean(), 4), win=rnd((r > 0).mean(), 2), more=rnd(n.mean(), 0))


# ---------- instruments ----------
# code, price, fund that shows how it moves (daily futures closes are taken at another hour than the index), name, dollars a point
FUTURES = [("MES", "ES=F", "SPY", "Micro E-mini S&P 500", 5), ("ES", "ES=F", "SPY", "E-mini S&P 500", 50), ("MNQ", "NQ=F", "QQQ", "Micro E-mini Nasdaq 100", 2), ("NQ", "NQ=F", "QQQ", "E-mini Nasdaq 100", 20), ("M2K", "RTY=F", "IWM", "Micro E-mini Russell 2000", 5), ("RTY", "RTY=F", "IWM", "E-mini Russell 2000", 50)]
FUNDS = [("SH", "S&P 500, one times opposite", -1), ("PSQ", "Nasdaq 100, one times opposite", -1), ("RWM", "Russell 2000, one times opposite", -1), ("SDS", "S&P 500, two times opposite", -2), ("QID", "Nasdaq 100, two times opposite", -2)]


def instruments(P):
    """Last price of each contract or fund, and how it moved with the S&P 500 over the last year. What does not arrive is left out and named."""
    since, spx, out, missing, seen = iso(P.index[-1] - pd.Timedelta(days=420)), P.spx.pct_change(fill_method=None), [], [], {}

    def get(t):
        if t not in seen:
            try:
                seen[t] = M.yahoo(t, since)
            except Exception as e:
                print(f"no price for {t}: {e}")
                seen[t] = None
        return seen[t]
    for code, t, like, name, mult, lev in [(*x, 1) for x in FUTURES] + [(t, t, t, n, 1, k) for t, n, k in FUNDS]:
        s, m = get(t), get(like)
        if s is None or m is None or (P.index[-1] - s.index[-1]).days > 7:
            missing.append(code)
            continue
        z = pd.concat([m.reindex(P.index).pct_change(fill_method=None), spx], axis=1).dropna().iloc[-252:]
        c = np.cov(z.to_numpy().T)
        out.append(dict(code=code, name=name, kind="future" if lev == 1 else "fund", price=rnd(s.iloc[-1], 2), date=iso(s.index[-1]), mult=mult, lev=lev, beta=rnd(c[0, 1] / c[1, 1], 3), corr=rnd(c[0, 1] / (c[0, 0] * c[1, 1]) ** .5, 3), vol=rnd(c[0, 0] ** .5 * 252 ** .5, 4)))
    return dict(list=out, missing=missing, spxVol=rnd(spx.iloc[-252:].std() * 252 ** .5, 4))


# ---------- components ----------
def percentile(s, n=M.YEARS5):
    return s.rolling(n, min_periods=M.MINP).rank(pct=True)


def components(P, f, us, world, X, chance, push, now):
    """Six groups. The first four move the scores, sentiment and macro are shown for context: in the study they added nothing."""
    ix = P.index

    def put(s, fill=5):
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.reindex(ix.union(s.index)).ffill(limit=fill).reindex(ix)
    v3, move = put(M.bar("CBOE_3-Month_VIX_$VXV")), put(M.bar("Move_Index_$MOVE"))
    hy = put(M.high_yield())
    ig = pd.read_csv(os.path.join(M.BASE, "historical", "credit_spreads", "BAMLC0A0CM.csv"))
    ig = pd.Series(pd.to_numeric(ig["close"], errors="coerce").to_numpy(), index=pd.to_datetime(ig.iloc[:, 0]).dt.normalize()).dropna()
    ig = ig * (100 if ig.median() < 20 else 1)
    rr = load("risk_regime.json")
    real = None
    if rr:
        d = pd.to_datetime(rr["dates"])
        ig, real = pd.Series(rr["ig_oas"], d, dtype=float).dropna().combine_first(ig), pd.Series(rr["real5"], d, dtype=float).dropna()
    fg = pd.read_csv(os.path.join(M.DATA, "cnn_fear_greed.csv"), parse_dates=[0], index_col=0).iloc[:, 0].dropna()
    iss = P.adv + P.dec
    # name: (value, share of risk 0 to 1, used by the model, how to print, what it says when high)
    G = {
        "Breadth": [(k, None, us[k], True, "") for k in us if not k.startswith("High-yield")] + [(k, None, world[k], True, "") for k in world] + [("Stocks above 50-day average", put(M.bar("Percent_of_Stocks_Above_50-Day_Average_$MMFI")), None, False, "%")],
        "Momentum": [("Distance from the one-year high", f["dd"] * 100, None, True, "%"), ("Distance from the 200-day average", f["b200"] * 100, None, True, "%"), ("Change over 3 months", P.spx.pct_change(63) * 100, None, True, "%"), ("Change over 12 months", P.spx.pct_change(252) * 100, None, True, "%"), ("RSI, 14 days", f["rsi"], None, True, "")],
        "Volatility": [("Swings over one month, a year", f["rv21"], "high", True, "%"), ("Swings over three months, a year", f["rv63"], "high", True, "%"), ("VIX", P.vix, "high", True, ""), ("VIX against its 3-month version", P.vix / v3, "high", False, "x"), ("VVIX, swings of the VIX", P.vvix, "high", False, "")],
        "Credit": [("High-yield spread, change over 3 months", P.hy.pct_change(63, fill_method=None) * 100, "high", True, "%"), ("High-yield spread", hy, "high", False, "bp"), ("Investment-grade spread", put(ig), "high", False, "bp")],
        "Sentiment": [("CNN Fear & Greed", put(fg), None, False, ""), ("Put/call ratio, single stocks", put(M.bar("Equity_PutCall_Ratio_$CPCS")).rolling(10).mean(), None, False, "x"), ("Put/call ratio, all options", put(M.bar("Total_PutCall_Ratio_$CPC")).rolling(10).mean(), None, False, "x")],
        "Macro and liquidity": [("MOVE, swings of Treasury yields", move, "high", False, ""), ("3-month bill rate, change over 12 months", (P.rf * 25200).diff(252), "high", False, "pt")] + ([("5-year real yield", put(real), "high", False, "%")] if real is not None else []),
    }
    level = {"A/D line": None, "Summation index": None, "Stocks above 200-day average": P.a200, "New highs minus new lows": None}
    base, H = float(chance[21](X.iloc[-1:])[0]), now["H"]
    drive = {}
    for g, cols in M.FAMILIES.items():                              # the chance of today if this group stood at its average
        z = push[21](X.iloc[-1:]).iloc[0]
        odds = np.log(base / (1 - base)) - z[cols].sum()
        drive[g] = base - 1 / (1 + np.exp(-odds))
    dd, rsi = f["dd"].iloc[-1:], f["rsi"].iloc[-1:]
    last_us, last_w = us.iloc[-1], world.iloc[-1]

    def hos(u, w):
        W = np.nanmean([u.mean(), w.mean()])
        return float(M.opportunity(dd, pd.Series(W, dd.index), rsi)[0].iloc[0])
    spread = [k for k in us if k.startswith("High-yield")]
    neutral_b, neutral_c = last_us.copy(), last_us.copy()
    neutral_b[[k for k in us if k not in spread]] = .5
    neutral_c[spread] = .5
    hosnow = hos(last_us, last_w)
    gives = {"Breadth": dict(chance=drive["Breadth"], H=hosnow - hos(neutral_b, last_w * 0 + .5)), "Momentum": dict(chance=drive["Trend"], H=None), "Volatility": dict(chance=drive["Volatility"], H=0.), "Credit": dict(chance=0., H=hosnow - hos(neutral_c, last_w)), "Sentiment": None, "Macro and liquidity": None}
    out, hist = [], {}
    grid = P.loc[M.CHART_FROM:].iloc[::-5].index[::-1]
    for g, items in G.items():
        L = []
        for name, value, risky, used, unit in items:
            q = risky if isinstance(risky, pd.Series) else percentile(value) if value is not None else None
            v = value if value is not None else level.get(name)
            if q is None or not np.isfinite(q.iloc[-1]):
                L.append(dict(name=name, missing=True))
                continue
            L.append(dict(name=name, used=used, unit="%" if name == "Stocks above 200-day average" else unit, value=rnd(v.iloc[-1], 2) if v is not None else None, rank=rnd(q.iloc[-1], 3), month=rnd(q.iloc[-22], 3), kind="weak" if isinstance(risky, pd.Series) else risky or "level"))
            hist[name] = dict(rank=col(q.reindex(grid) * 100, 0), value=col(v.reindex(grid), 2) if v is not None else None)
        ok = [i for i in L if not i.get("missing")]
        main = [i for i in ok if i["used"]] or ok
        risk_of = lambda i, c: i[c] if i["kind"] in ("weak", "high") else 1 - i[c]
        out.append(dict(group=g, used=gives[g] is not None, chance=rnd(gives[g]["chance"], 4) if gives[g] else None, H=rnd(gives[g]["H"], 1) if gives[g] and gives[g]["H"] is not None else None, rank=rnd(np.mean([risk_of(i, "rank") for i in main]), 3) if main and g != "Sentiment" else None, month=rnd(np.mean([risk_of(i, "month") for i in main]), 3) if main and g != "Sentiment" else None, items=L))
    return out, dict(dates=[iso(d) for d in grid], spx=col(P.spx.reindex(grid), 1), items=hist)


# ---------- scenarios ----------
SCEN = dict(spx=[-.10, -.07, -.05, -.03, 0., .03, .05], vix=[-.2, 0., .2, .5, 1.], internals=[-.3, -.15, 0., .15, .3], credit=[-50, 0, 50, 150])
STEPS = 10


class Scenarios:
    """The models of this year, ready to be asked about a history that is ten sessions longer."""

    def __init__(s, P, C, f, us, world, X, S, prob, low, vol, vix3m, base):
        p, ix = P.spx, P.index
        year, i0 = ix[-1].year, ix.searchsorted(pd.Timestamp(f"{ix[-1].year}-01-01"))
        s.P, s.C, s.f, s.us, s.world, s.X, s.S, s.vix3m, s.base = P, C, f, us, world, X, S, vix3m, base
        s.chance, s.push = {}, {}
        for h in M.FALLS:
            s.chance[h], s.push[h] = M.fit(X, M.risk_outcome(p, h), M.risk_rows(ix, year, h))
        s.rank = {h: np.sort(q.dropna().to_numpy()) for h, q in prob.items()}
        start = ix.searchsorted(pd.Timestamp("1966-01-01"))
        Z = D.vol_inputs(p, P.vix)
        s.vol, s.unit, s.logit = {}, {}, {}
        for h in D.HORIZONS:
            s.vol[h] = D.vol_model(Z, D.realised(p, h).shift(-h), i0, h)
            s.unit[h] = np.sort((np.log1p(low[h]) / (vol[h] * np.sqrt(h / 252))).iloc[:i0 - h].dropna().to_numpy())
            for x in D.FALLS:
                s.logit[(h, x)] = M.fit(X, (low[h] <= -x).astype(float).where(low[h].notna()), np.arange(start, i0 - h)[::5])[0]
        rv, since = f["rv21"], slice("1990-01-01", None)
        s.k = float((rv / P.vix).loc[since].median())               # realised swings for each point of the VIX
        a, b = np.log(P.vix).diff(STEPS), np.log(vix3m).diff(STEPS)
        ok = a.notna() & b.notna()
        s.slow = float(np.polyfit(a[ok], b[ok], 1)[0])              # how far the three-month VIX follows
        s.top = np.sort(P.vix.iloc[-M.YEARS5:].to_numpy())

    def path(s, x, v):
        """Ten sessions: the index moves by x in total, with daily swings that fit the VIX at the end. The VIX moves by v in equal steps."""
        n = 1700
        P, last = s.P.iloc[-n:], s.P.index[-1]
        days = pd.bdate_range(last, periods=STEPS + 1)[1:]
        vix = P.vix.iloc[-1] * np.exp(np.log1p(v) * np.arange(1, STEPS + 1) / STEPS)
        swing = vix[-1] * s.k / 100 / np.sqrt(252)
        r = np.log1p(x) / STEPS + swing * np.where(np.arange(STEPS) % 2, 1, -1)
        more = pd.DataFrame(dict(spx=P.spx.iloc[-1] * np.exp(np.cumsum(r)), vix=vix), index=days)
        Q = pd.concat([P, more])
        C = pd.concat([s.C.iloc[-n:], pd.DataFrame(np.repeat(s.C.iloc[-1:].to_numpy(), STEPS, 0), days, s.C.columns)])
        f, _, _, X = M.features(Q, C)
        Z = D.vol_inputs(Q.spx, Q.vix)
        return f, X.iloc[-1:].copy(), {h: float(np.exp(m.predict(Z.iloc[-1:])[0])) for h, m in s.vol.items()}, float(vix[-1])

    def readings(s, path, shift, wider):
        """Internals move by shift (share of the ranking) and the high-yield spread by wider basis points, both in equal steps."""
        f, X, vol, vix = path
        u1, w1 = s.us.iloc[-1].copy(), s.world.iloc[-1].copy()
        for k in u1.index:
            if k.startswith("High-yield"):
                ch = s.P.hy.pct_change(63, fill_method=None).iloc[-M.YEARS5:]
                then = s.P.hy.iloc[-64 + STEPS]
                if wider:
                    u1[k] = float((ch <= (s.P.hy.iloc[-1] + wider) / then - 1).mean())
            else:
                u1[k] = np.clip(u1[k] + shift, 0, 1)
        w1 = (w1 + shift).clip(0, 1)
        W0, W1 = s.f["W"].iloc[-1], float(np.mean([u1.mean(), w1.mean()]))
        n = max(int(s.heldTier) + 6, 12)                                # far enough back to meet the open hedge before it began
        W = pd.concat([s.f["W"].iloc[-n:], pd.Series(W0 + (W1 - W0) * np.arange(1, STEPS + 1) / STEPS, f["dd"].index[-STEPS:])])
        dd, rsi = f["dd"].reindex(W.index), f["rsi"].reindex(W.index)
        H = M.opportunity(dd, W, rsi)[0]
        tier = float(M.score_hedge(H, W, rsi).iloc[-1])
        X = X.copy()
        for c in M.BREADTH:
            X[c] = np.clip(s.X[c].iloc[-1] - shift, 0, 1)
        X["summ"], X["adl"] = 1 - u1["Summation index"], 1 - u1["A/D line"]
        alert = float(s.S["alert"].iloc[-1]) if s.heldAlert + STEPS < T.ALERT_DAYS and rsi.iloc[-1] >= 30 else 0.
        bounce, two = float(s.S["rally"].iloc[-1]), s.ready
        for below, r in zip(f["b200"].iloc[-STEPS:] < 0, f["rsi"].iloc[-STEPS:]):      # the pressure stays where it is today
            ok = below and r > R.BOUNCE and s.pressure >= R.HIGH
            bounce = (bounce if below and r >= R.EXHAUSTED and s.pressure >= R.LOW else 0.) if bounce else R.SIZE * (ok and two)
            two = ok
        return dict(X=X, vol=vol, vix=vix, H=float(H.iloc[-1]), W=W1, tier=tier, alert=alert, rally=float(bounce), dd=float(dd.iloc[-1]), rsi=float(rsi.iloc[-1]), rv21=float(f["rv21"].iloc[-1]), b200=float(f["b200"].iloc[-1]))

    def answer(s, L):
        """Scores, chances and position for a list of readings, all at once."""
        X = pd.concat([r["X"] for r in L], ignore_index=True)
        score = {h: np.searchsorted(s.rank[h], s.chance[h](X)) / len(s.rank[h]) * 100 for h in M.FALLS}
        A = np.zeros((len(L), len(D.HORIZONS), len(D.FALLS)))
        for i, h in enumerate(D.HORIZONS):
            unit = np.array([r["vol"][h] for r in L]) * np.sqrt(h / 252)
            for j, x in enumerate(D.FALLS):
                A[:, i, j] = (np.searchsorted(s.unit[h], np.log1p(-x) / unit, side="right") / len(s.unit[h]) + s.logit[(h, x)](X)) / 2
        A, out = D.ordered(A), []
        for i, r in enumerate(L):
            brake, high = float(np.clip(1 - 15 / r["rv21"], 0, 1)), max(r["tier"], r["alert"])
            tact = max(high, r["rally"])
            p21 = A[i, D.HORIZONS.index(21), D.FALLS.index(.05)]
            curve = s.vix3m.iloc[-1] * (r["vix"] / s.P.vix.iloc[-1]) ** s.slow
            top = np.searchsorted(s.top, r["vix"], side="right") / len(s.top)
            state = "Exhaustion" if r["rsi"] < 30 or (r["vix"] > curve and top > .9) else "Attractive" if high > 0 else "Rally" if tact > 0 else "Late stage" if brake > .15 or (r["b200"] < 0 and top > .5) else "Elevated" if p21 / s.base >= 1.25 else "Normal"
            out.append(dict(risk=[rnd(score[h][i], 0) for h in M.FALLS], H=rnd(r["H"], 0), p=[rnd(A[i, k, D.FALLS.index(FALL_AT[h])], 3) for k, h in enumerate(D.HORIZONS)], tactical=tact, brake=rnd(brake, 3), state=state, rsi=rnd(r["rsi"], 0), W=rnd(r["W"], 2), dd=rnd(r["dd"], 3)))
        return out

    def seen(s):
        """How often two weeks since 1990 looked like each pair of index and VIX moves, and the usual VIX move for each index move."""
        x, v = s.P.spx.pct_change(STEPS).loc["1990-02-01":], s.P.vix.pct_change(STEPS).loc["1990-02-01":]
        near = lambda q, L: np.abs(q.to_numpy()[:, None] - np.array(L)).argmin(1)
        a, b = near(x, SCEN["spx"]), near(v, SCEN["vix"])
        n = np.zeros((len(SCEN["spx"]), len(SCEN["vix"])))
        np.add.at(n, (a, b), 1)
        return n.astype(int).tolist(), [int(near(pd.Series([v.to_numpy()[a == i].mean() if (a == i).any() else 0.]), SCEN["vix"])[0]) for i in range(len(SCEN["spx"]))], int(len(x))

    def run(s, before):
        L, keys = [], []
        for i, x in enumerate(SCEN["spx"]):
            for j, v in enumerate(SCEN["vix"]):
                path = s.path(x, v)
                for k, w in enumerate(SCEN["internals"]):
                    for m, c in enumerate(SCEN["credit"]):
                        L.append(s.readings(path, w, c))
        rows = s.answer(L)
        n, usual, total = s.seen()
        for r in rows:
            q = T.sizes(dict(tactical=r["tactical"], brake=r["brake"]))
            r.update(futures=q["futures"], cut=q["cut"])
        names = ["Attractive", "Normal", "Elevated", "Late stage", "Exhaustion", "Rally"]
        pack = [[*r["risk"], r["H"], *r["p"], r["futures"], r["cut"], names.index(r["state"]), r["W"], r["rsi"], r["dd"]] for r in rows]
        return dict(axes=SCEN, steps=STEPS, columns=["m21", "m42", "m63", "H", "p10", "p21", "p42", "p63", "futures", "cut", "state", "W", "rsi", "dd"], states=names, rows=pack, seen=n, usual=usual, windows=total, swing=rnd(s.k, 2))


# ---------- output ----------
def write(path, doc):
    json.dump(doc, open(path + ".tmp", "w", encoding="utf-8"), separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    return os.path.getsize(path) / 1e3


def others(P):
    """What the older models of the site say today. Any of them may be missing."""
    o, risk, vixy, btd, thrust = {}, load("market_risk.json"), load("vixy.json"), load("btd_window.json"), load("btd_thrusts_v2.json")
    if risk:
        o["trendHealth"] = risk["metrics"].get("thmScore")
    if vixy:
        o["vixyOn"] = bool(vixy["current_signals"].get("e5_ma30_on"))
    if btd:
        w = btd["now"]
        o.update(windowOpen=bool(w["open"]), windowCloses=w.get("closes"), buyDate=(w.get("lastBuy") or {}).get("date"), buyDays=int((P.index > pd.Timestamp(w["lastBuy"]["date"])).sum()) if w.get("lastBuy") else None)
    if thrust:
        o["thrust"] = thrust["latest"]["score"]
    line = None
    if vixy:
        v = vixy["vixy"]
        line = pd.DataFrame(dict(equity=v["strategies"][VIXY_MODEL]["equity"], weight=v["strategies"][VIXY_MODEL]["hedge_weight"]), index=pd.to_datetime(v["dates"]))
    return o, line


def health(name, ix):
    """Out of stocks while a composite of the site (Trend Health, long term) says BEAR. 1 is out, 0 is in."""
    d = pd.read_csv(os.path.join(M.DATA, name), index_col=0, parse_dates=True)["Trend"].dropna()
    s = d[~d.index.duplicated(keep="last")].reindex(ix.union(d.index)).ffill(limit=5).reindex(ix)
    return (1 - s).where(ix >= d.index[0])


def parts(P, f, us, world, S, pos, ief, vixy):
    """What the page "Model" shows for any day: the readings, the four signals, and the size of every model. Readings are cut, not rounded, so a
    reading below a threshold never prints as the threshold."""
    ix = P.loc[PARTS_FROM:].index
    cut = lambda s, k: col(np.floor(s.reindex(ix).astype(float) * 10 ** k + 1e-7) / 10 ** k, k)
    r = load("short_the_rally.json")
    push = pd.DataFrame({k: r["series"][k] for k in ("rates", "defensive")}, index=pd.to_datetime(r["series"]["dates"]), dtype=float) if r else pd.DataFrame({"rates": [], "defensive": []}, dtype=float)
    none = P.spx * 0.
    alone = {"score": (S["tier"], none), "alert": (S["alert"], none), "rally": (S["rally"], none), "brake": (none, S["brake"].where(S["brake"] >= .05, 0.))}
    model = {"now": pos["dynamic"], "before": pos["one"], "risk": pos["risk"], "average": pos["trend"]}
    for k, name in (("health", "market_risk_health_model.csv"), ("long", "market_risk_lt_composite.csv")):
        try:
            model[k] = (health(name, P.index).fillna(0), none)
        except (OSError, KeyError, ValueError) as e:
            print(f"without {name}: {e}")
    size = {k: v[0] + v[1] for k, v in model.items()}
    if vixy is not None:
        size["vixy"] = vixy["weight"].reindex(P.index).ffill()
    table = []
    for key, a in (("2011", "2011-01-04"), ("2019", "2019-01-02")):
        i = P.loc[a:].index
        row = lambda k, x, s: dict(key=k, **{q: v for q, v in stats((P.tr + x)[i], P.tr[i], P.rf[i], x[i], s[i]).items() if q in ("cagr", "fall", "sharpe", "size", "trades", "win")})
        L = [row("hold", none, none)] + [row(k, returns(P, ief, v), (v[0] + v[1]).shift(2).fillna(0)) for k, v in {**alone, **model}.items()]
        if vixy is not None:
            L.append(row("vixy", (vixy["equity"].reindex(P.index).ffill().pct_change(fill_method=None) - P.tr).fillna(0), size["vixy"].fillna(0)))
        table.append(dict(key=key, start=iso(i[0]), end=iso(i[-1]), rows=L))
    return dict(dates=[iso(d) for d in ix], spx=col(P.spx[ix], 2), dd=cut(f["dd"] * 100, 2), rsi=cut(f["rsi"], 2), rv=cut(f["rv21"], 2), b200=cut(f["b200"] * 100, 2), H=cut(S["H"], 2), W=cut(f["W"] * 100, 2),
                us={k: cut(v * 100, 0) for k, v in us.items()}, world={k: cut(v * 100, 0) for k, v in world.items()}, corr={k: cut(S[f"c_{k}"], 4) for k in ("vix", "vvix", "gold")}, rates=cut(push["rates"], 1), defensive=cut(push["defensive"], 1),
                tier=cut(S["tier"], 1), alert=cut(S["alert"], 1), rally=cut(S["rally"], 1), brake=cut(S["brake"] * 100, 1), futures=cut(pos["dynamic"][0], 1), moved=cut(pos["dynamic"][1] * 100, 1), size={k: cut(v * 100, 0) for k, v in size.items() if k != "now"}, tables=table)


def main():
    t0 = time.time()
    P, C, frozen = M.panel()
    f, us, world, X = M.features(P, C)
    mprob, _ = M.risk(P.spx, X)
    MR = {h: M.score(q) for h, q in mprob.items()}
    bounce, push = M.rally(P, f)
    S = M.signals(P, f, bounce)
    vix3m = M.bar("CBOE_3-Month_VIX_$VXV").reindex(P.index).ffill(limit=3)
    low, vol, prob = D.chances(P.spx, P.vix, X)
    usual = {h: float((low[h].loc["1966-01-01":].dropna() <= -FALL_AT[h]).mean()) for h in D.HORIZONS}
    base = D.usual(low[21], .05, 21)
    rel = prob[(21, .05)] / base
    st = D.states(f["rsi"], P.vix, vix3m, f["b200"], S["brake"], S["near_high"], S["rally"], rel)
    ief = M.yahoo("IEF", "2002-07-01")
    if ief.index[0] > pd.Timestamp("2002-12-31"):
        raise SystemExit("the history of the Treasury fund is too short. The last good files stay.")
    ief = ief.reindex(P.index).ffill(limit=3).pct_change(fill_method=None)
    more, vixy = others(P)
    held = {k: int((S[k][::-1] > 0).cumprod().sum()) for k in ("tier", "alert", "rally", "tactical")}
    g = lambda s, i=-1: float(s.iloc[i])
    top = P.vix.rolling(M.YEARS5, min_periods=252).rank(pct=True)
    n = dict(tactical=g(S["tactical"]), tier=g(S["tier"]), alert=g(S["alert"]), rally=g(S["rally"]), brake=g(S["brake"]), before=g(S["tactical"], -2), brakeBefore=g(S["brake"], -2), H=g(S["H"]), Hbefore=g(S["H"], -2), W=g(f["W"]), wUS=g(f["w_us"]), wWorld=g(f["w_world"]), rsi=g(f["rsi"]), dd=g(f["dd"]), rv21=g(f["rv21"]), b200=g(f["b200"]),
             vix=g(P.vix), vix3m=g(vix3m) if np.isfinite(g(vix3m)) else None, vixRank=g(top), p21=g(prob[(21, .05)]), base21=usual[21], week21=g(prob[(21, .05)], -6), held=held["tactical"], heldTier=held["tier"], heldAlert=held["alert"], average=g(P.spx.rolling(200).mean()), rates=push["rates"] / 100, defensive=push["defensive"] / 100, pressureDate=push["date"], rallyReady=bool(push["ready"] and push["date"] == iso(P.index[-1])), state=st.iloc[-1], alertFires=bool(S["fires"].iloc[-1]), hyRank=g(us["High-yield spread, 3-month change"]), other=more)
    bad = [k for k, v in n.items() if isinstance(v, float) and not np.isfinite(v)]
    if bad:
        raise SystemExit(f"no value for the last session: {', '.join(bad)}. The last good files stay.")
    # the four horizons: the chance of the fall that is watched, and its rank among all days since 1980
    H = []
    for h in D.HORIZONS:
        q, rank = prob[(h, FALL_AT[h])], M.score(prob[(h, FALL_AT[h])]) if h == 10 else MR[h]
        H.append(dict(h=h, fall=FALL_AT[h], prob=rnd(g(q), 4), base=rnd(usual[h], 4), week=rnd(g(q, -6), 4), score=rnd(g(rank), 0), scoreWeek=rnd(g(rank, -6), 0), regime=M.regime(g(rank))))
    pos = positions(P, S, MR, prob)
    table, curve, periods, add, size = backtests(P, ief, pos, vixy, frozen)
    sc = Scenarios(P, C, f, us, world, X, S, mprob, low, vol, vix3m, g(base))
    sc.heldTier, sc.heldAlert, sc.pressure, sc.ready = held["tier"], held["alert"], push["pressure"] / 100, n["rallyReady"]
    comp, history = components(P, f, us, world, X, sc.chance, sc.push, n)
    change = S["tactical"].diff().fillna(0) != 0
    last = S["tactical"].index[change][-1]
    ready = {k: rnd(v, 4) if isinstance(v, float) else v for k, v in n.items()}
    kind = "near_high" if g(S["near_high"]) > 0 else "rally"         # compared with past hedges of the same kind
    act, size_now = T.say(n), T.sizes(n)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = dict(computedAt=stamp, asOf=iso(P.index[-1]), frozen=iso(frozen), spx=rnd(g(P.spx), 2), high=rnd(g(P.spx.rolling(252).max()), 2), action=act, evidence=T.evidence(n), triggers=T.triggers(n), instruments=T.choose(n), prices=instruments(P), horizons=H,
               change=dict(date=iso(last), size=rnd(S["tactical"][last], 2), before=rnd(S["tactical"].shift(1)[last], 2)), late=joining_late(P, S[kind], int((S[kind][::-1] > 0).cumprod().sum())) if n["tactical"] > 0 else None, readings=ready, stateDays=int((st[::-1] == st.iloc[-1]).cumprod().sum()), components=comp, scenarios=sc.run(n["tactical"]))
    a = write(OUT, doc)
    c = slice(M.CHART_FROM, None)
    daily = dict(dates=[iso(d) for d in P.loc[c].index], futures=col(pos["dynamic"][0].loc[c], 1), cut=col(pos["dynamic"][1].loc[c], 2))
    ev = dict(computedAt=stamp, asOf=doc["asOf"], frozen=doc["frozen"], vixyModel=VIXY_MODEL, tables=table, curve=curve, periods=periods, daily=daily, after=after_signal(P, pos, vixy), rebalancing=rebalancing(P, ief, pos["dynamic"]), history=history)
    b = write(EVIDENCE, ev)
    write(PARTS, dict(computedAt=stamp, asOf=doc["asOf"], **parts(P, f, us, world, S, pos, ief, vixy)))
    print(f"{doc['asOf']}: {act['head']} ({act['code']}), stocks {size_now['stocks']:.0%}, {len(doc['prices']['list'])} prices ({time.time() - t0:.0f}s, {a:.0f} and {b:.0f} kB)")
    return dict(P=P, f=f, S=S, MR=MR, prob=prob, st=st, pos=pos, add=add, size=size, ief=ief, sc=sc, n=n, doc=doc, ev=ev, us=us, world=world, X=X, C=C)


if __name__ == "__main__":
    main()
