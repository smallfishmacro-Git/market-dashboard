"""
compute_market_risk_model_json.py - Market Risk Score and Hedge Opportunity Score for the Market Risk site (27 December 2026).

Two questions, two scores:

  MARKET RISK SCORE (1, 2, 3 months)  how rough could it get? Chance of a fall of 5% in 21, 7.5% in 42 or 10% in 63 sessions from a
        logistic regression on volatility, trend and breadth, refitted every January on earlier data only, then ranked from 0 to 100
        among all days since 1980. Regimes: Low < 20, Moderate < 50, Elevated < 80, High < 90, Extreme.
  HEDGE OPPORTUNITY SCORE  is it a good moment to buy protection? 100 x nearness x weakness x not exhausted
        nearness       1 within 3% of the 252-session closing high, 0 at 10% below
        weakness       0 at W = 0.4, 1 at W = 0.8. W is the mean of a US and a world reading of market internals (0 strong, 1 weak)
        not exhausted  0 at an RSI (14) of 30, 1 at 40

Hedge = the largest of four triggers, as a share of the stocks held:
  SCORE   50% after two closes at 50 or more, 100% after two at 70 or more; until W < 0.5, RSI < 30 or 63 sessions
  ALERT   50% when the SPX correlation alert fires within 3% of the high; until RSI < 30 or 21 sessions
  RALLY   50% on a bounce below the 200-day average while yields rise fast or defensive sectors lead (compute_short_the_rally_json.py, which runs
          first). Added on 27 December 2026 as version 2.0. The other three together are version 1.0
  BRAKE   1 - 15% / realised volatility (21 sessions), never below 0

A high risk score does not start a hedge: returns after such days were as good as after any other. Known at the close, trade at the next.

Reads the Barchart CSVs and risk_regime.json of this repository, fresh fund prices from Yahoo, and two fixed files written by the study:
  market_risk_model_history.csv   fund prices, total return of the S&P 500 and the three-month bill rate up to 24 December 2026
  market_risk_model_study.json    results of the study that do not change from day to day
If the fund prices do not arrive, or a check fails, the script stops and the last good JSON stays in place.
"""
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = os.environ.get("MARKET_DASHBOARD", os.path.dirname(os.path.abspath(__file__)))
BARCHART, DATA = os.path.join(BASE, "data", "barchart"), os.path.join(BASE, "data", "datasets")
OUT = os.environ.get("MARKET_RISK_MODEL_OUT", os.path.join(DATA, "market_risk_model.json"))
HISTORY, STUDY = os.path.join(DATA, "market_risk_model_history.csv"), os.path.join(DATA, "market_risk_model_study.json")

COUNTRIES = "EWJ EWU EWG EWQ EWL EWA EWH EWI EWP EWD EWN EWS EWK EWO EWC".split()
FUNDS = COUNTRIES + ["SPY", "GLD"]
BILL = "^IRX"
FALLS = {21: .05, 42: .075, 63: .10}
VOL, TREND, BREADTH = ["lrv21", "lrv63", "liv"], ["t200", "m63", "m252", "dd", "m21"], ["summ", "adl", "adma", "adgap"]
FAMILIES = {"Volatility": VOL, "Trend": TREND, "Breadth": BREADTH}
REGIMES = [("Low", 20), ("Moderate", 50), ("Elevated", 80), ("High", 90), ("Extreme", 101)]
SHRINK = {"alpha": 50.} if "alpha" in LogisticRegression().get_params() else {"C": .02}                      # the same setting: scikit-learn 1.10 renamed it (alpha = 1 / C)
RALLY, RALLY_SIZE = os.path.join(DATA, "short_the_rally.json"), .5
YEARS5, MINP, COST, CHART_FROM = 1260, 504, .0003, "1998-01-02"
# closes that are wrong in the Barchart file of the index
SPX_FIX = {"2002-10-08": 798.55, "2006-08-02": 1277.41, "2006-08-30": 1305.37, "2006-09-19": 1317.64, "2008-09-30": 1166.36, "2009-07-13": 901.05, "2009-11-27": 1091.49}


# ---------- inputs ----------
def bar(name):
    d = pd.read_csv(os.path.join(BARCHART, f"{name}.csv"), dtype=str)
    s = pd.Series(pd.to_numeric(d["Last"].str.replace(",", ""), errors="coerce").to_numpy(), index=pd.to_datetime(d.iloc[:, 0].str[:10], errors="coerce"))
    s = s[s.index.notna() & s.notna()].groupby(level=0).last().sort_index()
    return s[s >= 0]


def high_yield():
    """High-yield spread in basis points: the long file, and FRED as the risk regime job reads it where that has a value."""
    d = pd.read_csv(os.path.join(BASE, "historical", "credit_spreads", "BAMLH0A0HYM2.csv"))
    s = pd.Series(pd.to_numeric(d["close"], errors="coerce").to_numpy(), index=pd.to_datetime(d.iloc[:, 0]).dt.normalize()).dropna()
    s = s[~s.index.duplicated()]
    rr = json.load(open(os.path.join(DATA, "risk_regime.json"), encoding="utf-8"))
    u = pd.Series(rr["hy_oas"], index=pd.to_datetime(rr["dates"]), dtype=float).dropna()
    both = s.index.intersection(u.index)
    if (s[both] / u[both]).median() < .1:
        s = s * 100
    return u.combine_first(s)


def yahoo(ticker, start):
    """Adjusted closes. yfinance first, the plain chart service if it fails."""
    err = None
    for i in range(3):
        try:
            import yfinance as yf
            d = yf.download(ticker, start=start, auto_adjust=True, progress=False, threads=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            s = d["Close"].dropna()
            if len(s):
                return pd.Series(s.to_numpy(float), index=pd.to_datetime(s.index).tz_localize(None).normalize())
            err = "empty answer"
        except Exception as e:
            err = e
        try:
            import requests
            r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}", timeout=20, headers={"User-Agent": "Mozilla/5.0"},
                             params={"period1": int(pd.Timestamp(start).timestamp()), "period2": int(time.time()) + 86400, "interval": "1d"})
            r.raise_for_status()
            q = r.json()["chart"]["result"][0]
            ix = (pd.to_datetime(q["timestamp"], unit="s") + pd.Timedelta(seconds=q["meta"]["gmtoffset"])).normalize()
            s = pd.Series(q["indicators"]["adjclose"][0]["adjclose"], index=ix, dtype=float).dropna()
            if len(s):
                return s[~s.index.duplicated(keep="last")]
        except Exception as e:
            err = e
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"no prices for {ticker}: {err}")


def funds(hist):
    """The fixed history, continued with live prices. Live adjusted prices are scaled to the history on their first common day, so returns are unbroken."""
    last, start, out = hist.index[-1], (hist.index[-1] - pd.Timedelta(days=20)).strftime("%Y-%m-%d"), {}
    for t in FUNDS:
        live = yahoo(t, start)
        common = live.index.intersection(hist[t].dropna().index)
        if not len(common):
            raise RuntimeError(f"{t}: live prices do not overlap the history")
        k = common[-1]
        live = live * (hist.at[k, t] / live[k])
        out[t] = pd.concat([hist[t], live[live.index > last]])
    bill = yahoo(BILL, start)
    return pd.DataFrame(out), pd.concat([hist["bill"], bill[bill.index > last]])


def panel():
    q = bar("NASD_Advancing_Stocks_$QSHU")
    spx = bar("S&P_500_Index_$SPX")
    spx = spx.drop(spx.index[(spx.diff() == 0) & (spx.index > q.index.min()) & ~spx.index.isin(q.index)])   # copies on days without trading
    for d, v in SPX_FIX.items():
        spx.loc[pd.Timestamp(d)] = v
    spx = spx[spx.index >= "1960-01-01"].sort_index()
    ix = spx.index
    P = pd.DataFrame({"spx": spx})

    def put(k, s, fill=3, lag=0):
        P[k] = s[~s.index.duplicated(keep="last")].sort_index().reindex(ix).ffill(limit=fill).shift(lag)
    for k, f, n in (("adv", "NYSE_Advancing_Stocks_$NSHU", 1), ("dec", "NYSE_Declining_Stocks_$NSHD", 1), ("nh", "52-Week_Highs_NYSE_$MAHN", 3), ("nl", "52-Week_Lows_NYSE_$MALN", 3),
                    ("a200", "Percent_of_Stocks_Above_200-Day Average_$MMTH", 3), ("vix", "CBOE_Volatility_Index_$VIX", 3), ("vvix", "CBOE_Vvolatility_$VVIX", 3)):
        put(k, bar(f), n)
    tot = P.adv + P.dec
    usual = tot / tot.shift(1).rolling(21, min_periods=10).median()
    P.loc[(usual < .5) | (usual > 1.6), ["adv", "dec"]] = np.nan                                             # impossible counts
    put("hy", high_yield(), 5, 1)                                                                            # published a day later
    hist = pd.read_csv(HISTORY, index_col=0, parse_dates=True)
    F, bill = funds(hist)
    F = F.reindex(ix)
    P["rf"] = (bill.reindex(ix.union(bill.index)).ffill().reindex(ix) / 100 / 252).fillna(0)
    spy = F.SPY.ffill() * spx / spx.where(F.SPY.notna()).ffill()        # a session Yahoo does not have yet follows the index
    P["tr"] = hist["tr"].reindex(ix).where(ix <= hist.index[-1], spy.pct_change(fill_method=None)).fillna(0)
    P["spy"], P["gld"] = spy.fillna(spx), F.GLD.ffill(limit=1)
    return P, F[COUNTRIES].ffill(limit=3), hist.index[-1]


# ---------- features ----------
ema = lambda s, n: s.ewm(span=n, adjust=False, ignore_na=True).mean()
rank5 = lambda s: s.rolling(YEARS5, min_periods=MINP).rank(pct=True)
zscore = lambda s, n: (s - s.rolling(n, min_periods=n // 2).mean()) / s.rolling(n, min_periods=n // 2).std()


def features(P, C):
    p = P.spx
    lp = np.log(p)
    r = lp.diff()
    rv = lambda n: r.rolling(n).std() * np.sqrt(252) * 100
    f = {"dd": p / p.rolling(252).max() - 1, "rv21": rv(21), "rv63": rv(63)}
    up, dn = r.clip(lower=0), -r.clip(upper=0)
    f["rsi"] = 100 - 100 / (1 + up.ewm(alpha=1 / 14).mean() / dn.ewm(alpha=1 / 14).mean())
    f["b200"] = p / p.rolling(200).mean() - 1
    # US internals
    iss = P.adv + P.dec
    net = (P.adv - P.dec) / iss
    mco = ema(net * 1000, 19) - ema(net * 1000, 39)
    summ, ad = mco.fillna(0).cumsum(), net.fillna(0).cumsum()
    live = p.index >= "1966-03-01"
    raw = {"A/D line": (ad - ad.rolling(200).mean()).where(live), "Summation index": (summ - summ.rolling(252, min_periods=126).mean()).where(live), "Stocks above 200-day average": P.a200,
           "New highs minus new lows": ((P.nh - P.nl) / iss.rolling(21, min_periods=5).mean()).rolling(20).mean(), "High-yield spread, 3-month change": P.hy.diff(63) / P.hy.shift(63)}
    raw = {k: v.replace([np.inf, -np.inf], np.nan) for k, v in raw.items()}
    pct = {k: rank5(v) for k, v in raw.items()}
    us = pd.DataFrame({k: v if k.startswith("High-yield") else 1 - v for k, v in pct.items()})
    f["w_us"] = us.mean(axis=1).where(us.notna().sum(axis=1) >= 2)
    # world internals
    n = C.notna().sum(axis=1)
    cr = C.pct_change(fill_method=None)
    share = ((C > C.rolling(200).mean()) & C.notna()).sum(axis=1) / n
    hilo = (((C >= C.rolling(252).max()).sum(axis=1) - (C <= C.rolling(252).min()).sum(axis=1)) / n).rolling(20).mean()
    cn = ((cr > 0).sum(axis=1) - (cr < 0).sum(axis=1)) / n
    ca = cn.cumsum()
    adl = (ca - ca.rolling(200).mean()) / cn.rolling(200).std()
    world_raw = {"Countries above 200-day average": share, "Country highs minus lows": hilo, "Country A/D line": adl}
    world = pd.DataFrame({k: 1 - rank5(v) for k, v in world_raw.items()})
    f["w_world"] = ((3 - (1 - world).sum(axis=1, skipna=False)) / 3).where(n >= 5)
    f["W"] = pd.concat([f["w_us"], f["w_world"]], axis=1).mean(axis=1).where(f["w_us"].notna())
    # risk model
    v21, v63 = f["rv21"], f["rv63"]
    X = pd.DataFrame({"lrv21": np.log(v21), "lrv63": np.log(v63), "liv": np.log(P.vix.fillna(v21 * .8 + v63 * .2 + 4)),
                      "t200": f["b200"] / v63 * 100, "m63": lp.diff(63) / v63 * 100, "m252": lp.diff(252) / v63 * 100, "dd": f["dd"], "m21": lp.diff(21) / v21 * 100,
                      "summ": pct["Summation index"], "adl": pct["A/D line"], "adma": rank5(ema(P.adv / iss, 10)), "adgap": rank5(zscore(ad.diff(63), 756) - zscore(lp.diff(63), 756))})
    return f, us, world, X.replace([np.inf, -np.inf], np.nan)


def lows(p, h):
    """Lowest close over h sessions after buying at the close of the next session, and the return at the end."""
    e = p.shift(-1)
    low = p[::-1].rolling(h, min_periods=h).min()[::-1].shift(-2)
    return np.minimum(low / e - 1, 0), p.shift(-1 - h) / e - 1


def fit(X, y, t):
    """One logistic model on the rows t. Gives back the function that turns inputs into a chance, and the push of each input in log odds against an average day."""
    t = t[y.iloc[t].notna().to_numpy()]
    A = X.iloc[t]
    med = A.median()
    s = StandardScaler().fit(A.fillna(med))
    m = LogisticRegression(**SHRINK, max_iter=500).fit(s.transform(A.fillna(med)), y.iloc[t].astype(int))
    ready = lambda B: s.transform(B[X.columns].fillna(med))
    return lambda B: m.predict_proba(ready(B))[:, 1], lambda B: pd.DataFrame(ready(B) * m.coef_[0], B.index, X.columns)


def risk_rows(ix, year, h):
    """What the risk model of a year may learn from: every fifth day since 1966 whose outcome was known before that year began."""
    return np.arange(ix.searchsorted(pd.Timestamp("1966-01-01")), ix.searchsorted(pd.Timestamp(f"{year}-01-01")) - h - 2)[::5]


def risk_outcome(p, h):
    low, _ = lows(p, h)
    return (low <= -FALLS[h]).astype(float).where(low.notna())


def risk(p, X):
    """Walk forward: the model of a year has seen only days whose outcome was known before that year began."""
    ix, prob, drive = X.index, {}, {}
    for h in FALLS:
        y, out = risk_outcome(p, h), pd.Series(np.nan, index=ix)
        for yr in range(1980, ix[-1].year + 1):
            i0, i1 = ix.searchsorted(pd.Timestamp(f"{yr}-01-01")), ix.searchsorted(pd.Timestamp(f"{yr + 1}-01-01"))
            chance, push = fit(X, y, risk_rows(ix, yr, h))
            out.iloc[i0:i1] = chance(X.iloc[i0:i1])
        c = push(X.iloc[-1:]).iloc[0]
        drive[h] = {k: round(float(c[v].sum()), 2) for k, v in FAMILIES.items()}
        prob[h] = out
    return prob, drive


def score(q):
    """Rank from 0 to 100 among all days so far."""
    x = q.dropna()
    r = (x.expanding().rank(method="average") - .5) / np.arange(1, len(x) + 1) * 100
    r.iloc[:252] = np.nan
    return r.reindex(q.index)


# ---------- rules ----------
def hold(entry, exit_, most):
    e, x, s, on, n = np.asarray(entry, bool), np.asarray(exit_, bool), np.zeros(len(entry)), False, 0
    for i in range(len(e)):
        if on:
            n += 1
            on = not (x[i] or n >= most)
        elif e[i] and not x[i]:
            on, n = True, 0
        s[i] = on
    return pd.Series(s, index=entry.index)


def opportunity(dd, W, rsi):
    """Hedge Opportunity Score and its three parts."""
    near, weak, fresh = (1 - (-dd - .03) / .07).clip(0, 1), ((W - .4) / .4).clip(0, 1), ((rsi - 30) / 10).clip(0, 1)
    return (100 * near * weak * fresh).where(W.notna()), near, weak, fresh


def score_hedge(H, W, rsi):
    """Half after two closes at 50, full after two at 70; until the internals recover, selling is exhausted or 63 sessions are over."""
    a = hold((H >= 50) & (H.shift(1) >= 50), (W < .5) | (rsi < 30), 63)
    top = ((H >= 70) & (H.shift(1) >= 70)).where(a > 0, False).groupby((a.gt(0) & ~a.shift(1, fill_value=0).gt(0)).cumsum()).cummax()
    return a * np.where(top, 1., .5)


def rally(P, f):
    """The rally hedge of version 2.0, from the file that compute_short_the_rally_json.py wrote just before: (size on each day, its readings).
    If that file is older than the prices, an open hedge stays until a condition on the price closes it, and no new one is opened."""
    d = json.load(open(RALLY, encoding="utf-8"))
    ix, s = P.index, pd.Series(0., P.index)
    for r in d["rallies"]:
        s[(ix >= r["start"]) & (ix < (r["end"] or "2100"))] = RALLY_SIZE
    for i in np.flatnonzero(ix > d["asOf"]):
        s.iloc[i] = s.iloc[i - 1] if f["b200"].iloc[i] < 0 and f["rsi"].iloc[i] >= 30 else 0.
    return s, d["now"]


def signals(P, f, bounce=None):
    """Version 2.0 with the rally hedge, version 1.0 without it."""
    dd, W, rsi = f["dd"], f["W"], f["rsi"]
    H, near, weak, fresh = opportunity(dd, W, rsi)
    tier = score_hedge(H, W, rsi)
    corr = lambda b, n: P.spy.rolling(n).corr(b).replace([np.inf, -np.inf], np.nan)
    c = {"vix": corr(P.vix, 7), "vvix": corr(P.vvix, 7), "gold": corr(P.gld, 50)}
    fires = (c["gold"] > .65) & ((c["vix"] > 0) | (c["vvix"] > 0))
    alert = hold(fires & (dd >= -.03), rsi < 30, 21) * .5
    brake = (1 - 15 / f["rv21"]).clip(0, 1).fillna(0)
    near_high = np.maximum(tier, alert)
    bounce = tier * 0. if bounce is None else bounce
    tactical = np.maximum(near_high, bounce)
    return dict(near=near, weak=weak, fresh=fresh, H=H, tier=tier, alert=alert, rally=bounce, near_high=near_high, brake=brake, tactical=tactical, hedge=np.maximum(tactical, brake), fires=fires, **{f"c_{k}": v for k, v in c.items()})


def pnl(P, pos):
    """Short future: decided at the close of t, traded at the close of t+1, 3 basis points a side."""
    h = pos.shift(2).fillna(0)
    return -h * (P.tr - P.rf) - h.diff().abs().fillna(0) * COST


def hedges(P, S, dd):
    """Every tactical hedge since 1968: when, why, how deep, and what the index did while it was on."""
    t, p, ex, out = S["tactical"], P.spx, P.tr - P.rf, []
    on = t > 0
    for g, d in t[on].groupby((on & ~on.shift(1, fill_value=False)).cumsum()):
        a, b = p.index.get_loc(d.index[0]), p.index.get_loc(d.index[-1])
        seg = ex.iloc[a + 2:b + 3]
        out.append(dict(start=iso(d.index[0]), end=None if b == len(p) - 1 else iso(p.index[b + 1]), why=next((n for n, k in (("Score", "tier"), ("Alert", "alert")) if S[k].iloc[a] > 0), "Rally"), size=float(d.max()), days=len(d),
                        dd=rnd(dd.iloc[a], 4), spx=rnd(p.iloc[a], 2), move=rnd((1 + seg).prod() - 1, 4) if len(seg) else None, result=rnd(pnl(P, t).iloc[a + 2:b + 4].sum(), 4)))
    return out


def analogues(p, Z, now, k=10, gap=126):
    """The most similar days of the past, at most one in half a year. Distance over the inputs that decide the two scores."""
    D = Z.dropna()
    s = D.iloc[:-gap]
    d = (((s - D.iloc[-1]) / D.std()) ** 2).mean(axis=1) ** .5
    fwd = {h: lows(p, h) for h in FALLS}
    pick = []
    for t in d.sort_values().index:
        if all(abs(p.index.get_loc(t) - p.index.get_loc(u)) > gap for u in pick):
            pick.append(t)
        if len(pick) == k:
            break
    base = {h: rnd(fwd[h][1].loc[D.index[0]:].mean(), 4) for h in FALLS}
    return dict(base=base, rows=[dict(date=iso(t), distance=rnd(d[t], 2), **{f"r{h}": rnd(fwd[h][1][t], 4) for h in FALLS}, low63=rnd(fwd[63][0][t], 4), **{c: rnd(D.at[t, c], 4) for c in D}) for t in pick], now={c: rnd(D.iloc[-1][c], 4) for c in D})


# ---------- output ----------
iso = lambda t: t.strftime("%Y-%m-%d")
rnd = lambda v, n: None if v is None or not np.isfinite(v) else round(float(v), n)
col = lambda s, n: [None if not np.isfinite(v) else round(float(v), n) for v in s.to_numpy(float)]
regime = lambda v: next(n for n, top in REGIMES if v < top)


def main():
    t0 = time.time()
    P, C, fixed = panel()
    f, us, world, X = features(P, C)
    prob, drive = risk(P.spx, X)
    MR = {h: score(q) for h, q in prob.items()}
    S = signals(P, f, rally(P, f)[0])
    i, w = -1, max(-6, -len(P))
    miss = [k for k, v in {**{f"risk {h}": MR[h] for h in FALLS}, "opportunity": S["H"], "world internals": f["w_world"]}.items() if not np.isfinite(v.iloc[i])]
    if miss:
        raise SystemExit(f"no value for the last session: {', '.join(miss)}. The last good file stays.")
    held = {k: int((S[k][::-1] > 0).cumprod().sum()) for k in ("tier", "alert", "rally", "tactical")}
    fired = lambda v, lv: bool((v.iloc[-2:] >= lv).all())
    comp = [dict(name=k, side="US", value=rnd(v.iloc[i], 3), week=rnd(v.iloc[w], 3)) for k, v in us.items()] + [dict(name=k, side="World", value=rnd(v.iloc[i], 3), week=rnd(v.iloc[w], 3)) for k, v in world.items()]
    now = dict(date=iso(P.index[i]), spx=rnd(P.spx.iloc[i], 2), dd=rnd(f["dd"].iloc[i], 4), high=rnd(P.spx.rolling(252).max().iloc[i], 2), rsi=rnd(f["rsi"].iloc[i], 1), vix=rnd(P.vix.iloc[i], 2), rv21=rnd(f["rv21"].iloc[i], 1), b200=rnd(f["b200"].iloc[i], 4),
               W=rnd(f["W"].iloc[i], 3), wUS=rnd(f["w_us"].iloc[i], 3), wWorld=rnd(f["w_world"].iloc[i], 3),
               risk={h: dict(score=rnd(MR[h].iloc[i], 0), week=rnd(MR[h].iloc[w], 0), prob=rnd(prob[h].iloc[i], 3), regime=regime(MR[h].iloc[i]), drive=drive[h]) for h in FALLS},
               H=rnd(S["H"].iloc[i], 0), Hweek=rnd(S["H"].iloc[w], 0), Hyesterday=rnd(S["H"].iloc[-2], 0), parts=dict(near=rnd(S["near"].iloc[i], 3), weak=rnd(S["weak"].iloc[i], 3), fresh=rnd(S["fresh"].iloc[i], 3)),
               two50=fired(S["H"], 50), two70=fired(S["H"], 70), hedge=rnd(S["hedge"].iloc[i], 3), tier=rnd(S["tier"].iloc[i], 2), alert=rnd(S["alert"].iloc[i], 2), rally=rnd(S["rally"].iloc[i], 2), brake=rnd(S["brake"].iloc[i], 3), held=held,
               corr={k: rnd(S[f"c_{k}"].iloc[i], 2) for k in ("vix", "vvix", "gold")}, alertFires=bool(S["fires"].iloc[i]), components=comp)
    both = lambda a: ((1 + P.tr.loc[a:]).cumprod(), (1 + (P.tr + pnl(P, S["hedge"])).loc[a:]).cumprod())
    e0, e1 = both("2007-06")
    c = slice(CHART_FROM, None)
    ser = dict(dates=[iso(d) for d in P.loc[c].index], spx=col(P.spx.loc[c], 2), **{f"m{h}": col(MR[h].loc[c], 0) for h in FALLS}, H=col(S["H"].loc[c], 0), W=col(f["W"].loc[c], 2), tier=col(S["tier"].loc[c], 1), alert=col(S["alert"].loc[c], 1), rally=col(S["rally"].loc[c], 1), brake=col(S["brake"].loc[c], 2),
               eqIndex=col(e0.reindex(P.loc[c].index), 3), eqModel=col(e1.reindex(P.loc[c].index), 3))
    Z = pd.DataFrame({"m63": MR[63] / 100, "m21": MR[21] / 100, "W": f["W"], "dd": f["dd"], "b200": f["b200"], "vol": np.log(f["rv21"])})
    doc = dict(computedAt=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), asOf=now["date"], frozen=iso(fixed), now=now, series=ser, hedges=hedges(P, S, f["dd"]), analogues=analogues(P.spx, Z, i), study=json.load(open(STUDY, encoding="utf-8")),
               inputs={k: iso(s.last_valid_index()) for k, s in {"S&P 500": P.spx, "NYSE breadth": bar("NYSE_Advancing_Stocks_$NSHU"), "New highs and lows": bar("52-Week_Highs_NYSE_$MAHN"), "Stocks above 200-day average": bar("Percent_of_Stocks_Above_200-Day Average_$MMTH"), "VIX": bar("CBOE_Volatility_Index_$VIX"), "VVIX": bar("CBOE_Vvolatility_$VVIX"), "High-yield spread": high_yield(), "Country funds": C.dropna().iloc[:, 0]}.items()})
    json.dump(doc, open(OUT + ".tmp", "w", encoding="utf-8"), separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    os.replace(OUT + ".tmp", OUT)
    print(f"{now['date']}: risk {[now['risk'][h]['score'] for h in FALLS]}, opportunity {now['H']}, hedge {now['hedge']:.0%} ({time.time() - t0:.0f}s, {os.path.getsize(OUT) / 1e3:.0f} kB)")
    return P, f, S, MR


if __name__ == "__main__":
    main()
