"""
compute_buy_window_json.py - the "buy window" for the BTD Dashboard.

Finding behind it (study "Beyond breadth", December 2026): the BTD oversold trigger has no edge by itself. It has one during the
63 sessions that follow either of two events:

  THRUST   the Breadth Thrust Score (version 2) reaches 2 points after a 10% fall (compute_thrust_v2_json.py)
  PANIC    30% or more of the stress gauges below reached their 97.5th percentile of the last five years within the last five
           sessions, and the S&P 500 made its 252-session closing high less than 63 sessions ago

Tiers   1  THRUST, or a trigger inside a THRUST window          2  a trigger inside a PANIC window (no THRUST in 63 sessions)
        3  a ten-session closing low inside an open window      4  the PANIC day itself: it opens the window, it is not a purchase
        0  a trigger outside the window: no edge

Everything is known at the close; trade at the next close. Reads only files that the daily job already refreshes.
The study used 16 gauges; this script uses the 11 that this repo holds. On the study's data the two versions give the same picture
(triggers inside the window: 45 against 42 cases, one-quarter excess 9.5% against 9.8%).
"""
import json
import os

import numpy as np
import pandas as pd

import compute_thrust_v2_json as T2

BASE = os.environ.get("MARKET_DASHBOARD", os.path.dirname(os.path.abspath(__file__)))  # the repository that holds data/
DATA = os.path.join(BASE, "data", "datasets")
OUT = os.environ.get("BUY_WINDOW_OUT", os.path.join(DATA, "btd_window.json"))
YEARS5, MINP, Q, LOOK, SHARE, MINAV, FRESH, WINDOW, START = 1260, 504, .975, 5, .30, 5, 63, 63, "1965-08-01"
HIST = "2005-01-03"
GAUGES = [("vix", "VIX", "Implied volatility"), ("vfut", "VIX futures curve (first / second month)", "Implied volatility"), ("vvix", "Volatility of the VIX (VVIX)", "Implied volatility"),
          ("rv10", "Realised volatility, 10 days, %", "Realised volatility"), ("rviv", "Realised (21 days) minus implied volatility", "Realised volatility"), ("move", "Treasury volatility (MOVE)", "Rates"),
          ("hy", "High-yield spread, basis points", "Credit"), ("pc10", "Total put/call ratio, 10-day median", "Options"), ("dec10", "Declining NYSE issues, 10-day average, %", "Breadth"),
          ("newlow", "New 52-week lows, % of NYSE issues, 5 days", "Breadth"), ("b50", "Stocks below their 50-day average, %", "Breadth")]
# 1965-2026, S&P 500 price return from the next close, from the study (bb_system.py). excess = above the average of the surrounding ten years
STUDY = [dict(tier=1, label="1 HIGH CONVICTION", what="Thrust confirmed, or a trigger within 63 sessions after one", n=67, perYear=1.1, m1=.039, m3=.105, m6=.182, m12=.258, up3=.925, up6=.985, worst3=-.127, worst6=-.026, excess6=.141),
         dict(tier=2, label="2 STRONG", what="Trigger within 63 sessions after a panic", n=24, perYear=.4, m1=.038, m3=.098, m6=.127, m12=.160, up3=.957, up6=.783, worst3=-.041, worst6=-.124, excess6=.074),
         dict(tier=3, label="3 TACTICAL", what="Ten-day low inside an open window", n=109, perYear=1.8, m1=.026, m3=.065, m6=.108, m12=.132, up3=.798, up6=.872, worst3=-.135, worst6=-.182, excess6=.062),
         dict(tier=4, label="4 EARLY", what="The panic day: opens the window, not a purchase", n=43, perYear=.7, m1=.021, m3=.059, m6=.100, m12=.130, up3=.762, up6=.810, worst3=-.097, worst6=-.194, excess6=.051),
         dict(tier=0, label="NO EDGE", what="Trigger outside the window", n=196, perYear=3.2, m1=.006, m3=.017, m6=.036, m12=.099, up3=.613, up6=.665, worst3=-.284, worst6=-.363, excess6=-.001)]


def bar(f):
    return T2.read(f)


def spread():
    d = pd.read_csv(os.path.join(BASE, "historical", "credit_spreads", "BAMLH0A0HYM2.csv"))
    c = {x.lower(): x for x in d.columns}
    t = d[c["time"]]
    t = pd.to_datetime(t, unit="s") if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t)
    s = pd.Series(pd.to_numeric(d[c["close"]], errors="coerce").to_numpy(), index=t.dt.normalize()).dropna()
    s = s[~s.index.duplicated(keep="last")]
    s = s * (100 if s.median() < 30 else 1)
    rr = json.load(open(os.path.join(DATA, "risk_regime.json"), encoding="utf-8"))
    u = pd.Series(rr["hy_oas"], index=pd.to_datetime(rr["dates"]), dtype=float).dropna()
    s = pd.concat([s, u[u.index > s.index[-1]]])
    return s.iloc[:-1] if len(s) > 1 and s.iloc[-1] == s.iloc[-2] else s      # the last day is a copy until FRED publishes


def gauges(P):
    ix, px = P.index, P["spx"]
    lr = np.log(px).diff()
    rv = lambda n: lr.rolling(n).std() * np.sqrt(252) * 100
    tot = P["adv"] + P["dec"]
    g = lambda f: (lambda s: s[s > 0].reindex(ix))(bar(f))
    vix = g("CBOE_Volatility_Index_$VIX.csv")
    nl = bar("52-Week_Lows_NYSE_$MALN.csv").reindex(ix)
    return {"vix": vix, "vfut": g("VIX_Front_Month_Futures_VI1.csv") / g("VIX_Second_Month_Futures_VI2.csv"), "vvix": g("CBOE_Vvolatility_$VVIX.csv"), "rv10": rv(10), "rviv": rv(21) - vix,
            "move": g("Move_Index_$MOVE.csv"), "hy": spread().reindex(ix), "pc10": g("Total_PutCall_Ratio_$CPC.csv").rolling(10, min_periods=8).median(),
            "dec10": 100 * (1 - T2.ema(P["adv"] / tot, 10)), "newlow": (100 * nl / tot).rolling(5, min_periods=4).mean(), "b50": 100 - bar("Percent_of_Stocks_Above_50-Day_Average_$MMFI.csv").reindex(ix)}


def spacing(px, cand):
    """The dashboard's spacing: more than 15 sessions, or more than 5 and a price 2% lower, or a price 3% lower."""
    out = []
    for t in np.flatnonzero(cand):
        if out:
            g, d = t - out[-1], px[t] / px[out[-1]] - 1
            if not (g > 15 or (g > 5 and d <= -.02) or d <= -.03):
                continue
        out.append(t)
    return out


def after(sig, w=WINDOW):
    return pd.Series(np.r_[False, np.asarray(sig, bool)[:-1]].astype(float)).rolling(w, min_periods=1).max().to_numpy() > 0


def compute():
    M = T2.compute()
    P, idx, px, T = M["P"], M["idx"], M["px"], M["T"]
    n = np.arange(T)
    G = gauges(P)
    pct = {k: s.rolling(YEARS5, min_periods=MINP).rank(pct=True) for k, s in G.items()}
    act = np.column_stack([(pct[k] >= Q).to_numpy() for k, *_ in GAUGES])
    av = np.column_stack([pct[k].notna().to_numpy() for k, *_ in GAUGES])
    hot = np.column_stack([pd.Series((act[:, j] & av[:, j]).astype(float)).rolling(LOOK, min_periods=1).max().to_numpy() > 0 for j in range(len(GAUGES))]) & av
    count, avail = hot.sum(1), av.sum(1)
    share = count / np.maximum(avail, 1)
    age = n - np.maximum.accumulate(np.where(M["dd"] >= 0, n, 0))
    panic = T2.first((share >= SHARE) & (avail >= MINAV)) & (age < FRESH)
    start = int(idx.searchsorted(pd.Timestamp(START)))
    thrust = M["confirmed"] & (n >= start)
    trig = np.zeros(T, bool)
    btd = (json.load(open(T2.BTD_JSON, encoding="utf-8")).get("composite") or {}).get("triggers") or [] if os.path.exists(T2.BTD_JSON) else []
    pos = idx.get_indexer(pd.to_datetime(btd))
    trig[pos[pos >= 0]] = True
    wt, wp = after(thrust), after(panic)
    low = (px <= pd.Series(px).rolling(10).min().to_numpy() + 1e-9) & (n >= start)
    dip = np.zeros(T, bool)
    dip[spacing(px, low)] = True
    tier = np.full(T, -1)
    tier[trig & ~(wt | wp)] = 0
    tier[panic] = 4
    tier[dip & (wt | wp) & ~trig] = 3
    tier[trig & wp & ~wt] = 2
    tier[thrust | (trig & wt)] = 1
    return dict(M=M, G=G, pct=pct, hot=hot, av=av, count=count, avail=avail, share=share, age=age, panic=panic, thrust=thrust, trig=trig, wt=wt, wp=wp, dip=dip, tier=tier, start=start)


def main():
    C = compute()
    M = C["M"]
    idx, px, T, dd = M["idx"], M["px"], M["T"], M["dd"]
    r = T2.r
    day = lambda i: idx[i].strftime("%Y-%m-%d")
    fwd = {}
    for key, h in T2.HORIZONS:
        f = np.full(T, np.nan)
        f[:T - 1 - h] = px[1 + h:] / px[1:T - h] - 1
        fwd[key] = f
    first_trig = int(np.flatnonzero(C["trig"])[0]) if C["trig"].any() else T
    ev = []
    for i in np.flatnonzero(C["tier"] >= 0):
        if i < C["start"]:
            continue
        kind = "THRUST" if C["thrust"][i] else "PANIC" if C["tier"][i] == 4 else "TRIGGER" if C["trig"][i] else "10-DAY LOW"
        by = "THRUST" if C["wt"][i] else "PANIC" if C["wp"][i] else None
        x = [GAUGES[j][1] for j in range(len(GAUGES)) if C["hot"][i, j]] if C["panic"][i] else None
        ev.append({"date": day(i), "tier": int(C["tier"][i]), "kind": kind, "window": by, "spx": r(px[i], 2), "belowHigh": r(dd[i]), "gauges": x, **{k: r(fwd[k][i]) for k, _ in T2.HORIZONS}})
    # the window now: last opening event whose 63 sessions are not over (counted for a purchase at the next close)
    op = [(i, "THRUST") for i in np.flatnonzero(C["thrust"])[-3:]] + [(i, "PANIC") for i in np.flatnonzero(C["panic"])[-3:]]
    live = [(i, k) for i, k in op if T - 1 - i < WINDOW]
    now = {"open": bool(live), "openedBy": None, "openedOn": None, "closes": None, "sessionsLeft": 0}
    if live:
        ti = [i for i, k in live if k == "THRUST"]
        i, k = (max(ti), "THRUST") if ti else (max(q for q, _ in live), "PANIC")
        e = max(q for q, _ in live)
        left = WINDOW - (T - 1 - e)
        now.update(openedBy=k, openedOn=day(i), sessionsLeft=int(left), closes=T2.ahead(idx[-1], left).strftime("%Y-%m-%d"))
        now["triggersInside"] = [day(j) for j in np.flatnonzero(C["trig"]) if j > min(q for q, _ in live)]
    lt = int(C["tier"][-1])
    now["tierToday"] = lt if lt >= 0 else None
    now["tenDayLowBelow"] = r(px[-9:].min(), 2)
    now["panicGauges"], now["availableGauges"], now["needGauges"] = int(C["count"][-1]), int(C["avail"][-1]), int(np.ceil(SHARE * max(C["avail"][-1], 1)))
    now["sessionsSinceHigh"], now["highDate"], now["belowHigh"] = int(C["age"][-1]), day(T - 1 - int(C["age"][-1])), r(dd[-1])
    now["thrustScore"] = int(M["score"][-1])
    h = idx >= HIST
    gs = []
    for j, (k, name, fam) in enumerate(GAUGES):
        s, p = C["G"][k], C["pct"][k]
        up = s.rolling(YEARS5, min_periods=MINP).quantile(Q)
        ls = s.last_valid_index()
        a = np.flatnonzero(C["hot"][:, j])
        gs.append({"id": k, "name": name, "family": fam, "value": r(s[ls], 3), "valueDate": ls.strftime("%Y-%m-%d"), "percentile": r(p[ls], 3), "extreme": r(up[ls], 3), "active": bool(C["hot"][-1, j]), "lastExtreme": day(a[-1]) if len(a) else None,
                   "values": [r(v, 3) for v in s[h].to_numpy()], "uppers": [r(v, 3) for v in up[h].to_numpy()]})
    live_stats = []
    for t in (1, 2, 3, 4, 0):
        i = np.flatnonzero((C["tier"] == t) & (np.arange(T) >= first_trig))
        row = {"tier": t, "n": int(len(i))}
        for k, _ in T2.HORIZONS:
            v = fwd[k][i]
            v = v[np.isfinite(v)]
            row[k], row[k + "_up"], row[k + "_min"] = (r(v.mean()), r((v > 0).mean(), 3), r(v.min())) if len(v) else (None, None, None)
        live_stats.append(row)
    k0 = np.arange(T) >= first_trig
    base = {k: r(np.nanmean(fwd[k][k0])) for k, _ in T2.HORIZONS}
    keep = idx >= "1990-01-02"
    code = np.where(C["wt"], 2, np.where(C["wp"], 1, 0))
    out = {"computedAt": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "asOf": day(T - 1), "version": 1,
           "rule": {"window": WINDOW, "share": SHARE, "percentile": Q, "look": LOOK, "fresh": FRESH, "gauges": len(GAUGES)}, "now": {**now, "spx": r(px[-1], 2)}, "study": STUDY, "since2001": live_stats, "baseline2001": base, "events": ev, "gauges": gs,
           "gaugeDates": [d.strftime("%Y-%m-%d") for d in idx[h]], "gaugeSpx": [r(v, 2) for v in px[h]],
           "series": {"dates": [d.strftime("%Y-%m-%d") for d in idx[keep]], "spx": [r(v, 2) for v in px[keep]], "share": [r(100 * v, 0) if a >= MINAV else None for v, a in zip(C["share"][keep], C["avail"][keep])], "window": [int(v) for v in code[keep]]}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"), allow_nan=False)
    w = out["now"]
    print(f"btd_window.json saved: as of {out['asOf']}, window {'open (' + w['openedBy'] + ' ' + w['openedOn'] + ', closes ' + w['closes'] + ')' if w['open'] else 'closed'}, {len(ev)} events, {os.path.getsize(OUT) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
