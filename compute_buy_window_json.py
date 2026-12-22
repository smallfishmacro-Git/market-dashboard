"""
compute_buy_window_json.py - buy window and clean dips for the BTD Dashboard (version 2, 22 December 2026).

Two studies stand behind it. The first: the BTD oversold trigger has no edge by itself, it has one in the 63 sessions after

  THRUST   the Breadth Thrust Score (version 2) reaches 2 points after a 10% fall (compute_thrust_v2_json.py)
  PANIC    30% or more of the stress gauges below reached their 97.5th percentile of the last five years within the last five
           sessions, and the S&P 500 made its 252-session closing high less than 63 sessions ago

The second adds one macro question: is the fear only in stocks, or in bonds too?

  FEAR GAP   z(VIX) - z(MOVE), each against its own last 756 sessions (504 at least), today included
  CLEAN      fear gap of 1 or more, and WTI oil below its level on the day of the last 252-session closing high of the S&P 500

Tier 1  THRUST, or a BTD trigger in a THRUST window                                       no macro question
Tier 2  a BTD trigger in a PANIC window                                                   only if clean
Tier 3  a ten-session closing low in a THRUST window; in a PANIC window                   only if clean
Tier 4  no window open: BTD trigger, ten-session closing low, first close 5% below high   only if clean
Tier 0  every other dip: skip                     Tier 5  the PANIC day itself: opens the window, no purchase

Version 1 had no macro question; its tier 4 was the panic day. The thrust score, the panic day and the 63 sessions are unchanged.
Everything is known at the close; trade at the next close. Reads only files that the daily job already refreshes, plus
wti_crude.csv (update_wti.py) and clean_dips_study.json (fixed results of the study, and its signals of 1992 to 2005, for which
the VIX and MOVE files here are too short). The study used 16 stress gauges; this script uses the 11 that this repo holds.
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
ZWIN, ZMIN, GAP_MIN, LIVE_FROM = 756, 504, 1.0, "2006-01-03"          # from 2006 the VIX and MOVE files fill the whole three-year window
WTI, STUDY_JSON = os.path.join(DATA, "wti_crude.csv"), os.path.join(DATA, "clean_dips_study.json")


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


def macro(idx, px, dd):
    """Fear gap, and oil against its level on the day of the last high. A price that is missing stays missing for at most a few sessions."""
    own = {k: (lambda s: s[s > 0].reindex(idx))(bar(f)) for k, f in (("vix", "CBOE_Volatility_Index_$VIX.csv"), ("move", "Move_Index_$MOVE.csv"))}
    vix, move = own["vix"].ffill(limit=3), own["move"].ffill(limit=3)
    roll = lambda s: s.rolling(ZWIN, min_periods=ZMIN)
    vm, vs, mm, ms = roll(vix).mean(), roll(vix).std(), roll(move).mean(), roll(move).std()
    zv, zm = (vix - vm) / vs, (move - mm) / ms
    T = len(idx)
    hp = pd.Series(np.where(dd >= 0, np.arange(T), np.nan)).ffill().fillna(0).astype(int).to_numpy()
    raw = pd.read_csv(WTI, parse_dates=["Date"]).set_index("Date")
    p = raw.Price[raw.Price > 0]
    oil = p.reindex(idx.union(p.index)).ffill(limit=5).reindex(idx).to_numpy(float)
    chg = oil / oil[hp] - 1
    gap = (zv - zm).to_numpy()
    known = np.isfinite(gap) & np.isfinite(chg)
    with np.errstate(invalid="ignore"):
        clean = known & (gap >= GAP_MIN) & (chg < 0)
    return dict(vix=vix.to_numpy(), move=move.to_numpy(), vm=vm.to_numpy(), vs=vs.to_numpy(), mm=mm.to_numpy(), ms=ms.to_numpy(), zv=zv.to_numpy(), zm=zm.to_numpy(), gap=gap, oil=oil, chg=chg, known=known, clean=clean, hp=hp, raw=raw, last={k: s.last_valid_index().strftime("%Y-%m-%d") for k, s in own.items()})


def first_close(dd, depth=.05):
    """First close 5% or more below the 252-session closing high since that high."""
    out, on = np.zeros(len(dd), bool), True
    for t in range(1, len(dd)):
        if dd[t] >= 0:
            on = True
        elif on and dd[t] <= -depth:
            out[t], on = True, False
    return out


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
    Q_ = macro(idx, px, M["dd"])
    first5 = first_close(M["dd"])
    clean, inside = Q_["clean"], wt | wp
    tier = np.full(T, -1)
    tier[(trig | dip | first5) & Q_["known"]] = 0
    tier[panic & (tier < 1)] = 5
    tier[(trig | dip | first5) & ~inside & clean] = 4
    tier[dip & ~trig & (wt | (wp & clean))] = 3
    tier[trig & wp & ~wt & clean] = 2
    tier[thrust | (trig & wt)] = 1
    return dict(M=M, G=G, pct=pct, hot=hot, av=av, count=count, avail=avail, share=share, age=age, panic=panic, thrust=thrust, trig=trig, wt=wt, wp=wp, dip=dip, first5=first5, tier=tier, start=start, Q=Q_)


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
    S = json.load(open(STUDY_JSON, encoding="utf-8"))
    X = C["Q"]
    live = int(idx.searchsorted(pd.Timestamp(LIVE_FROM)))
    ev = [e for e in S["events"] if e["date"] < LIVE_FROM]
    for i in np.flatnonzero(C["tier"] >= 0):
        if i < live:
            continue
        t = int(C["tier"][i])
        kind = "THRUST" if C["thrust"][i] else "PANIC" if t == 5 else "TRIGGER" if C["trig"][i] else "10-DAY LOW" if C["dip"][i] else "FIRST CLOSE -5%"
        by = "THRUST" if C["wt"][i] else "PANIC" if C["wp"][i] else None
        x = [GAUGES[j][1] for j in range(len(GAUGES)) if C["hot"][i, j]] if C["panic"][i] else None
        ev.append({"date": day(i), "tier": t, "kind": kind, "panic": bool(C["panic"][i]), "window": by, "spx": r(px[i], 2), "belowHigh": r(dd[i]), "gap": r(X["gap"][i], 2), "oil": r(X["chg"][i], 3), "clean": bool(X["clean"][i]), "gauges": x, **{k: r(fwd[k][i]) for k, _ in T2.HORIZONS}})
    # the window now: last opening event whose 63 sessions are not over (counted for a purchase at the next close)
    op = [(i, "THRUST") for i in np.flatnonzero(C["thrust"])[-3:]] + [(i, "PANIC") for i in np.flatnonzero(C["panic"])[-3:]]
    opened = [(i, k) for i, k in op if T - 1 - i < WINDOW]
    now = {"open": bool(opened), "openedBy": None, "openedOn": None, "closes": None, "sessionsLeft": 0}
    if opened:
        ti = [i for i, k in opened if k == "THRUST"]
        i, k = (max(ti), "THRUST") if ti else (max(q for q, _ in opened), "PANIC")
        e = max(q for q, _ in opened)
        left = WINDOW - (T - 1 - e)
        now.update(openedBy=k, openedOn=day(i), sessionsLeft=int(left), closes=T2.ahead(idx[-1], left).strftime("%Y-%m-%d"))
        now["triggersInside"] = [day(j) for j in np.flatnonzero(C["trig"]) if j > min(q for q, _ in opened)]
    lt = int(C["tier"][-1])
    now["tierToday"] = lt if lt >= 0 else None
    now["dipToday"] = [n for n, on in (("BTD trigger", C["trig"][-1]), ("ten-day closing low", C["dip"][-1]), ("first close 5% below the high", C["first5"][-1])) if on]
    h_ = int(X["hp"][-1])
    ok = lambda v: v is not None and np.isfinite(v)
    od = X["raw"][(X["raw"].Price > 0) & (X["raw"].index <= idx[-1])]                       # last oil price up to the last session
    now["macro"] = {"gap": r(X["gap"][-1], 2), "gapMin": GAP_MIN, "zVix": r(X["zv"][-1], 2), "zMove": r(X["zm"][-1], 2), "vix": r(X["vix"][-1], 2), "move": r(X["move"][-1], 2), "vixDate": X["last"]["vix"], "moveDate": X["last"]["move"], "vixMean": r(X["vm"][-1], 2), "moveMean": r(X["mm"][-1], 2),
                    "vixNeeded": r(X["vm"][-1] + X["vs"][-1] * (X["zm"][-1] + GAP_MIN), 1), "oil": r(X["oil"][-1], 2), "oilDate": od.index[-1].strftime("%Y-%m-%d"), "oilSource": str(od.Source.iloc[-1]), "oilAtHigh": r(X["oil"][h_], 2), "highDate": day(h_), "oilChange": r(X["chg"][-1], 4),
                    "known": bool(X["known"][-1]), "gapOk": bool(ok(X["gap"][-1]) and X["gap"][-1] >= GAP_MIN), "oilOk": bool(ok(X["chg"][-1]) and X["chg"][-1] < 0), "clean": bool(X["clean"][-1])}
    used = bool(C["first5"][h_:].any())
    now["fivePercentLevel"] = None if used else r(px[h_] * .95, 2)
    buys = [e for e in ev if e["tier"] in (1, 2, 3, 4)]
    now["lastBuy"] = {k: buys[-1][k] for k in ("date", "tier", "kind", "spx", "gap")} if buys else None
    # the close that would count as a ten-day low at the next session, spacing included
    j = np.flatnonzero(C["dip"])
    gone = T - j[-1] if len(j) else 99
    limit = np.inf if gone > 15 else px[j[-1]] * (.98 if gone > 5 else .97)
    now["nextLow"] = r(min(px[-9:].min(), limit), 2)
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
    stats = []
    for t in (1, 2, 3, 4, 0, 5):
        g = [e for e in ev if e["tier"] == t]
        row = {"tier": t, "n": len(g)}
        for k, _ in T2.HORIZONS:
            v = np.array([e[k] for e in g if e[k] is not None], float)
            row[k], row[k + "_up"], row[k + "_min"] = (r(v.mean()), r((v > 0).mean(), 3), r(v.min())) if len(v) else (None, None, None)
        stats.append(row)
    k0 = np.arange(T) >= int(idx.searchsorted(pd.Timestamp(S["since"])))
    base = {k: r(np.nanmean(fwd[k][k0])) for k, _ in T2.HORIZONS}
    keep = idx >= "1990-01-02"
    code = np.where(C["wt"], 2, np.where(C["wp"], 1, 0))
    early = pd.DataFrame(S["series"]).set_index("dates")
    early.index = pd.to_datetime(early.index)
    own = np.arange(T) >= live
    gapS, oilS = np.where(own, X["gap"], early.gap.astype(float).reindex(idx)), np.where(own, X["chg"], early.oil.astype(float).reindex(idx))
    ch = np.arange(max(0, T - WINDOW), T)                                                    # the last quarter for the VIX / MOVE map
    path = {"dates": [day(i) for i in ch], "vix": [r(v, 1) for v in (X["vix"] - X["vm"])[ch]], "move": [r(v, 1) for v in (X["move"] - X["mm"])[ch]]}
    out = {"computedAt": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "asOf": day(T - 1), "version": 2,
           "rule": {"window": WINDOW, "share": SHARE, "percentile": Q, "look": LOOK, "fresh": FRESH, "gauges": len(GAUGES), "gapMin": GAP_MIN, "zWindow": ZWIN}, "now": {**now, "spx": r(px[-1], 2)}, "study": {k: S[k] for k in S if k not in ("events", "series", "about")}, "own": stats, "baseline": base, "path": path, "events": ev, "gauges": gs,
           "gaugeDates": [d.strftime("%Y-%m-%d") for d in idx[h]], "gaugeSpx": [r(v, 2) for v in px[h]],
           "series": {"dates": [d.strftime("%Y-%m-%d") for d in idx[keep]], "spx": [r(v, 2) for v in px[keep]], "share": [r(100 * v, 0) if a >= MINAV else None for v, a in zip(C["share"][keep], C["avail"][keep])], "window": [int(v) for v in code[keep]],
                      "gap": [r(v, 2) for v in gapS[keep]], "oil": [r(v, 3) for v in oilS[keep]]}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"), allow_nan=False)
    w = out["now"]
    print(f"btd_window.json saved: as of {out['asOf']}, window {'open (' + w['openedBy'] + ' ' + w['openedOn'] + ', closes ' + w['closes'] + ')' if w['open'] else 'closed'}, fear gap {w['macro']['gap']}, oil {w['macro']['oilChange']} since {w['macro']['highDate']} (price of {w['macro']['oilDate']}, {w['macro']['oilSource']}), clean {w['macro']['clean']}, tier today {w['tierToday']}, {len(ev)} events, {os.path.getsize(OUT) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
