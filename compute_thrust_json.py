"""
compute_thrust_json.py - Breadth Thrust Count for the BREADTH THRUST page of the BTD Vercel app.

Reads the Barchart CSVs in data/barchart (and the BTD oversold triggers in data/datasets/btd_indicators.json),
computes nine breadth-thrust signals, how many fired in the last 20 sessions (the count) and its level, and
writes data/datasets/btd_thrusts.json.

Levels: 0 none, 1 = one signal (initial), 2 = two (developing), 3 = three or four (confirmed), 4 = five or more.
A signal known at a close is traded at the next close; forward returns are S&P 500 price changes from there.

Signals
  1 Zweig breadth thrust       NYSE 10-day EMA of advances/(adv+dec) from <= 0.40 to >= 0.615 within 10 sessions
  2 Breakaway momentum         NYSE 10-day advances / 10-day declines >= 1.97 after 15 sessions below
  3 Whaley advance thrust      NYSE 5-day advances/(adv+dec) >= 73.66% after 15 sessions below
  4 McClellan thrust           walk-forward rule (below) on the NYSE McClellan oscillator
  5 NASDAQ Zweig thrust        walk-forward rule on the NASDAQ 10-day EMA of advance share
  6 NASDAQ breakaway momentum  walk-forward rule on NASDAQ 10-day advances / declines
  7 Up-volume thrust           walk-forward rule on NYSE 5-day up volume / (up + down volume)
  8 1-month new highs thrust   walk-forward rule on NYSE 1-month new highs as % of advances + declines
  9 % above 20-day thrust      walk-forward rule on % of US stocks above their 20-day average ($MMTW)
Walk-forward rule: the series crosses its own 95th percentile within 10 sessions of sitting at or below its
20th percentile; percentiles use only history up to the previous close (expanding window, 756-session minimum).
Bad rows (negative counts; sessions whose total is far from the prior 21-day median) are set to missing.
Research: Claude Docs "Breadth thrust confirmation system" (21 Dec 2026).
"""
import json
import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BARCHART = os.environ.get("THRUST_BARCHART", os.path.join(BASE_DIR, "data", "barchart"))
BTD_JSON = os.environ.get("THRUST_BTD_JSON", os.path.join(BASE_DIR, "data", "datasets", "btd_indicators.json"))
OUT = os.environ.get("THRUST_OUT", os.path.join(BASE_DIR, "data", "datasets", "btd_thrusts.json"))

FILES = {
    "spx": "S&P_500_Index_$SPX.csv", "adv": "NYSE_Advancing_Stocks_$NSHU.csv", "dec": "NYSE_Declining_Stocks_$NSHD.csv",
    "upv": "NYSE_Advancing_Volume_$NVLU.csv", "dnv": "NYSE_Declining_Volume_$DVCN.csv",
    "qadv": "NASD_Advancing_Stocks_$QSHU.csv", "qdec": "NASD_Declining_Stocks_$QSHD.csv",
    "nh1m": "1-Month_Highs_NYSE_$M1HN.csv", "mmtw": "Percent_of_Stocks_Above_20-Day_Average_$MMTW.csv",
}
WINDOW = 20          # sessions over which signals are counted
MINP = 756           # minimum history for walk-forward percentiles
GAP = 21             # a new event needs 21 sessions without a hit
CONFIRM = 63         # confirmation window after an oversold trigger, sessions
HORIZONS = [("1W", 5), ("1M", 21), ("3M", 63), ("6M", 126), ("1Y", 252)]
HIST_FROM = "1968-01-01"
SIGNAL_HIST_FROM = "2000-01-01"

SIGNALS = [
    # id, name, family, kind, series, scale, rule text
    ("zbt", "Zweig breadth thrust", "NYSE issues", "classic", "ny_zweig", 1,
     "NYSE 10-day EMA of advances / (advances + declines) rises from 0.40 or less to 0.615 or more within 10 sessions"),
    ("bam", "Breakaway momentum", "NYSE issues", "classic", "ny_adr10", 1,
     "NYSE 10-day advances / 10-day declines reaches 1.97 after 15 sessions below"),
    ("adt", "Whaley advance thrust", "NYSE issues", "classic", "ny_share5", 100,
     "NYSE 5-day advances / (advances + declines) reaches 73.66% after 15 sessions below"),
    ("mco", "McClellan thrust", "NYSE issues", "walk-forward", "ny_mco", 1,
     "NYSE McClellan oscillator crosses its 95th percentile within 10 sessions of its 20th percentile"),
    ("nqz", "NASDAQ Zweig thrust", "NASDAQ issues", "walk-forward", "nq_zweig", 1,
     "NASDAQ 10-day EMA of advance share crosses its 95th percentile within 10 sessions of its 20th"),
    ("nqb", "NASDAQ breakaway momentum", "NASDAQ issues", "walk-forward", "nq_adr10", 1,
     "NASDAQ 10-day advances / declines crosses its 95th percentile within 10 sessions of its 20th"),
    ("upv", "Up-volume thrust", "NYSE volume", "walk-forward", "ny_upv5", 100,
     "NYSE 5-day up volume / (up + down volume) crosses its 95th percentile within 10 sessions of its 20th"),
    ("h1m", "1-month new highs thrust", "New highs", "walk-forward", "ny_h1m", 1,
     "NYSE 1-month new highs (% of issues) crosses its 95th percentile within 10 sessions of its 20th"),
    ("p20", "% above 20-day thrust", "Participation", "walk-forward", "mmtw", 1,
     "% of US stocks above their 20-day average crosses its 95th percentile within 10 sessions of its 20th"),
]
CLASSIC = {"zbt": (0.40, 0.615), "bam": (None, 1.97), "adt": (None, 0.7366)}


def read(fname):
    df = pd.read_csv(os.path.join(BARCHART, fname))
    d = pd.to_datetime(df.iloc[:, 0].astype(str).str[:10], errors="coerce")
    v = pd.to_numeric(df["Last"].astype(str).str.replace(",", ""), errors="coerce")
    s = pd.Series(v.values, index=d).dropna()
    s = s[s.index.notna()]
    return s[~s.index.duplicated(keep="last")].sort_index()


def ema(s, span):
    return s.ewm(span=span, adjust=False, ignore_na=True).mean().where(s.notna().cumsum() > 0)


def flag_bad(a, b, lo, hi):
    tot = a + b
    r = tot / tot.rolling(21, min_periods=10).median().shift(1)
    bad = (a < 0) | (b < 0) | (r < lo)
    if hi is not None:
        bad |= r > hi
    return bad.fillna(False)


def panel():
    spx = read(FILES["spx"])
    cal = spx.index[spx.index >= "1965-03-01"]
    P = pd.DataFrame(index=cal)
    P["spx"] = spx.reindex(cal)
    for k, f in FILES.items():
        if k == "spx":
            continue
        s = read(f)
        P[k] = s.reindex(cal, method="ffill", limit=1)          # never bridge more than one missing session
        P.loc[P.index < s.index.min(), k] = np.nan
    for a, b, lo, hi in [("adv", "dec", 0.5, 1.6), ("qadv", "qdec", 0.5, None), ("upv", "dnv", 0.25, 3.0)]:
        bad = flag_bad(P[a], P[b], lo, hi)
        P.loc[bad, [a, b]] = np.nan
    return P


def series(P):
    A, D = P["adv"], P["dec"]
    t = A + D
    X = pd.DataFrame(index=P.index)
    X["ny_zweig"] = ema(A / t, 10)
    X["ny_adr10"] = A.rolling(10, min_periods=8).sum() / D.rolling(10, min_periods=8).sum()
    X["ny_share5"] = A.rolling(5, min_periods=4).sum() / t.rolling(5, min_periods=4).sum()
    rana = (A - D) / t * 1000
    X["ny_mco"] = ema(rana, 19) - ema(rana, 39)
    qA, qD = P["qadv"], P["qdec"]
    X["nq_zweig"] = ema(qA / (qA + qD), 10)
    X["nq_adr10"] = qA.rolling(10, min_periods=8).sum() / qD.rolling(10, min_periods=8).sum()
    U, Dn = P["upv"], P["dnv"]
    X["ny_upv5"] = U.rolling(5, min_periods=4).sum() / (U + Dn).rolling(5, min_periods=4).sum()
    X["ny_h1m"] = P["nh1m"] / t * 100
    X["mmtw"] = P["mmtw"]
    return X


def cross(x, U, B=15):
    below = x.shift(1).rolling(B, min_periods=B).max() < U
    return ((x >= U) & below).fillna(False)


def zweig(x, L, U, W):
    return ((x >= U) & (x.shift(1) < U) & (x.rolling(W, min_periods=W - 2).min() <= L)).fillna(False)


def walk_forward(x, qL=0.20, qU=0.95, W=10):
    lo = x.expanding(min_periods=MINP).quantile(qL).shift(1)
    hi = x.expanding(min_periods=MINP).quantile(qU).shift(1)
    up = (x >= hi) & (x.shift(1) < hi.shift(1))
    dep = (x <= lo).astype(float).rolling(W, min_periods=1).max() == 1
    return (up & dep & hi.notna()).fillna(False), lo, hi


def events(hit):
    """First hit after GAP sessions without one (positions)."""
    out, last = [], -10 ** 9
    for i in np.where(hit)[0]:
        if i - last > GAP:
            out.append(i)
        last = i
    return np.array(out, dtype=int)


def r(v, nd=4):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def main():
    P = panel()
    X = series(P)
    px = P["spx"].values
    idx = X.index
    T = len(idx)

    fired, lows, highs = {}, {}, {}
    for sid, name, fam, kind, ser, scale, rule in SIGNALS:
        x = X[ser]
        if sid == "zbt":
            fired[sid] = zweig(x, 0.40, 0.615, 10)
            lows[sid] = pd.Series(0.40, index=idx)
            highs[sid] = pd.Series(0.615, index=idx)
        elif sid in ("bam", "adt"):
            fired[sid] = cross(x, CLASSIC[sid][1])
            lows[sid] = pd.Series(np.nan, index=idx)
            highs[sid] = pd.Series(CLASSIC[sid][1], index=idx)
        else:
            f, lo, hi = walk_forward(x)
            fired[sid], lows[sid], highs[sid] = f, lo, hi
    S = pd.DataFrame(fired)
    count = S.astype(float).rolling(WINDOW, min_periods=1).max().sum(axis=1).astype(int).values
    level = np.select([count >= 5, count >= 3, count == 2, count == 1], [4, 3, 2, 1], 0)

    # forward returns from the next close
    fwd = {}
    for key, h in HORIZONS:
        f = np.full(T, np.nan)
        f[:T - 1 - h] = px[1 + h:] / px[1:T - h] - 1
        fwd[key] = f
    start = int(np.searchsorted(idx.values, np.datetime64("1968-03-01")))   # four signals live from here
    base = {k: r(np.nanmean(fwd[k][start:])) for k, _ in HORIZONS}

    level_stats = []
    for k, lab in [(1, "1 INITIAL"), (2, "2 DEVELOPING"), (3, "3 CONFIRMED"), (4, "4 STRONG CLUSTER")]:
        hit = (level >= k) & (np.r_[0, level[:-1]] < k)
        hit[:start] = False
        ev = events(hit)
        row = {"level": k, "label": lab, "n": int(len(ev))}
        for key, _ in HORIZONS:
            v = fwd[key][ev]
            v = v[np.isfinite(v)]
            row[key] = r(v.mean()) if len(v) else None
            row[key + "_up"] = r((v > 0).mean(), 3) if len(v) else None
        level_stats.append(row)

    # Level 3 history with outcomes
    hit3 = (level >= 3) & (np.r_[0, level[:-1]] < 3)
    hit3[:start] = False
    ev3 = events(hit3)
    l3 = []
    for e in ev3:
        prior_low = np.nanmin(px[max(0, e - 63):e + 1])
        nxt = px[e + 1:min(T, e + 64)]
        entry = px[e + 1] if e + 1 < T else np.nan
        broke = bool(len(nxt) and np.nanmin(nxt) < prior_low)
        mae = float(np.nanmin(nxt) / entry - 1) if len(nxt) else np.nan
        y1 = fwd["1Y"][e]
        if np.isfinite(y1) and y1 < 0:
            outcome = "LOWER AFTER 1Y"
        elif broke or (np.isfinite(mae) and mae <= -0.10):
            outcome = "SETBACK"
        elif not np.isfinite(y1):
            outcome = "OPEN"
        else:
            outcome = "WORKED"
        row = {"date": idx[e].strftime("%Y-%m-%d"), "count": int(count[e]), "spx": r(px[e], 2), "outcome": outcome}
        for key, _ in HORIZONS:
            row[key] = r(fwd[key][e])
        l3.append(row)

    # oversold triggers of the BTD dashboard and the confirmation window
    triggers = []
    if os.path.exists(BTD_JSON):
        with open(BTD_JSON, encoding="utf-8") as f:
            triggers = (json.load(f).get("composite") or {}).get("triggers") or []
    oversold = {"triggers": triggers, "lastTrigger": None}
    if triggers:
        last = pd.Timestamp(triggers[-1])
        pos = int(idx.searchsorted(last))
        since = T - 1 - pos
        lv_since = int(level[pos:].max()) if pos < T else 0
        end = (np.busday_offset(np.datetime64(idx[pos].date()), CONFIRM, roll="forward")
               if pos < T else None)
        oversold.update({"lastTrigger": triggers[-1], "sessionsSince": since, "windowOpen": bool(since <= CONFIRM),
                         "sessionsLeft": int(max(0, CONFIRM - since)), "windowEndsApprox": str(end) if end is not None else None,
                         "maxLevelSince": lv_since,
                         "confirmedOn": next((idx[i].strftime("%Y-%m-%d") for i in range(pos, T) if level[i] >= 3), None)})

    # per-signal status and history
    t = T - 1
    sh = idx >= SIGNAL_HIST_FROM
    sigs = []
    for sid, name, fam, kind, ser, scale, rule in SIGNALS:
        x = X[ser] * scale
        hi = highs[sid] * scale
        lo = lows[sid] * scale
        fd = S.index[S[sid].values]
        lo_t = lo.iloc[t]
        armed = None if not np.isfinite(lo_t) else bool((x.iloc[t - 9:t + 1] <= lo.iloc[t - 9:t + 1]).any())
        fired20 = bool(S[sid].iloc[t - 19:t + 1].any())
        sigs.append({
            "id": sid, "name": name, "family": fam, "kind": kind, "rule": rule,
            "value": r(x.iloc[t]), "upper": r(hi.iloc[t]), "lower": r(lo_t),
            "status": "FIRED" if fired20 else ("ARMED" if armed else "IDLE"),
            "lastFired": fd[-1].strftime("%Y-%m-%d") if len(fd) else None,
            "events": [d.strftime("%Y-%m-%d") for d in fd],
            "values": [r(v) for v in x[sh].values],
            "uppers": [r(v) for v in hi[sh].values],
            "lowers": [r(v) for v in lo[sh].values],
        })

    keep = idx >= HIST_FROM
    latest_level = int(level[-1])
    out = {
        "computedAt": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asOf": idx[-1].strftime("%Y-%m-%d"),
        "rule": {"window": WINDOW, "confirmWindow": CONFIRM, "nSignals": len(SIGNALS)},
        "latest": {"count": int(count[-1]), "level": latest_level, "spx": r(px[-1], 2),
                   "lastLevel3": l3[-1]["date"] if l3 else None},
        "composite": {"dates": [d.strftime("%Y-%m-%d") for d in idx[keep]], "spx": [r(v, 2) for v in px[keep]],
                      "count": [int(v) for v in count[keep]], "level": [int(v) for v in level[keep]],
                      "level3": [row["date"] for row in l3]},
        "oversold": oversold,
        "signals": sigs,
        "signalDates": [d.strftime("%Y-%m-%d") for d in idx[sh]],
        "signalSpx": [r(v, 2) for v in px[sh]],
        "levelStats": level_stats,
        "baseline": base,
        "level3History": l3,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"btd_thrusts.json saved: as of {out['asOf']}, count {out['latest']['count']}, level {latest_level}, "
          f"{len(l3)} Level 3 events, {os.path.getsize(OUT) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
