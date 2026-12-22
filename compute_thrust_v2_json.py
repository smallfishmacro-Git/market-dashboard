"""
compute_thrust_v2_json.py - Breadth Thrust Score (version 2) for the BTD Dashboard.

Reads the repo's Barchart CSVs, computes the revised thrust score and writes data/datasets/btd_thrusts_v2.json.
Version 1 (compute_thrust_json.py -> btd_thrusts.json, the nine-signal count) is left untouched next to it.

Condition: the S&P 500 has closed at least 10% below its 252-day closing high within the last 63 sessions.
Points (a rule counts only if it fires while the condition holds; each point lasts 20 sessions):
  1  Price thrust     three up days in a row that add 5% or more
  1  Breadth surge    two sessions within 10 on which 85% or more of the NYSE issues that moved advanced
  2  Classic thrust   any one of
       Zweig          NYSE 10-day EMA of advances/(adv+dec) from <= 0.40 to >= 0.615 within 10 sessions
       Deemer         NYSE 10-day advances >= 1.97 x 10-day declines, after 15 sessions below
       Whaley         NYSE 5-day advances/(adv+dec) >= 73.66%, after 15 sessions below
Score: 1 = early sign, 2 = confirmed, 3 or 4 = strong. Signals are known at the close; trade at the next close.

Changes against version 1: the look-back counts ten elapsed sessions (version 1 counted nine); days on which the
exchange was closed are dropped from the S&P 500 file; a missing NYSE session stays missing instead of being filled
with the day before; a confirmation must come after the oversold trigger it confirms.
"""
import json
import os

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)

BASE_DIR = os.environ.get("MARKET_DASHBOARD", os.path.dirname(os.path.abspath(__file__)))  # the repository that holds data/
BARCHART = os.environ.get("THRUST_BARCHART", os.path.join(BASE_DIR, "data", "barchart"))
OUT = os.environ.get("THRUST_V2_OUT", os.path.join(BASE_DIR, "data", "datasets", "btd_thrusts_v2.json"))
BTD_JSON = os.path.join(BASE_DIR, "data", "datasets", "btd_indicators.json")
FILES = {"spx": "S&P_500_Index_$SPX.csv", "adv": "NYSE_Advancing_Stocks_$NSHU.csv", "dec": "NYSE_Declining_Stocks_$NSHD.csv",
         "qadv": "NASD_Advancing_Stocks_$QSHU.csv"}
WINDOW, GATE, GATE_W, CONFIRM, GAP = 20, -0.10, 63, 126, 21
HORIZONS = [("1W", 5), ("1M", 21), ("3M", 63), ("6M", 126), ("1Y", 252)]
# Seven closes in the S&P 500 file that two other sources contradict (they are intraday or late-print values). Corrected here, the file stays as it is.
SPX_FIX = {"2002-10-08": 798.55, "2006-08-02": 1277.41, "2006-08-30": 1305.37, "2006-09-19": 1317.64, "2008-09-30": 1166.36, "2009-07-13": 901.05, "2009-11-27": 1091.49}
START = "1965-06-01"             # first year of NYSE counts leaves the averages warm by then
SIGNAL_HIST_FROM = "1998-01-01"
SIGNALS = [
    ("price", "Price thrust", "Price", 1, "The S&P 500 closes up three days in a row and gains 5% or more over them"),
    ("surge", "Breadth surge", "NYSE issues", 1, "Two sessions within 10 on which 85% or more of the NYSE issues that moved advanced"),
    ("zweig", "Zweig breadth thrust", "NYSE issues", 2, "10-day EMA of advances / (advances + declines) goes from 0.40 or less to 0.615 or more within 10 sessions"),
    ("deemer", "Deemer breakaway momentum", "NYSE issues", 2, "10-day advances reach 1.97 times 10-day declines"),
    ("whaley", "Whaley advance thrust", "NYSE issues", 2, "5-day advances reach 73.66% of advances + declines"),
]


class NYSE(AbstractHolidayCalendar):
    rules = [Holiday("New Year", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
             Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday), Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
             USLaborDay, USThanksgivingDay, Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


def ahead(after, k):
    """Date of the k-th NYSE session after a date."""
    d = pd.bdate_range(after + pd.Timedelta(days=1), periods=k + 25)
    return d[~d.isin(NYSE().holidays(d[0], d[-1]))][k - 1]


def read(fname):
    df = pd.read_csv(os.path.join(BARCHART, fname), dtype=str)
    d = pd.to_datetime(df.iloc[:, 0].str[:10], errors="coerce")
    v = pd.to_numeric(df["Last"].str.replace(",", "", regex=False), errors="coerce")
    s = pd.Series(v.to_numpy(), index=d)
    s = s[s.index.notna() & s.notna()]
    return s.groupby(level=0).last().sort_index()


def ema(s, span):
    return s.ewm(span=span, adjust=False, ignore_na=True).mean()


def panel():
    spx, q = read(FILES["spx"]), read(FILES["qadv"])
    closed = spx.index[(spx.diff() == 0) & (spx.index > q.index.min()) & ~spx.index.isin(q.index)]
    spx = spx.drop(closed)                                        # unchanged close and no NASDAQ row: exchange closed
    for d, v in SPX_FIX.items():
        if pd.Timestamp(d) in spx.index:
            spx.loc[pd.Timestamp(d)] = v
    P = pd.DataFrame({"spx": spx})
    P["adv"], P["dec"] = read(FILES["adv"]).reindex(P.index), read(FILES["dec"]).reindex(P.index)
    tot = P["adv"] + P["dec"]
    ref = tot.shift(1).rolling(21, min_periods=10).median()
    P.loc[(P["adv"] < 0) | (P["dec"] < 0) | (tot / ref < .5) | (tot / ref > 1.6), ["adv", "dec"]] = np.nan
    return P, [d.strftime("%Y-%m-%d") for d in closed]


def up_cross(x, U, quiet=15):
    return ((x >= U) & (x.shift(1).rolling(quiet, min_periods=quiet).max() < U)).fillna(False).to_numpy()


def recent(hit, W):
    return pd.Series(np.asarray(hit, float)).rolling(W, min_periods=1).max().to_numpy().astype(int)


def first(b):
    return b & ~np.r_[False, b[:-1]]


def events(hit, start):
    i = np.flatnonzero(hit)
    i = i[i >= start]
    return i[np.r_[True, np.diff(i) > GAP]] if len(i) else i


def r(v, nd=4):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def compute():
    P, closed = panel()
    A, D, px, idx = P["adv"], P["dec"], P["spx"].to_numpy(), P.index
    T = len(idx)
    sh = A / (A + D)
    z = ema(sh, 10)
    sA10, sD10 = A.rolling(10, min_periods=8).sum(), D.rolling(10, min_periods=8).sum()
    sA5, sD5 = A.rolling(5, min_periods=4).sum(), D.rolling(5, min_periods=4).sum()
    adr, sh5 = sA10 / sD10, sA5 / (sA5 + sD5)
    up = np.r_[False, px[1:] > px[:-1]]
    r3 = np.r_[[np.nan] * 3, px[3:] / px[:-3] - 1]
    big = (sh >= .85).to_numpy()
    raw = {
        "price": (r3 >= .05) & up & np.r_[False, up[:-1]] & np.r_[False, False, up[:-2]],
        "surge": big & (pd.Series(big.astype(float)).rolling(10, min_periods=1).sum().to_numpy() >= 2),
        "zweig": ((z >= .615) & (z.shift(1) < .615) & (z.rolling(11, min_periods=1).min() <= .40)).fillna(False).to_numpy(),
        "deemer": up_cross(adr, 1.97), "whaley": up_cross(sh5, .7366)}
    dd = px / pd.Series(px).rolling(252, min_periods=1).max().to_numpy() - 1
    gate = pd.Series(dd).rolling(GATE_W, min_periods=1).min().to_numpy() <= GATE
    hit = {k: v & gate for k, v in raw.items()}
    classic = hit["zweig"] | hit["deemer"] | hit["whaley"]
    p, s, c = recent(hit["price"], WINDOW), recent(hit["surge"], WINDOW), recent(classic, WINDOW)
    score = p + s + 2 * c
    confirmed = classic | first((p > 0) & (s > 0))
    strong = first((c > 0) & ((p > 0) | (s > 0)))
    X = {"price": pd.Series(100 * r3, index=idx), "surge": 100 * sh, "zweig": z, "deemer": adr, "whaley": 100 * sh5}
    return dict(P=P, X=X, idx=idx, px=px, T=T, raw=raw, hit=hit, dd=dd, gate=gate, score=score, confirmed=confirmed, strong=strong, early=hit["price"] | hit["surge"], z=z, sh=sh, big=big, closed=closed)


def main():
    M = compute()
    idx, px, T, score, dd, gate = (M[k] for k in ("idx", "px", "T", "score", "dd", "gate"))
    start = int(idx.searchsorted(pd.Timestamp(START)))
    level = np.minimum(score, 3)
    day = lambda i: idx[i].strftime("%Y-%m-%d")
    fwd = {}
    for key, h in HORIZONS:
        f = np.full(T, np.nan)
        f[:T - 1 - h] = px[1 + h:] / px[1:T - h] - 1
        fwd[key] = f
    ev = {k: events(M[k], start) for k in ("early", "confirmed", "strong")}

    def stats(lv, label, e):
        row = {"level": lv, "label": label, "n": int(len(e))}
        for key, _ in HORIZONS:
            v = fwd[key][e]
            v = v[np.isfinite(v)]
            row[key], row[key + "_up"], row[key + "_min"] = (r(v.mean()), r((v > 0).mean(), 3), r(v.min())) if len(v) else (None, None, None)
        return row
    level_stats = [stats(1, "1 EARLY SIGN", ev["early"]), stats(2, "2 CONFIRMED", ev["confirmed"]), stats(3, "3-4 STRONG", ev["strong"])]
    base = {k: r(np.nanmean(fwd[k][start:])) for k, _ in HORIZONS}

    # low of the running sell-off (5% below the 252-day high until a new high), for the outcome column
    lo, cur, on = np.full(T, np.nan), np.inf, False
    for i in range(T):
        if not on and dd[i] <= -.05:
            on, cur = True, np.inf
        elif on and dd[i] >= 0:
            on = False
        if on:
            cur = min(cur, px[i])
            lo[i] = cur
    names = {"price": "PRICE", "surge": "SURGE", "zweig": "ZWEIG", "deemer": "DEEMER", "whaley": "WHALEY"}
    hist = []
    for e in ev["confirmed"]:
        nxt = px[e + 1:min(T, e + 64)]
        entry = px[e + 1] if e + 1 < T else np.nan
        broke = bool(len(nxt) and np.isfinite(lo[e]) and nxt.min() < lo[e])
        fell = bool(len(nxt) and nxt.min() / entry - 1 <= -.10)
        y1 = fwd["1Y"][e]
        outcome = "LOWER AFTER 1Y" if np.isfinite(y1) and y1 < 0 else "SETBACK" if broke or fell else "OPEN" if not np.isfinite(y1) else "WORKED"
        row = {"date": day(e), "score": int(score[e]), "spx": r(px[e], 2), "belowHigh": r(dd[e]), "outcome": outcome,
               "rules": [names[k] for k, *_ in SIGNALS if M["hit"][k][max(0, e - WINDOW + 1):e + 1].any()]}
        row.update({key: r(fwd[key][e]) for key, _ in HORIZONS})
        hist.append(row)

    # oversold triggers and the confirmation that must follow them
    trig = []
    if os.path.exists(BTD_JSON):
        with open(BTD_JSON, encoding="utf-8") as f:
            trig = (json.load(f).get("composite") or {}).get("triggers") or []
    over = {"triggers": trig, "lastTrigger": None}
    if trig:
        pos = int(idx.searchsorted(pd.Timestamp(trig[-1])))
        since = T - 1 - pos
        after = [i for i in range(pos + 1, T) if M["confirmed"][i]]
        over.update({"lastTrigger": trig[-1], "sessionsSince": since, "windowOpen": bool(since <= CONFIRM), "sessionsLeft": int(max(0, CONFIRM - since)),
                     "windowEnds": day(pos + CONFIRM) if pos + CONFIRM < T else ahead(idx[-1], CONFIRM - since).strftime("%Y-%m-%d"),
                     "confirmedOn": day(after[0]) if after else None, "maxScoreSince": int(score[pos:].max())})

    # condition, and what the Zweig thrust still needs
    w = dd[-GATE_W:]
    lastdeep = int(np.flatnonzero(dd <= GATE)[-1])
    left = GATE_W - 1 - (T - 1 - lastdeep)
    cond = {"met": bool(gate[-1]), "belowHigh": r(dd[-1]), "worst": r(w.min()), "worstDate": day(T - len(w) + int(w.argmin())),
            "validUntil": ahead(idx[-1], left).strftime("%Y-%m-%d") if gate[-1] and left > 0 else day(T - 1) if gate[-1] else None}
    zz = M["z"].to_numpy()
    below = int(np.flatnonzero(zz <= .40)[-1])
    zl = 10 - (T - 1 - below)
    zweig = {"open": bool(zl > 0 and zz[-1] < .615), "lastBelow": day(below), "sessionsLeft": int(max(0, zl))}
    if zweig["open"]:
        q = (9 / 11) ** zl
        zweig.update({"deadline": ahead(idx[-1], zl).strftime("%Y-%m-%d"), "needAverageShare": r((.615 - zz[-1] * q) / (1 - q), 3)})

    sh = idx >= SIGNAL_HIST_FROM
    trigger = {"price": 5.0, "surge": 85.0, "zweig": .615, "deemer": 1.97, "whaley": 73.66}
    sigs = []
    for sid, name, fam, pts, rule in SIGNALS:
        x, fire = M["X"][sid], np.flatnonzero(M["hit"][sid])
        fired = bool(len(fire) and T - 1 - fire[-1] < WINDOW)
        armed = zweig["open"] if sid == "zweig" else bool(M["big"][-10:].sum() == 1) if sid == "surge" else False
        sigs.append({"id": sid, "name": name, "family": fam, "points": pts, "rule": rule, "value": r(x.iloc[-1]), "upper": trigger[sid], "lower": .40 if sid == "zweig" else None,
                     "status": "FIRED" if fired else "ARMED" if armed else "IDLE", "lastFired": day(fire[-1]) if len(fire) else None,
                     "expires": ahead(idx[-1], WINDOW - (T - 1 - fire[-1]) - 1).strftime("%Y-%m-%d") if fired and WINDOW - (T - 1 - fire[-1]) > 1 else None,
                     "events": [day(i) for i in fire], "firedWithoutFall": [day(i) for i in np.flatnonzero(M["raw"][sid] & ~gate) if i >= start], "values": [r(v) for v in x[sh].to_numpy()]})
    keep = np.arange(T) >= start
    out = {
        "computedAt": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "asOf": day(T - 1), "version": 2,
        "rule": {"window": WINDOW, "fall": -GATE, "fallWindow": GATE_W, "confirmWindow": CONFIRM, "maxScore": 4},
        "latest": {"score": int(score[-1]), "level": int(level[-1]), "spx": r(px[-1], 2), "lastConfirmed": hist[-1]["date"] if hist else None, "lastEarly": day(ev["early"][-1])},
        "condition": cond, "zweig": zweig,
        "composite": {"dates": [d.strftime("%Y-%m-%d") for d in idx[keep]], "spx": [r(v, 2) for v in px[keep]], "score": [int(v) for v in score[keep]],
                      "fall": [int(v) for v in gate[keep]], "confirmed": [h["date"] for h in hist], "early": [day(i) for i in ev["early"]]},
        "oversold": over, "signals": sigs, "signalDates": [d.strftime("%Y-%m-%d") for d in idx[sh]], "signalSpx": [r(v, 2) for v in px[sh]],
        "levelStats": level_stats, "baseline": base, "history": hist,
        "data": {"closedDaysDropped": M["closed"], "nyseSessionsMissing": [d.strftime("%Y-%m-%d") for d in idx[(M["sh"].isna()).to_numpy() & (idx >= "1965-03-15")]]},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"), allow_nan=False)
    print(f"btd_thrusts_v2.json saved: as of {out['asOf']}, score {out['latest']['score']}, {len(hist)} confirmations, {os.path.getsize(OUT) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
