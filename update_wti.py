"""
update_wti.py - daily WTI crude oil price for the clean-dip question on the BUY WINDOW page.

1. EIA spot price at Cushing (public domain) from github.com/datasets/oil-prices; FRED DCOILWTICO if that cannot be read.
   It is published with a lag of about a week.
2. The sessions after the last EIA price: front-month futures (Yahoo, CL=F), brought to the level of the spot price with the
   median ratio of the last 20 common days. They are replaced as soon as the EIA price is out.

Nothing is made up: a day that no source has stays missing, and the page shows the date of the last price.
If no source can be read, the file of the day before is kept.

Output  data/datasets/wti_crude.csv  with the columns Date, Price, Source (EIA or CL=F).
"""
import io
import os
import sys

import pandas as pd
import requests

from market_time import session_is_complete

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "datasets", "wti_crude.csv")
SPOT = [("https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv", "EIA, datasets/oil-prices"),
        ("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO", "EIA, FRED")]


def spot(log=print):
    best = None
    for url, name in SPOT:
        try:
            a = requests.get(url, timeout=30)
            a.raise_for_status()
            d = pd.read_csv(io.StringIO(a.text))
            s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").to_numpy(), index=pd.to_datetime(d.iloc[:, 0], errors="coerce")).dropna().sort_index()
            s = s[s.index.notna()]
            if len(s) < 9000 or s.index[0].year > 1986:
                raise ValueError(f"only {len(s)} prices from {s.index[0].date()}")
            log(f"  {name}: {len(s)} prices to {s.index[-1].date()}")
            best = s if best is None else best.combine_first(s)                    # the same EIA series twice: the second fills days the first lacks
        except Exception as e:
            log(f"  {name}: not read ({type(e).__name__}: {str(e)[:120]})")
    return best


def futures(log=print):
    try:
        import yfinance as yf
        d = yf.download("CL=F", period="6mo", progress=False, timeout=30, auto_adjust=False)
        c = d["Close"]
        c = (c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c).dropna()
        c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
        c = c[(c > 0) & ~c.index.duplicated(keep="last")].sort_index()
        c = c[[session_is_complete(q.date()) for q in c.index]]
        if len(c) < 40:
            raise ValueError(f"only {len(c)} closes")
        log(f"  Yahoo CL=F: {len(c)} closes to {c.index[-1].date()}")
        return c
    except Exception as e:
        log(f"  Yahoo CL=F: not read ({type(e).__name__}: {str(e)[:120]})")
        return None


def join(s, f, log=print):
    """Spot prices, continued with the futures at the level of the spot price."""
    out = pd.DataFrame({"Price": s.round(2), "Source": "EIA"})
    if f is None:
        return out
    common = s.index.intersection(f.index)[-20:]
    if len(common) < 10:
        log(f"  futures not used: only {len(common)} common days")
        return out
    ratio = float((s[common] / f[common]).median())
    if not .93 < ratio < 1.07:
        log(f"  futures not used: ratio to the spot price {ratio:.3f}")
        return out
    late = f[f.index > s.index[-1]]
    log(f"  {len(late)} days from the futures, times {ratio:.4f}")
    return pd.concat([out, pd.DataFrame({"Price": (late * ratio).round(2), "Source": "CL=F"})]) if len(late) else out


def main(log=print):
    old = pd.read_csv(OUT, parse_dates=["Date"]).set_index("Date") if os.path.exists(OUT) else None
    s = spot(log)
    if s is None:
        if old is None:
            log("wti_crude.csv: no source and no earlier file")
            return 1
        s = old.loc[old.Source == "EIA", "Price"]                                # keep the known spot prices, try to continue them
    new = join(s, futures(log), log)
    if old is not None and new.index[-1] < old.index[-1]:                         # a source was missing today: keep yesterday's later days
        keep = old[old.index > new.index[-1]]
        new = pd.concat([new, keep])
        log(f"  kept {len(keep)} later days of the last file")
    new.index.name = "Date"
    new.to_csv(OUT, date_format="%Y-%m-%d")
    log(f"wti_crude.csv saved: {len(new)} prices, last {new.index[-1].date()} {new.Price.iloc[-1]} ({new.Source.iloc[-1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
