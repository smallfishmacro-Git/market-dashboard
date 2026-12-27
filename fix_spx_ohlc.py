"""
fix_spx_ohlc.py - Repairs SPX CSV: fixes empty OHLC rows AND adds missing trading days.
Uses yfinance (^GSPC) as fallback. Runs after data_updater.py in GitHub Actions.
"""
import os, sys, io, pandas as pd, yfinance as yf
from datetime import datetime, timedelta
from market_time import session_is_complete

if isinstance(sys.stdout, io.TextIOWrapper) and sys.stdout.encoding.lower() not in ("utf-8","utf_8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SPX_PATH = os.path.join(BASE_DIR, "data", "barchart", "S&P_500_Index_$SPX.csv")

def merge_change_columns(df):
    """This script used to write the percent change to a column of its own, "Change%", next to Barchart's "%Chg".
    The extra column made the Barchart update of $SPX fail. Moves its values over and drops it."""
    if "Change%" not in df.columns:
        return df
    old = df["Change%"]
    empty = df["%Chg"].isna() | df["%Chg"].astype(str).str.strip().isin(["", "0", "0.0"])
    df["%Chg"] = df["%Chg"].astype(object).where(~(empty & old.notna()), old)
    return df.drop(columns="Change%")

def fix_spx_ohlc(log_fn=print):
    if not os.path.exists(SPX_PATH):
        log_fn(f"  Warning: SPX CSV not found at {SPX_PATH}"); return False
    df = pd.read_csv(SPX_PATH, parse_dates=True, index_col=0, date_format="%Y-%m-%d")
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()].sort_index()
    df = merge_change_columns(df)
    # Barchart writes these as text ("unch", "+0.71%", "1,107,468,000"), Yahoo as numbers.
    df = df.astype({c: object for c in ("Change", "%Chg", "Volume") if c in df.columns})
    ohlc_cols = ["Open","High","Low","Last"]
    for col in ohlc_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",","").str.strip().replace("",pd.NA), errors="coerce")

    # --- PART 1: Fix rows with empty OHLC ---
    mask = df[ohlc_cols].isna().all(axis=1)
    broken_dates = df.index[mask]
    repaired = 0

    if not broken_dates.empty:
        log_fn(f"  Found {len(broken_dates)} rows with missing OHLC")
        start = (broken_dates[0] - timedelta(days=5)).strftime("%Y-%m-%d")
        end = (broken_dates[-1] + timedelta(days=2)).strftime("%Y-%m-%d")
        yf_df = yf.download("^GSPC", start=start, end=end, progress=False, timeout=30)
        if not yf_df.empty:
            if isinstance(yf_df.columns, pd.MultiIndex):
                yf_df.columns = yf_df.columns.get_level_values(0)
            yf_df.index = pd.to_datetime(yf_df.index)
            for date in broken_dates:
                if date in yf_df.index:
                    row = yf_df.loc[date]
                    df.at[date,"Open"] = round(float(row["Open"]),2)
                    df.at[date,"High"] = round(float(row["High"]),2)
                    df.at[date,"Low"] = round(float(row["Low"]),2)
                    df.at[date,"Last"] = round(float(row["Close"]),2)
                    prev_idx = df.index.get_loc(date)
                    if prev_idx > 0:
                        prev_close = df.iloc[prev_idx-1]["Last"]
                        if pd.notna(prev_close) and prev_close != 0:
                            change = round(float(row["Close"]) - prev_close, 2)
                            df.at[date,"Change"] = change
                            df.at[date,"%Chg"] = f"{round(change/prev_close*100,2)}%"
                    vol = df.at[date,"Volume"] if "Volume" in df.columns else 0
                    if pd.isna(vol) or vol == 0:
                        df.at[date,"Volume"] = int(row.get("Volume",0))
                    repaired += 1
                    log_fn(f"    Fixed {date.strftime('%Y-%m-%d')}: O={df.at[date,'Open']:.2f} H={df.at[date,'High']:.2f} L={df.at[date,'Low']:.2f} C={df.at[date,'Last']:.2f}")
                else:
                    df = df.drop(date)
                    log_fn(f"    {date.strftime('%Y-%m-%d')}: not a trading day - removed")
                    repaired += 1

    # --- PART 2: Add missing recent trading days ---
    log_fn("  Checking for missing recent trading days...")
    fetch_start = (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d")
    # No `end=`: yfinance's end is EXCLUSIVE, so any fixed end is wrong both ways
    # — today-exclusive drops today's just-closed bar (the BD-2 bug), while a
    # future end makes Yahoo hand back the latest bar as NaN. Omitting end fetches
    # through the latest AVAILABLE bar; session_is_complete() gates a partial
    # same-day bar, and the NaN-guard below drops any bar Yahoo hasn't finalized
    # yet (its prior-session EOD often lags into the next morning as all-NaN).
    yf_recent = yf.download("^GSPC", start=fetch_start, progress=False, timeout=30)
    added = 0
    if not yf_recent.empty:
        if isinstance(yf_recent.columns, pd.MultiIndex):
            yf_recent.columns = yf_recent.columns.get_level_values(0)
        yf_recent.index = pd.to_datetime(yf_recent.index)
        # Yahoo can return an all-NaN bar for a just-settled session during
        # pre-market hours. Never insert a NaN bar — it would poison _load_spx()
        # (dropna) downstream and stall the THM at BD-2. Drop them; the row
        # fills on a later run once Yahoo settles real OHLC.
        yf_recent = yf_recent.dropna(subset=["Open", "High", "Low", "Close"])
        for date in yf_recent.index:
            # Skip a bar only while its session is still unsettled (ET clock).
            if not session_is_complete(date.date()):
                continue
            if date not in df.index:
                row = yf_recent.loc[date]
                close_val = round(float(row["Close"]),2)
                new_row = {col: 0 for col in df.columns}
                new_row["Open"] = round(float(row["Open"]),2)
                new_row["High"] = round(float(row["High"]),2)
                new_row["Low"] = round(float(row["Low"]),2)
                new_row["Last"] = close_val
                new_row["Volume"] = int(row.get("Volume",0))
                prev_dates = df.index[df.index < date]
                if len(prev_dates) > 0:
                    prev_close = df.at[prev_dates[-1], "Last"]
                    if pd.notna(prev_close) and prev_close != 0:
                        change = round(close_val - prev_close, 2)
                        new_row["Change"] = change
                        new_row["%Chg"] = f"{round(change/prev_close*100,2)}%"
                df.loc[date] = new_row
                added += 1
                log_fn(f"    Added {date.strftime('%Y-%m-%d')}: O={new_row['Open']:.2f} H={new_row['High']:.2f} L={new_row['Low']:.2f} C={new_row['Last']:.2f}")
    df = df.sort_index()
    df.to_csv(SPX_PATH)
    log_fn(f"  SPX OHLC done - repaired {repaired}, added {added} missing days.")
    return True

if __name__ == "__main__":
    print(f"[fix_spx_ohlc] Starting at {datetime.now().isoformat()}")
    fix_spx_ohlc()
    print("[fix_spx_ohlc] Done.")
