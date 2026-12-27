"""The S&P 500 file takes rows from Barchart (data_updater) and from Yahoo (fix_spx_ohlc). Neither may block the other."""
import os
import sys
import types

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if "yfinance" not in sys.modules:
    try:
        import yfinance  # noqa: F401
    except ImportError:
        sys.modules["yfinance"] = types.ModuleType("yfinance")

import data_updater
import fix_spx_ohlc

NAME = "spx.csv"
OLD = """Time,Open,High,Low,Last,Change,%Chg,Volume,Change%
2026-03-27,6400,6410,6350,6368.85,-10.0,-0.16%,5000000000,
2026-03-30,6403.37,6427.31,6316.91,6343.72,-25.13,-0.39%,5458640000,-0.39%
2026-03-31,6395.88,6539.05,6395.88,6528.52,184.8,0,6396100000,2.91%
"""
CLEAN = ["Time"] + data_updater.BARCHART_COLS


class Session:
    """Answers like Barchart: newest first, everything as text."""
    cookies = types.SimpleNamespace(get_dict=lambda: {"XSRF-TOKEN": "x"})

    def get(self, url, **_):
        rows = [("04/01/2026", "6,530.00", "6,560.00", "6,500.00", "6,528.52", "unch", "unch", "6,100,000,000", "$SPX", 9),
                ("03/31/2026", "6,395.88", "6,539.05", "6,395.88", "6,528.50", "+184.78", "+2.91%", "6,396,100,000", "$SPX", 9)]
        keys = ["tradeTime", "openPrice", "highPrice", "lowPrice", "lastPrice", "priceChange", "percentChange", "volume", "symbolCode", "symbolType"]
        return types.SimpleNamespace(json=lambda: {"data": [dict(zip(keys, r)) for r in rows]})


def yahoo(*_, **__):
    return pd.DataFrame(dict(Open=[6530.0, 6540.0], High=[6560.0, 6600.0], Low=[6500.0, 6530.0], Close=[6528.52, 6593.81], Volume=[1, 2]), index=pd.to_datetime(["2026-04-01", "2026-04-02"]))


@pytest.fixture
def path(tmp_path, monkeypatch):
    p = tmp_path / NAME
    p.write_text(OLD)
    monkeypatch.setattr(data_updater, "BARCHART", str(tmp_path))
    monkeypatch.setattr(fix_spx_ohlc, "SPX_PATH", str(p))
    monkeypatch.setattr(fix_spx_ohlc.yf, "download", yahoo, raising=False)
    return p


def test_barchart_update_survives_an_extra_column(path):
    assert data_updater.update_symbol("$SPX", NAME, Session(), log_fn=lambda *_: None)
    d = pd.read_csv(path, index_col=0)
    assert d.loc["2026-04-01", "Last"] == 6528.52 and d.loc["2026-03-31", "Last"] == 6528.50


def test_percent_change_goes_into_one_column(path):
    fix_spx_ohlc.fix_spx_ohlc(log_fn=lambda *_: None)
    d = pd.read_csv(path)
    assert list(d.columns) == CLEAN
    assert list(d["%Chg"]) == ["-0.16%", "-0.39%", "2.91%", "0.0%", "1.0%"]


def test_both_sources_in_turn(path):
    for _ in range(2):
        fix_spx_ohlc.fix_spx_ohlc(log_fn=lambda *_: None)
        assert data_updater.update_symbol("$SPX", NAME, Session(), log_fn=lambda *_: None)
    d = pd.read_csv(path)
    assert list(d.columns) == CLEAN and d.Time.is_unique and d.Time.is_monotonic_increasing
    assert d.Last.iloc[-1] == 6593.81 and d.Last.notna().all()


def test_empty_row_is_repaired_among_barchart_text(path):
    path.write_text("Time,Open,High,Low,Last,Change,%Chg,Volume\n2026-03-31,6395,6539,6395,6528.52,unch,unch,\"6,396,100,000\"\n2026-04-02,,,,,unch,unch,\"1,000\"\n")
    fix_spx_ohlc.fix_spx_ohlc(log_fn=lambda *_: None)
    d = pd.read_csv(path, index_col=0)
    assert d.loc["2026-04-02", "Last"] == 6593.81 and d.loc["2026-04-02", "%Chg"] == "1.0%"
