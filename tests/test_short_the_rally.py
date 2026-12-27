"""Rules of Short the Rally 2.0. Run: python -m pytest tests/test_short_the_rally.py"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compute_market_risk_model_json as M  # noqa: E402
import compute_short_the_rally_json as Z  # noqa: E402

DAYS = pd.bdate_range("2020-01-01", periods=300)
line = lambda *parts: pd.Series(np.concatenate([np.full(n, float(v)) for n, v in parts]), index=DAYS)
DOWN, CALM, PUSH = line((250, 100), (50, 90)), line((300, 50)), line((300, .7))


def test_opens_on_the_second_close_with_all_three_conditions():
    h = Z.rally_hedge(DOWN, CALM, PUSH)
    assert (h.iloc[:251] == 0).all() and h.iloc[251] == Z.SIZE and h.iloc[-1] == Z.SIZE


@pytest.mark.parametrize("spx, rsi, push", [(line((300, 100)), CALM, PUSH), (DOWN, line((300, 38)), PUSH), (DOWN, CALM, line((300, .6)))])
def test_stays_closed_when_one_condition_is_missing(spx, rsi, push):
    assert Z.rally_hedge(spx, rsi, push).sum() == 0


@pytest.mark.parametrize("spx, rsi, push", [(line((250, 100), (20, 90), (30, 120)), CALM, PUSH), (DOWN, line((270, 50), (30, 29)), PUSH), (DOWN, CALM, line((270, .7), (30, .45)))])
def test_each_exit_closes_the_hedge(spx, rsi, push):
    h = Z.rally_hedge(spx, rsi, push)
    assert h.iloc[269] == Z.SIZE and (h.iloc[270:] == 0).all()


def test_pressure_between_the_two_limits_keeps_the_hedge():
    assert Z.rally_hedge(DOWN, CALM, line((270, .7), (30, .55))).iloc[-1] == Z.SIZE


def test_readings_use_only_the_past():
    g, ix = np.random.default_rng(1), pd.bdate_range("2010-01-01", periods=1500)
    y = {k: pd.Series(3 + g.normal(0, .05, 1500).cumsum(), index=ix) for k in ("DGS1", "DGS2", "DGS10")}
    month = pd.date_range("2010-01-01", "2015-09-01", freq="MS")
    y.update({f"IRLTLT01{c}M156N": pd.Series(3 + g.normal(0, .1, len(month)).cumsum(), index=month) for c in Z.ABROAD})
    funds = pd.DataFrame({t: 100 * np.exp(g.normal(0, .01, 1500).cumsum()) for t in Z.DEFENSIVE + Z.CYCLICAL}, index=ix)
    none, cut = pd.Series(dtype=float, index=pd.DatetimeIndex([])), ix[1299]
    full, part = Z.rates(y, ix)[0], Z.rates({k: s.loc[:cut] for k, s in y.items()}, ix[:1300])[0]
    pd.testing.assert_series_equal(full.iloc[:1300], part, check_freq=False)
    full, part = Z.defensive(funds, none, ix)[0], Z.defensive(funds.iloc[:1300], none, ix[:1300])[0]
    pd.testing.assert_series_equal(full.iloc[:1300], part, check_freq=False)
    assert full.iloc[1200:].between(0, 1).all()


def test_a_us_yield_is_used_one_session_late():
    s = pd.Series(range(10), index=DAYS[:10], dtype=float)
    assert Z.on_sessions(s, DAYS[:10], 5, 1).iloc[5] == 4


def test_falls_are_counted_from_the_peak():
    p = pd.Series([100, 95, 89, 92, 101, 100, 120, 110, 100], index=DAYS[:9], dtype=float)
    assert Z.falls(p) == [(DAYS[0], DAYS[2]), (DAYS[6], DAYS[8])]


def test_figures_of_a_known_path():
    P = pd.DataFrame({"spx": 100., "tr": np.where(np.arange(300) % 2, .012, -.01), "rf": 0.}, index=DAYS)
    x = Z.stats(P, P.tr * 0, DAYS[0])
    assert x["size"] == 0 and x["cost"] == 0 and x["cagr"] == Z.stats(P, None, DAYS[0])["cagr"]


def test_published_file_agrees_with_version_one():
    if not os.path.exists(Z.OUT):
        pytest.skip("not calculated yet")
    d, m = json.load(open(Z.OUT, encoding="utf-8")), json.load(open(M.OUT, encoding="utf-8"))
    assert d["now"]["two"] >= d["now"]["one"] and len(d["series"]["dates"]) == len(d["series"]["two"])
    assert all(b >= a for a, b in zip(d["series"]["one"], d["series"]["two"]))
    if d["asOf"] == m["asOf"]:
        assert d["now"]["one"] == pytest.approx(m["now"]["hedge"], abs=.002)
