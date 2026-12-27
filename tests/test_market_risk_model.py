"""Rules of the market risk model on small made-up series. Run: python -m pytest tests/test_market_risk_model.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compute_market_risk_model_json as M  # noqa: E402

DAYS = pd.bdate_range("2020-01-01", periods=100)
flags = lambda *on: pd.Series([i in on for i in range(100)], index=DAYS)


def test_hold_ends_after_the_limit_and_on_the_exit():
    assert M.hold(flags(5), flags(), 21).sum() == 21
    h = M.hold(flags(5), flags(9), 63)
    assert h.iloc[5:9].all() and h.iloc[9:].sum() == 0


def test_no_entry_while_the_exit_holds():
    assert M.hold(flags(5), flags(5), 21).sum() == 0


def test_hedge_trades_at_the_next_close():
    P = pd.DataFrame({"tr": .01, "rf": 0.}, index=DAYS)
    r = M.pnl(P, pd.Series(np.where(np.arange(100) == 10, 1., 0.), index=DAYS))
    assert abs(r.iloc[12] - (-.01 - M.COST)) < 1e-12 and (r.iloc[:12] == 0).all()


def test_lows_start_at_the_next_close():
    p = pd.Series(100., index=DAYS)
    p.iloc[10], p.iloc[12] = 90., 80.
    low, end = M.lows(p, 21)
    assert abs(low.iloc[10] + .20) < 1e-12 and low.iloc[12] == 0 and end.iloc[10] == 0


def test_score_uses_only_the_past():
    q = pd.Series(np.random.default_rng(1).normal(size=400))
    pd.testing.assert_series_equal(M.score(q).iloc[:300], M.score(q.iloc[:300]))


def test_regime_names():
    assert [M.regime(v) for v in (0, 19.9, 20, 79.9, 80, 90, 100)] == ["Low", "Low", "Moderate", "Elevated", "High", "Extreme", "Extreme"]
