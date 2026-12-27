"""Rules of the drawdown probabilities on small made-up series. Run: python -m pytest tests/test_drawdown_probabilities.py"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compute_drawdown_probabilities_json as D  # noqa: E402

DAYS = pd.bdate_range("2020-01-01", periods=60)
flat = lambda v: pd.Series(float(v), index=DAYS)


def test_worst_counts_from_todays_close_and_never_above_zero():
    p = flat(100)
    p.iloc[10], p.iloc[12] = 90., 80.
    low = D.worst(p, 10)
    assert low.iloc[5] == pytest.approx(-.20) and low.iloc[10] == pytest.approx(80 / 90 - 1) and low.iloc[12] == 0
    assert low.iloc[-10:].isna().all() and low.iloc[:-10].notna().all()


def test_usual_frequency_waits_for_the_outcome():
    low = pd.Series(np.where(np.arange(3000) >= 2000, -.10, 0.), index=pd.bdate_range("2000-01-03", periods=3000))
    u = D.usual(low, .05, 21)
    assert u.iloc[2020] == 0 and u.iloc[2021] > 0


def test_ordered_by_size_and_horizon():
    A = D.ordered(np.random.default_rng(1).uniform(size=(50, 4, 6)))
    assert (np.diff(A, axis=2) <= 0).all() and (np.diff(A, axis=1) >= 0).all()


def test_states_first_match_wins():
    rsi, vix, v3, b200, brake, tact, rel = flat(50), flat(15), flat(18), flat(.05), flat(0), flat(0), flat(1)
    s = lambda **k: D.states(**{**dict(rsi=rsi, vix=vix, vix3m=v3, b200=b200, brake=brake, near_high=tact, bounce=tact, rel=rel), **k}).iloc[-1]
    assert s() == "Normal" and s(rel=flat(1.3)) == "Elevated" and s(rel=flat(1.3), brake=flat(.2)) == "Late stage"
    assert s(brake=flat(.2), near_high=flat(.5)) == "Attractive" and s(rsi=flat(25), near_high=flat(.5)) == "Exhaustion"
    assert s(brake=flat(.2), bounce=flat(.5)) == "Rally" and s(near_high=flat(.5), bounce=flat(.5)) == "Attractive"


def chain(S=700., vol=.18, when=pd.Timestamp("2026-12-24"), days=43, rate=.04):
    T, K = days / 365, np.arange(500., 760., 5)
    F, disc = S * np.exp((rate - .012) * T), np.exp(-rate * T)
    put = D.black(F, K, T, vol, disc)[0]
    q = pd.concat([pd.DataFrame(dict(strike=K, type=t, mid=v)) for t, v in (("P", put), ("C", put + disc * (F - K)))])
    return q.assign(exp=when + pd.Timedelta(days=days), bid=q.mid - .02, ask=q.mid + .02), S, when, rate


def test_spread_buys_at_the_ask_and_finds_the_deltas():
    x = D.spread(*chain(), moves=np.random.default_rng(2).normal(0, .15, 5000))
    a, b = x["legs"]
    assert abs(a["delta"] + .40) < .03 and abs(b["delta"] + .15) < .03 and abs(a["iv"] - .18) < .01
    assert x["cost"] == pytest.approx(a["ask"] - b["bid"], abs=.011) and x["most"] == pytest.approx(a["strike"] - b["strike"] - x["cost"], abs=.011)
    assert x["payoff"][0]["gain"] <= 0 < x["payoff"][-1]["gain"] and 0 < x["value"] < 1.2


def test_no_price_is_made_up_when_quotes_are_bad():
    q, S, when, rate = chain()
    with pytest.raises(RuntimeError):
        D.spread(q.assign(bid=0.), S, when, rate, np.zeros(10))


def test_old_quotes_give_a_marked_estimate(monkeypatch):
    q, S, when, _ = chain()
    monkeypatch.setattr(D, "quotes_yahoo", lambda: (q, S, when, "test"))
    trade = lambda day: D.option_trade(day, S, 18., .04, np.random.default_rng(2).normal(0, .15, 5000))
    assert trade(when)[0]["kind"] == "quote" and trade(when)[1] is None
    x, why = trade(when + pd.Timedelta(days=10))
    assert x["kind"] == "estimate" and why and "quoted" not in x and "bid" not in x["legs"][0]
    assert abs(x["legs"][0]["delta"] + .40) < .01 and abs(x["legs"][1]["delta"] + .15) < .01 and x["cost"] + x["most"] == pytest.approx(x["legs"][0]["strike"] - x["legs"][1]["strike"], abs=.011)


def test_advice_follows_the_model():
    n = lambda t, a, b, r=0.: dict(tier=t, alert=a, rally=r, brake=b)
    assert D.advice("Attractive", n(.5, 0., .2))["tactical"] == .5
    assert D.advice("Rally", n(0., 0., .2, .5))["kind"] == "Short index futures"
    x = D.advice("Exhaustion", n(0., 0., .4))
    assert x["tactical"] == 0 and x["cut"] == .4 and D.advice("Exhaustion", n(0., .5, .4))["size"] == .5
    assert D.advice("Late stage", n(0., 0., .3))["kind"] == "Hold less stock" and D.advice("Normal", n(0., 0., 0.))["size"] == 0
