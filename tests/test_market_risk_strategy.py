"""The step from readings to a decision. Run: python -m pytest tests/test_market_risk_strategy.py"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compute_market_risk_center_json as Z  # noqa: E402
import market_risk_strategy as T  # noqa: E402

CALM = dict(tactical=0., tier=0., alert=0., brake=0., before=0., brakeBefore=0., H=0., Hbefore=0., W=.3, wUS=.3, wWorld=.3, rsi=60., dd=-.01, rv21=10., b200=.05, vix=14., vix3m=17., vixRank=.2, p21=.10, base21=.165, week21=.1, held=0, heldTier=0, heldAlert=0, rally=0., average=100., rates=.3, defensive=.3, rallyReady=False, state="Normal", alertFires=False, hyRank=.4, other={})
n = lambda **k: {**CALM, **k}


@pytest.mark.parametrize("code, k", [
    ("NONE", {}), ("WATCH", dict(W=.6)), ("NONE", dict(W=.6, dd=-.2)), ("PREPARE", dict(W=.7, H=55.)), ("LESS", dict(brake=.3, rv21=21.)), ("EXHAUSTED", dict(state="Exhaustion", brake=.5, rsi=25.)),
    ("OPEN", dict(tactical=.5, tier=.5, state="Attractive")), ("KEEP", dict(tactical=.5, before=.5, tier=.5)), ("RAISE", dict(tactical=1., before=.5, tier=1.)), ("REDUCE", dict(tactical=.5, before=1., alert=.5)),
    ("PREPARE", dict(rallyReady=True, b200=-.05, rates=.7)), ("OPEN", dict(tactical=.5, rally=.5, b200=-.05, rates=.7, state="Rally")), ("KEEP", dict(tactical=.5, before=.5, rally=.5, b200=-.05)), ("CLOSE", dict(before=.5))])
def test_each_action_is_reached(code, k):
    assert T.decide(n(**k)) == code


def test_position_is_the_larger_of_the_two_and_never_the_sum():
    assert T.sizes(n(tactical=.5, brake=.27)) == dict(futures=.5, cut=0., total=.5, stocks=.5)
    assert T.sizes(n(tactical=.5, brake=.7)) == dict(futures=.5, cut=.2, total=.7, stocks=.3)
    assert T.sizes(n(brake=.04))["total"] == 0 and T.sizes(n(brake=.4))["cut"] == .4


def test_every_situation_gives_complete_sentences():
    for t, b, a, st, H, W, rsi in itertools.product((0., .5, 1.), (0., .5, 1.), (0., .1, .6), ("Normal", "Exhaustion", "Late stage"), (0., 55., 80.), (.3, .8), (25., 60.)):
        x = n(tactical=t, tier=t, before=b, brake=a, state=st, H=H, Hbefore=H, W=W, wUS=W, wWorld=W, rsi=rsi, rv21=15 / (1 - a))
        s, e, g, c = T.say(x), T.evidence(x), T.triggers(x), T.choose(x)
        assert s["head"] and s["why"].endswith(".") and "nan" not in str((s, e, g, c)) and "None" not in (s["head"] + s["why"]).replace("None of the", "")
        assert {i["key"] for i in c} == {"futures", "cash", "spread", "put", "inverse", "treasuries", "vixy"} and len(c) == 7
        assert any(i["status"] == "now" for i in c) == (s["total"] > 0)
        assert g and all(i["rule"] and i["then"] for i in g)
        assert any(i["kind"] == "CLOSE" for i in g) == (t > 0)


def test_missing_older_models_leave_no_trace():
    e = T.evidence(n(vix3m=None, other={}))
    assert not {"Trend Health model", "VIXY model", "Buy the dip", "Volatility curve"} & {i["name"] for i in e["protect"] + e["wait"]}


def test_short_future_is_traded_one_close_after_the_signal():
    ix = pd.bdate_range("2020-01-01", periods=8)
    P = pd.DataFrame(dict(spx=100., tr=[0, .01, .02, .03, .04, .05, .06, .07], rf=0.), ix)
    pos = pd.Series([0, 1., 1., 1., 0, 0, 0, 0], ix)
    x = Z.returns(P, P.tr * 0, (pos, pos * 0))
    assert x.iloc[:3].abs().sum() == 0 and x.iloc[3] == pytest.approx(-.03 - Z.FUT) and x.iloc[5] == pytest.approx(-.05) and x.iloc[6] == pytest.approx(-Z.FUT)


def test_stats_on_a_known_path():
    ix = pd.bdate_range("2020-01-01", periods=504)
    base = pd.Series(np.where(np.arange(504) % 2, .012, -.01), ix)
    zero = base * 0
    s = Z.stats(base, base, zero, zero, zero)
    assert s["up"] == 100 and s["down"] is None or s["down"] == 100
    half = Z.stats(base * .5, base, zero, -base * .5, zero + .5)
    assert half["size"] == 50 and half["vol"] == pytest.approx(s["vol"] / 2, abs=.06) and half["cagr"] == pytest.approx(half["fixed"], abs=.02)


def test_patience_waits_for_the_band_but_not_to_close():
    c = pd.Series([0, .2, .25, .31, .28, 0, .06])
    assert Z.patient(c, .1).tolist() == pytest.approx([0, .2, .2, .31, .31, 0, .06])


@pytest.mark.parametrize("rates, defensive, words", [(.7, .3, "yields are rising fast"), (.3, .7, "defensive sectors lead"), (.7, .7, "yields are rising fast and defensive sectors lead"), (.55, .3, "has not eased enough")])
def test_a_rally_hedge_names_its_reason_and_its_exits(rates, defensive, words):
    x = n(tactical=.5, rally=.5, b200=-.05, rates=rates, defensive=defensive, state="Rally")
    assert words in T.say(x)["why"] and "close to free" not in T.say(x)["why"]
    close = [i["rule"] for i in T.triggers(x) if i["kind"] == "CLOSE"]
    assert len(close) == 3 and any("200-day" in r for r in close) and any("RSI" in r for r in close)
    assert "Not tested with the rally hedge" in next(i["why"] for i in T.choose(x) if i["key"] == "spread")


def test_one_of_two_open_hedges_closes_only_its_part():
    both = {i["then"] for i in T.triggers(n(tactical=.5, before=.5, tier=.5, rally=.5, b200=-.05)) if i["kind"] == "CLOSE" and "RSI" not in i["rule"]}
    assert both == {"Close this part of the hedge"}


def test_a_late_pressure_file_keeps_the_hedge_but_opens_none(tmp_path, monkeypatch):
    import json
    ix, file = pd.bdate_range("2024-01-01", periods=8), tmp_path / "r.json"
    P, day = pd.DataFrame(dict(spx=100.), ix), ix.strftime("%Y-%m-%d")
    f = dict(b200=pd.Series([-.05] * 7 + [.01], ix), rsi=pd.Series(50., ix))
    monkeypatch.setattr(Z.M, "RALLY", str(file))
    for end, want in ((None, [0, 0, .5, .5, .5, .5, .5, 0]), (day[4], [0, 0, .5, .5, 0, 0, 0, 0])):
        file.write_text(json.dumps(dict(asOf=day[4], now={}, rallies=[dict(start=day[2], end=end)])))
        assert Z.M.rally(P, f)[0].tolist() == want
