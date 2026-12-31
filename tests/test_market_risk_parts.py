"""The page "Model" explains every day with the readings in market_risk_parts.json. So the published rules, applied to nothing but that file, must
give the signals of the model on every day. Run after compute_market_risk_center_json.py: python -m pytest tests/test_market_risk_parts.py"""
import json
import os

import numpy as np
import pytest

FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "datasets", "market_risk_parts.json")
num = lambda v: np.array([np.nan if x is None else x for x in v], float)
before = lambda x: np.r_[False, x[:-1]]


@pytest.fixture(scope="module")
def d():
    return json.load(open(FILE, encoding="utf-8"))


def held(opens, closes, most=10 ** 6):
    s, on, k = np.zeros(len(opens), bool), False, 0
    for i in range(len(opens)):
        if on:
            k += 1
            on = not (closes[i] or k >= most)
        elif opens[i] and not closes[i]:
            on, k = True, 0
        s[i] = on
    return s


def test_score_hedge(d):
    H, W, rsi = num(d["H"]), num(d["W"]), num(d["rsi"])
    on, size, full = held((H >= 50) & before(H >= 50), (W < 50) | (rsi < 30), 63), np.zeros(len(H)), False
    for i in range(1, len(H)):
        full = on[i] and ((full and on[i - 1]) or (H[i] >= 70 and H[i - 1] >= 70))
        size[i] = (1. if full else .5) if on[i] else 0.
    assert (size == num(d["tier"])).all()


def test_correlation_alert(d):
    c = {k: num(v) for k, v in d["corr"].items()}
    on = held((c["gold"] > .65) & ((c["vix"] > 0) | (c["vvix"] > 0)) & (num(d["dd"]) >= -3), num(d["rsi"]) < 30, 21)
    assert (on * .5 == num(d["alert"])).all()


def test_rally_hedge(d):
    b, rsi, push = num(d["b200"]), num(d["rsi"]), np.fmax(num(d["rates"]), num(d["defensive"]))
    ready = (b < 0) & (rsi > 40) & (push >= 65)
    assert (held(ready & before(ready), (b >= 0) | (push < 50) | (rsi < 30)) * .5 == num(d["rally"])).all()


def test_volatility_rule_and_position(d):
    brake, fut = num(d["brake"]), np.max([num(d[k]) for k in ("tier", "alert", "rally")], axis=0)
    assert np.abs(np.clip(1 - 15 / num(d["rv"]), 0, 1) * 100 - brake).max() < .2
    assert (fut == num(d["futures"])).all()
    assert np.abs(np.where(brake >= 5, np.clip(brake - fut * 100, 0, None), 0) - num(d["moved"])).max() < .11


def test_score_is_the_product_of_three_readings(d):
    H = 100 * np.clip(1 - (-num(d["dd"]) - 3) / 7, 0, 1) * np.clip((num(d["W"]) - 40) / 40, 0, 1) * np.clip((num(d["rsi"]) - 30) / 10, 0, 1)
    assert np.abs(H - num(d["H"])).max() < .6


def test_every_model_is_measured_over_the_same_days(d):
    for t in d["tables"]:
        assert {"hold", "score", "alert", "rally", "brake", "now", "before", "risk", "average"} <= {r["key"] for r in t["rows"]}
