import numpy as np
import pandas as pd
import pytest

from evalset.hillstrom_readout import compare, holm, readout, srm


def _df():
    rows = []
    for arm, n, conv, spend in [("No E-Mail", 1000, 0.01, 50.0), ("Mens E-Mail", 1000, 0.03, 60.0),
                                ("Womens E-Mail", 1000, 0.02, 55.0)]:
        k = int(n * conv)
        for i in range(n):
            bought = i < k
            rows.append({"segment": arm, "visit": int(i < 3 * k), "conversion": int(bought),
                         "spend": spend if bought else 0.0, "mens": i % 2, "womens": 1 - i % 2})
    return pd.DataFrame(rows)


def test_compare_matches_hand_calculation():
    t, c = pd.Series([1, 0, 1, 1]), pd.Series([0, 0, 1, 0])
    e = compare(t, c)
    se = np.sqrt(t.var(ddof=1) / 4 + c.var(ddof=1) / 4)
    assert e["diff"] == pytest.approx(0.5) and e["relative_lift"] == pytest.approx(2.0)
    assert e["ci"] == pytest.approx([0.5 - 1.959964 * se, 0.5 + 1.959964 * se], rel=1e-5)


def test_holm_is_step_down_and_monotone():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_srm_flags_unequal_arms():
    assert srm([1000, 1000, 1000])["p"] == pytest.approx(1.0)
    assert srm([1000, 1000, 1200])["p"] < 0.001


def test_readout_uses_assigned_customers_and_break_even():
    rep = readout(_df(), margin=0.4)
    assert rep["arms"]["Mens E-Mail"]["n"] == 1000 and rep["arms"]["No E-Mail"]["conversion"] == 0.01
    mens = rep["vs_control"]["Mens E-Mail"]
    # spend per assigned customer: 30 x 60 / 1000 = 1.8 vs 10 x 50 / 1000 = 0.5
    assert mens["spend"]["diff"] == pytest.approx(1.3)
    assert mens["break_even_cost_per_email"]["estimate"] == pytest.approx(1.3 * 0.4)
    assert mens["incremental_spend_per_1000"]["estimate"] == pytest.approx(1300)
    assert all(mens[m]["p_holm"] >= mens[m]["p"] for m in ("visit", "conversion", "spend"))
