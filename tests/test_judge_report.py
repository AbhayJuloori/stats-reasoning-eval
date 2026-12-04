import json

import pytest
from sklearn.metrics import cohen_kappa_score

from evalset.judge_report import FAMILIES, SPLIT, family, kappa, kappa_ci, make_split, reason, score_split
from evalset.sandbox import ROOT


def review_ids():
    return [json.loads(l)["review_id"] for l in open(ROOT / "prompts" / "review_set.jsonl")]


def test_family_parsing():
    assert family("multiple_comparisons_09_flawed") == "multiple_comparisons"
    assert family("wrong_test_01_clean") == "wrong_test"
    assert {family(r) for r in review_ids()} == set(FAMILIES)


def test_split_has_no_family_leakage():
    split = json.loads(SPLIT.read_text())
    assert split == make_split(split["seed"], len(split["held_out"]))  # committed file is reproducible
    assert not set(split["dev"]) & set(split["held_out"])
    assert set(split["dev"]) | set(split["held_out"]) == set(FAMILIES)
    # every item, flawed answers and clean controls alike, lands on exactly one side by family
    for rid in review_ids():
        assert (family(rid) in split["held_out"]) != (family(rid) in split["dev"])


def test_kappa_matches_sklearn_and_known_values():
    h, j = [0, 1, 2, 2, 1, 0, 2, 1], [0, 1, 2, 1, 1, 0, 2, 2]
    assert kappa(h, j) == pytest.approx(cohen_kappa_score(h, j))
    assert kappa([0, 1, 2], [0, 1, 2]) == 1.0
    # worked by hand: po = 0.8, pe = 0.5 -> 0.6; po = 0.7, pe = 0.5 -> 0.4
    assert kappa([1] * 5 + [0] * 5, [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]) == pytest.approx(0.6)
    assert kappa([1, 1, 1, 0, 0, 0, 1, 0, 1, 0], [1, 1, 0, 0, 0, 1, 1, 0, 0, 0]) == pytest.approx(0.4)


def test_kappa_ci_brackets_estimate_and_is_seeded():
    h = [0, 1, 2] * 10
    j = [0, 1, 2] * 8 + [1, 2, 0] * 2
    lo, hi = kappa_ci(h, j)
    assert lo <= kappa(h, j) <= hi
    assert kappa_ci(h, j) == [lo, hi]
    assert kappa_ci([1, 1], [1, 1]) == [None, None]  # one class: undefined in every resample


def test_score_split_counts_errors_by_type():
    pairs = [{"model": "m", "review_id": f"peeking_0{i}_flawed", "planted": "peeking", "hand": h, "judge": j,
              "judge_reason": ""} for i, (h, j) in enumerate([(2, 2), (1, 0), (0, 1), (2, 2)])]
    s = score_split(pairs)
    assert s["n"] == 4 and s["raw_agreement"] == 0.5
    assert s["errors_by_type"]["peeking"] == {"n": 4, "errors": 2, "judge_higher": 1, "judge_lower": 1}
    assert [w["review_id"] for w in s["wrong"]] == ["peeking_01_flawed", "peeking_02_flawed"]


def test_reason_formats():
    assert reason('```json\n{"score": 1, "reason": "partial"}\n```') == "partial"
    assert reason("NO.\n\nMisses the confounder.") == "NO. Misses the confounder."
    assert reason(None).startswith("(no judge call")
