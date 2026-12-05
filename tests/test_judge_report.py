import json

import pytest
from sklearn.metrics import cohen_kappa_score

from evalset.judge_report import (FAMILIES, SPLIT, case_id, family, kappa, kappa_ci, make_split, reason, report,
                                  score_split)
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


def test_case_clusters_keep_clean_twin_together():
    assert case_id("peeking_05_flawed") == case_id("peeking_05_clean") == "peeking_05"
    # two clusters of identical items: every cluster resample has kappa 1 or one class, never in between
    h = [0, 0, 0, 2, 2, 2]
    lo, hi = kappa_ci(h, h, groups=["a", "a", "a", "b", "b", "b"])
    assert lo == hi == 1.0


def test_cluster_ci_is_wider_than_item_ci_for_correlated_items():
    h = [0, 1, 2] * 6
    j = [0, 1, 2, 0, 1, 2, 1, 2, 0] * 2
    groups = [i // 3 for i in range(18)]  # each case contributes 3 reviews that agree or disagree together
    item = kappa_ci(h, j)
    clustered = kappa_ci(h, j, groups=groups)
    assert clustered[1] - clustered[0] > item[1] - item[0]


def test_report_skips_runs_graded_under_another_rubric(tmp_path, monkeypatch):
    import evalset.judge_report as jr

    (tmp_path / "hand_grades.jsonl").write_text(json.dumps(
        {"model": "m", "review_id": "peeking_01_flawed", "planted": "peeking", "score": 2}) + "\n")
    row = {"judge": "j", "model": "m", "review_id": "peeking_01_flawed", "planted": "peeking", "score": 2,
           "rubric_version": "0.9"}
    (tmp_path / "judge_grades_x.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(jr, "RESULTS", tmp_path)
    rep = report(make_split())
    assert "skipped" in rep["judges"]["judge_grades_x"]


def test_report_refuses_hand_grades_from_another_rubric(tmp_path, monkeypatch):
    import evalset.judge_report as jr

    (tmp_path / "hand_grades.jsonl").write_text(json.dumps(
        {"model": "m", "review_id": "peeking_01_flawed", "planted": "peeking", "score": 2,
         "rubric_version": "0.9"}) + "\n")
    monkeypatch.setattr(jr, "RESULTS", tmp_path)
    with pytest.raises(SystemExit):
        report(make_split())


def test_single_label_split_writes_null_kappa_not_nan():
    pairs = [{"model": "m", "review_id": f"peeking_0{i}_flawed", "planted": "peeking", "hand": 2, "judge": 2,
              "judge_reason": ""} for i in range(3)]
    s = score_split(pairs)
    assert s["kappa"] is None and s["weighted_kappa"] is None
    json.dumps(s, allow_nan=False)  # strict JSON


def test_v2_rows_carry_the_rules_version_they_encode():
    from evalset.judge import V2_RULES_VERSION

    assert V2_RULES_VERSION == "1.0"  # bump with grade_v2's questions when the rubric changes


def test_split_must_cover_every_family_once():
    from evalset.judge_report import validate_split

    with pytest.raises(SystemExit):
        validate_split({"dev": ["peeking"], "held_out": ["peeking", "leakage"]})
    with pytest.raises(SystemExit):
        validate_split({"dev": [], "held_out": ["leakage"]})
    validate_split(make_split())


def test_report_counts_unscored_hand_items(tmp_path, monkeypatch):
    import evalset.judge_report as jr

    hand = [{"model": "m", "review_id": f"peeking_0{i}_flawed", "planted": "peeking", "score": 2} for i in (1, 2)]
    (tmp_path / "hand_grades.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hand))
    row = {"judge": "j", "model": "m", "review_id": "peeking_01_flawed", "planted": "peeking", "score": 2}
    (tmp_path / "judge_grades_x.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(jr, "RESULTS", tmp_path)
    run = report(make_split())["judges"]["judge_grades_x"]
    assert run["scored"] == 1 and run["excluded"] == ["m peeking_02_flawed"]


def _rep(kappa=0.86, raw=0.9, scored=80):
    side = {"n": 40, "kappa": kappa, "raw_agreement": raw}
    return {"rubric": "1.0", "judges": {"judge_v2_x": {"scored": scored, "dev": dict(side), "held_out": dict(side)}}}


def test_regression_check_passes_unchanged_and_small_moves():
    from evalset.judge_report import baseline_of, check

    base = baseline_of(_rep())
    assert check(_rep(), base) == []
    assert check(_rep(kappa=0.82), base) == []  # within 0.05
    assert check(_rep(kappa=0.81, raw=0.85), base) == []  # exactly 0.05 is allowed despite float error


def test_regression_check_fails_on_drops_lost_items_and_missing_runs():
    from evalset.judge_report import baseline_of, check

    base = baseline_of(_rep())
    fails = check(_rep(kappa=0.80), base)
    assert len(fails) == 2 and all("kappa" in f for f in fails)  # dev and held-out
    assert any("scored 70" in f for f in check(_rep(scored=70), base))
    assert any("raw_agreement" in f for f in check(_rep(raw=0.8), base))
    assert any("missing" in f for f in check({"rubric": "1.0", "judges": {}}, base))
    assert any("rubric" in f for f in check({**_rep(), "rubric": "1.1"}, base))


def test_invalid_judge_scores_are_reported(tmp_path, monkeypatch):
    import evalset.judge_report as jr

    rows = [{"score": 2}, {"score": None}, {"score": 3}, {"score": "1"}, {}]
    (tmp_path / "judge_grades_x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(jr, "RESULTS", tmp_path)
    assert jr.invalid_scores() == ["judge_grades_x.jsonl:2 score None", "judge_grades_x.jsonl:3 score 3",
                                   "judge_grades_x.jsonl:4 score '1'", "judge_grades_x.jsonl:5 score None"]


def test_committed_results_meet_the_committed_baseline():
    from evalset.judge_report import BASELINE, check, invalid_scores, make_split, report

    assert invalid_scores() == []
    assert check(report(json.loads(SPLIT.read_text())), json.loads(BASELINE.read_text())) == []
