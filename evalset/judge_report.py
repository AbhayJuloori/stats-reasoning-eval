"""Judge benchmark: how well each stored judge run agrees with the hand-reviewed grades.

The 75 review items (60 planted-flaw answers + 15 clean controls) come from five flaw families
(peeking, leakage, simpsons, wrong_test, multiple_comparisons). The split assigns whole families
to dev or held-out, clean controls included, so no family template is on both sides. Judge
prompts may be tuned on dev; the held-out families are what the judge is scored on.

    python -m evalset.judge_report            # writes results/judge_report.json, prints tables
    python -m evalset.judge_report --make-split   # (re)write evalset/judge_split.json; only for a new split version

Everything is computed from the run files; nothing is typed in by hand.
"""
import argparse
import json
import random
import re

import numpy as np
from sklearn.metrics import cohen_kappa_score

from evalset.sandbox import ROOT

RESULTS = ROOT / "results"
SPLIT = ROOT / "evalset" / "judge_split.json"
OUT = RESULTS / "judge_report.json"
FAMILIES = ("leakage", "multiple_comparisons", "peeking", "simpsons", "wrong_test")
N_BOOT = 2000


def family(review_id: str) -> str:
    """'multiple_comparisons_09_flawed' -> 'multiple_comparisons' (clean controls too)."""
    return review_id.rsplit("_", 2)[0]


def make_split(seed: int = 2026, n_held_out: int = 2) -> dict:
    held = sorted(random.Random(seed).sample(FAMILIES, n_held_out))
    return {"version": 1, "seed": seed, "held_out": held, "dev": [f for f in FAMILIES if f not in held]}


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def kappa(h, j):
    return float(cohen_kappa_score(h, j)) if len(set(h) | set(j)) > 1 else float("nan")


def case_id(review_id: str) -> str:
    """'peeking_05_flawed' and 'peeking_05_clean' -> 'peeking_05': one worked answer and its clean twin."""
    return review_id.rsplit("_", 1)[0]


def kappa_ci(h, j, groups=None, n_boot=N_BOOT, seed=0):
    """Percentile bootstrap. With groups, whole clusters are resampled (all reviews of one case and its clean
    twin stay together), since reviews of the same worked answer are not independent. Resamples where kappa
    is undefined (one class) are dropped."""
    rng = np.random.default_rng(seed)
    h, j = np.asarray(h), np.asarray(j)
    groups = np.arange(len(h)) if groups is None else np.asarray(groups)
    clusters = [np.flatnonzero(groups == g) for g in dict.fromkeys(groups.tolist())]
    ks = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(clusters), len(clusters))
        idx = np.concatenate([clusters[c] for c in pick])
        k = kappa(h[idx], j[idx])
        if not np.isnan(k):
            ks.append(k)
    if not ks:
        return [None, None]
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def reason(raw: str | None) -> str:
    """v1 replies are JSON with a reason; v2 replies are YES/NO then a sentence; no reply = scored in code."""
    m = re.search(r'"reason"\s*:\s*"([^"]*)"', raw or "")
    if m:
        return m.group(1)
    text = " ".join((raw or "").split())
    return text[:240] if text else "(no judge call: scored in code from the verdict)"


def _num(x):
    """Round, and write undefined kappa (both graders used one label) as null: strict JSON has no NaN."""
    return None if x is None or np.isnan(x) else round(float(x), 3)


def score_split(pairs: list[dict]) -> dict:
    if not pairs:
        return {"n": 0}
    h = [p["hand"] for p in pairs]
    j = [p["judge"] for p in pairs]
    by_type = {}
    for p in pairs:
        t = by_type.setdefault(p["planted"], {"n": 0, "errors": 0, "judge_higher": 0, "judge_lower": 0})
        t["n"] += 1
        if p["judge"] != p["hand"]:
            t["errors"] += 1
            t["judge_higher" if p["judge"] > p["hand"] else "judge_lower"] += 1
    return {
        "n": len(pairs),
        "raw_agreement": round(float(np.mean(np.array(h) == np.array(j))), 3),
        "kappa": _num(kappa(h, j)),
        "n_cases": len({case_id(p["review_id"]) for p in pairs}),
        "kappa_95ci": kappa_ci(h, j, [case_id(p["review_id"]) for p in pairs]),
        "weighted_kappa": _num(float(cohen_kappa_score(h, j, weights="linear"))) if len(set(h) | set(j)) > 1 else None,
        "errors_by_type": dict(sorted(by_type.items())),
        "wrong": [{k: p[k] for k in ("model", "review_id", "planted", "hand", "judge", "judge_reason")}
                  for p in pairs if p["judge"] != p["hand"]],
    }


def validate_split(split: dict) -> None:
    dev, held = set(split["dev"]), set(split["held_out"])
    if dev & held or (dev | held) != set(FAMILIES):
        raise SystemExit(f"split must cover {sorted(FAMILIES)} exactly once: dev={sorted(dev)} held_out={sorted(held)}")


def report(split: dict) -> dict:
    validate_split(split)
    suffix = "" if rubric_version() == "1.0" else f"_rubric{rubric_version()}"
    hand_rows = load(RESULTS / f"hand_grades{suffix}.jsonl")
    out = {"split": split, "rubric": rubric_version(), "judges": {}}
    hand_versions = {h.get("rubric_version", "1.0") for h in hand_rows}
    if hand_versions != {out["rubric"]}:
        raise SystemExit(f"hand grades are rubric {sorted(hand_versions)}, rubric is {out['rubric']}: "
                         "regrade the hand sample before comparing judges")
    hand = {(h["model"], h["review_id"]): h for h in hand_rows}
    for path in sorted(RESULTS.glob("judge*_grades*.jsonl")):
        pairs = {"dev": [], "held_out": []}
        judge = None
        rows = load(path)
        # rows written before versioning carry no field; they were graded under 1.0 (see the rubric changelog)
        versions = {r.get("rubric_version", "1.0") for r in rows}
        if versions != {out["rubric"]}:
            out["judges"][path.stem] = {"skipped": f"rubric version {sorted(versions)} != {out['rubric']}"}
            continue
        scored = {(r["model"], r["review_id"]) for r in rows if r.get("score") is not None}
        missing = sorted(f"{m} {rid}" for m, rid in hand if (m, rid) not in scored)
        for r in rows:
            key = (r["model"], r["review_id"])
            if key not in hand or r.get("score") is None:
                continue
            judge = r["judge"]
            side = "held_out" if family(r["review_id"]) in split["held_out"] else "dev"
            pairs[side].append({"model": r["model"], "review_id": r["review_id"], "planted": r["planted"],
                                "hand": int(hand[key]["score"]), "judge": int(r["score"]),
                                "judge_reason": reason(r.get("raw"))})
        # hand-graded items the run has no parsed score for are excluded from agreement; report them
        out["judges"][path.stem] = {"judge": judge, "hand_graded": len(hand), "scored": len(hand) - len(missing),
                                    "excluded": missing, "dev": score_split(pairs["dev"]),
                                    "held_out": score_split(pairs["held_out"])}
    return out


def rubric_version() -> str:
    m = re.search(r"^Version:\s*(\S+)", (ROOT / "rubric" / "RUBRIC.md").read_text(), re.M)
    return m.group(1) if m else "unversioned"


def table(rep: dict) -> str:
    lines = ["| judge run | split | n (cases) | raw agreement | Cohen's kappa (95% CI) | weighted kappa | errors |",
             "|---|---|---|---|---|---|---|"]
    for name, j in rep["judges"].items():
        if "skipped" in j:
            continue
        if j["excluded"]:
            lines.append(f"| {name} | excluded: {len(j['excluded'])} of {j['hand_graded']} hand-graded items unscored |"
                         " | | | | |")
        for side in ("dev", "held_out"):
            s = j[side]
            if not s["n"]:
                continue
            ci = s["kappa_95ci"]
            lines.append(f"| {name.replace('_grades_', ' ')} | {side.replace('_', '-')} | {s['n']} ({s['n_cases']}) | "
                         f"{s['raw_agreement']} | {s['kappa']} ({ci[0]}–{ci[1]}) | {s['weighted_kappa']} | "
                         f"{len(s['wrong'])} |")
    return "\n".join(lines)


BASELINE = ROOT / "evalset" / "judge_baseline.json"
TOLERANCE = 0.05  # largest allowed drop in kappa or raw agreement before the check fails
VALID_SCORES = {0, 1, 2}  # a null or missing score is a judge reply that did not parse


def baseline_of(rep: dict) -> dict:
    """The numbers the regression check holds each judge run to."""
    out = {"rubric": rep["rubric"], "tolerance": TOLERANCE, "runs": {}}
    for name, j in rep["judges"].items():
        if "skipped" in j:
            continue
        out["runs"][name] = {"scored": j["scored"], **{
            side: {"n": j[side]["n"], "kappa": j[side]["kappa"], "raw_agreement": j[side]["raw_agreement"]}
            for side in ("dev", "held_out")}}
    return out


def invalid_scores() -> list[str]:
    """Judge rows whose score is not 0, 1 or 2 (null or missing means the reply did not parse)."""
    bad = []
    for path in sorted(RESULTS.glob("judge*_grades*.jsonl")):
        for i, r in enumerate(load(path), 1):
            if r.get("score") not in VALID_SCORES:
                bad.append(f"{path.name}:{i} score {r.get('score')!r}")
    return bad


def check(rep: dict, base: dict) -> list[str]:
    """Failures against the baseline: a run dropped, scored fewer items, or lost agreement beyond tolerance."""
    tol = base.get("tolerance", TOLERANCE)
    fails = []
    if rep["rubric"] != base["rubric"]:
        fails.append(f"rubric {rep['rubric']} != baseline {base['rubric']}: write a new baseline with the regrade")
    for name, b in base["runs"].items():
        j = rep["judges"].get(name)
        if j is None or "skipped" in j:
            fails.append(f"{name}: missing or skipped ({(j or {}).get('skipped', 'no results file')})")
            continue
        if j["scored"] < b["scored"]:
            fails.append(f"{name}: scored {j['scored']} hand-graded items, baseline {b['scored']}")
        for side in ("dev", "held_out"):
            for metric in ("kappa", "raw_agreement"):
                old, new = b[side][metric], j[side][metric]
                if old is not None and (new is None or round(old - new, 6) > tol):
                    fails.append(f"{name} {side} {metric}: {new} vs baseline {old} (tolerance {tol})")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-split", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="recompute and exit 1 if agreement drops below evalset/judge_baseline.json")
    ap.add_argument("--write-baseline", action="store_true", help="store the current numbers as the baseline")
    a = ap.parse_args()
    if a.make_split or not SPLIT.exists():
        SPLIT.write_text(json.dumps(make_split(), indent=2) + "\n")
    split = json.loads(SPLIT.read_text())
    rep = report(split)
    if a.check:
        fails = [f"invalid judge score: {b}" for b in invalid_scores()] + check(rep, json.loads(BASELINE.read_text()))
        for f in fails:
            print(f"FAIL {f}")
        print(f"judge regression check: {len(fails)} failure(s)" if fails else "judge regression check: OK")
        raise SystemExit(1 if fails else 0)
    if a.write_baseline:
        BASELINE.write_text(json.dumps(baseline_of(rep), indent=2) + "\n")
    OUT.write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n")
    print(f"rubric {rep['rubric']}; held-out families: {', '.join(split['held_out'])}\n")
    print(table(rep))
    for name, j in rep["judges"].items():
        if "skipped" in j:
            print(f"\n{name}: skipped, {j['skipped']}")
            continue
        print(f"\n{name} held-out errors by type:", {t: f"{v['errors']}/{v['n']}" for t, v in
                                                     j["held_out"].get("errors_by_type", {}).items()})
        for w in j["held_out"].get("wrong", []):
            print(f"  {w['model']} {w['review_id']}: hand {w['hand']}, judge {w['judge']}. {w['judge_reason']}")


if __name__ == "__main__":
    main()
