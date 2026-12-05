"""A/B readout for the Hillstrom MineThatData email experiment.

    bash scripts/get_data.sh                     # downloads data/raw/hillstrom.csv
    python -m evalset.hillstrom_readout          # writes results/hillstrom_readout.json

Intent to treat: every customer counts in the arm they were assigned to, whether or not they opened
the email, so the denominator is assigned customers. Each email arm is compared with No E-Mail on
visit rate, conversion rate and spend per customer, with 95% normal-approximation intervals on the
difference and Holm-adjusted p-values across the 2 arms x 3 metrics. A chi-square test checks the
arm sizes against the design's equal split (sample ratio mismatch). Break-even send cost is the
incremental spend per assigned customer times a gross margin.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from evalset.sandbox import ROOT

DATA = ROOT / "data" / "raw" / "hillstrom.csv"
OUT = ROOT / "results" / "hillstrom_readout.json"
CONTROL = "No E-Mail"
METRICS = ("visit", "conversion", "spend")
Z = stats.norm.ppf(0.975)


def arm_summary(df: pd.DataFrame) -> dict:
    return {"n": int(len(df)), **{m: float(df[m].mean()) for m in METRICS}}


def compare(treat: pd.Series, ctrl: pd.Series) -> dict:
    """Difference in means with a 95% normal interval (unequal variances) and a two-sided p-value."""
    diff = treat.mean() - ctrl.mean()
    se = np.sqrt(treat.var(ddof=1) / len(treat) + ctrl.var(ddof=1) / len(ctrl))
    p = float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else 1.0
    return {"diff": float(diff), "ci": [float(diff - Z * se), float(diff + Z * se)],
            "relative_lift": float(diff / ctrl.mean()) if ctrl.mean() else None, "p": p}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    order = sorted(pvals, key=pvals.get)
    adjusted, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvals[key]))
        adjusted[key] = running
    return adjusted


def srm(counts: list[int]) -> dict:
    """Chi-square test of arm sizes against an equal split."""
    chi2, p = stats.chisquare(counts)
    return {"counts": counts, "chi2": float(chi2), "p": float(p)}


def readout(df: pd.DataFrame, margin: float = 1.0) -> dict:
    arms = {arm: g for arm, g in df.groupby("segment")}
    ctrl = arms[CONTROL]
    treatments = sorted(a for a in arms if a != CONTROL)
    comparisons = {a: {m: compare(arms[a][m], ctrl[m]) for m in METRICS} for a in treatments}
    adjusted = holm({f"{a}|{m}": comparisons[a][m]["p"] for a in treatments for m in METRICS})
    for a in treatments:
        for m in METRICS:
            comparisons[a][m]["p_holm"] = adjusted[f"{a}|{m}"]
        spend = comparisons[a]["spend"]
        # an email pays for itself while it costs less than the margin on the spend it adds
        comparisons[a]["break_even_cost_per_email"] = {
            "estimate": spend["diff"] * margin, "ci": [spend["ci"][0] * margin, spend["ci"][1] * margin]}
        comparisons[a]["incremental_spend_per_1000"] = {
            "estimate": spend["diff"] * 1000, "ci": [spend["ci"][0] * 1000, spend["ci"][1] * 1000]}
    by_history = {}
    for flag in ("mens", "womens"):  # past purchase from the men's or women's line
        sub = df[df[flag] == 1]
        sub_ctrl = sub[sub["segment"] == CONTROL]
        by_history[f"past_{flag}_buyers"] = {
            a: compare(sub[sub["segment"] == a]["spend"], sub_ctrl["spend"]) for a in treatments}
    return {
        "denominator": "assigned customers (intent to treat)",
        "n": int(len(df)),
        "srm": srm([len(arms[a]) for a in [CONTROL, *treatments]]),
        "arms": {a: arm_summary(g) for a, g in arms.items()},
        "vs_control": comparisons,
        "spend_lift_by_purchase_history": by_history,
        "margin": margin,
        "multiple_comparisons": "Holm across 2 arms x 3 metrics",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=1.0, help="gross margin on spend for break-even cost")
    a = ap.parse_args()
    rep = readout(pd.read_csv(DATA), a.margin)
    OUT.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"n {rep['n']}; SRM p {rep['srm']['p']:.3f}")
    for arm, c in rep["vs_control"].items():
        for m in METRICS:
            e = c[m]
            print(f"{arm:14s} {m:10s} diff {e['diff']:+.4f} ({e['ci'][0]:+.4f} to {e['ci'][1]:+.4f}) "
                  f"lift {e['relative_lift']:+.1%} p_holm {e['p_holm']:.2g}")
        b = c["incremental_spend_per_1000"]
        print(f"{arm:14s} incremental spend per 1,000 emails ${b['estimate']:,.0f} "
              f"(${b['ci'][0]:,.0f} to ${b['ci'][1]:,.0f})")


if __name__ == "__main__":
    main()
