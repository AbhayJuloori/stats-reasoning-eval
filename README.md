# Statistics reasoning eval set for LLMs

[![CI](https://github.com/AbhayJuloori/stats-reasoning-eval/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AbhayJuloori/stats-reasoning-eval/actions/workflows/ci.yml)

An evaluation set for how well language models handle applied statistics: running the right
test on real data, and spotting methodology mistakes in someone else's analysis. Built on two
public sources, the [QRData](https://github.com/xxxiaol/QRData) benchmark sheets and the
[Hillstrom MineThatData](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
email experiment (64,000 customers, randomized into three arms).

**Results page with a browsable explorer of all 60 flawed answers:** https://abhayjuloori.github.io/stats-reasoning-eval/

Everything runs on free models: four open models served locally with Ollama, plus one free
OpenRouter model as a second judge.

## What is in it

| Part | Size | Where |
|---|---|---|
| Data science prompts with reference solutions in pandas / statsmodels | 150 (99 on Hillstrom, 51 on QRData sheets) | `prompts/prompts.jsonl`, built by `evalset/build_prompts.py` |
| QRData benchmark items (stratified sample, official grading rule) | 100 of 411 | `evalset/run_solve.py --set qrdata` |
| Worked answers with one planted methodology flaw | 60 (12 each: peeking, target leakage, Simpson's paradox, wrong test, uncorrected multiple comparisons) | `prompts/worked_answers.jsonl`, built by `evalset/build_flaws.py` |
| Corrected twin of every flawed answer | 60 (15 used as clean controls in the review set) | same file |
| Grading rubric | 0 / 1 / 2 per review | `rubric/RUBRIC.md` |
| Feedback per failure type, with corrected reasoning and code | 5 | `feedback/` |

Every reference answer and every number inside a worked answer comes from executing the code
shown, so the flawed answers read like an analyst's honest write up of a broken method.

## How it works

1. **Solving.** The model gets a data preview and a question, writes a Python script, and the
   script runs in a subprocess. If it crashes, the traceback goes back once for a fix. The last
   printed line is graded against the reference with a per-item tolerance (`evalset/grading.py`).
2. **Reviewing.** The model reviews a worked answer and returns `VERDICT: SOUND|FLAWED`,
   `ISSUE`, `FIX`. The prompt never says a flaw was planted, and clean controls look the same.
3. **Judging.** An LLM judge (phi4:14b) scores each review on the rubric. Two versions:
   v1 hands the judge the whole rubric; v2 parses the verdict in code and asks the judge one
   yes/no question (did the review name the planted mechanism?).
4. **Judge checks.** Judge scores are compared with hand-reviewed grades using Cohen's kappa
   (`evalset/hand_grade.py`), and the judge is shown each flawed / clean pair in both orders to
   measure position bias.

## Results

Full tables: [`results/tables.md`](results/tables.md). All numbers below come from
`python -m evalset.analyze` over the run files in `results/`.

### Catching planted flaws (judge v2, 60 flawed answers + 15 clean controls per model)

| model | names the planted flaw | flags it as flawed | flags clean controls as flawed |
|---|---|---|---|
| gemma3:12b | 60% | 98% | 100% |
| qwen3:14b | 57% | 100% | 100% |
| qwen3:8b | 45% | 100% | 100% |
| llama3.1:8b | 8% | 50% | 20% |

- **Flag rate on its own is meaningless here.** Three of the four models called every clean
  control flawed too, so a review set without controls would have scored them near perfect.
  The useful number is whether the review names the actual mechanism.
- **Multiple comparisons was nearly invisible:** 1 catch in 48 reviews. Models invented design
  problems ("the analysis ignores the third arm") instead of counting the tests.
- **Simpson's paradox was caught most** (31 of 48), mainly in the pooled-table framings. The
  regression framings did worse; on the Whickham logistic regression all four models attacked
  valid grouped binomial syntax and missed age as the confounder.

### Judge quality

| | v1 (full rubric) | v2 (verdict in code + yes/no) |
|---|---|---|
| judge scores that contradict the review's own verdict | 26% | 0% (by construction) |
| raw agreement with 80 hand-reviewed grades (0/1/2) | 65% | 91% |
| Cohen's kappa vs hand-reviewed grades | 0.50 | 0.87 |

Moving the verdict check into code took the judge from moderate to strong agreement. Raw
agreement overstates both: v1 still matches 94% of grades on the simpler "caught or not"
question, where its kappa is 0.87.

Hand-reviewed grades: a stratified sample of 80 reviews (by flaw type and verdict). Each got a
draft score with a one line reason from a second grader (an LLM that never saw the judge's
scores), and each draft was confirmed or changed by hand: 1 of 79 changed, plus 1 graded
without a draft. Files: `results/draft_grades.jsonl`, `results/hand_grades.jsonl`.

### Hillstrom email experiment readout

`python -m evalset.hillstrom_readout` (writes `results/hillstrom_readout.json`) is the reference
analysis for the Hillstrom data. It does what several planted flaws get wrong. The denominator is
every customer assigned to an arm (intent to treat), not only visitors. Both email arms are compared
with No E-Mail on all three metrics, with Holm-adjusted p-values across those 6 tests. A chi-square
test checks the arm sizes against the design's equal split.

64,000 customers; arm sizes 21,306 / 21,307 / 21,387 (sample ratio p = 0.904). Differences vs No
E-Mail with 95% intervals:

| arm | visit rate | conversion rate | spend per customer | spend per 1,000 emails |
|---|---|---|---|---|
| Mens E-Mail | +7.66 pts (7.00 to 8.32) | +0.68 pts (0.50 to 0.86) | +$0.770 (0.485 to 1.055) | +$770 ($485 to $1,055) |
| Womens E-Mail | +4.52 pts (3.89 to 5.16) | +0.31 pts (0.15 to 0.47) | +$0.424 (0.169 to 0.680) | +$424 ($169 to $680) |

All six differences hold after Holm adjustment (largest adjusted p = 0.0011). At 100% margin an
email breaks even below $0.77 (mens) or $0.42 (womens) per send; `--margin` scales that. Among past
men's-line buyers the womens email's spend lift is not distinguishable from zero (+$0.26, -0.12 to
0.63), while the mens email adds $0.90 (0.46 to 1.33).

### Judge benchmark: dev and held-out flaw families (retrospective)

`python -m evalset.judge_report` (writes `results/judge_report.json`). Rubric version 1.0; the report
refuses to score a judge run graded under a different rubric version.
Whole flaw families go to one side, clean controls included, so no case template is in both:
held-out = leakage and peeking (seeded, `evalset/judge_split.json`), dev = the other three.
Kappa 95% CIs are percentile bootstraps (2,000 resamples) over cases: all reviews of one worked
answer and its clean twin are resampled together, because they are not independent.

| judge run | split | n reviews (cases) | raw agreement | Cohen's kappa (95% CI) | weighted kappa | disagreements |
|---|---|---|---|---|---|---|
| phi4:14b v1 | dev | 46 (27) | 0.674 | 0.523 (0.322–0.703) | 0.633 | 15 |
| phi4:14b v1 | held-out | 34 (22) | 0.618 | 0.456 (0.224–0.671) | 0.610 | 13 |
| phi4:14b v2 | dev | 46 (27) | 0.913 | 0.867 (0.740–0.967) | 0.893 | 4 |
| phi4:14b v2 | held-out | 34 (22) | 0.912 | 0.865 (0.713–1.000) | 0.895 | 3 |

**Regression check.** `python -m evalset.judge_report --check` recomputes this report from the
committed judge and hand-grade files and compares it with `evalset/judge_baseline.json`. It exits 1
if a judge row has a score other than 0, 1 or 2, including an unparsed (null) score. It also exits 1 if a baseline run is
missing or scores fewer hand-graded items, or if kappa or raw agreement on either split falls more
than 0.05 below baseline. CI runs it after the tests. A deliberate rubric or judge change refreshes
the numbers with `--write-baseline`. No model is called.

- This is retrospective agreement, not a test on unseen families: the split was made after both
  judge runs, and v2 was designed while looking at all five families. What it shows is retrospective
  agreement on these two pooled splits, about the same on each; with 22 to 27 cases per side the intervals
  are wide. Both runs scored all 80 hand-graded items (none excluded).
- v1 mostly scores lower than the hand grade: 9 of 12 multiple-comparisons items (all partial
  scored as missed) and 7 of 13 leakage items (6 partial scored as missed, 1 caught scored as partial).
- 5 of v2's 7 disagreements are clean controls: the review flagged a minor caveat (hand score 1)
  and the judge called it a false alarm (0). The clean-control yes/no question is the next thing
  to fix.
- These held-out families have been seen during v2's design, so they cannot give an untouched
  estimate for v2 or its successors. A clean holdout needs new case templates written after the
  judge is frozen (stage 2). Until then, judge changes are tuned on dev and checked on held-out.

### Position bias (flawed vs corrected twin, both orders)

| judge | accuracy | correct when clean shown first | correct when clean shown second |
|---|---|---|---|
| phi4:14b (local) | 81% | 63% | 98% |
| nemotron-3-super-120b (OpenRouter free, 20 pairs) | 100% | 100% | 100% |

The smaller judge leans toward whichever answer it reads second; swapping the order exposes it.

### Solving (model writes a script, the script runs, the printed answer is graded)

| model | 150 written prompts | QRData sample (99 items) | QRData statistical | QRData causal |
|---|---|---|---|---|
| qwen3:8b | 65% | 53% | 60% | 48% |
| qwen3:14b | 62% | 54% | 66% | 47% |
| gemma3:12b | 60% | 47% | 57% | 42% |
| llama3.1:8b | 55% | 31% | 37% | 28% |

- The QRData paper reports 37% for its best open model and 58% for GPT-4 on all 411 items.
  The qwen3 and gemma3 models here are about a year newer than the paper's; their 95% intervals
  on 99 items are wide (qwen3:14b: 44% to 63%). Reference answers never appear in the prompt.
- Causal questions are the weak spot, as in the paper. Most are two-way multiple choice, and
  llama3.1:8b scored 23 of 60 multiple choice items against 22.8 expected from guessing.
- Of 236 misses on the written prompts, 114 were scripts that still failed after one repair turn
  (13% to 26% of prompts per model). The top causes were invented APIs (importing
  `proportions_ztest` or `ztest` from `scipy.stats`, 29 times) and passing pandas boolean dummy
  columns straight into statsmodels (21). The other misses printed a wrong number.
- Power analysis was missed by every model on every prompt (0 of 28 for sample size, 1 of 20
  for minimum detectable effect). In 19 of the 28 sample size scripts the model passed the raw
  difference in rates (e.g. 0.003) as the effect size, though `NormalIndPower` expects Cohen's h
  and the prompt asked for it; some scripts did this right under a comment defining Cohen's h.
  7 more crashed.

## Running it

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
./scripts/get_data.sh                      # QRData (CC BY-NC 4.0) and Hillstrom, not committed
.venv/bin/python -m evalset.build_prompts  # runs every reference solution
.venv/bin/python -m evalset.build_flaws    # runs every flawed and corrected analysis
ollama pull qwen3:8b && ollama pull llama3.1:8b && ollama pull gemma3:12b && ollama pull qwen3:14b && ollama pull phi4:14b
./scripts/run_mac.sh                       # reviews, judge, position bias
.venv/bin/python -m evalset.run_solve --set prompts --models ollama/qwen3:8b
.venv/bin/python -m evalset.hand_grade     # hand grades for the kappa check
.venv/bin/python -m evalset.analyze
.venv/bin/python -m evalset.export_site    # refreshes docs/data.json for the results page
.venv/bin/python -m pytest -q tests
```

The solve sets were run on a Kaggle 2x T4 notebook (`scripts/kaggle/`), one Ollama server per
GPU. On a 16 GB laptop keep one model in memory at a time; `evalset/llm.py` unloads the others
before each call.

## Limits

- 12 flawed answers per type and four small open models: per-type rates move a lot with one
  or two reviews (Wilson intervals are in `results/summary.json`).
- One judge model grades every review; its errors are measured against hand-reviewed grades, not removed.
- The hand-reviewed grades started from drafts, so they are not fully independent of a model:
  1 of 79 drafts was changed on review.
- Five Simpson's paradox cases use published tables (kidney stones, Berkeley admissions,
  Florida death penalty, Jeter vs Justice, Whickham) that models have likely seen in training.

## Data and licenses

QRData is CC BY-NC 4.0 and is downloaded by `scripts/get_data.sh`, not redistributed here.
The Hillstrom data is published by Kevin Hillstrom for public analysis.
