# Predicting project hours — the `compare` model

This folder predicts `hours_spent` for Hack Club projects. The last live score
for the previous version was **0.7474 RMSLE** (lower is better). A tail-expansion
experiment scored **0.7537** and has been reverted.

The current version keeps the bagged ensemble and adds two data-handling fixes.
It has **not been scored live yet**.

## The model in one paragraph

Four different models each make a guess, and the four guesses are averaged with
equal weight:

- **ExtraTrees** — two copies of a 160-tree randomised forest.
- **HistGradientBoosting with native categories** — five copies.
- **A deeper HistGradientBoosting** — five copies.
- **KernelRidge** with a Laplacian kernel — one copy, since it is deterministic.

The models are trained on `log(hours + 1)`, which stops the largest projects from
dominating the loss. Predictions are converted back to hours and clipped to the
range seen in training.

Each model gets a slightly different view of the same rows: one plain numeric
view, one view with native category columns, and one view with target-encoded
categories. Anything that uses `hours_spent` is fitted inside the training fold,
never on the rows being scored.

Bagging is the part that mattered most. The two HistGB models early-stop on a
random slice of their training data, so a single run can wobble. Averaging five
copies with different seeds removes most of that wobble.

## What I changed in this version

Two fixes, both about missing or unseen values:

### 1. Blank first-commit share

`pct_code_in_first_commit` is blank for **186 of 4,500 rows (4.1%)**. The old
code multiplied by that column directly, so `real_lines_added` and `real_loc`
became blank for those rows even though `lines_added_total` and `lines_of_code`
were known.

A blank now counts as `0`, so the derived line counts survive:

```python
first_share = X["pct_code_in_first_commit"].fillna(0)
X["real_lines_added"] = X["lines_added_total"] * (1 - first_share)
X["real_loc"] = X["lines_of_code"] * (1 - first_share)
```

### 2. Unseen categories

`project_category` already contains a `missing` value, but `primary_language`,
`framework` and `hosting_type` do not. An unseen value in those columns used to
fall back to the alphabetically first category — `Astro`, for example — which is
arbitrary.

Every category dtype now includes a fitted `missing` value, so an unseen hidden
category maps to `missing` instead of a random real category.

### The bundle was retrained

`model_bundle.joblib` was rebuilt from `train.csv` with both fixes. The bagging
scheme is unchanged: 2 ExtraTrees, 5 + 5 HistGB, 1 KernelRidge.

## What I tried and rejected

### Tail expansion

The model under-predicts large projects locally, and the live gap suggested the
hidden set might be tail-heavy. I added a mild expansion above about 10 hours:

```text
log1p(prediction) += 0.10 * max(0, log1p(prediction) - log(10))
```

It improved the fixed-split CV slightly and helped a reweighted validation a lot,
but the live score moved the wrong way: **0.7537 vs 0.7474**. It has been
removed.

This is a useful reminder that the live set does not behave like the reweighted
local validation, and that a 0.006 live difference is still within the noise of
500 rows.

### Averaging two full fits

I also tried averaging two independent full fits with different pipeline and
model seeds. It improved the fixed-split mean by about **0.00065**, which is
below the 0.001 decision bar, so it was not shipped.

## What the numbers look like

| check | score |
|---|---:|
| previous version, live | 0.7474 |
| tail-expanded version, live | 0.7537 |
| earlier compare2 variant (first-share fix), live | 0.7463 |
| fixed-split CV, one copy, before fixes | 0.65198 |
| fixed-split CV, one copy, with fixes | 0.65269 |
| fixed-split CV, bagged candidate, seed 11 | 0.65308 |

The local CV says the fixes are about **0.0007 worse**. The live evidence from
the earlier compare2 run says they were about **0.0011 better**. Both differences
are small compared with the ~0.02 noise of a 500-row live score.

The reason for shipping them is that they fix real data-handling problems rather
than betting on a distribution shape. If the hidden set contains blank
first-commit shares or unseen categories, the old code was throwing information
away or choosing an arbitrary category.

`train.py`'s own 10-fold CV on this version printed 0.65349, and its 20% holdout
printed 0.64029. Those use a different split from the fixed-split table above, so
do not compare them directly.

## How to run

The folder expects `train.csv` and `test.csv` in the working directory; the
grader supplies them. Dependencies:

```bash
pip install numpy pandas scipy scikit-learn joblib matplotlib
```

Train and predict:

```bash
python train.py     # cross-validation, then retrain and save model_bundle.joblib
python predict.py   # reads test.csv, writes predictions.csv
```

`predict.py` loads the saved bundle and falls back to retraining if the bundle
is missing or incompatible.

## How to revert

The previous `0.7474` version is commit `8fb00ec`. To restore its code and
bundle:

```bash
git checkout 8fb00ec -- predict.py pipeline_utils.py model_bundle.joblib
```

The old bundle is also backed up outside the repository at
`/tmp/opencode/compare_7474_bundle.joblib`.

If you only want to disable the new fixes without changing the bundle, restore
`pipeline_utils.py` and the old bundle together — a bundle must be used with the
feature code that trained it.

## Caveat

The current version is a small, evidence-based improvement attempt, not a large
one. Submit it and compare the live score with 0.7474. If it is not better,
revert with the command above. Do not read too much into a difference smaller
than about 0.02, which is the rough noise level of the live 500-row score.

## Files

- `train.py` — 10-fold CV, a random holdout check, bagged retrain, and `results_graph.png`.
- `predict.py` — loads the bundle and writes predictions.
- `pipeline_utils.py` — feature engineering, the three views, and the four model definitions.
- `model_bundle.joblib` — the fitted bagged ensemble, retrained with the two fixes.
- `results_graph.png` — training diagnostics.
- `README.md` — this file.
