# Prediction and meta-evaluation: how the cheap methods are compared

This step answers the project's question: which cheap method best predicts an agent's long-task score at the same
token budget? `analysis/features.py` gives each method's number per agent, budget and random draw. Here each
method's number is turned into a predicted long-task score for agents the fit has not seen, and the predictions are
scored. Last updated 2026-12-06.

```bash
python -m analysis.predict --truth-steps $DATA_ROOT/runs/sw_long_*/steps.parquet \
    --tasks $DATA_ROOT/catalogs/scienceworld.parquet --features $DATA_ROOT/features \
    --out $DATA_ROOT/predict/predictions.parquet
python -m analysis.metrics --predictions $DATA_ROOT/predict/predictions.parquet \
    --out $DATA_ROOT/predict/metrics.parquet
```

`--features` is a folder with the `b1`, `b2`, `b3` and `b3_items` Parquet files that `analysis.features` writes.
`--truth-steps` takes the long runs' steps files. Only the columns it needs are read, so full runs fit in memory.

## The true score

**Definition:** an agent's true score is its mean progress (the best score of each episode) over its long
episodes. Progress is the same measure as B1 and B2.

**Targets:**
- It is computed over all tasks.
- It is also computed per band of gold-path length: 30-49, 50-79 and 80 or more steps. On the 268 ScienceWorld
  test tasks these hold 70, 74 and 124 tasks.
- Each band is a separate target, fitted and scored on its own. The bands test whether a method's advantage grows
  with task length (H3).

## The splits

| Split | Held out together | Folds with the 14 agents of 2026-12-06 |
| --- | --- | --- |
| S1 | one agent | 14 |
| S2 | one base model with all its variants (adapters, scaffolds, thinking) | 5 |
| S3 | a pair of agents with the same base model that differ in exactly one of scaffold, adapter or thinking | 15 |

S3 pairs include base against adapter, adapter against adapter (the fine-tune data), thinking on against off, and
ReAct against Notepad or Verify.

## The fit

- **B2, B3, B3-PACE:** ridge regression of the true score on the method's number.
  - The feature is standardized using the training agents only.
  - The ridge strength is chosen from 0.01, 0.1, 1, 10 and 100 by leave-one-out over the training agents.
  - The held-out agents enter neither the fit, the standardization nor the choice of strength.
  - A fit needs at least 3 training agents with a number. A held-out agent without a number (nothing fits the
    budget) gets no prediction.
- **B3-PACE** chooses its 100 questions again in every fold, from the training agents' answers and true scores
  (`analysis/pace.py`). It is then fitted like B3. At a budget the chosen questions' tokens pass, it has no number.
- **B1 is not fitted:** it is a mean long-task progress already.
  - **The fix:** B1 is drawn from one seed's episodes, so it is checked against the agent's true score over the
    other seeds only, never the seed it was drawn from. This closes the open question in `docs/baselines.md`: B1
    no longer contains part of the answer it predicts.
  - **Consequence:** B1's number is the same in every split.
- **Every random draw** of a method's number gets its own fit and predictions.

## The noise floor

"seed-to-seed" predicts each agent's score over the other seeds from its score on one seed. That is how far two
full evaluations of the same agent are apart, which no cheap method can be expected to beat. With seeds 0, 1 and 2
for 14 agents (all tasks): mean absolute error 0.010, Kendall tau 0.93, smallest reliable gap 0.025. Two seeds had
given 0.012, 0.96 and 0.006: the third seed shows full runs of one agent vary more than two seeds suggested. The
three-seed results are in the results dataset under `predict/all-14-agents-3-seeds-2026-12-06/`.

## The measures (`analysis/metrics.py`)

**Per draw.** Each measure is computed per draw, then averaged over the draws. The spread over draws is kept as
`sd_over_draws`.

| Split | Measures |
| --- | --- |
| S1, S2 | mean absolute error and root mean squared error of the predicted score; Kendall's tau-b between the predicted and the true order |
| S3 | the share of pairs whose better agent is predicted better (pairs with no true difference left out); the mean absolute error of the predicted gap |
| S1 | the smallest reliable gap (see below), and the agreement of every bucket of true gap |

**Interval.** The 95% interval resamples the held-out agents (pairs, for S3) with replacement, 10,000 times with a
fixed seed. In each resample the measure is averaged over the draws. The smallest reliable gap has no interval.

**Coverage.** `answered` is the share of predictions made. A method that gives no number for many agents at a
budget shows it there instead of looking better on the few it answers.

## The smallest reliable gap

This is the minimum detectable ability difference (MDAD) of Yauney et al. (2026, "How reliable is language model
micro-benchmarking?", arXiv 2510.08730, section 3).

**How it is computed:**
1. Every pair of agents in every draw is one case. It goes into a bucket by the difference between the two agents'
   true scores. The buckets are [0, w/2), [w/2, 3w/2), [3w/2, 5w/2), and so on, as in the paper.
2. A bucket's agreement is the share of its cases that the predictions order the same way as the true scores. A
   predicted tie counts as wrong, and a pair with no true difference is left out.
3. The smallest reliable gap is the centre of the bucket where agreement reaches 0.8, the paper's threshold from
   statistical power analysis.

The `agreement` rows of the metrics table hold the whole curve, and `analysis/figures.py` draws it (`by_gap`), like
the paper's figure 2.

**Two changes from the paper, for our much smaller number of agents:**
- **Buckets are 2.5 score points wide** (0.025 on the 0-1 scale), against the paper's 0.5 accuracy points. The paper
  has about 1,225 pairs of models per trial; 14 agents give 91 pairs, and 30 give 435. Narrower buckets would hold
  one or two pairs each.
- **The gap is where the curve crosses 0.8 for good:** the lowest bucket such that it and every larger bucket reach
  0.8. The paper takes the lowest bucket that reaches 0.8. On its smooth curves the two agree, and the paper's
  figure 2 describes the number as where each curve crosses the threshold. On our jagged curves an early bucket can
  reach 0.8 by chance. On the 14 agents, B3's bucket at 0.05 has 6 pairs and reaches 0.83, which would have made the
  weakest method look the most precise.

## Things to know when reading the numbers

- **Leave-one-out tau goes below 0 for a weak feature.** When a feature carries little information, the fit
  predicts close to the training agents' mean. Holding out a strong agent lowers that mean, and holding out a weak
  one raises it. So the predicted order comes out reversed, and tau falls below 0 rather than to 0.
  - B3 at 0.5% and 1% shows this (tau about -0.55). There the two thinking agents have no B3 number, and on the
    other 12 agents B3 says little.
  - Read a negative S1 tau as "no information", not as "informative in reverse".
- **Single-draw methods have no spread.** B3 and B3-PACE use one fixed set of questions, so they have one draw.
  Their agreement curve counts each pair once.
- **Pairs are found automatically.** S3 pairs come from `configs/agents.yaml`. Agents without ground truth are left
  out, so pairs appear as their long runs land.

## Figures (`analysis/figures.py`)

```bash
python -m analysis.figures --metrics $DATA_ROOT/predict/metrics.parquet --out $DATA_ROOT/predict/figures
```

Two figures, each as PNG and PDF:
- **`by_budget`:** S1 tau, S2 tau, S3 pair accuracy and S1 mean absolute error against the budget. There is one line
  per method with its 95% band. A dashed line marks the seed-to-seed noise floor.
- **`by_length`:** S1 tau and S3 pair accuracy against the gold-path length band, at one budget (5% by default).

Each method keeps one color and marker in every figure. Every line is named at its end, because four of the colors
are below 3:1 contrast on white. matplotlib is in the `figures` dependency group, which `uv sync` installs by
default, so the environment, serving and training projects that install `core` do not get it.

## Still to come

- **Probe features under a budget** (draws of probe items until the budget is spent, one feature per family). This
  waits on the probe runs. The probes then enter as methods, alone and with B2 at half the budget each.
- **Q1:** how many dimensions the probe scores have across agents.
- **Q4:** how to split a budget between probes and long tasks.
