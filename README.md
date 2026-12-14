# agent-perf-proxies

Code for the course report "One Step at a Time: Forecasting Long-Horizon Agent Success with Cheap Proxies"
(Johns Hopkins 601.768 LM Agents, Fall 2026).

Evaluating a language-model agent on long tasks is expensive. Which cheap evaluation best predicts the score of
that full evaluation, when every cheap evaluation may spend the same share of its token cost? We ran 30 agents on
268 long ScienceWorld tasks, three seeds each. The agents are small open models (Granite-4.1, Granite-4.2,
Gemma-4) with thinking off or on, under three scaffolds (ReAct, Notepad, Verify), six of them with a LoRA
fine-tune. Then we compared three baselines and four kinds of capability probe, at 0.5% to 10% of the full cost:

- B1, a few long tasks: random long episodes until the budget is spent.
- B2, short tasks: tasks of the same types, cut off after 20 steps.
- B3, static questions: 100 questions from MMLU-Pro, GSM8K and BIG-Bench Hard, answered with no environment and no
  scaffold. B3-PACE chooses the 100 questions with the PACE criterion instead of at random.
- Capability probes: a scripted history is replayed through the agent's own scaffold up to one point in a task, and
  the agent's single next action is scored. The four kinds test compounding errors, error recovery, state tracking
  and deferred instructions.

![The agent pool feeds the baselines and the capability probes; a predictor fit on training agents turns each cheap evaluation's number into a predicted long-horizon score, which is compared with the full evaluation on held-out agents](docs/study_overview.png)

The figure is the report's study design. β is the budget, as a share of `C_full(a)`, the tokens that one seed of
agent `a`'s full evaluation costs. MAE is the mean absolute error of the predicted score. MDAD (minimum detectable
ability difference) is the smallest gap in true score at which a method orders at least 80% of agent pairs
correctly. S1 holds out one agent at a time, S2 holds out one base model with all its variants, and S3 compares
two agents that share a base model and differ in exactly one of scaffold, adapter or thinking.

The report, the proposal and the design spec are kept outside this repository.

## Findings

These numbers are from the report, at a budget of 5% unless another is given. An agent's score is its mean
progress, the best score each episode reached, from 0 to 1. Errors are in points, hundredths of that scale.

- Short tasks are the best single cheap evaluation at every budget. With one agent held out at a time, their
  predictions rank the agents with a Kendall's tau of 0.72 and are off by 4.4 points on average. A second full
  run of the same agent, which no cheap evaluation can be expected to beat, reaches 0.93 and 1.1.
- Static questions measure the model and not the agent: agents that differ only in scaffold get the same number. On
  the 45 pairs of agents that share a base model and differ in one setting, static questions name the better agent
  24% of the time (a predicted tie counts as wrong), short tasks 75%, and a second full run 85%.
- A few long tasks are too noisy at small budgets. At 0.5% the budget buys 1.7 long episodes on average and gives
  no prediction for about a third of the draws. At 10% they rank the agents best (tau 0.75).
- No probe replaces short tasks, but state tracking helps where short tasks are weakest. On tasks whose gold
  trajectory has 80 or more steps, it has the lowest error of any cheap evaluation: 6.0 points, against 9.6 for
  short tasks. When two agents with different base models are compared and one uses thinking, a fine-tune or a
  different scaffold, giving half the budget to state-tracking probes raises the share of pairs ordered correctly
  from 75.0% to 86.2%. That comparison covers 20 of the 30 agents.
- No cheap evaluation we tested is reliable for small differences between variants of one model.

## Layout

| Folder | Venv | Purpose |
| --- | --- | --- |
| `core/` | root | Row schemas, trajectory store, provenance, model client, scaffolds, episode and probe runner, builders for the four kinds of probe (`core.probes`), fine-tuning data (`core.sft`), `core.run` entry point |
| `envs/scienceworld/` | own | ScienceWorld adapter, task catalog, smoke test. Ships its own JRE via `jdk4py` |
| `envs/alfworld/` | own | ALFWorld adapter, task catalog, smoke test. Text games only; its planner compiles from source on install |
| `serve/` | own | vLLM OpenAI-compatible server for one base model and its LoRA adapters |
| `train/` | own | LoRA fine-tuning on the training chats `core.sft` makes (`train/sft.py`) |
| `analysis/` | root | Baseline features from finished runs (`features.py`), choice of test questions (`pace.py`), predictions with agents held out (`predict.py`), their meta-evaluation (`metrics.py`) and figures (`figures.py`) |
| `configs/` | | `agents.yaml`: the agent pool (base, adapter, scaffold) |
| `runs/` | | Run configs for `core.run` |
| `cluster/` | | `run.sh` (pick a venv, source `site.env`), `site.env.example`, batch job scripts, `publish.sh` |
| `tests/` | root | CPU tests with a scripted environment and a scripted model |
| `docs/` | | `baselines.md`: what was decided for the baselines B1, B2 and B3, and what is still open; `lora.md`: the fine-tuning data and training; `scaffolds.md`: the three scaffolds; `predict.md`: how the cheap methods are compared; `colab-run-*.md`: records of the B2 and B3 runs made on Colab; `study_overview.png`: the figure above |

Each folder with a `pyproject.toml` is its own `uv` project and installs `core` by path. Environments, vLLM
and training never share a venv.

## Quickstart

`cluster/run.sh` sources `cluster/site.env` itself, but a `$DATA_ROOT` typed on the command line is expanded by
your shell first, so source it in your shell too: `source cluster/site.env`.

Login node, once:

```bash
cp cluster/site.env.example cluster/site.env   # set DATA_ROOT, HF caches, Slurm account
source cluster/site.env
UV_PYTHON=3.12 uv sync && .venv/bin/python -m pytest        # core + tests
cd envs/scienceworld && UV_PYTHON=3.12 uv sync && .venv/bin/python -m env_scienceworld.smoke && cd ../..
cluster/run.sh envs/scienceworld -m env_scienceworld.catalog --out $DATA_ROOT/catalogs/scienceworld.parquet
cd envs/alfworld && UV_PYTHON=3.12 uv sync && cd ../..   # compiles a planner; if the login node is too slow, use a CPU job
envs/alfworld/.venv/bin/alfworld-download                 # 2.2 GB of games into $ALFWORLD_DATA, set in site.env
cluster/run.sh envs/alfworld -m env_alfworld.smoke
cluster/run.sh envs/alfworld -m env_alfworld.catalog --workers 8 --out $DATA_ROOT/catalogs/alfworld.parquet
```

GPU node (interactive or sbatch), once per base model:

```bash
cd serve && UV_PYTHON=3.12 uv sync && cd ..
cluster/run.sh serve serve/server.py --base ibm-granite/granite-4.1-8b --out $DATA_ROOT/serve/granite-4.1-8b &
# wait for "serving [...] at http://127.0.0.1:PORT/v1"
```

Then, on the same node, run the pilot and build probes:

```bash
cluster/run.sh envs/scienceworld -m core.run --config runs/pilot_sw_long.yaml
cluster/run.sh envs/alfworld -m core.run --config runs/alfworld_example.yaml   # the same kind of run on ALFWorld
cluster/run.sh envs/scienceworld -m core.probes.build recovery --env scienceworld \
    --tasks $DATA_ROOT/catalogs/scienceworld.parquet --out $DATA_ROOT/probes/scienceworld/recovery.jsonl --max-tasks 3
cluster/run.sh envs/scienceworld -m core.run --config runs/pilot_recovery.yaml
```

`core.probes.build` takes `recovery`, `compounding`, `state` or `deferred` as the kind of probe; the top of
`core/probes/build.py` has an example command for each.

The report's full evaluation is `runs/pilot_sw_long.yaml` for every agent in `configs/agents.yaml`, with at most 20
tasks per task type (`-o suite.cap_per_type=20`, which gives the 268 tasks) and seeds 0, 1 and 2. Agents without
thinking get 256 output tokens under ReAct and 512 under Notepad and Verify, and thinking agents get 8,192
(`-o sampling.max_tokens=...`).

As a batch job, `cluster/serve_and_run.sbatch` starts the server on the job's GPUs, runs the lines of a command file
against it and stops it; `cluster/submit.sh <agent id> <kind> <run suffix> [server args]` queues one agent that way.
The kind is `episodes` (the pilot's 15 long episodes), `probes` (recovery and compounding), `recovery`,
`state-deferred`, `state`, `deferred`, `short` (B2) or `static` (B3). `ENVIRONMENT=alfworld` in front runs the probe
and static kinds on ALFWorld.
The CPUs, memory, GPU type and hours it asks for are set in `cluster/site.env` (see `cluster/site.env.example`).

Any setting in a run config can be overridden: `-o agents='[granite-4.1-3b/none/react]' -o seeds='[0,1]'`.
Runs resume: rerunning a config skips `(agent, item, seed)` triples already in `steps.jsonl`.

## Outputs

Under `$DATA_ROOT`: `catalogs/<env>.parquet` (tasks with gold trajectories and splits),
`catalogs/scienceworld_dev_gold_scores.parquet` (the dev tasks again, where each row's `meta` also holds
`gold_scores`, the gold path's score after each step; B2 needs it. The scores stop where the environment ends the
episode, at the task's end or at its limit of about 100 steps, so a longer gold path's last score can be below 1),
`catalogs/alfworld.parquet` (every ALFWorld game; train is ALFWorld's train, dev its valid_seen, test its valid_unseen.
The gold paths come from ALFWorld's planner, which knows where hidden objects are, with each `go to` naming the
receptacle the next action works on. An ALFWorld episode scores 0 until the task is done, then 1),
`probes/<env>/<family>.jsonl` (probe items),
`runs/<run_id>/steps.{jsonl,parquet}` (one row per agent action, with the prompt sent, the completion, the parsed
action, environment score, and token counts), and
`provenance.json` beside each run (commit, patch of uncommitted changes, config, package versions).

## Sharing results

Finished runs are shared through the private Hugging Face dataset named by `RESULTS_REPO` in `cluster/site.env`,
as `traces/<SITE>/<run_id>/` holding `steps.parquet`, `provenance.json` and `provenance.diff`. Probe items and
catalogs live under `configs/` there. Download them, never rebuild them, so every site answers the same items;
each run's provenance records their sha256 as `items_sha256`.

The dev catalog with gold scores is a separate file so that `catalogs/scienceworld.parquet`, which earlier runs
answered, stays as it is. One site builds it once and uploads it to `configs/catalogs/`; every other site downloads it:

```bash
cluster/run.sh envs/scienceworld -m env_scienceworld.catalog --splits dev \
    --out $DATA_ROOT/catalogs/scienceworld_dev_gold_scores.parquet
```

```bash
cluster/publish.sh <run_id>...     # refuses a run that has not finished or whose commit is not on origin
.venv/bin/hf download $RESULTS_REPO --repo-type dataset --local-dir $DATA_ROOT/shared
cluster/run.sh . -m core.index $DATA_ROOT/shared --tasks $DATA_ROOT/shared/configs/catalogs/scienceworld.parquet
```

A shared run is never edited or deleted. A bad run is listed in `excluded.txt` at the dataset root, one run id per
line, which `core.index` skips; a rerun gets a new run id.

## Status

The study is finished. All results are on ScienceWorld.

In this repository:
- ScienceWorld and ALFWorld adapters and task catalogs.
- The ReAct, Notepad and Verify scaffolds (`docs/scaffolds.md`), and the episode and probe runner with resume.
- Builders for all four kinds of probe, on both environments.
- LoRA training data and training script (`core.sft`, `train/sft.py`, `docs/lora.md`). The six adapters are stored in
  the results dataset under `adapters/` and listed in `configs/agents.yaml`, which holds all 30 agents.
- B1 (`analysis/features.py b1`).
- B2: short tasks cut off after 20 steps (`runs/b2_sw_cutoff.yaml`, and `runs/b2_sw_short_plain.yaml` for comparison).
- B3: the question pool is built once with `python -m core.static.build --out $DATA_ROOT/static/pool.jsonl` and
  answered with `runs/b3_static.yaml` or `cluster/submit.sh <agent> static <suffix>`. `analysis/pace.py` chooses the
  questions of B3-PACE.
- Prediction, meta-evaluation and figures for B1, B2, B3 and B3-PACE (`analysis/predict.py`, `analysis/metrics.py`,
  `analysis/figures.py`, `docs/predict.md`).
- The vLLM launcher and CPU tests.

The long runs of all 30 agents (268 tasks, seeds 0, 1 and 2) are in the results dataset.

Not in this repository:
- The step that turns probe runs into one number per agent under a budget, and the predictions that include probes.
  `analysis/features.py` covers B1, B2 and B3 only, so the report's probe results cannot be rebuilt from this code
  alone.
- Any ALFWorld evaluation. The adapter, the catalog and the probe builders work there, but no agent's long ALFWorld
  score was measured, and `cluster/submit.sh` has no `episodes` or `short` kind for ALFWorld.

The files in `docs/` were written while the work was under way, and each gives the date it was last updated.
`docs/predict.md` reports numbers for the 14 agents that had long runs on 2026-12-06; the report's numbers are for all
30. `docs/baselines.md` records what was decided for B1, B2 and B3. `docs/colab-run-2026-11-30.md` records the B2 and
B3 runs of the 8 base agents, `docs/colab-run-2026-12-05.md` those of the six LoRA adapter agents, and
`docs/colab-run-2026-12-06.md` the B2 runs of the 16 Notepad and Verify agents.
