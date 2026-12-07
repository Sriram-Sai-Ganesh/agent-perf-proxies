# agent-perf-proxies

Which cheap evaluation best predicts a language-model agent's long-horizon performance, at a matched token
budget? We run small open models (Granite, Gemma) under different scaffolds and LoRA fine-tunes on
ScienceWorld (and later ALFWorld), measure their full long-horizon scores, and compare cheap predictors:
random subsets of long tasks, short tasks, static questions, and single-decision capability probes
(compounding errors, state tracking, error recovery, deferred instructions). The design spec and the proposal
are kept outside git.

## Layout

| Folder | Venv | Purpose |
| --- | --- | --- |
| `core/` | root | Row schemas, trajectory store, provenance, model client, scaffolds, episode and probe runner, probe builders, fine-tuning data (`core.sft`), `core.run` entry point |
| `envs/scienceworld/` | own | ScienceWorld adapter, task catalog, smoke test. Ships its own JRE via `jdk4py` |
| `envs/alfworld/` | own | ALFWorld adapter, task catalog, smoke test. Text games only; its planner compiles from source on install |
| `serve/` | own | vLLM OpenAI-compatible server for one base model and its LoRA adapters |
| `train/` | own | LoRA fine-tuning on the training chats `core.sft` makes (`train/sft.py`) |
| `analysis/` | root | Baseline features from finished runs (`features.py`), choice of test questions (`pace.py`), predictions with agents held out (`predict.py`) and their meta-evaluation (`metrics.py`) |
| `configs/` | | `agents.yaml`: the agent pool (base, adapter, scaffold) |
| `runs/` | | Run configs for `core.run` |
| `cluster/` | | `run.sh` (pick a venv, source `site.env`), `site.env.example`, batch job scripts, `publish.sh` |
| `tests/` | root | CPU tests with a scripted environment and a scripted model |
| `docs/` | | `baselines.md`: what was decided for the baselines B1, B2 and B3, and what is still open; `lora.md`: the fine-tuning data and training; `scaffolds.md`: the three scaffolds; `predict.md`: how the cheap methods are compared |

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

As a batch job, `cluster/serve_and_run.sbatch` starts the server on the job's GPUs, runs the lines of a command file
against it and stops it; `cluster/submit.sh <agent id> <episodes|probes> <run suffix> [server args]` queues one agent that way.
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

Working: ScienceWorld and ALFWorld adapters and catalogs, ReAct, Notepad and Verify scaffolds (`docs/scaffolds.md`), episode and probe runner with resume, recovery and
compounding probe builders, B2 (short tasks cut off after 20 steps: `runs/b2_sw_cutoff.yaml`, and
`runs/b2_sw_short_plain.yaml` for comparison), B1 (`analysis/features.py b1`), B3 (pool built once with
`python -m core.static.build --out $DATA_ROOT/static/pool.jsonl`, answered with `runs/b3_static.yaml` or
`cluster/submit.sh <agent> static <suffix>`, PACE question choice in `analysis/pace.py`), vLLM launcher, CPU tests.
LoRA training data and training script (`core.sft`, `train/sft.py`, see `docs/lora.md`); the six adapters are
trained, stored in the results dataset under `adapters/`, and listed in `configs/agents.yaml`.
Every base agent is in `configs/agents.yaml` under each scaffold; the Notepad and Verify agents have B2 runs but no
long runs yet.
Prediction, meta-evaluation and figures for B1, B2, B3 and B3-PACE (`analysis/predict.py`, `analysis/metrics.py`,
`analysis/figures.py`, see `docs/predict.md`).
Not yet: ALFWorld probes, state and deferred probes, probe features under a budget.
`docs/baselines.md` records what was decided for B1, B2 and B3 and what is still open.
`docs/colab-run-2026-11-30.md` records the B2 and B3 runs for all 8 agents, where they are, and what Colab needed.
`docs/colab-run-2026-12-05.md` records the B2 and B3 runs of the six LoRA adapter agents and how they compare
with their base models.
`docs/colab-run-2026-12-06.md` records the B2 runs of the 16 Notepad and Verify agents and how they compare with
ReAct.
