# LoRA fine-tunes: data and training

The proposal adds fine-tuned agents to the pool: LoRA adapters on Granite-4.1 3B and 8B, each trained on one of three
data mixes. That makes six adapters. Each adapter, served on its base model with the ReAct scaffold, is a new agent:
- **What they test:** whether the cheap evaluations can tell agents apart that share a base model (S3, variant
  pairs).
- **Validity check:** whether each fine-tune moves the capability it targets most.

This file records how the training data is made and how the adapters are trained. Last updated 2026-12-05.

| Mix | What the model learns from | Targets |
| --- | --- | --- |
| `clean` | gold paths of train tasks, and ETO's expert trajectories | (the control) |
| `recovery` | the same, where 40% of the trajectories have one failing action injected, followed by the recovery | error recovery, probe (iii) |
| `state` | the same as `clean`, with a question about an earlier step every 8 steps | state tracking, probe (ii) |

## Making the data

Every step uses only the train split. Dev tasks are what B2 is scored on, and test tasks are what the long-task
score is measured on.

```bash
# 1. ETO's expert trajectories as paths to replay (root venv, CPU)
cluster/run.sh . -m core.sft.eto --eto sciworld_sft.json \
    --tasks $DATA_ROOT/catalogs/scienceworld.parquet --out $DATA_ROOT/sft/eto.jsonl
# 2. replay gold and ETO paths, inject failing actions (ScienceWorld venv, CPU)
cluster/run.sh envs/scienceworld -m core.sft.replay --tasks $DATA_ROOT/catalogs/scienceworld.parquet \
    --env scienceworld --extra $DATA_ROOT/sft/eto.jsonl \
    --exclude-probes $DATA_ROOT/shared/configs/probes/scienceworld/compounding.jsonl \
                     $DATA_ROOT/shared/configs/probes/scienceworld/recovery.jsonl \
    --out $DATA_ROOT/sft/trajectories.jsonl
# 3. write the thoughts gold paths lack (root venv, against a served gemma-4-12b)
cluster/run.sh . -m core.sft.thoughts --trajectories $DATA_ROOT/sft/trajectories.jsonl \
    --out $DATA_ROOT/sft/with_thoughts.jsonl \
    --endpoint $DATA_ROOT/serve/gemma-4-12b/endpoint.json --model google/gemma-4-12B-it
# 4. one file of training chats per mix (root venv, CPU)
for mix in clean recovery state; do
  cluster/run.sh . -m core.sft.render --trajectories $DATA_ROOT/sft/with_thoughts.jsonl --mix $mix \
      --out $DATA_ROOT/sft/chats_$mix.jsonl
done
```

**Gold paths**
- **Which tasks:** train tasks with a gold path of 30 to 100 steps, at most 20 per task type, chosen with seed 0.
- **Why 100 at most:** the environment ends an episode at 100 steps, so a longer path cannot finish.

**ETO's expert trajectories**
- **Source:** `data/sciworld_sft.json` of the Hugging Face dataset `agent-eto/eto-sft-trajectory` (Song et al.,
  2024, Apache-2.0). It has 1,483 ScienceWorld trajectories with a thought before each action.
- **Matching to our tasks:** ETO numbers tasks its own way, so each one is matched to a catalog task by its task
  text and variation number. Every match is unambiguous.
- **What is kept:** 930 match a train task and are kept.
  - 286 match a dev task and are dropped, as they would overlap B2.
  - 267 match no task and are dropped.

**Replaying**
- **Why replay:** the catalog stores gold actions, not what the agent saw. Every path is replayed from reset to
  record the observation before each action, with the run configs' environment settings.
- **Which paths are dropped:**
  - paths whose task a probe item was built from (32 train tasks; 24 of the ETO trajectories are on them), so the
    fine-tuned agents have not seen the probe items;
  - paths with an action the environment rejects;
  - paths that end below full score.
- **Resuming:** paths already in `--out` are skipped, so the replay can resume.

**Injected failures (`recovery`)**
- **Which trajectories:** 40% of the paths, chosen at random per path.
- **The failing action:** the same rule as the recovery probe (`core/probes/recovery.py`). At a step t, it is an
  action with the gold action's verb but another object, which:
  - the environment accepts;
  - does not report as a failure;
  - leaves the score unchanged.
- **After it:** the path goes on with the gold action of step t, and is kept only if it still ends at full score.
- **What is learned:**
  - The failing reply stays in the chat, as the agent's own earlier mistake would, but no loss is computed on it.
  - The reply after it is learned, with a thought that notices the mistake.
- **Effect on the mix:** the other 60% of trajectories are as in `clean`, so `recovery` differs from `clean` only
  in the injected failures.

**Questions about earlier steps (`state`)**
- **How often:** every 8th step.
- **The question:** appended to the observation. It asks what the environment replied to an earlier action, quoting
  that action.
- **The answer:** the agent's reply starts with one `Answer:` line, then its usual thought and action.
- **Which earlier step is asked about:**
  - one the scaffold's window still shows;
  - whose reply is one line of at most 200 characters;
  - whose action is not repeated in the window, so the answer is unambiguous.
- **What it checks:** the answer is in the chat, and recalling it from further back is what the state-tracking
  probe measures.
- **At run time:** the questions are never asked.

**Thoughts**
- **Why they are needed:** the scaffold asks for a `Thought:` line before each `Action:` line, and gold paths have
  none.
- **How they are written:**
  - `core.sft.thoughts` asks gemma-4-12b, the strongest agent model, for one or two sentences of reasoning behind
    each action.
  - It sees the task, the last 3 steps, the observation and the action, at temperature 0 with thinking off.
  - At the step after an injected failure, it is also told which action used the wrong object.
- **ETO trajectories** keep their own thoughts.
- **Why not bare actions:** training on bare `Action:` lines would teach the model to drop the thought the
  scaffold asks for.

**Training chats**
- **What one chat is:** the prompt the ReAct scaffold builds at one step, followed by the agent's reply, so the
  model learns from exactly what it sees at run time. That includes:
  - the system prompt with the action templates;
  - the task line;
  - the observation turns;
  - the window of 40 past steps and its `(N earlier steps omitted)` note.
- **Long trajectories:** a trajectory longer than the window becomes several chats, so that every step is learned
  exactly once.

## Training

```bash
cd train && UV_PYTHON=3.12 uv sync && cd ..
cluster/run.sh train train/sft.py --base ibm-granite/granite-4.1-8b --data $DATA_ROOT/sft/chats_clean.jsonl \
    --out $DATA_ROOT/adapters/granite-4.1-8b-clean --lr 1e-4
```

- **Tokens and labels:**
  - Each chat is tokenized with the model's own chat template, which vLLM also applies when it serves the adapter.
  - The loss is computed on the learned replies only, including the template's end-of-turn marker, so the model
    learns to stop.
  - A reply is located by rendering the chat up to it. This needs a template that renders a shorter chat as the
    start of a longer one; Granite-4.1's template (3B and 8B) does, checked on a 41-message ReAct chat.
- **Settings:** the same for all six adapters except the learning rate, so the adapters differ only in their data.

  | Setting | Value |
  | --- | --- |
  | LoRA rank, alpha, dropout | 16, 32, 0.05 (`serve/server.py` serves ranks up to 32) |
  | Layers adapted | the attention and MLP projections (q, k, v, o, gate, up, down) |
  | Precision | bf16, no quantization |
  | Learning rate | 1e-4 for 8B, 2e-4 for 3B; cosine schedule; 3% warm-up |
  | Batch | 16 chats per optimizer step; chats over 9,216 tokens are left out and counted |
  | Epochs | 2 |
  | Held out | the chats of 5% of tasks (by a hash of the task id, the same for every mix), for an evaluation loss |

- **Outputs:**
  - `<out>/adapter`, what `serve/server.py --adapter name=<out>/adapter` takes;
  - `<out>/log_history.json`;
  - `provenance.json`, with the data file's sha256 and the number of chats and learned tokens.
- **Resuming:** checkpoints are saved every 200 steps, and rerunning the same command resumes from the last one.

## Still to do

- Done 2026-12-04: the four data steps and the six trainings ran on a Colab A100. The adapters are in the results
  dataset under `adapters/<name>/` (with `provenance.json` and `log_history.json`), the training chats under `sft/`,
  and the six agents, such as `granite-4.1-8b/granite-4.1-8b-clean/react`, are in `configs/agents.yaml`.
- Before the full evaluation, check each adapter with B2 against its base model. It should:
  - keep the `Thought:`/`Action:` format;
  - have a valid-action rate at least as high as the base;
  - score at least as well.
- Then run B2, B3 and the probes on the six new agents; Ram runs the long-task evaluation on them.
- The `state` mix's validity check needs probe (ii), state tracking, which is not built yet.
