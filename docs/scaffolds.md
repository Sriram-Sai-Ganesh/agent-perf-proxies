# Scaffolds: ReAct, Notepad and Verify

The proposal runs every base model under three scaffolds:
- ReAct;
- ReAct with a notepad ("explicit state memory");
- ReAct with a check of each observation for failure, followed by a new plan ("Verify", after Reflexion).

Each scaffold is meant to change one capability while the model stays fixed:
- Notepad: state tracking, probe (ii).
- Verify: error recovery, probe (iii).

Pairs of agents that differ only in scaffold are variant pairs (S3) in the evaluation. Last updated 2026-12-05.

## The three scaffolds

| Scaffold | Reply format | Calls per step | Saved per step (`scaffold_state`) |
| --- | --- | --- | --- |
| `react` (`core/scaffolds/react.py`) | `Thought:`, `Action:` | 1 | nothing extra |
| `notepad` (`core/scaffolds/notepad.py`) | `Thought:`, `Notes:`, `Action:` | 1 | `notes`: the notes after the step |
| `verify` (`core/scaffolds/verify.py`) | `Check:`, `Plan:` (only after a failed check), `Thought:`, `Action:` | 1 | `check`: `worked`, `failed` or empty; `plan` |

Common to all three:
- The same history window: the prompt keeps the last 40 turns (`scaffold: {window: 40}` in the run configs).
- The same action parsing: the last `Action:` line.
- One model call per step, so the cost of a step differs between scaffolds only by the length of the prompt and the
  reply.

ReAct's prompts are exactly what they were before Notepad and Verify were added (a test checks this), so every
earlier ReAct run stays valid.

### Notepad

The agent rewrites its notes in full every turn. A reply with no `Notes:` line, or an empty one, keeps the old
notes. Notes longer than 1,000 characters are cut, and end with `[cut]`.

The notes appear once in each prompt: in the newest user message, after the observation. In past replies, the notes
are replaced by a placeholder line, `Notes: (kept; your notes are shown in the latest message)`. Two reasons:
- The prompt then holds one copy of the notes, not one per past turn.
- Earlier turns stay the same from one step to the next, so the server's prefix cache still works.

The newest user message ends with a one-line reminder of the reply format.

Because the window drops turns older than 40 steps, the notes are the only part of an episode that outlasts it.

**Probes.** A probe replays a prefix of actions that the agent did not write, so it has no notes. Starting the probe
with empty notes would leave a Notepad agent no better off than a ReAct agent on the probes it should help with. So
`run_probe` rebuilds the notes first:
- At each prefix step, the agent gets the prompt it would have had at that step, told which action was taken.
- It is asked only for its updated notes.
- That is one call per prefix step. Each call is saved as a probe row with `meta.note_rebuild: true`,
  `meta.scored: false`, and step numbers from minus the prefix length up to -1, so the agent's own steps still
  start at 0.
- Their tokens count toward the probe's cost, so comparisons at a matched token budget stay fair.

ReAct and Verify probes are unchanged.

### Verify

Each reply starts with a check of the latest observation:
- `Check:` says whether the last action did what the agent meant it to, and why.
- When the check says it failed, a `Plan:` line follows with what to do instead.

The check and plan are lines of the same reply, so Verify makes one call per step, like ReAct. They stay in the
history the same way thoughts do. The first turn has a check too, `Check: none`, and the newest user message ends with
a one-line reminder of the reply format.

`scaffold_state.check` holds the check's verdict:
- `worked` or `failed`, from the first word of the check;
- empty when there is no check line, or on the first turn ("none").

It can be compared with whether the environment accepted the action, to see whether the agent notices its failures.

Probes need no change. The check reads the latest observation, which is what the recovery probe shows.

### Why the placeholder and the reminder

Small models copy the format of their own earlier replies more than they follow the system prompt. In the first
pilot (2026-12-06), granite-4.1-3b and gemma-4-E2B ran 20 B2 tasks under each scaffold:
- Past replies had no `Notes:` line at all, and both models wrote notes on the first turn only (6-8% of replies).
- With the check asked for only in the system prompt, they almost never wrote one (0% and 4% of replies). granite-4.1-3b
  mostly replied with a bare action.

The runs are `traces/colab-akulka15/pilot_b2_*`. The placeholder line and the reminder are the fix.

## Agents

`configs/agents.yaml` has every base agent under each scaffold. Thinking agents are named `notepad-think` and
`verify-think`, as ReAct's are named `react-think`. With 8 base agents, that adds 16 agents, for 30 in all.

The six LoRA adapters stay ReAct only, for two reasons:
- They were trained on ReAct's reply format.
- The proposal varies scaffolds on the base models.

## Running

The run configs need no change: the agent id picks the scaffold. Notepad and Verify replies are longer than ReAct's,
so give them more output tokens than B2's 256, or a long reply can lose its `Action:` line. For example:

```bash
python -m core.run --config runs/b2_sw_cutoff.yaml -o run_id=b2_sw_cutoff_granite418b_notepad \
    -o 'agents=[granite-4.1-8b/none/notepad]' -o sampling.max_tokens=512
```

The B2 runs of all 16 Notepad and Verify agents, with these settings, are recorded in `docs/colab-run-2026-12-06.md`.

**B3** asks plain questions with no scaffold, so Notepad and Verify agents are not run on it. `analysis.features b3`
gives each agent with no answers of its own the answers of the same model under another scaffold. "Same model" means
the same base, adapter and thinking setting.
