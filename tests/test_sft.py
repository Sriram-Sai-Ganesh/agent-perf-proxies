import random
import re
from collections import Counter

from fakes import ChainEnv

from core.llm import Reply, Sampling
from core.scaffolds.react import ReAct
from core.schema import SftSource, TaskRow, to_record
from core.sft import eto, render, replay, thoughts, tokens


def chain_task(k: int) -> TaskRow:
    return next(t for t in ChainEnv().catalog() if t.gold_len == k)


def chain_trajectories(k: int = 6):
    """The clean trajectory of a chain task's gold path and the one with an injected failure."""
    task = chain_task(k)
    source = SftSource(f"gold/{task.task_id}", "gold", task.task_id, task.gold_actions, [])
    made, dropped = replay.build(ChainEnv(), task, source, True, random.Random(0), tries=5)
    assert dropped is None
    return task, made[0], made[1]


def with_thoughts(task, *trajectories):
    for trajectory in trajectories:
        for step in trajectory.steps:
            step["thought"] = f"I will {step['action']}."
    return (task, *trajectories)


def failure_step(trajectory) -> int:
    return int(trajectory.trajectory_id.rsplit("-", 1)[1])


def eto_record(record_id: str, agent_turns: list[str]) -> dict:
    turns = [{"from": "human", "value": "instructions"}, {"from": "gpt", "value": "OK"}]
    turns.append({"from": "human", "value": "Your task is to boil water."})
    for text in agent_turns:
        turns += [{"from": "gpt", "value": text}, {"from": "human", "value": "Observation: something"}]
    return {"id": record_id, "conversations": turns}


def test_eto_records_are_matched_to_train_tasks_only():
    catalog = [
        to_record(TaskRow("sw/boil/3", "sw", "boil", "3", "train", 2, ["a", "b"], "Your task is to boil water.")),
        to_record(TaskRow("sw/boil/9", "sw", "boil", "9", "dev", 2, ["a", "b"], "Your task is to boil water.")),
    ]
    records = [
        eto_record("0_3", ["Thought: First I look.\nAction: look around", "Thought: Then I go.\n Action: go kitchen"]),
        eto_record("0_9", ["Thought: x\nAction: look around"]),
        eto_record("0_5", ["Thought: x\nAction: look around"]),
        eto_record("0_3", ["I just look around"]),
    ]
    sources, dropped = eto.convert(records, catalog, "train")
    assert [(s.trajectory_id, s.task_id) for s in sources] == [("eto/0_3", "sw/boil/3")]
    assert sources[0].actions == ["look around", "go kitchen"]
    assert sources[0].thoughts == ["First I look.", "Then I go."]
    assert dropped == Counter(
        {
            "the task is in the dev split": 1,
            "no catalog task with this task text and variation": 1,
            "an agent turn has no Action line": 1,
        }
    )


def test_replay_keeps_the_gold_path_and_injects_a_silent_failure():
    task, clean, failed = chain_trajectories()
    assert [s["action"] for s in clean.steps] == task.gold_actions
    assert all(s["kind"] == "normal" and s["thought"] is None for s in clean.steps)
    assert clean.final_score == 1.0 and clean.templates == ["step N"]
    t = failure_step(failed)
    kinds = [s["kind"] for s in failed.steps]
    assert kinds[t] == "failure" and kinds[t + 1] == "recovery" and kinds.count("normal") == len(kinds) - 2
    assert failed.steps[t]["action"] != task.gold_actions[t] == failed.steps[t + 1]["action"]
    assert failed.meta == {"clean_trajectory_id": clean.trajectory_id, "failing_action": failed.steps[t]["action"]}


def test_replay_drops_paths_with_a_rejected_action_or_below_full_score():
    task = chain_task(4)
    rejected = SftSource("a", "gold", task.task_id, ["step 1", "jump"], [])
    short = SftSource("b", "gold", task.task_id, ["step 1", "step 2"], [])
    assert replay.build(ChainEnv(), task, rejected, False, random.Random(0), 5) == (
        [],
        "the environment rejected an action",
    )
    assert replay.build(ChainEnv(), task, short, False, random.Random(0), 5) == ([], "the path ends below full score")


def test_render_matches_the_scaffold_prompt_and_learns_every_step_once():
    _, clean, failed = with_thoughts(*chain_trajectories())
    scaffold = ReAct(window=2)
    examples, counts = render.render([clean, failed], "clean", scaffold, every=8, seed=0)
    pairs = [(s["observation"], render.reply(s)) for s in clean.steps]
    state = scaffold.start(clean.task_text, clean.templates)
    state["history"] = pairs[:-1]
    assert examples[-1].messages == scaffold.prompt(state, pairs[-1][0]) + [
        {"role": "assistant", "content": pairs[-1][1]}
    ]
    assert "earlier steps omitted" in examples[-1].messages[1]["content"]
    learned = [m["content"] for e in examples for m, flag in zip(e.messages, e.train, strict=True) if flag]
    assert learned == [reply for _, reply in pairs]
    assert counts["trajectories"] == 1 and counts["chats"] == len(examples) == 2


def test_recovery_mix_uses_the_failure_version_without_learning_the_failing_action():
    _, clean, failed = with_thoughts(*chain_trajectories())
    examples, counts = render.render([clean, failed], "recovery", ReAct(), every=8, seed=0)
    assert counts["trajectories with an injected failure"] == 1 and len(examples) == 1
    replies = [(m["content"], flag) for m, flag in zip(examples[0].messages, examples[0].train, strict=True)]
    replies = [r for r, m in zip(replies, examples[0].messages, strict=True) if m["role"] == "assistant"]
    t = failure_step(failed)
    assert replies[t] == (render.reply(failed.steps[t]), False)
    assert all(flag for i, (_, flag) in enumerate(replies) if i != t)


def test_state_mix_asks_what_the_environment_replied_to_an_earlier_action():
    _, clean, _ = with_thoughts(*chain_trajectories())
    examples, counts = render.render([clean], "state", ReAct(), every=3, seed=0)
    assert counts["questions"] == 1
    messages = examples[0].messages
    at = next(i for i, m in enumerate(messages) if "Question:" in m["content"])
    asked = re.search(r'action "(.*?)"', messages[at]["content"]).group(1)
    j = next(i for i, s in enumerate(clean.steps) if s["action"] == asked)
    answer = messages[at + 1]["content"]
    assert answer.startswith(f"Answer: {clean.steps[j + 1]['observation']}\nThought: ")


class RecordingClient:
    def __init__(self):
        self.requests = []

    def chat(self, messages, seed, sampling, extra=None):
        self.requests.append(messages[-1]["content"])
        return Reply("Thought: I should go on.\nAction: step 9", 0, 0, 0, 0.0)


def test_thoughts_are_written_for_every_step_and_the_recovery_step_is_told_the_failure():
    _, _, failed = chain_trajectories()
    client = RecordingClient()
    assert thoughts.fill(client, failed, Sampling()) == 0
    assert all(s["thought"] == "I should go on." for s in failed.steps)
    t = failure_step(failed)
    told = [i for i, text in enumerate(client.requests) if "used the wrong object" in text]
    assert told == [t + 1] and f'"{failed.steps[t]["action"]}"' in client.requests[t + 1]


class CharacterTokenizer:
    """One token per character, and a chat template that wraps each message in <role>...</>."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_labels_cover_only_the_learned_replies_and_their_end_of_turn_marker():
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
        {"role": "assistant", "content": "A2"},
    ]
    out = tokens.tokenize(CharacterTokenizer(), messages, [False, False, False, False, True])
    assert len(out["input_ids"]) == len(out["labels"])
    assert "".join(chr(t) for t in out["labels"] if t != tokens.IGNORE) == "A2</>"
