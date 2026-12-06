import random
import re
from dataclasses import replace

from fakes import ChainEnv, ScriptedClient

from core.agent import load_agents
from core.llm import Sampling
from core.probes import recovery
from core.runner import run_episode, run_probe
from core.scaffolds import load_scaffold
from core.scaffolds.notepad import Notepad
from core.scaffolds.react import SYSTEM, ReAct
from core.scaffolds.verify import Verify, verdict

S = Sampling()


class NotesClient(ScriptedClient):
    """Like ScriptedClient, and writes notes: `Notes: at step k` each turn, or only notes when asked for notes."""

    def chat(self, messages, seed, sampling, extra=None):
        reply = super().chat(messages, seed, sampling, extra)
        last = messages[-1]["content"]
        at = re.search(r"step (\d+) of", last).group(1)
        if "already chosen" in last:
            return replace(reply, text=f"Notes: saw step {at}")
        return replace(reply, text=reply.text.replace("Action:", f"Notes: at step {at}\nAction:"))


class CheckClient(ScriptedClient):
    """Like ScriptedClient, and starts each reply with a check that says the last action failed, and a plan."""

    def chat(self, messages, seed, sampling, extra=None):
        reply = super().chat(messages, seed, sampling, extra)
        return replace(reply, text=f"Check: failed, nothing moved.\nPlan: take the next step.\n{reply.text}")


def test_react_prompt_is_unchanged():
    react = ReAct()
    state = react.start("take 2 steps in order", ["step N"])
    react.parse(state, "You are at step 0 of 2.", "Thought: go.\nAction: step 1")
    assert react.prompt(state, "You are at step 1 of 2.") == [
        {"role": "system", "content": SYSTEM.format(templates="step N")},
        {"role": "user", "content": "Task: take 2 steps in order\n\nObservation: You are at step 0 of 2."},
        {"role": "assistant", "content": "Thought: go.\nAction: step 1"},
        {"role": "user", "content": "Observation: You are at step 1 of 2."},
    ]
    assert react.record(state) == {}


def test_load_scaffold_takes_the_window_for_every_scaffold():
    for name, cls in (("react", ReAct), ("notepad", Notepad), ("verify", Verify)):
        scaffold = load_scaffold(name, window=7)
        assert isinstance(scaffold, cls) and scaffold.window == 7


def test_notepad_keeps_notes_shows_them_once_and_drops_them_from_the_history():
    pad = Notepad()
    state = pad.start("find the key", ["take OBJ"])
    assert "{" not in state["system"] and "take OBJ" in state["system"] and "1000 characters" in state["system"]
    assert pad.prompt(state, "A room.")[-1]["content"].endswith("Your notes:\n(none yet)")
    action = pad.parse(state, "A room.", "Thought: look.\nNotes: key is in the box\nsecond line\nAction: Take Box.")
    assert action == "take box" and state["notes"] == "key is in the box\nsecond line"
    assert state["history"] == [("A room.", "Thought: look.\nAction: Take Box.")]
    msgs = pad.prompt(state, "You have the box.")
    assert msgs[-1]["content"] == "Observation: You have the box.\n\nYour notes:\nkey is in the box\nsecond line"
    assert sum("key is in the box" in m["content"] for m in msgs) == 1
    assert pad.record(state) == {"notes": "key is in the box\nsecond line"}


def test_notepad_reply_without_notes_keeps_the_old_notes_and_long_notes_are_cut():
    pad = Notepad(notes_cap=10)
    state = pad.start("t", ["x"])
    pad.parse(state, "o", "Notes: 0123456789abc\nAction: x")
    assert state["notes"] == "0123456789 [cut]"
    assert pad.parse(state, "o", "Thought: hm.\nAction: y") == "y" and state["notes"] == "0123456789 [cut]"
    pad.parse(state, "o", "Notes:\nAction: z")  # empty notes keep the old ones too
    assert state["notes"] == "0123456789 [cut]"


def test_notepad_notes_outlast_the_history_window():
    env, task = ChainEnv(), ChainEnv().catalog(splits=("test",))[1]
    rows = run_episode(NotesClient(), "a", False, Notepad(window=2), env, task, 0, S, "r", max_steps=20)
    assert rows[-1].score == 1.0
    last = rows[-1].prompt
    assert "earlier steps omitted" in last[1]["content"]
    assert last[-1]["content"].endswith(f"Your notes:\nat step {len(rows) - 2}")
    assert [r.scaffold_state["notes"] for r in rows] == [f"at step {i}" for i in range(len(rows))]


def test_notepad_probe_rebuilds_the_notes_over_the_prefix():
    env = ChainEnv()
    (item,) = recovery.build(env, env.catalog(("train",))[:1], per_task=1, rng=random.Random(0))
    n = len(item.prefix)
    client = NotesClient()
    rows = run_probe(client, "a", False, Notepad(), env, item, 0, S, "r")
    rebuilt, scored = rows[:n], rows[n:]
    assert client.calls == n + 1 and len(scored) == 1
    assert [r.step for r in rebuilt] == list(range(-n, 0)) and [r.action for r in rebuilt] == [
        a for _, a in item.prefix
    ]
    assert all(r.meta["note_rebuild"] and not r.meta["scored"] for r in rebuilt)
    assert "already chosen" in rebuilt[0].prompt[-1]["content"]
    assert rebuilt[-1].score == scored[0].meta["score_before"]
    # the scored step sees the notes from the last rebuild call, and is right as with ReAct
    last_at = re.search(r"step (\d+) of", item.prefix[-1][0]).group(1)
    assert scored[0].prompt[-1]["content"].endswith(f"Your notes:\nsaw step {last_at}")
    assert scored[0].meta["scored"] and scored[0].meta["correct_exact"] and scored[0].step == 0
    (react_row,) = run_probe(ScriptedClient(), "a", False, ReAct(), env, item, 0, S, "r")
    assert react_row.action == scored[0].action


def test_notepad_from_prefix_has_the_prefix_and_no_notes():
    pad = Notepad()
    state = pad.from_prefix("t", ["x"], [["o1", "a1"], ["o2", "a2"]])
    assert state["history"] == [("o1", "Action: a1"), ("o2", "Action: a2")] and state["notes"] == ""


def test_verify_records_the_check_and_plan_of_each_step():
    env, task = ChainEnv(), ChainEnv().catalog()[0]
    rows = run_episode(CheckClient(), "a", False, Verify(), env, task, 0, S, "r", max_steps=20)
    assert rows[-1].score == 1.0
    assert all(r.scaffold_state == {"check": "failed", "plan": "take the next step."} for r in rows)
    assert "Check:" in rows[0].prompt[0]["content"] and "{" not in rows[0].prompt[0]["content"]
    plain = run_episode(ScriptedClient(), "a", False, Verify(), env, task, 0, S, "r", max_steps=20)
    assert all(r.scaffold_state == {"check": None, "plan": None} for r in plain)


def test_verify_probe_uses_the_prefix_like_react():
    env = ChainEnv()
    (item,) = recovery.build(env, env.catalog(("train",))[:1], per_task=1, rng=random.Random(0))
    (row,) = run_probe(CheckClient(), "a", False, Verify(), env, item, 0, S, "r")
    assert row.meta["correct_exact"] and row.scaffold_state["check"] == "failed"


def test_verdict():
    assert verdict("failed: the door is locked") == "failed"
    assert verdict("Worked, the box is open.") == "worked"
    assert verdict("**Failed** - nothing happened") == "failed"
    assert verdict("none") is None and verdict("") is None and verdict("maybe") is None


def test_every_base_agent_runs_under_every_scaffold():
    agents = load_agents("configs/agents.yaml")
    plain = {(a.base, a.thinking) for a in agents if a.adapter is None}
    for scaffold in ("react", "notepad", "verify"):
        assert {(a.base, a.thinking) for a in agents if a.adapter is None and a.scaffold == scaffold} == plain
    assert all(a.scaffold == "react" for a in agents if a.adapter)
