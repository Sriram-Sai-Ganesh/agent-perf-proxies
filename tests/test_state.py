"""The parts of the state-tracking probe builder that do not need an environment, and how the runner shows a question."""

import random
from collections import Counter
from dataclasses import replace

from fakes import ChainEnv, ScriptedClient

from core.llm import Sampling
from core.probes import fill, recovery
from core.probes.state import (
    RECEPTACLE,
    Need,
    balance_letters,
    choose_options,
    classify_act,
    find_needs,
    gap_points,
    object_kind,
    place_phrase,
    plan,
    question,
    receptacle_phrase,
)
from core.runner import run_probe
from core.scaffolds.react import ReAct
from core.schema import ProbeItem, TaskRow


def test_find_needs_finds_every_action_on_a_carried_object_with_the_quiet_stretch_before_it():
    actions = [
        "pick up thermometer",  # 0
        "go to kitchen",
        "open fridge",
        "use thermometer in inventory on water",  # 3: two quiet actions before it
        "look around",
        "use thermometer in inventory on water",  # 5: one quiet action before it
        "move thermometer to counter",  # 6: no quiet action; no longer carried after it
        "focus on thermometer",  # not carried any more: not a need
        "focus on metal pot",  # never picked up: not a need
    ]
    assert find_needs(actions, "scienceworld") == [
        Need("thermometer", 0, 3, 2),
        Need("thermometer", 0, 5, 1),
        Need("thermometer", 0, 6, 0),
    ]


def test_alfworld_needs_run_from_take_until_the_object_is_moved():
    actions = [
        "go to countertop 2",
        "take egg 1 from countertop 2",  # 1
        "go to microwave 1",
        "heat egg 1 with microwave 1",  # 3: one quiet action before it
        "go to fridge 1",
        "open fridge 1",
        "move egg 1 to fridge 1",  # 6: two quiet actions before it; no longer carried after it
        "go to countertop 1",
        "take apple 1 from countertop 1",  # 8
        "go to fridge 1",
        "move apple 1 to fridge 1",  # 10
    ]
    assert find_needs(actions, "alfworld") == [
        Need("egg 1", 1, 3, 1),
        Need("egg 1", 1, 6, 2),
        Need("apple 1", 8, 10, 1),
    ]


def test_alfworld_receptacles_are_read_from_the_first_observation_and_worded_as_the_game_does():
    first = (
        "You are in the middle of a room. Looking quickly around you, you see a cabinet 10, a cabinet 1, "
        "an armchair 1, and a sinkbasin 1."
    )
    assert RECEPTACLE.findall(first) == ["cabinet 10", "cabinet 1", "armchair 1", "sinkbasin 1"]
    assert receptacle_phrase("drawer 3") == "in the drawer 3"  # it opens
    assert receptacle_phrase("countertop 2") == "on the countertop 2"


def test_gap_points_fit_inside_the_quiet_stretch():
    assert gap_points(Need("thermometer", 5, 30, 20), (2, 8, 16)) == [(2, 28), (8, 22), (16, 14)]
    assert gap_points(Need("thermometer", 5, 30, 8), (2, 8, 16)) == [(2, 28), (8, 22)]
    assert gap_points(Need("thermometer", 5, 7, 1), (2, 8, 16)) == []


def test_object_kind_drops_what_tells_copies_apart():
    assert object_kind("flower pot 3") == "flower pot"
    assert object_kind("metal pot containing liquid unknown substance d") == "metal pot"
    assert object_kind("thermometer") == "thermometer"


def task(task_id: str, task_type: str, actions: list[str]) -> TaskRow:
    return TaskRow(task_id, "scienceworld", task_type, "0", "train", len(actions), actions, "a task")


def quiet_path(obj: str, quiet: int) -> list[str]:
    return [f"pick up {obj}", *["look around"] * quiet, f"use {obj} in inventory on water"]


def test_plan_groups_needs_by_task_type_and_object_kind_trying_needs_that_fit_more_gaps_first():
    tasks = [
        task("t/boil/1", "boil", quiet_path("thermometer", 3)),  # fits gap 2 only
        task("t/boil/2", "boil", quiet_path("thermometer", 20)),  # fits gaps 2, 8 and 16
        task("t/boil/3", "boil", quiet_path("thermometer", 9)),  # fits gaps 2 and 8
        task("t/boil/4", "boil", quiet_path("flower pot 1", 3)),
        task("t/boil/5", "boil", quiet_path("flower pot 2", 3)),  # a copy of the same kind: same group
        task("t/melt/1", "melt", quiet_path("thermometer", 3)),  # another task type: its own group
        task("t/melt/2", "melt", quiet_path("thermometer", 1)),  # fits no gap: left out
    ]
    groups = dict(plan(tasks, (2, 8, 16), seed=0))
    assert set(groups) == {("boil", "thermometer"), ("boil", "flower pot"), ("melt", "thermometer")}
    assert [t.task_id for t, _ in groups[("boil", "thermometer")]] == ["t/boil/2", "t/boil/3", "t/boil/1"]
    assert {t.task_id for t, _ in groups[("boil", "flower pot")]} == {"t/boil/4", "t/boil/5"}
    assert [t.task_id for t, _ in groups[("melt", "thermometer")]] == ["t/melt/1"]
    assert plan(tasks, (2, 8, 16), seed=0) == plan(tasks, (2, 8, 16), seed=0)


def test_fill_tries_candidates_in_order_until_enough_gave_items_or_the_tries_run_out():
    candidates = [(task(f"t/x/{i}", "x", []), Need("o", 0, i, 2)) for i in range(6)]

    def attempt(t, need):  # needs 0, 2 and 3 fail; the others give one item
        if need.need_at in (0, 2, 3):
            return [], Counter({"failed": 1})
        return [f"item {need.need_at}"], Counter()

    assert fill(candidates, attempt, per_group=2, max_tries=6) == (["item 1", "item 4"], Counter({"failed": 3}))
    assert fill(candidates, attempt, per_group=2, max_tries=3) == (["item 1"], Counter({"failed": 2}))


def test_place_phrase():
    assert place_phrase("hallway") == "in the hallway"
    assert place_phrase("kitchen > fridge") == "in the fridge, in the kitchen"
    assert place_phrase("kitchen > counter > drawer") == "in the drawer in the counter, in the kitchen"
    assert place_phrase("kitchen > agent > inventory") == "in your inventory"


def test_choose_options_has_the_true_place_the_outdated_one_and_two_others():
    others = ["in the kitchen", "in the greenhouse", "in the outside", "in the hallway", "in your inventory"]
    options = choose_options("in the hallway", others, random.Random(0))
    assert len(options) == len(set(options)) == 4
    assert "in the hallway" in options and "in your inventory" in options
    assert choose_options("in the hallway", others, random.Random(0)) == options
    assert (
        choose_options("in the hallway", ["in the hallway", "in your inventory", "in the kitchen"], random.Random(0))
        is None
    )


def ask_item(i: int, options: list[str], true_place: str) -> ProbeItem:
    meta = {"version": "ask", "object": "thermometer", "true_place": true_place, "options": options}
    return ProbeItem(f"state/{i}/ask", "state", "chain", "t", None, "task", [], "obs", ["?"], meta=meta)


def test_balance_letters_puts_the_kth_right_answer_at_letter_k_mod_4_and_rewrites_the_question():
    options = ["in the kitchen", "in your inventory", "in the hallway", "in the outside"]
    items = [ask_item(i, options, "in the hallway") for i in range(5)]
    balance_letters(items)
    assert [it.meta["answer"] for it in items] == ["A", "B", "C", "D", "A"]
    for it in items:
        letter = it.meta["answer"]
        assert it.meta["options"]["ABCD".index(letter)] == "in the hallway" and it.gold_actions == [letter.lower()]
        assert f"{letter}. in the hallway" in it.meta["question"]
    assert items[0].meta["options"] == ["in the hallway", "in the kitchen", "in your inventory", "in the outside"]


def test_question_lists_the_options_by_letter():
    text = question("thermometer", ["in the hallway", "in your inventory", "in the kitchen", "in the outside"])
    assert text.startswith("Question: where is the thermometer now?")
    assert "B. in your inventory" in text and "Action: B" in text


def test_a_question_in_the_item_is_shown_after_the_observation_of_the_scored_step_only():
    env = ChainEnv()
    (item,) = recovery.build(env, env.catalog(("train",))[:1], per_task=1, rng=random.Random(0))
    asked = replace(item, meta={**item.meta, "question": "Question: which step are you at?"})
    rows = run_probe(ScriptedClient(), "a", False, ReAct(), env, asked, 0, Sampling(), "r", continuation=1)
    last_message = rows[0].prompt[-1]["content"]
    assert last_message.endswith("\n\nQuestion: which step are you at?") and "step" in last_message.split("\n\n")[0]
    assert "Question" not in rows[1].prompt[-1]["content"]  # the step after the scored one has no question
    (plain,) = run_probe(ScriptedClient(), "a", False, ReAct(), env, item, 0, Sampling(), "r")
    assert "Question" not in plain.prompt[-1]["content"]


def test_classify_act():
    meta = {
        "object": "thermometer",
        "updated_action": "go to hallway",
        "outdated_actions": ["use thermometer in inventory on water", "use thermometer on water"],
    }
    assert classify_act("go to hallway", meta) == "updated"
    assert classify_act("use thermometer on water", meta) == "outdated"
    assert classify_act("pick up thermometer", meta) == "outdated"  # assumes it is within reach
    assert classify_act("look around", meta) == "neither"
    assert classify_act("go to kitchen", meta) == "neither"
