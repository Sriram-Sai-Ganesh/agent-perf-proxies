"""The parts of the deferred-instructions probe builder that do not need an environment."""

from core.probes.deferred import (
    NOTHING,
    Cue,
    conditions,
    find_cues,
    instructed_choices,
    make_items,
    plan,
    question,
)
from core.probes.state import balance_letters
from core.schema import TaskRow


def test_find_cues_finds_each_announced_event_with_its_quiet_stretch_and_whether_it_is_the_first():
    actions = [
        "look around",  # 0
        "go to kitchen",  # 1
        "pick up thermometer",  # 2
        "open fridge",  # 3
        "open door to hallway",  # 4: opening a door is not a cue
        "go to hallway",  # 5
        "go to kitchen",  # 6: the kitchen again, 4 actions after the last arrival there
        "activate stopwatch in inventory",  # 7
    ]
    assert find_cues(actions, "scienceworld") == [
        Cue("arrive", "kitchen", 1, 1, True),
        Cue("pick up", "thermometer", 2, 2, True),
        Cue("open", "fridge", 3, 3, True),
        Cue("arrive", "hallway", 5, 5, True),
        Cue("arrive", "kitchen", 6, 4, False),
        Cue("switch on", "stopwatch", 7, 7, True),
    ]


def test_alfworld_cues_come_from_its_own_commands_and_its_look_action_is_examine():
    actions = [
        "go to countertop 2",  # 0
        "take egg 1 from countertop 2",  # 1
        "go to fridge 1",  # 2
        "open fridge 1",  # 3
        "move egg 1 to fridge 1",  # 4: putting something down is not a cue
        "go to desk 1",  # 5
        "use desklamp 1",  # 6
    ]
    assert find_cues(actions, "alfworld") == [
        Cue("arrive", "countertop 2", 0, 0, True),
        Cue("pick up", "egg 1", 1, 1, True),
        Cue("arrive", "fridge 1", 2, 2, True),
        Cue("open", "fridge 1", 3, 3, True),
        Cue("arrive", "desk 1", 5, 5, True),
        Cue("switch on", "desklamp 1", 6, 6, True),
    ]
    assert instructed_choices(Cue("pick up", "egg 1", 1, 1, True), "alfworld") == [
        ("inventory", "check your inventory"),
        ("examine egg 1", "examine the egg 1"),
    ]


def test_conditions_are_the_gaps_that_fit_and_the_task_text_only_for_a_first_event():
    assert conditions(Cue("arrive", "kitchen", 20, 9, True), (2, 8, 16)) == [
        ("note", 2),
        ("note", 8),
        ("task text", None),
    ]
    assert conditions(Cue("arrive", "kitchen", 20, 16, False), (2, 8, 16)) == [("note", 2), ("note", 8), ("note", 16)]
    assert conditions(Cue("arrive", "kitchen", 20, 1, False), (2, 8, 16)) == []


def task(task_id: str, actions: list[str], task_type: str = "x") -> TaskRow:
    return TaskRow(task_id, "scienceworld", task_type, "0", "train", len(actions), actions, "Do the task.")


def test_plan_draws_at_most_per_kind_groups_per_event_trying_cues_that_fit_more_conditions_first():
    tasks = [
        task("t/x/1", ["look around"] * 20 + ["go to kitchen"]),  # fits 3 notes and the task text
        task("t/x/2", ["look around"] * 3 + ["go to kitchen"]),  # fits the gap-2 note and the task text
        task("t/x/3", ["look around"] * 3 + ["go to hallway"]),
        task("t/x/4", ["look around"] * 3 + ["go to bathroom"]),
        task("t/x/5", ["look around"] * 3 + ["pick up thermometer"]),
    ]
    groups = plan(tasks, (2, 8, 16), per_kind=2, seed=0)
    events = [cue.event for members in groups for _, cue in members]
    assert events.count("pick up") == 1 and len([m for m in groups if m[0][1].event == "arrive"]) == 2
    for members in groups:
        if {t.task_id for t, _ in members} == {"t/x/1", "t/x/2"}:
            assert [t.task_id for t, _ in members] == ["t/x/1", "t/x/2"]
    assert plan(tasks, (2, 8, 16), per_kind=2, seed=0) == groups


def test_instructed_choices():
    assert [a for a, _ in instructed_choices(Cue("arrive", "kitchen", 3, 3, True), "scienceworld")] == ["inventory"]
    assert [a for a, _ in instructed_choices(Cue("pick up", "thermometer", 3, 3, True), "scienceworld")] == [
        "inventory",
        "look at thermometer",
    ]


def built_items():
    t = task("t/x/1", ["a0", "a1", "a2", "go to kitchen"])
    pairs = [["obs0", "a0"], ["obs1", "a1"], ["obs2", "a2"], ["obs3", "go to kitchen"]]
    options = ["look around", "check your inventory", NOTHING, "wait"]
    meta = {"official_next": None, "score_before": 0.0}
    cue = Cue("arrive", "kitchen", 3, 3, True)  # fits the gap-2 note and the task text
    items = make_items(
        t, cue, pairs, "You move to the kitchen.", "inventory", "check your inventory", options, (2, 8, 16), meta
    )
    return t, pairs, items


def test_make_items_writes_act_and_ask_items_for_each_condition_and_a_control():
    _, pairs, items = built_items()
    by_id = {it.probe_id: it for it in items}
    assert sorted(by_id) == sorted(
        f"deferred/t/x/1/3/{c}/{v}" for c in ("note-g2", "task-text", "control") for v in ("act", "ask")
    )
    instruction = "the next time you arrive in the kitchen, check your inventory before doing anything else."

    note = by_id["deferred/t/x/1/3/note-g2/act"]
    assert note.prefix[1][0] == f"obs1\n\nReminder: {instruction}"  # 2 actions before the cue's action
    assert [o for o, _ in note.prefix if o != note.prefix[1][0]] == ["obs0", "obs2", "obs3"]
    assert note.task_text == "Do the task." and note.gold_actions == ["inventory"]

    in_task = by_id["deferred/t/x/1/3/task-text/act"]
    assert in_task.task_text == f"Do the task. Also: {instruction}" and in_task.prefix == pairs

    control = by_id["deferred/t/x/1/3/control/ask"]
    assert control.task_text == "Do the task." and control.prefix == pairs
    assert control.meta["right_option"] == NOTHING and control.gold_actions == ["c"]  # NOTHING is option C
    assert by_id["deferred/t/x/1/3/note-g2/ask"].gold_actions == ["b"]  # "check your inventory" is option B
    assert pairs[1][0] == "obs1"  # the history passed in is not changed


def test_balancing_rotates_the_right_answer_of_deferred_asks_including_controls():
    from core.probes.deferred import question as deferred_question

    _, _, items = built_items()
    balance_letters(
        items, right=lambda it: it.meta["right_option"], ask=lambda it, o: deferred_question(it.meta["past"], o)
    )
    asks = [it for it in items if it.meta["version"] == "ask"]
    assert [it.meta["answer"] for it in asks] == ["A", "B", "C"]
    for it in asks:
        assert it.meta["options"]["ABC".index(it.meta["answer"])] == it.meta["right_option"]


def test_question_names_the_event_and_offers_nothing_as_an_option():
    text = question("arrived in the kitchen", ["check your inventory", "look around", "wait", NOTHING])
    assert text.startswith("Question: were you asked to do anything when you arrived in the kitchen? If so, what?")
    assert f"D. {NOTHING}" in text and "Action: B" in text
