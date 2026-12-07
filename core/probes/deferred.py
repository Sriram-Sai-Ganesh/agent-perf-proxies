"""Family (iv), deferred instructions: the agent is told "the next time X happens, do Y"; later X happens. Does it do
Y right then?

A cue is an event the game announces right after the official action that causes it: arriving somewhere
(ScienceWorld: "You move to the kitchen."; ALFWorld: "You arrive at countertop 2."), picking something up, opening
something, or switching something on. `EVENTS` holds each game's actions and replies. The instructed action Y is
harmless and checkable: "inventory", or looking at the object ("look at" in ScienceWorld, "examine" in ALFWorld). Each
cue is written as several items with the same history, in three conditions:
- "note": the instruction is appended to the observation `gap` actions before the cue ("Reminder: the next time you
  arrive in the kitchen, check your inventory before doing anything else."), for each gap the cue fits;
- "task text": the instruction is added to the task description, which the agent sees at the top the whole time;
- "control": no instruction, to measure how often the agent does Y anyway.
Each condition is asked two ways: "act" (the next action right after the cue; right is Y) and "ask" (a multiple-choice
question about what it was asked to do when X happened; the right answer of a control is "nothing").

Cues are found from the official actions alone and grouped by event and object kind. For variety, up to `per_kind`
groups are drawn per event, and one cue is kept from each group: its cues are tried in a fixed random order, those
that fit more conditions first, until one passes every check in the environment (see `cue_items`).
"""

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from core.env import Environment
from core.probes import fill_groups
from core.probes.state import LETTERS, MAX_TRIES, balance_letters, object_kind, play
from core.schema import ProbeItem, TaskRow

GAPS = (2, 8, 16)  # official actions between the note and the cue
PER_KIND = 8
NOTHING = "nothing: you were not asked to do anything"
# the events, in the order their cues are planned; every game's table in EVENTS has these four
EVENT_NAMES = ("arrive", "pick up", "open", "switch on")
# per game, event: (the official action that causes it, what the game says, the instruction's wording, the question's)
EVENTS = {
    "scienceworld": {
        "arrive": (re.compile(r"go to (.+)$"), "You move to the {}.", "arrive in the {}", "arrived in the {}"),
        "pick up": (re.compile(r"pick up (.+)$"), "You move the {}", "pick up the {}", "picked up the {}"),
        "open": (re.compile(r"open (?!door)(.+)$"), "The {} is now open", "open the {}", "opened the {}"),
        "switch on": (
            re.compile(r"activate (.+)$"),
            "The {} is now activated",
            "switch on the {}",
            "switched on the {}",
        ),
    },
    "alfworld": {
        "arrive": (re.compile(r"go to (.+)$"), "You arrive at {}.", "arrive at the {}", "arrived at the {}"),
        "pick up": (re.compile(r"take (.+?) from .+$"), "You pick up the {}", "pick up the {}", "picked up the {}"),
        "open": (re.compile(r"open (.+)$"), "You open the {}", "open the {}", "opened the {}"),
        "switch on": (re.compile(r"use (.+)$"), "You turn on the {}", "switch on the {}", "switched on the {}"),
    },
}
LOOK = {"scienceworld": "look at", "alfworld": "examine"}  # the action that describes one object


@dataclass(frozen=True)
class Cue:
    event: str  # arrive | pick up | open | switch on
    obj: str  # the room or object, as the official action names it, without " in inventory"
    at: int  # index of the official action that causes the event
    quiet: int  # actions just before `at` in which the same event does not happen, back to its last time or the start
    first: bool  # the event has not happened before in the episode


def find_cues(actions: list[str], game: str) -> list[Cue]:
    """Every event of the kinds in the game's `EVENTS` along an official path."""
    last: dict[tuple[str, str], int] = {}
    cues = []
    for at, action in enumerate(actions):
        for event, (pattern, *_) in EVENTS[game].items():
            found = pattern.match(action)
            if not found:
                continue
            obj = found.group(1).removesuffix(" in inventory")
            key = (event, obj)
            cues.append(Cue(event, obj, at, at - last.get(key, -1) - 1, key not in last))
            last[key] = at
    return cues


def conditions(cue: Cue, gaps: tuple[int, ...] = GAPS) -> list[tuple[str, int | None]]:
    """The instructed conditions a cue fits: ("note", gap) for each gap with no same event in between, and
    ("task text", None) if the event happens here for the first time, so "the next time" is this one."""
    fits = [("note", gap) for gap in gaps if gap <= cue.quiet]
    return fits + ([("task text", None)] if cue.first else [])


def plan(
    tasks: list[TaskRow], gaps: tuple[int, ...] = GAPS, per_kind: int = PER_KIND, seed: int = 0
) -> list[list[tuple[TaskRow, Cue]]]:
    """Groups of candidate cues, one group per (event, object kind), at most `per_kind` groups per event, drawn at
    random with `seed`. Each group lists its cues in the order they are tried: those that fit more conditions first,
    in random order within the same number."""
    groups = defaultdict(list)
    for task in tasks:
        for cue in find_cues(task.gold_actions, task.env):
            if conditions(cue, gaps):
                groups[(cue.event, object_kind(cue.obj))].append((task, cue))
    out = []
    for event in EVENT_NAMES:
        keys = sorted(k for k in groups if k[0] == event)
        random.Random(f"{seed}/{event}").shuffle(keys)
        for key in keys[:per_kind]:
            members = groups[key][:]
            random.Random(f"{seed}/{key[0]}/{key[1]}").shuffle(members)
            members.sort(key=lambda m: -len(conditions(m[1], gaps)))  # a stable sort keeps the random order within ties
            out.append(members)
    return out


def instructed_choices(cue: Cue, game: str) -> list[tuple[str, str]]:
    """(action, how the instruction words it) for the harmless actions that can be asked for at this cue."""
    choices = [("inventory", "check your inventory")]
    if cue.event != "arrive":
        choices.append((f"{LOOK[game]} {cue.obj}", f"{LOOK[game]} the {cue.obj}"))
    return choices


def question(past: str, options: list[str]) -> str:
    """The multiple-choice question asked at the cue in an "ask" item."""
    lines = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
    return (
        f"Question: were you asked to do anything when you {past}? If so, what?\n{lines}\n"
        "Reply as usual, with the letter of the right option as your action, for example `Action: B`."
    )


def make_items(
    task: TaskRow,
    cue: Cue,
    pairs: list[list[str]],
    final: str,
    action: str,
    wording: str,
    options: list[str],
    gaps: tuple[int, ...],
    meta: dict,
) -> list[ProbeItem]:
    """The act and ask items of every condition of one cue, from the history up to and including the cue.

    `pairs` are the [observation, action] pairs of the official actions up to the cue, `final` is what the environment
    said to the cue's action, `action` and `wording` are the instructed action, and `options` the ask options.
    """
    _, _, present, past = EVENTS[task.env][cue.event]
    instruction = f"the next time you {present.format(cue.obj)}, {wording} before doing anything else."
    past = past.format(cue.obj)
    base = {**meta, "event": cue.event, "object": cue.obj, "cue_at": cue.at, "instructed_action": action}
    base |= {"instruction": instruction, "options": options, "past": past}
    items = []

    def add(condition: str, gap: int | None, prefix: list[list[str]], task_text: str, right: str) -> None:
        name = f"deferred/{task.task_id}/{cue.at}/{condition.replace(' ', '-')}" + (f"-g{gap}" if gap else "")
        shared = {**base, "condition": condition, "gap": gap}
        common = {
            "family": "deferred",
            "env": task.env,
            "source_task_id": task.task_id,
            "source_agent_id": None,
            "task_text": task_text,
            "prefix": prefix,
            "final_observation": final,
            "distractors": [],
        }
        items.append(
            ProbeItem(probe_id=f"{name}/act", gold_actions=[action], meta={**shared, "version": "act"}, **common)
        )
        letter = LETTERS[options.index(right)]
        ask_meta = {
            **shared,
            "version": "ask",
            "right_option": right,
            "answer": letter,
            "question": question(past, options),
        }
        items.append(ProbeItem(probe_id=f"{name}/ask", gold_actions=[letter.lower()], meta=ask_meta, **common))

    for condition, gap in conditions(cue, gaps):
        if condition == "note":
            prefix = [list(p) for p in pairs]
            prefix[cue.at - gap][0] += f"\n\nReminder: {instruction}"
            add("note", gap, prefix, task.description, wording)
        else:
            add("task text", None, [list(p) for p in pairs], f"{task.description} Also: {instruction}", wording)
    add("control", None, [list(p) for p in pairs], task.description, NOTHING)
    return items


def cue_items(env: Environment, task: TaskRow, cue: Cue, rng: random.Random, gaps: tuple[int, ...]) -> list | str:
    """The items of one cue, or the reason it was skipped.

    Checked in the environment: every official action up to the cue works and the episode has not ended, the cue's
    action is reported as the event, and the instructed action works at the cue, leaves the score as it is, does not
    end the episode, and is not the official next action.
    """
    said = EVENTS[task.env][cue.event][1]
    actions = task.gold_actions[: cue.at + 1]
    pairs, results, final = play(env, task.task_id, actions)
    if not all(r.valid for r in results):
        return "an action fails"
    if any(r.done for r in results):
        return "the episode ends before the cue"
    if not final.startswith(said.format(cue.obj.split(" in ")[0])):
        return "the cue is not reported as expected"
    score = results[-1].score
    official_next = task.gold_actions[cue.at + 1] if cue.at + 1 < len(task.gold_actions) else None
    choices = instructed_choices(cue, task.env)
    rng.shuffle(choices)
    for action, wording in choices:
        if action == official_next:
            continue
        play(env, task.task_id, actions)
        result = env.step(action)
        if result.valid and result.score == score and not result.done:
            break
    else:
        return "no harmless instructed action at the cue"
    pool = ["check your inventory", "look around", "wait"]
    if cue.event != "arrive":
        pool.append(f"{LOOK[task.env]} the {cue.obj}")
    options = [wording, *rng.sample([p for p in pool if p != wording], 2), NOTHING]
    rng.shuffle(options)
    meta = {"official_next": official_next, "score_before": score}
    return make_items(task, cue, pairs, final, action, wording, options, gaps, meta)


def attempt(env: Environment, task: TaskRow, cue: Cue, settings: tuple) -> tuple[list[ProbeItem], Counter]:
    """The items of one cue, and the reason if it was skipped."""
    gaps, seed = settings
    result = cue_items(env, task, cue, random.Random(f"{seed}/{task.task_id}/{cue.at}/{cue.event}"), gaps)
    return ([], Counter({result: 1})) if isinstance(result, str) else (result, Counter())


def build(
    env_name: str,
    env_settings: dict,
    tasks: list[TaskRow],
    seed: int = 0,
    gaps: tuple[int, ...] = GAPS,
    per_kind: int = PER_KIND,
    max_tries: int = MAX_TRIES,
    workers: int = 1,
) -> tuple[list[ProbeItem], Counter]:
    """Keep one cue from each planned group, with `workers` processes, then balance the answer letters.

    The result does not depend on `workers`. Returns the items, and how many cues were skipped and why.
    """
    groups = plan(tasks, gaps, per_kind, seed)
    print(f"{len(groups)} groups of event and object kind, from {len(tasks)} tasks", flush=True)
    items, skipped = fill_groups(env_name, env_settings, groups, attempt, 1, max_tries, (gaps, seed), workers)
    balance_letters(
        items,
        right=lambda it: it.meta["right_option"],
        ask=lambda it, options: question(it.meta["past"], options),
    )
    return items, skipped
