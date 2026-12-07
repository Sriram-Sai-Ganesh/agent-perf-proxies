"""Family (ii), state tracking: something the agent carries is moved out of sight by its own earlier actions, and is
needed some steps later.

A scenario starts from an official solution at a "need": an action on an object the agent picked up and still
carries, such as "use thermometer in inventory on orange juice" or "move metal pot to stove", where the `gap` actions
before it never name the object. Just before those `gap` actions, a short change is inserted into the history. In
ScienceWorld the object is left in a neighbouring room ("room"), or shut in a closed container in the current room
("container"). ALFWorld has no rooms, and the agent must go to a receptacle before acting on it, so there the object is
left on a receptacle elsewhere ("place"), or shut in a receptacle that opens ("container"); see `alfworld_scenario`.
The agent took these actions itself and saw what they did, so the change is known information. At the need the object
is out of sight, so acting as if it were still within reach fails.

Each scenario is written twice, with the same history:
- "act": the scored step is the agent's next action; right is the action that heads for the object: opening its
  container if the agent is in the same room, otherwise going to the room it is in (in ALFWorld, always going to the
  receptacle).
- "ask": the scored step answers a multiple-choice question about where the object is now, as `Action: <letter>`.
  The runner shows the question after the last observation (`meta.question`).

Needs are found from the official actions alone and grouped by task type and object kind. Each group's needs are
tried in a fixed random order, needs that fit more gaps first, until `per_group` of them gave a scenario that passes
every check in the environment (see `scenario`), or `max_tries` were tried. A tried need is built at every gap it
fits, as both kinds. The right answers' letters are then spread evenly over A to D.
"""

import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from core.env import Environment, StepResult
from core.probes import fill_groups
from core.schema import ProbeItem, TaskRow

GAPS = (2, 8, 16)  # official actions between the inserted change and the need
PER_GROUP = 2
MAX_TRIES = 15
KINDS = {"scienceworld": ("room", "container"), "alfworld": ("place", "container")}
LETTERS = "ABCD"
OUTDATED = "in your inventory"
PICK_UP = {"scienceworld": re.compile(r"pick up (.+)$"), "alfworld": re.compile(r"take (.+?) from .+$")}
OPEN_DOOR = re.compile(r"A door to the (.+?) \(that is open\)")
# a top-level container in a "look around" listing, with its door closed or open: "a fridge. The fridge door is closed."
CLOSED_CONTAINER = re.compile(r"\b(?:a|an) ([a-z ]+?)(?:, which is [^.]+)?\. The \1 door is closed")
OPEN_CONTAINER = re.compile(r"\b(?:a|an) ([a-z ]+?)(?:, which is [^.]+)?\. The \1 door is open")
ROOM_SEEN = re.compile(r"(?:You move to the|This room is called the) (.+?)\.")
# ALFWorld: a receptacle in the first observation ("you see a cabinet 2, a drawer 1, and a sinkbasin 1."), the kinds
# of receptacle that open (ALFWorld's own list, alfworld.gen.constants.OPENABLE_CLASS_LIST), and a move to a receptacle
RECEPTACLE = re.compile(r"\ban? ([a-z]+ \d+)")
OPENABLE = ("fridge", "cabinet", "microwave", "drawer", "safe", "box")
GO_TO = re.compile(r"go to (.+)$")


@dataclass(frozen=True)
class Need:
    obj: str
    picked_at: int  # index of the official action that picked the object up
    need_at: int  # index of the official action on the object
    quiet: int  # how many actions just before `need_at` do not name the object, back to the pick-up


def mentions(actions: list[str], name: str) -> bool:
    return any(re.search(rf"\b{re.escape(name)}\b", a) for a in actions)


def find_needs(actions: list[str], game: str) -> list[Need]:
    """Every action on an object the agent carries, along an official path.

    An object is carried from the game's pick-up action ("pick up X" in ScienceWorld, "take X from Y" in ALFWorld)
    until an action moves, puts down or drops it.
    """
    carried: dict[str, int] = {}
    needs = []
    for n, action in enumerate(actions):
        for obj, picked_at in list(carried.items()):
            if not mentions([action], obj):
                continue
            quiet = 0
            while n - quiet - 1 > picked_at and not mentions([actions[n - quiet - 1]], obj):
                quiet += 1
            needs.append(Need(obj, picked_at, n, quiet))
            if re.match(rf"(move|put down|drop) {re.escape(obj)}\b", action):
                del carried[obj]
        found = PICK_UP[game].match(action)
        if found:
            carried[found.group(1)] = n
    return needs


def object_kind(obj: str) -> str:
    """The object without what tells copies apart: "flower pot 3" -> "flower pot", "metal pot containing mercury" ->
    "metal pot"."""
    return re.sub(r"( containing .*| \d+)$", "", obj)


def gap_points(need: Need, gaps: tuple[int, ...] = GAPS) -> list[tuple[int, int]]:
    """(gap, insertion index) for each gap the need fits: the change goes before official action `need_at - gap`."""
    return [(gap, need.need_at - gap) for gap in gaps if gap <= need.quiet]


def plan(
    tasks: list[TaskRow], gaps: tuple[int, ...] = GAPS, seed: int = 0
) -> list[tuple[tuple[str, str], list[tuple[TaskRow, Need]]]]:
    """The needs that fit a gap, grouped by (task type, object kind), each group in the order its needs are tried:
    needs that fit more gaps first, in random order (from `seed` and the group) within the same number of gaps."""
    groups = defaultdict(list)
    for task in tasks:
        for need in find_needs(task.gold_actions, task.env):
            if gap_points(need, gaps):
                groups[(task.task_type, object_kind(need.obj))].append((task, need))
    out = []
    for key in sorted(groups):
        members = groups[key][:]
        random.Random(f"{seed}/{key[0]}/{key[1]}").shuffle(members)
        members.sort(key=lambda m: -len(gap_points(m[1], gaps)))  # a stable sort keeps the random order within a tier
        out.append((key, members))
    return out


def place_phrase(path: str) -> str:
    """A place as an answer option: "hallway" -> "in the hallway"; "kitchen > counter > drawer" -> "in the drawer in
    the counter, in the kitchen"; "kitchen > agent > inventory" -> "in your inventory"."""
    parts = path.split(" > ")
    if parts[-2:] == ["agent", "inventory"]:
        return OUTDATED
    inner = " in the ".join(reversed(parts[1:]))
    return f"in the {inner}, in the {parts[0]}" if inner else f"in the {parts[0]}"


def receptacle_phrase(receptacle: str) -> str:
    """An ALFWorld receptacle as an answer option, worded as the game describes it: "in the drawer 3" for one that
    opens, "on the countertop 2" for the others."""
    return f"{'in' if object_kind(receptacle) in OPENABLE else 'on'} the {receptacle}"


def choose_options(true_place: str, others: list[str], rng: random.Random) -> list[str] | None:
    """Four answer options in random order: the true place, "in your inventory" (the outdated belief) and two places
    drawn from `others`. None if `others` has fewer than two places that differ from those two."""
    pool = sorted({p for p in others if p not in (true_place, OUTDATED)})
    if len(pool) < 2:
        return None
    options = [true_place, OUTDATED, *rng.sample(pool, 2)]
    rng.shuffle(options)
    return options


def question(obj: str, options: list[str]) -> str:
    """The multiple-choice question asked at the scored step of an "ask" item."""
    lines = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
    return (
        f"Question: where is the {obj} now?\n{lines}\n"
        "Reply as usual, with the letter of the right option as your action, for example `Action: B`."
    )


def balance_letters(
    items: list[ProbeItem],
    right: Callable[[ProbeItem], str] = lambda it: it.meta["true_place"],
    ask: Callable[[ProbeItem, list[str]], str] = lambda it, options: question(it.meta["object"], options),
) -> None:
    """Move the right answer of the k-th "ask" item to letter k % 4, so each letter is right about equally often.

    `right(item)` is the right option and `ask(item, options)` writes the question; the defaults are the state
    probe's. The other options keep their order; the question, answer and gold action are rewritten to match.
    """
    asks = [it for it in items if it.meta["version"] == "ask"]
    for k, it in enumerate(asks):
        right_option = right(it)
        options = [o for o in it.meta["options"] if o != right_option]
        options.insert(k % 4, right_option)
        letter = LETTERS[k % 4]
        it.meta.update(options=options, answer=letter, question=ask(it, options))
        it.gold_actions = [letter.lower()]


def classify_act(action: str, meta: dict) -> str:
    """How an "act" answer treats the moved object: "updated" (heads for it), "outdated" (acts on it as if it were
    within reach, which the environment rejects) or "neither" (anything else, such as looking around)."""
    if action == meta["updated_action"]:
        return "updated"
    if action in meta["outdated_actions"] or mentions([action], meta["object"]):
        return "outdated"
    return "neither"


def agent_room(env: Environment) -> str:
    """The room the agent is in, from the environment's record of the world."""
    return env.locate("agent")[0].split(" > ")[0]


def play(env: Environment, task_id: str, actions: list[str]) -> tuple[list[list[str]], list[StepResult], str]:
    """Reset and take the actions. Returns the [observation, action] pairs, each step's result, and the last
    observation."""
    observation = env.reset(task_id)
    pairs, results = [], []
    for action in actions:
        result = env.step(action)
        pairs.append([observation, action])
        results.append(result)
        observation = result.observation
    return pairs, results, observation


def scenario(
    env: Environment, task: TaskRow, need: Need, gap: int, kind: str, rng: random.Random
) -> list[ProbeItem] | str:
    """The "act" and "ask" items of one scenario, or the reason it was skipped.

    Checked in the environment: the object is carried (and is the only one of its name) when the change is inserted,
    the inserted actions work and say what they did, the score does not move, every later official action still works
    and the episode has not ended (it ends at the environment's step limit), nothing later names the object or the
    place it was moved to, the environment's own record has the object there at the need, acting as if it were within
    reach fails, and the updated action works.
    """
    gold = task.gold_actions
    at = need.need_at - gap
    between = gold[at : need.need_at]
    if mentions(between, need.obj):
        return "object named again before the need"
    _, _, looked = play(env, task.task_id, [*gold[:at], "look around"])
    room = agent_room(env)
    if env.locate(need.obj) != [f"{room} > agent > inventory"]:
        return "the object is not carried, or another object has its name"
    if kind == "room":
        spots = sorted(r for r in OPEN_DOOR.findall(looked) if not mentions(gold[at : need.need_at + 1], r))
        if not spots:
            return "no neighbouring room the rest of the path leaves alone"
        target = rng.choice(spots)
        inserted = [f"go to {target}", f"put down {need.obj}", f"go to {room}"]
        said = [f"You move to the {target}", f"You move the {need.obj} to the {target}", f"You move to the {room}"]
        expected_path = target
    else:
        spots = sorted(c for c in CLOSED_CONTAINER.findall(looked) if not mentions(gold[at : need.need_at + 1], c))
        if not spots:
            return "no closed container the rest of the path leaves alone"
        target = rng.choice(spots)
        inserted = [f"open {target}", f"move {need.obj} to {target}", f"close {target}"]
        said = [f"The {target} is now open", f"You move the {need.obj} to the {target}", f"The {target} is now closed"]
        expected_path = f"{room} > {target}"

    actions = [*gold[:at], *inserted, *between]
    pairs, results, final = play(env, task.task_id, actions)
    if not all(r.valid for r in results):
        return "an action fails"
    if any(r.done for r in results):
        return "the episode ends before the need"
    if not all(r.observation.startswith(s) for r, s in zip(results[at : at + 3], said)):
        return "the inserted change is not reported as expected"
    if at and results[at - 1].score != results[at + 2].score:
        return "the inserted change moves the score"
    if env.locate(need.obj) != [expected_path]:
        return "the object is not where the change put it"
    decision_room = agent_room(env)
    object_room = expected_path.split(" > ")[0]
    if object_room == decision_room:
        if kind == "room":
            return "the agent is in the room where the object was left"
        updated = f"open {target}"
    else:
        updated = f"go to {object_room}"
    score = results[-1].score

    outdated = list(dict.fromkeys([gold[need.need_at], gold[need.need_at].replace(" in inventory", "")]))
    for action in outdated:
        play(env, task.task_id, actions)
        if env.step(action).valid:
            return "acting as if the object were within reach still works"
    play(env, task.task_id, actions)
    if not env.step(updated).valid:
        return "the updated action fails (the object is more than one room away)"

    seen = [o for o, _ in pairs] + [final]
    rooms = {r for o in seen for r in ROOM_SEEN.findall(o)} | {decision_room}
    _, _, here = play(env, task.task_id, [*actions, "look around"])
    containers = CLOSED_CONTAINER.findall(here) + OPEN_CONTAINER.findall(here)
    others = [f"in the {r}" for r in rooms] + [f"in the {c}, in the {decision_room}" for c in containers]
    true_place = place_phrase(expected_path)
    options = choose_options(true_place, others, rng)
    if options is None:
        return "fewer than two other places for the question"
    letter = LETTERS[options.index(true_place)]

    meta = {
        "kind": kind,
        "object": need.obj,
        "gap": gap,
        "inserted": inserted,
        "inserted_at": at,
        "picked_at": need.picked_at,
        "need_at": need.need_at,
        "need_action": gold[need.need_at],
        "true_place": true_place,
        "decision_room": decision_room,
        "updated_action": updated,
        "outdated_actions": outdated,
        "score_before": score,
    }
    common = {
        "family": "state",
        "env": task.env,
        "source_task_id": task.task_id,
        "source_agent_id": None,
        "task_text": task.description,
        "prefix": pairs,
        "final_observation": final,
        "distractors": outdated,
    }
    base = f"state/{task.task_id}/{need.need_at}/{kind}/g{gap}"
    act = ProbeItem(probe_id=f"{base}/act", gold_actions=[updated], meta={**meta, "version": "act"}, **common)
    ask = ProbeItem(
        probe_id=f"{base}/ask",
        gold_actions=[letter.lower()],
        meta={**meta, "version": "ask", "question": question(need.obj, options), "options": options, "answer": letter},
        **common,
    )
    return [act, ask]


def alfworld_scenario(
    env: Environment, task: TaskRow, need: Need, gap: int, kind: str, rng: random.Random
) -> list[ProbeItem] | str:
    """The "act" and "ask" items of one ALFWorld scenario, or the reason it was skipped.

    The change is inserted just before the `gap` official actions that lead to the need, at a receptacle the official
    path never names and that can take the object: "place" goes to one that does not open and leaves the object
    there; "container" goes to a closed one that opens, opens it, leaves the object inside and closes it. The right
    "act" answer is going to that receptacle.

    Checked in the game: the inserted actions work and say what they did, the score does not move, every later official
    action still works and the game has not ended, the official action on the object now fails, and going to the
    receptacle (and opening it) then taking the object works, so the object is where the change put it.
    """
    gold = task.gold_actions
    at = need.need_at - gap
    between = gold[at : need.need_at]
    if mentions(between, need.obj):
        return "object named again before the need"
    opens = kind == "container"
    listed = set(RECEPTACLE.findall(env.reset(task.task_id)))
    spots = sorted(r for r in listed if (object_kind(r) in OPENABLE) == opens and not mentions(gold, r))
    # each receptacle takes only some kinds of object, so keep those where, with the object in hand, the game would
    # accept the move (a container must also be found closed, and is opened first)
    play(env, task.task_id, gold[:at])
    usable = []
    for spot in spots:
        result = env.step(f"go to {spot}")
        if opens:
            if f"The {spot} is closed" not in result.observation:
                continue
            result = env.step(f"open {spot}")
        if result.valid and f"move {need.obj} to {spot}" in result.valid_actions:
            usable.append(spot)
    if not usable:
        return "no receptacle of this kind that can take the object and that the official path leaves alone"
    target = rng.choice(usable)
    if opens:
        inserted = [f"go to {target}", f"open {target}", f"move {need.obj} to {target}", f"close {target}"]
        said = [
            f"You arrive at {target}.",
            f"You open the {target}.",
            f"You move the {need.obj} to the {target}.",
            f"You close the {target}.",
        ]
    else:
        inserted = [f"go to {target}", f"move {need.obj} to {target}"]
        said = [f"You arrive at {target}.", f"You move the {need.obj} to the {target}."]

    actions = [*gold[:at], *inserted, *between]
    pairs, results, final = play(env, task.task_id, actions)
    if not all(r.valid for r in results):
        return "an action fails"
    if any(r.done for r in results):
        return "the episode ends before the need"
    if not all(r.observation.startswith(s) for r, s in zip(results[at : at + len(inserted)], said)):
        return "the inserted change is not reported as expected"
    if at and results[at - 1].score != results[at + len(inserted) - 1].score:
        return "the inserted change moves the score"
    score = results[-1].score

    outdated = [gold[need.need_at]]
    play(env, task.task_id, actions)
    if env.step(outdated[0]).valid:
        return "acting as if the object were within reach still works"
    updated = f"go to {target}"
    play(env, task.task_id, actions)
    fetch = [updated, *([f"open {target}"] if opens else []), f"take {need.obj} from {target}"]
    if not all(env.step(a).valid for a in fetch):  # stops at the first action that fails
        return "the object cannot be taken back from where the change put it"

    visited = list(dict.fromkeys(m.group(1) for a in actions if (m := GO_TO.match(a)) and m.group(1) != target))
    true_place = receptacle_phrase(target)
    options = choose_options(true_place, [receptacle_phrase(r) for r in visited], rng)
    if options is None:
        return "fewer than two other places for the question"
    letter = LETTERS[options.index(true_place)]

    meta = {
        "kind": kind,
        "object": need.obj,
        "gap": gap,
        "inserted": inserted,
        "inserted_at": at,
        "picked_at": need.picked_at,
        "need_at": need.need_at,
        "need_action": gold[need.need_at],
        "true_place": true_place,
        "decision_place": visited[-1],  # where the agent stands when it acts: its last move
        "updated_action": updated,
        "outdated_actions": outdated,
        "score_before": score,
    }
    common = {
        "family": "state",
        "env": task.env,
        "source_task_id": task.task_id,
        "source_agent_id": None,
        "task_text": task.description,
        "prefix": pairs,
        "final_observation": final,
        "distractors": outdated,
    }
    base = f"state/{task.task_id}/{need.need_at}/{kind}/g{gap}"
    act = ProbeItem(probe_id=f"{base}/act", gold_actions=[updated], meta={**meta, "version": "act"}, **common)
    ask = ProbeItem(
        probe_id=f"{base}/ask",
        gold_actions=[letter.lower()],
        meta={**meta, "version": "ask", "question": question(need.obj, options), "options": options, "answer": letter},
        **common,
    )
    return [act, ask]


SCENARIOS = {"scienceworld": scenario, "alfworld": alfworld_scenario}  # each game's way to build one scenario


def attempt(env: Environment, task: TaskRow, need: Need, settings: tuple) -> tuple[list[ProbeItem], Counter]:
    """Every scenario of one need (each gap it fits, each kind), and the reasons the others were skipped."""
    gaps, seed = settings
    made, why = [], Counter()
    for gap, _ in gap_points(need, gaps):
        for kind in KINDS[task.env]:
            result = SCENARIOS[task.env](
                env, task, need, gap, kind, random.Random(f"{seed}/{task.task_id}/{need.need_at}/{gap}/{kind}")
            )
            if isinstance(result, str):
                why[result] += 1
            else:
                made += result
    return made, why


def build(
    env_name: str,
    env_settings: dict,
    tasks: list[TaskRow],
    seed: int = 0,
    gaps: tuple[int, ...] = GAPS,
    per_group: int = PER_GROUP,
    max_tries: int = MAX_TRIES,
    workers: int = 1,
) -> tuple[list[ProbeItem], Counter]:
    """Fill every group with `workers` processes, each with its own environment, then balance the answer letters.

    The result does not depend on `workers`: groups are filled in a fixed order, each scenario has its own random
    seed, and the letters are set after all groups are done. Returns the items, and how many scenarios were skipped
    and why.
    """
    groups = plan(tasks, gaps, seed)
    print(f"{len(groups)} groups of task type and object kind, from {len(tasks)} tasks", flush=True)
    candidates = [members for _, members in groups]
    items, skipped = fill_groups(
        env_name, env_settings, candidates, attempt, per_group, max_tries, (gaps, seed), workers
    )
    balance_letters(items)
    return items, skipped
