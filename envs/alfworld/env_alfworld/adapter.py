"""ALFWorld adapter. One TextWorld game loaded at a time, from the game files alfworld-download puts in $ALFWORLD_DATA."""

import glob
import multiprocessing as mp
import re
from itertools import pairwise

from alfworld.agents.environment.alfred_tw_env import TASK_TYPES, AlfredDemangler
from alfworld.info import ALFWORLD_DATA
from textworld import EnvInfos, GameState
from textworld.envs import PddlEnv

from core.env import StepResult
from core.schema import TaskRow

# our split names, and the ALFWorld data folder each one reads
SPLITS = {"train": "train", "dev": "valid_seen", "test": "valid_unseen"}
REJECTED = "Nothing happens."
# the receptacle an action works on: "take O from R", "move O to R", "heat/cool/clean O with R", "open R", "close R"
RECEPTACLE = re.compile(r"^(?:take .+ from|move .+ to|(?:heat|cool|clean) .+ with|open|close) (.+)$")
# every command the six task types need; OBJ is the placeholder the shared ReAct prompt explains
TEMPLATES = [
    "go to OBJ",
    "open OBJ",
    "close OBJ",
    "take OBJ from OBJ",
    "move OBJ to OBJ",
    "examine OBJ",
    "use OBJ",
    "heat OBJ with OBJ",
    "cool OBJ with OBJ",
    "clean OBJ with OBJ",
    "inventory",
    "look",
]


class ALFWorld:
    name = "alfworld"

    def __init__(self):
        # one game per trial folder: $ALFWORLD_DATA/json_2.1.1/<split>/<task folder>/<trial id>/game.tw-pddl
        files = glob.glob(f"{ALFWORLD_DATA}/json_2.1.1/*/*/*/game.tw-pddl")
        if not files:
            raise SystemExit(f"no ALFWorld games under {ALFWORLD_DATA}; fetch them with alfworld-download")
        self.games = {path.split("/")[-2]: path for path in files}
        # AlfredDemangler turns the game's internal ids into names like "apple 1"
        self.env = AlfredDemangler(PddlEnv(EnvInfos(won=True, admissible_commands=True)))
        self.task_text = ""

    def catalog(self, splits=("train", "dev", "test"), task_types=None, max_per_split=None, workers=1) -> list[TaskRow]:
        """One row per game, in sorted trial order within each task type and split. The rows are built by `workers`
        processes, each loading its own games, and come back in that order, so the result does not depend on `workers`.
        """
        jobs = []
        for task_type in task_types or TASK_TYPES.values():
            for split in splits:
                trials = sorted(t for t, path in self.games.items() if f"/{SPLITS[split]}/{task_type}-" in path)
                jobs += [(f"alfworld/{task_type}/{t}", split) for t in trials[:max_per_split]]
        rows = []
        with mp.get_context("fork").Pool(workers, initializer=_init_worker) as pool:
            for row in pool.imap(_catalog_row, jobs):
                rows.append(row)
                if len(rows) % 100 == 0 or len(rows) == len(jobs):
                    print(f"{len(rows)}/{len(jobs)} games done", flush=True)
        return rows

    def reset(self, task_id: str) -> str:
        """The opening text is a banner, the room, and the task sentence, separated by blank lines."""
        _, observation, self.task_text = self._load(task_id)["feedback"].split("\n\n")
        return observation

    def step(self, action: str) -> StepResult:
        state, _, done = self.env.step(action)
        score = 1.0 if state["won"] else 0.0
        return StepResult(
            observation=state["feedback"],
            reward=score,  # the score changes once, on the winning step, which ends the episode
            score=score,
            done=done,
            valid=state["feedback"] != REJECTED,
            valid_actions=list(state["admissible_commands"]),
        )

    def gold_actions(self, task_id: str) -> list[str]:
        """The planner's shortest solution. It plans from the game's full state, so it knows where hidden objects are.

        Receptacles can share a spot, such as a coffee machine on a countertop, and arriving describes only the one
        named. The planner may go to one and then act on another at the same spot, taking an object the text never
        showed, so each `go to` is rewritten to name the receptacle the next action works on.
        """
        self.env.request_infos.policy_commands = True  # planning takes seconds, so only for this load
        plan = list(self._load(task_id)["policy_commands"])
        self.env.request_infos.policy_commands = False
        for i, (action, following) in enumerate(pairwise(plan)):
            used = RECEPTACLE.match(following)
            if action.startswith("go to ") and used:
                plan[i] = f"go to {used.group(1)}"
        return plan

    def action_templates(self) -> list[str]:
        return TEMPLATES

    def close(self) -> None:
        self.env.close()

    def _load(self, task_id: str) -> GameState:
        """Load and start the game of `task_id`, which is alfworld/<task type>/<trial id>."""
        _, _, trial = task_id.split("/")
        self.env.load(self.games[trial])
        return self.env.reset()


_worker: dict = {}  # the ALFWorld of one catalog process


def _init_worker() -> None:
    _worker["env"] = ALFWorld()


def _catalog_row(job: tuple[str, str]) -> TaskRow:
    """The catalog row of one game. Its official path is replayed and must win at its last step."""
    task_id, split = job
    env = _worker["env"]
    gold = env.gold_actions(task_id)
    env.reset(task_id)
    for action in gold:
        result = env.step(action)
    if not (result.score == 1.0 and result.done):
        raise RuntimeError(f"the official path of {task_id} does not win")
    _, task_type, trial = task_id.split("/")
    return TaskRow(
        task_id=task_id,
        env="alfworld",
        task_type=task_type,
        variation=trial,
        split=split,
        gold_len=len(gold),
        gold_actions=gold,
        description=env.task_text,
    )


def make(**settings) -> ALFWorld:
    return ALFWorld(**settings)
