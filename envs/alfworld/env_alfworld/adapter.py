"""ALFWorld adapter. One TextWorld game loaded at a time, from the game files alfworld-download puts in $ALFWORLD_DATA."""

import glob
import json
import math
import multiprocessing as mp
import re
import signal
from itertools import pairwise
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from alfworld.agents.environment.alfred_tw_env import TASK_TYPES, AlfredDemangler
from alfworld.info import ALFWORLD_DATA
from textworld import EnvInfos, GameState
from textworld.envs import PddlEnv

from core.env import StepResult
from core.schema import TaskRow, from_record, to_record

# our split names, and the ALFWorld data folder each one reads
SPLITS = {"train": "train", "dev": "valid_seen", "test": "valid_unseen"}
REJECTED = "Nothing happens."
GAME_TIMEOUT = 300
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

    def catalog_jobs(self, splits, task_types, max_per_split):
        """List the games in catalog order."""
        jobs = []
        for task_type in task_types or TASK_TYPES.values():
            for split in splits:
                trials = sorted(t for t, path in self.games.items() if f"/{SPLITS[split]}/{task_type}-" in path)
                jobs += [(f"alfworld/{task_type}/{t}", split) for t in trials[:max_per_split]]
        return jobs

    def catalog(self, splits=("train", "dev", "test"), task_types=None, max_per_split=None, workers=1) -> list[TaskRow]:
        """Build all selected rows and return them in catalog order."""
        jobs = self.catalog_jobs(splits, task_types, max_per_split)
        rows = {}
        for job, outcome, _, detail, row in catalog_results(jobs, workers, GAME_TIMEOUT):
            if outcome != "completed":
                raise RuntimeError(f"{job[0]} ({job[1]}): {outcome}: {detail}")
            rows[job] = from_record(TaskRow, row)
        return [rows[job] for job in jobs]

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


def _write_game_result(job, result_path):
    # Slurm can terminate the catalog and its children with the same signal.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        env = ALFWorld()
        try:
            row = to_record(_catalog_row(env, job))
        finally:
            env.close()
    except Exception as error:  # noqa: BLE001 - report game failures and let other games finish
        result = (monotonic(), None, f"{type(error).__name__}: {error}")
    else:
        result = (monotonic(), row, "")
    result_path.write_text(json.dumps(result))


def catalog_results(jobs, workers, timeout):
    """Yield each game's outcome as its process exits or reaches its deadline."""
    if workers < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("workers and game timeout must be positive, and timeout must be finite")
    context = mp.get_context("fork")
    pending = iter(enumerate(jobs))
    running = {}
    with TemporaryDirectory(prefix="alfworld-games-") as folder:
        try:
            while True:
                while len(running) < workers:
                    next_job = next(pending, None)
                    if next_job is None:
                        break
                    index, job = next_job
                    result_path = Path(folder) / f"{index}.json"
                    process = context.Process(target=_write_game_result, args=(job, result_path))
                    started = monotonic()
                    process.start()
                    running[process.sentinel] = (process, job, result_path, started)
                if not running:
                    break
                deadline = min(started + timeout for _, _, _, started in running.values())
                exited = set(wait(running, timeout=max(0, deadline - monotonic())))
                for sentinel, (process, job, result_path, started) in list(running.items()):
                    elapsed = monotonic() - started
                    if sentinel in exited:
                        process.join()
                        if process.exitcode == 0:
                            finished, row, detail = json.loads(result_path.read_text())
                            elapsed = finished - started
                            outcome = "completed" if row is not None else "error"
                        else:
                            outcome, detail, row = "worker_exited", f"exit code {process.exitcode}", None
                    elif elapsed >= timeout:
                        process.kill()
                        process.join()
                        outcome, detail, row = "timeout", f"exceeded {timeout:g}s", None
                    else:
                        continue
                    if outcome == "completed" and elapsed > timeout:
                        outcome, detail, row = "timeout", f"exceeded {timeout:g}s", None
                    del running[sentinel]
                    process.close()
                    result_path.unlink(missing_ok=True)
                    yield job, outcome, elapsed, detail, row
        finally:
            for process, _, _, _ in running.values():
                if process.is_alive():
                    process.kill()
                process.join()
                process.close()


def _catalog_row(env: ALFWorld, job: tuple[str, str]) -> TaskRow:
    """The catalog row of one game. Its official path is replayed and must win at its last step."""
    task_id, split = job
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
