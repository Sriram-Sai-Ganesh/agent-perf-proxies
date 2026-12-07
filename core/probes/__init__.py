"""Probe builders: each turns tasks (and, for compounding, an agent's own trajectories) into ProbeItems."""

import multiprocessing as mp
from collections import Counter
from collections.abc import Callable

from core.env import Environment, load_environment
from core.schema import ProbeItem, TaskRow


def walk(env: Environment, task: TaskRow, actions: list[str]) -> tuple[list[list[str]], str, float, list[str] | None]:
    """Step through actions from reset. Returns the prefix pairs, the final observation, the score, and valid actions."""
    obs = env.reset(task.task_id)
    pairs, score, valid = [], 0.0, None
    for a in actions:
        res = env.step(a)
        pairs.append([obs, a])
        obs, score, valid = res.observation, res.score, res.valid_actions
    return pairs, obs, score, valid


def fill(
    candidates: list,
    attempt: Callable[[TaskRow, object], tuple[list[ProbeItem], Counter]],
    per_group: int,
    max_tries: int,
) -> tuple[list[ProbeItem], Counter]:
    """Try the candidates, (task, situation) pairs, in order until `per_group` of them gave at least one item, or
    `max_tries` were tried.

    `attempt(task, situation)` returns the items made from one situation and the reasons its other items were
    skipped.
    """
    items, skipped, used = [], Counter(), 0
    for task, situation in candidates[:max_tries]:
        made, why = attempt(task, situation)
        items += made
        skipped += why
        used += bool(made)
        if used == per_group:
            break
    return items, skipped


_worker: dict = {}


def _init(env_name: str, env_settings: dict) -> None:
    _worker["env"] = load_environment(env_name, env_settings)


def _fill_group(job: tuple) -> tuple[list[ProbeItem], Counter]:
    attempt, candidates, per_group, max_tries, settings = job
    return fill(
        candidates, lambda task, situation: attempt(_worker["env"], task, situation, settings), per_group, max_tries
    )


def fill_groups(
    env_name: str,
    env_settings: dict,
    groups: list[list],
    attempt: Callable,
    per_group: int,
    max_tries: int,
    settings: tuple,
    workers: int = 1,
) -> tuple[list[ProbeItem], Counter]:
    """`fill` every group of candidates with `workers` processes, each with its own environment.

    `attempt(env, task, situation, settings)` must be a module-level function, so worker processes can find it. Groups
    are returned in order, so the result does not depend on `workers`.
    """
    jobs = [(attempt, candidates, per_group, max_tries, settings) for candidates in groups]
    items, skipped = [], Counter()
    with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(env_name, env_settings)) as pool:
        for i, (made, why) in enumerate(pool.imap(_fill_group, jobs), 1):
            items += made
            skipped += why
            print(f"{i}/{len(jobs)} groups done, {len(items)} items", flush=True)
    return items, skipped
