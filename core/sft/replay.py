"""Replay paths in an environment to make fine-tuning trajectories, inside an environment venv.

    python -m core.sft.replay --tasks $DATA_ROOT/catalogs/scienceworld.parquet --env scienceworld \
        --extra eto.jsonl --exclude-probes $DATA_ROOT/shared/configs/probes/scienceworld/*.jsonl \
        --min-gold 30 --max-gold 100 --cap-per-type 20 --failure-share 0.4 --out trajectories.jsonl

The paths are the gold paths of the catalog's train tasks (kept by gold length and capped per task type), plus the
paths in the --extra files (core.sft.eto). Each is replayed from reset to record what the agent sees before each
action. A path is dropped if its task is not in the train split, if a probe was built from its task (--exclude-probes:
the fine-tuned agents must not have seen the probe items), if the environment rejects one of its actions, or if it
ends below full score.

For --failure-share of the paths, chosen at random, a second trajectory is made with one failing action injected, as
the recovery probe does (core.probes.recovery): at a step t, an action with the same verb as the gold action but
another object, which the environment accepts without saying it failed and which leaves the score unchanged. The
path then goes on with the gold action of step t. The second trajectory is kept only if it still ends at full score.
Its failing step is marked `failure`, so no loss is computed on it, and the step after it `recovery`.

Paths already in --out are skipped, so the command resumes.
"""

import argparse
import json
import multiprocessing
import random
from collections import Counter

from core import store
from core.env import Environment, StepResult, load_environment
from core.probes.recovery import REJECTED
from core.schema import SftSource, SftTrajectory, TaskRow, from_record
from core.suites import select


def play(env: Environment, task_id: str, actions: list[str]) -> tuple[list[dict], list[StepResult]]:
    """Step through actions from reset until the episode ends. Returns the steps (observation before each action and
    the action) and the environment's result for each."""
    obs = env.reset(task_id)
    steps, results = [], []
    for action in actions:
        result = env.step(action)
        steps.append({"observation": obs, "action": action})
        results.append(result)
        obs = result.observation
        if result.done:
            break
    return steps, results


def inject_failure(
    env: Environment, task_id: str, actions: list[str], results: list[StepResult], rng: random.Random, tries: int
) -> tuple[list[dict], int] | None:
    """The steps of the path with one failing action injected, and the step it is at; None if no step allows one."""
    if len(actions) < 3:
        return None
    for t in rng.sample(range(1, len(actions) - 1), min(tries, len(actions) - 2)):
        verb = actions[t].split()[0]
        wrong = sorted(v for v in (results[t - 1].valid_actions or []) if v.split()[0] == verb and v != actions[t])
        if not wrong:
            continue
        failing = rng.choice(wrong)
        steps, new_results = play(env, task_id, actions[:t] + [failing] + actions[t:])
        if len(new_results) <= t:
            continue
        reply = new_results[t]
        silent = not any(k in reply.observation.lower() for k in REJECTED)
        harmless = reply.valid and not reply.done and reply.score == results[t - 1].score
        if silent and harmless and len(steps) == len(actions) + 1 and new_results[-1].score >= 1.0:
            return steps, t
    return None


def build(
    env: Environment,
    task: TaskRow,
    source: SftSource,
    failure: bool,
    rng: random.Random,
    tries: int,
) -> tuple[list[SftTrajectory], str | None]:
    """The trajectory of one path, and the one with an injected failure when `failure`; or why the path was dropped."""
    steps, results = play(env, task.task_id, source.actions)
    if not all(r.valid for r in results):
        return [], "the environment rejected an action"
    if results[-1].score < 1.0:
        return [], "the path ends below full score"
    templates = env.action_templates()
    for i, step in enumerate(steps):
        step.update(thought=source.thoughts[i] if i < len(source.thoughts) else None, kind="normal")
    clean = SftTrajectory(
        source.trajectory_id, source.source, task.task_id, env.task_text, templates, steps, results[-1].score
    )
    if not failure:
        return [clean], None
    actions = [s["action"] for s in steps]
    injected = inject_failure(env, task.task_id, actions, results, rng, tries)
    if injected is None:
        return [clean], None
    failed_steps, t = injected
    thoughts = [s["thought"] for s in steps]
    for i, step in enumerate(failed_steps):
        if i < t:
            step.update(thought=thoughts[i], kind="normal")
        elif i == t:
            step.update(thought=None, kind="failure")
        elif i == t + 1:
            step.update(thought=None, kind="recovery")  # a thought that notices the failure is written later
        else:
            step.update(thought=thoughts[i - 1], kind="normal")
    with_failure = SftTrajectory(
        f"{source.trajectory_id}/failure-{t}",
        source.source,
        task.task_id,
        env.task_text,
        templates,
        failed_steps,
        1.0,
        meta={"clean_trajectory_id": source.trajectory_id, "failing_action": failed_steps[t]["action"]},
    )
    return [clean, with_failure], None


def probe_task_ids(paths: list[str]) -> set[str]:
    """The tasks the probe items in these JSONL files were built from."""
    return {r["source_task_id"] for path in paths for r in store.read(path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="the task catalog Parquet file")
    ap.add_argument("--env", required=True)
    ap.add_argument("--env-settings", default="{}", help="JSON passed to the adapter; use the run configs' settings")
    ap.add_argument("--out", required=True, help="JSONL file of trajectories")
    ap.add_argument("--extra", nargs="*", default=[], help="JSONL files of more paths to replay (core.sft.eto)")
    ap.add_argument("--exclude-probes", nargs="*", default=[], help="probe item files whose tasks to leave out")
    ap.add_argument("--min-gold", type=int, default=30)
    ap.add_argument("--max-gold", type=int, default=100, help="the environment's step limit; longer paths cannot end")
    ap.add_argument("--cap-per-type", type=int, default=20, help="most gold paths per task type")
    ap.add_argument("--failure-share", type=float, default=0.4, help="share of paths that get an injected failure")
    ap.add_argument("--tries", type=int, default=5, help="steps tried for the injected failure")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="processes, each with its own environment")
    args = ap.parse_args()

    catalog = store.read_parquet(args.tasks)
    tasks = {r["task_id"]: from_record(TaskRow, r) for r in catalog}
    gold = select(
        catalog, "train", min_gold=args.min_gold, max_gold=args.max_gold, cap_per_type=args.cap_per_type, seed=args.seed
    )
    sources = [SftSource(f"gold/{t['task_id']}", "gold", t["task_id"], json.loads(t["gold_actions"]), []) for t in gold]
    for path in args.extra:
        sources += [from_record(SftSource, r) for r in store.read(path)]
    excluded = probe_task_ids(args.exclude_probes)
    done = {r["trajectory_id"] for r in store.read(args.out)}

    counts, jobs = Counter(), []
    for source in sources:
        task = tasks.get(source.task_id)
        if source.trajectory_id in done:
            counts["already in --out"] += 1
        elif task is None or task.split != "train":
            counts["the task is not in the train split"] += 1
        elif source.task_id in excluded:
            counts["a probe was built from the task"] += 1
        else:
            jobs.append((task, source, args.failure_share, args.tries, args.seed))
    print(f"{len(sources)} paths, {len(jobs)} to replay with {args.workers} workers", flush=True)

    settings = (args.env, json.loads(args.env_settings))
    with multiprocessing.Pool(args.workers, initializer=_start_worker, initargs=settings) as pool:
        for n, (trajectories, dropped) in enumerate(pool.imap_unordered(_replay_job, jobs), 1):
            if dropped:
                counts[dropped] += 1
            else:
                store.append(args.out, trajectories)  # both versions in one write, so a resumed run never has one alone
                counts["kept"] += 1
                counts["with an injected failure"] += len(trajectories) - 1
            if n % 100 == 0:
                print(f"{n} of {len(jobs)} replayed: {dict(counts)}", flush=True)
    print(f"{len(sources)} paths: {dict(counts)}; trajectories in {args.out}")


_worker: dict = {}


def _start_worker(env_name: str, env_settings: dict) -> None:
    """Start one environment in each worker process; it is reset for every path."""
    _worker["env"] = load_environment(env_name, env_settings)


def _replay_job(job: tuple) -> tuple[list[SftTrajectory], str | None]:
    task, source, failure_share, tries, seed = job
    rng = random.Random(f"{seed}/{source.trajectory_id}")  # the same choices whatever order paths come in
    return build(_worker["env"], task, source, rng.random() < failure_share, rng, tries)


if __name__ == "__main__":
    main()
