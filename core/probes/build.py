"""Build probe items, inside an environment venv.

    python -m core.probes.build recovery --tasks $DATA_ROOT/catalogs/scienceworld.parquet --out items.jsonl \
        --env scienceworld --split train --per-task 3 --max-tasks 60
    python -m core.probes.build compounding --tasks ... --out items.jsonl --env scienceworld --depths 0,2,5
    python -m core.probes.build state --tasks ... --out items.jsonl --env scienceworld --gaps 2,8,16 \
        --exclude-tasks $DATA_ROOT/shared/sft/chats_clean.jsonl --workers 6
    python -m core.probes.build deferred --tasks ... --out items.jsonl --env scienceworld --gaps 2,8,16 --per-kind 8 \
        --exclude-tasks $DATA_ROOT/shared/sft/chats_clean.jsonl --workers 6
"""

import argparse
import json
import random

from core import store
from core.env import load_environment
from core.probes import compounding, deferred, recovery, state
from core.schema import TaskRow, from_record
from core.suites import select


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["recovery", "compounding", "state", "deferred"])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--env-settings", default="{}", help="JSON passed to the adapter")
    ap.add_argument("--split", default="train")
    ap.add_argument("--min-gold", type=int, default=5)
    ap.add_argument("--max-tasks", type=int, default=None, help="cap per task type")
    ap.add_argument(
        "--exclude-tasks",
        nargs="*",
        default=[],
        help="JSONL files whose rows' task_id are left out, such as the SFT chats",
    )
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--after", type=int, default=0, help="recovery: gold steps after the failure")
    ap.add_argument("--depths", default="0,2,5")
    ap.add_argument(
        "--gaps",
        default="2,8,16",
        help="state and deferred: official steps between the change or note and the need or cue",
    )
    ap.add_argument("--per-group", type=int, default=state.PER_GROUP, help="state: needs kept per task type and object")
    ap.add_argument("--per-kind", type=int, default=deferred.PER_KIND, help="deferred: groups (one cue each) per event")
    ap.add_argument(
        "--max-tries", type=int, default=state.MAX_TRIES, help="state and deferred: candidates tried per group"
    )
    ap.add_argument(
        "--workers", type=int, default=1, help="state and deferred: processes, each with its own environment"
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    settings = json.loads(args.env_settings)
    excluded = {r["task_id"] for path in args.exclude_tasks for r in store.read(path)}
    catalog = [r for r in store.read_parquet(args.tasks) if r["task_id"] not in excluded]
    tasks = [
        from_record(TaskRow, r)
        for r in select(catalog, args.split, min_gold=args.min_gold, cap_per_type=args.max_tasks, seed=args.seed)
    ]
    if excluded:
        print(f"left out {len(excluded)} tasks named in {len(args.exclude_tasks)} files; {len(tasks)} tasks remain")
    if args.family in ("state", "deferred"):
        gaps = tuple(int(g) for g in args.gaps.split(","))
        if args.family == "state":
            items, skipped = state.build(
                args.env, settings, tasks, args.seed, gaps, args.per_group, args.max_tries, args.workers
            )
        else:
            items, skipped = deferred.build(
                args.env, settings, tasks, args.seed, gaps, args.per_kind, args.max_tries, args.workers
            )
        for reason, count in skipped.most_common():
            print(f"skipped {count}: {reason}")
    else:
        rng = random.Random(args.seed)
        env = load_environment(args.env, settings)
        if args.family == "recovery":
            items = recovery.build(env, tasks, args.per_task, rng, after=args.after)
        else:
            items = compounding.build(env, tasks, args.per_task, tuple(int(d) for d in args.depths.split(",")), rng)
        env.close()
    store.append(args.out, items)
    print(f"wrote {len(items)} {args.family} items to {args.out}")


if __name__ == "__main__":
    main()
