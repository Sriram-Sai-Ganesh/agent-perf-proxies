"""Build the ALFWorld task catalog (tasks.parquet).

python -m env_alfworld.catalog --out $DATA_ROOT/catalogs/alfworld.parquet [--task-types pick_heat_then_place_in_recep] [--splits test] [--max-per-split 20] [--workers 8]
"""

import argparse

from core import store
from core.schema import to_record
from env_alfworld.adapter import ALFWorld


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-types", default=None, help="comma-separated; default all 6")
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--max-per-split", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="processes, each loading its own games")
    args = ap.parse_args()
    env = ALFWorld()
    rows = env.catalog(
        splits=tuple(args.splits.split(",")),
        task_types=args.task_types.split(",") if args.task_types else None,
        max_per_split=args.max_per_split,
        workers=args.workers,
    )
    env.close()
    store.write_parquet([to_record(r) for r in rows], args.out)
    print(f"wrote {len(rows)} tasks to {args.out}")


if __name__ == "__main__":
    main()
