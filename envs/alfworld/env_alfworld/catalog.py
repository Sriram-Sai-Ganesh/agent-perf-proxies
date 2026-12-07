"""Build the ALFWorld task catalog (tasks.parquet).

python -m env_alfworld.catalog --out $DATA_ROOT/catalogs/alfworld.parquet --workers 8
Rerun with the same output and game selection to use the saved rows in <out>.sqlite.
"""

import argparse
import fcntl
import hashlib
import json
import math
import signal
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from core import store
from env_alfworld import adapter


def input_digest(env, jobs):
    """Identify the selected games and the code and lockfile that built their paths."""
    digest = hashlib.sha256(json.dumps(jobs).encode())
    for path in (Path(adapter.__file__), Path(adapter.__file__).parent.parent / "uv.lock"):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    for task_id, _ in jobs:
        game = Path(env.games[task_id.rsplit("/", 1)[-1]])
        with game.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def load_checkpoint(checkpoint, digest):
    """Read verified rows, and reject rows from a different build."""
    with closing(sqlite3.connect(checkpoint)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS inputs (digest TEXT NOT NULL)")
        db.execute(
            """CREATE TABLE IF NOT EXISTS results (
                task_id TEXT, split TEXT, outcome TEXT, elapsed REAL, detail TEXT, row TEXT,
                PRIMARY KEY (task_id, split)
            )"""
        )
        previous = db.execute("SELECT digest FROM inputs").fetchone()
        if previous is None:
            db.execute("INSERT INTO inputs VALUES (?)", (digest,))
        elif previous != (digest,):
            raise SystemExit(f"Checkpoint {checkpoint} has different games or planner code. Choose a new --out.")
        return {
            (task_id, split): json.loads(row)
            for task_id, split, row in db.execute("SELECT task_id, split, row FROM results WHERE outcome = 'completed'")
        }


def build_catalog(jobs, digest, out, workers, timeout):
    """Save each finished game and publish a Parquet file once every game has a row."""
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = out.with_name(out.name + ".sqlite")
    with checkpoint.with_suffix(".sqlite.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another build is using {checkpoint}") from None
        rows = load_checkpoint(checkpoint, digest)
        remaining = [job for job in dict.fromkeys(jobs) if job not in rows]
        print(f"{len(jobs)} games, {len(remaining)} to build, {workers} workers, {timeout:g}s per game", flush=True)
        with closing(adapter.catalog_results(remaining, workers, timeout)) as results:
            for (task_id, split), outcome, elapsed, detail, row in results:
                # Keep SQLite connections out of forked children.
                with closing(sqlite3.connect(checkpoint)) as db, db:
                    db.execute(
                        "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?)",
                        (task_id, split, outcome, elapsed, detail, json.dumps(row) if row is not None else None),
                    )
                if row is not None:
                    rows[task_id, split] = row
                print(
                    f"{len(rows)}/{len(jobs)} saved | {outcome} | {split} | {task_id} | {elapsed:.1f}s {detail}".rstrip(),
                    flush=True,
                )
        missing = sum(job not in rows for job in jobs)
        if missing:
            raise SystemExit(f"{missing} of {len(jobs)} games still need a row. Rerun to resume from {checkpoint}.")
        with TemporaryDirectory(dir=out.parent) as folder:
            temporary = Path(folder) / out.name
            store.write_parquet([rows[job] for job in jobs], temporary)
            temporary.replace(out)
        print(f"wrote {len(jobs)} tasks to {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-types", default=None, help="comma-separated; default all 6")
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--max-per-split", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="maximum number of games running at once")
    ap.add_argument(
        "--game-timeout", type=float, default=adapter.GAME_TIMEOUT, help="wall seconds per game (default 300)"
    )
    args = ap.parse_args()
    if args.workers < 1 or not math.isfinite(args.game_timeout) or args.game_timeout <= 0:
        ap.error("--workers and --game-timeout must be positive, and --game-timeout must be finite")
    env = adapter.ALFWorld()
    try:
        jobs = env.catalog_jobs(
            args.splits.split(","), args.task_types.split(",") if args.task_types else None, args.max_per_split
        )
        digest = input_digest(env, jobs)
    finally:
        env.close()
    build_catalog(jobs, digest, Path(args.out), args.workers, args.game_timeout)


def _stop(signum, _):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    main()
