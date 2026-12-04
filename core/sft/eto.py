"""Turn ETO's ScienceWorld expert trajectories into paths to replay.

    python -m core.sft.eto --eto sciworld_sft.json --tasks $DATA_ROOT/catalogs/scienceworld.parquet --out eto.jsonl

The trajectories are `data/sciworld_sft.json` of the dataset agent-eto/eto-sft-trajectory (Song et al., 2024,
"Trial and Error", Apache-2.0): ShareGPT-style chats whose third message is the task text and whose agent turns are
`Thought: ...` then `Action: ...`. ETO numbers tasks its own way, so each record is matched to a catalog task by its
task text and its variation number (the part of its id after `_`). Only records that match a task of --split are
kept: ETO's set also holds variations that are in the catalog's dev split, which B2 is scored on.
"""

import argparse
import json
import re
from collections import Counter

from core import store
from core.schema import SftSource

THOUGHT_ACTION_RE = re.compile(r"Thought:\s*(.*?)\s*Action:\s*(.+)", re.DOTALL)


def parse(record: dict) -> tuple[str, list[str], list[str]] | None:
    """The task text, the thoughts and the actions of one ETO record; None if an agent turn has no Action line."""
    turns = record["conversations"]
    task_text = turns[2]["value"].strip()
    thoughts, actions = [], []
    for turn in turns[3:]:
        if turn["from"] != "gpt":
            continue
        m = THOUGHT_ACTION_RE.search(turn["value"])
        if not m:
            return None
        thoughts.append(" ".join(m.group(1).split()))
        actions.append(m.group(2).strip().splitlines()[0].strip())
    return task_text, thoughts, actions


def convert(records: list[dict], catalog: list[dict], split: str) -> tuple[list[SftSource], Counter]:
    """The records that match a catalog task of `split`, as paths; and how many records were dropped, and why."""
    by_text = {(t["description"].strip(), t["variation"]): t for t in catalog}
    sources, dropped = [], Counter()
    for record in records:
        parsed = parse(record)
        if parsed is None:
            dropped["an agent turn has no Action line"] += 1
            continue
        task_text, thoughts, actions = parsed
        task = by_text.get((task_text, record["id"].split("_")[1]))
        if task is None:
            dropped["no catalog task with this task text and variation"] += 1
        elif task["split"] != split:
            dropped[f"the task is in the {task['split']} split"] += 1
        else:
            sources.append(SftSource(f"eto/{record['id']}", "eto", task["task_id"], actions, thoughts))
    return sources, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eto", required=True, help="ETO's sciworld_sft.json")
    ap.add_argument("--tasks", required=True, help="the task catalog Parquet file")
    ap.add_argument("--out", required=True, help="JSONL file of paths to replay")
    ap.add_argument("--split", default="train")
    args = ap.parse_args()
    with open(args.eto) as f:
        records = json.load(f)
    sources, dropped = convert(records, store.read_parquet(args.tasks), args.split)
    store.append(args.out, sources)
    print(f"wrote {len(sources)} of {len(records)} ETO trajectories to {args.out}; dropped: {dict(dropped)}")


if __name__ == "__main__":
    main()
