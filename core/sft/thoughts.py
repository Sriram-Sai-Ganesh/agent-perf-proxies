"""Write the thoughts that fine-tuning trajectories lack, with a served model.

    python -m core.sft.thoughts --trajectories trajectories.jsonl --out with_thoughts.jsonl \
        --endpoint $DATA_ROOT/serve/gemma-4-12b/endpoint.json --model google/gemma-4-12B-it

The ReAct scaffold asks for a `Thought:` line before each `Action:` line, but gold paths have actions only, and the
step after an injected failure needs a thought that notices it. For each step without a thought, the model is shown
the task, the last few steps, what the agent sees now and the action taken, and writes one or two sentences of
reasoning that lead to that action. At a recovery step it is also told which earlier action used the wrong object.
Thoughts are written at temperature 0 with thinking off. Trajectories already in --out are skipped, so the command
resumes.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from core import store
from core.llm import Client, Sampling
from core.schema import SftTrajectory, from_record

SYSTEM = (
    "You write the reasoning of an agent in a text-based science environment. You are given the task, the agent's "
    "last steps, what it sees now, and the action it takes next. Write the one or two sentences of reasoning the "
    "agent has just before that action: what it notices and why the action moves it towards the task. Write in the "
    "first person, as the agent, and do not say that the action was given to you. Reply with the sentences only."
)
RECOVERY = (
    "Note: the agent's previous action, \"{failing}\", used the wrong object, and the environment's reply did not "
    "say that it failed. The reasoning should notice this mistake and say why the next action is the right one."
)
CONTEXT_STEPS = 3  # earlier steps shown to the model
OBSERVATION_CHARS = 800  # each observation shown is cut to this length


def request(trajectory: SftTrajectory, i: int) -> list[dict]:
    """The chat that asks for the thought before step i."""
    steps = trajectory.steps
    lines = [f"Task: {trajectory.task_text}", ""]
    for step in steps[max(0, i - CONTEXT_STEPS) : i]:
        lines += [f"Observation: {step['observation'][:OBSERVATION_CHARS]}", f"Action: {step['action']}", ""]
    lines += [f"Observation now: {steps[i]['observation'][:OBSERVATION_CHARS]}", f"Action taken: {steps[i]['action']}"]
    if steps[i]["kind"] == "recovery":
        lines += ["", RECOVERY.format(failing=steps[i - 1]["action"])]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def clean_thought(text: str) -> str | None:
    """The reply as one line, without a `Thought:` label or anything from an `Action:` line on; None if empty."""
    text = text.split("Action:")[0].strip()
    text = text.removeprefix("Thought:").strip()
    return " ".join(text.split()) or None


def fill(client: Client, trajectory: SftTrajectory, sampling: Sampling) -> int:
    """Write every missing thought of the trajectory in place. Returns how many are still missing."""
    for i, step in enumerate(trajectory.steps):
        if step["thought"] is None:
            reply = client.chat(
                request(trajectory, i),
                seed=0,
                sampling=sampling,
                extra={"chat_template_kwargs": {"enable_thinking": False}},
            )
            step["thought"] = clean_thought(reply.text)
    return sum(step["thought"] is None for step in trajectory.steps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", required=True, help="JSONL file from core.sft.replay")
    ap.add_argument("--out", required=True, help="JSONL file of the trajectories with every thought written")
    ap.add_argument("--endpoint", required=True, help="endpoint.json that serve/server.py wrote")
    ap.add_argument("--model", required=True, help="the served model name, e.g. its hub id")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    with open(args.endpoint) as f:
        base_url = json.load(f)["base_url"]
    client = Client(base_url, args.model)
    sampling = Sampling(temperature=0.0, max_tokens=args.max_tokens)
    done = {r["trajectory_id"] for r in store.read(args.out)}
    todo = [from_record(SftTrajectory, r) for r in store.read(args.trajectories)]
    todo = [t for t in todo if t.trajectory_id not in done]
    counts = Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fill, client, t, sampling): t for t in todo}
        for future in as_completed(futures):  # written here, in one thread, as each trajectory is finished
            counts["thoughts still missing"] += future.result()
            store.append(args.out, [futures[future]])
            counts["written"] += 1
    print(f"{len(done)} already in {args.out}; {dict(counts)}")


if __name__ == "__main__":
    main()
