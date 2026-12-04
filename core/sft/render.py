"""Render fine-tuning trajectories as training chats for one data mix, exactly as the ReAct scaffold prompts the agent.

    python -m core.sft.render --trajectories with_thoughts.jsonl --mix clean --out sft_clean.jsonl

The proposal's three LoRA data mixes:
    clean     every trajectory without an injected failure.
    recovery  the same trajectories, except that where one also has a version with an injected failing action
              (core.sft.replay), that version is used instead. No loss is computed on the failing action itself.
    state     the clean trajectories, where every --question-every-th step also asks about an earlier step: the
              observation ends with a question about what the environment replied to an earlier action, and the
              agent's reply starts with an `Answer:` line before its thought and action.

A training chat is the prompt the scaffold builds at one step followed by the agent's reply, so the model learns from
the same system prompt, task line, observation turns and window of past turns that it gets at run time. A
trajectory longer than the window becomes several chats, each ending at a step and holding the steps the window
keeps before it, so every step is learned once.
"""

import argparse
import random
from collections import Counter

from core import store
from core.scaffolds.react import ReAct
from core.schema import SftExample, SftTrajectory, from_record

MIXES = ("clean", "recovery", "state")
QUESTION = (
    'Question: earlier you took the action "{action}". What did the environment reply? Start your reply with one '
    'line "Answer: <the reply>", then give your thought and action as usual.'
)
MAX_ANSWER_CHARS = 200  # a question is only asked about a reply this short, on one line


def reply(step: dict) -> str:
    """The agent's reply at a step, in the scaffold's format."""
    if step["thought"] is None:
        raise SystemExit(f"a step has no thought; run core.sft.thoughts first: {step['action']!r}")
    return f"Thought: {step['thought']}\nAction: {step['action']}"


def chats(trajectory: SftTrajectory, mix: str, scaffold: ReAct, pairs: list[tuple[str, str]]) -> list[SftExample]:
    """Training chats covering every step, given the (observation, reply) of each step."""
    window = scaffold.window
    examples = []
    end = len(pairs) - 1
    while end >= 0:
        state = scaffold.start(trajectory.task_text, trajectory.templates)
        state["history"] = pairs[:end]
        messages = scaffold.prompt(state, pairs[end][0]) + [{"role": "assistant", "content": pairs[end][1]}]
        first = max(0, end - window)  # the first step the window keeps
        train = [False] * len(messages)
        for k in range(first, end + 1):
            at = 2 + 2 * (k - first)  # system, first user turn, then one reply and one observation per step
            assert messages[at]["role"] == "assistant"
            train[at] = trajectory.steps[k]["kind"] != "failure"
        examples.append(
            SftExample(
                f"{trajectory.trajectory_id}/{mix}/{end}",
                mix,
                trajectory.trajectory_id,
                trajectory.task_id,
                messages,
                train,
                meta={"source": trajectory.source, "first_step": first, "last_step": end},
            )
        )
        end = first - 1
    return examples[::-1]


def with_questions(
    trajectory: SftTrajectory, every: int, window: int, rng: random.Random
) -> tuple[list[tuple[str, str]], int]:
    """The (observation, reply) of each step, with a question about an earlier step added every `every` steps.

    A question at step i asks for the environment's reply to the action of an earlier step j that the window still
    shows, whose reply is one short line, and whose action is not repeated in the window (so the answer is
    unambiguous). The reply to step j's action is the observation of step j + 1, so j is at most i - 2.
    """
    steps = trajectory.steps
    pairs = [(s["observation"], reply(s)) for s in steps]
    asked = 0
    for i in range(every, len(steps), every):
        shown = range(max(0, i - window), i - 1)
        actions = Counter(steps[j]["action"] for j in range(max(0, i - window), i))
        candidates = [
            j
            for j in shown
            if actions[steps[j]["action"]] == 1
            and "\n" not in steps[j + 1]["observation"].strip()
            and 0 < len(steps[j + 1]["observation"].strip()) <= MAX_ANSWER_CHARS
        ]
        if not candidates:
            continue
        j = rng.choice(candidates)
        answer = steps[j + 1]["observation"].strip()
        question = QUESTION.format(action=steps[j]["action"])
        pairs[i] = (f"{pairs[i][0]}\n\n{question}", f"Answer: {answer}\n{pairs[i][1]}")
        asked += 1
    return pairs, asked


def render(
    trajectories: list[SftTrajectory], mix: str, scaffold: ReAct, every: int, seed: int
) -> tuple[list[SftExample], Counter]:
    """The training chats of one mix, and counts of what went into it."""
    clean = [t for t in trajectories if "clean_trajectory_id" not in t.meta]
    with_failure = {t.meta["clean_trajectory_id"]: t for t in trajectories if "clean_trajectory_id" in t.meta}
    counts, examples = Counter(), []
    for trajectory in clean:
        if mix == "recovery" and trajectory.trajectory_id in with_failure:
            trajectory = with_failure[trajectory.trajectory_id]
            counts["trajectories with an injected failure"] += 1
        if mix == "state":
            rng = random.Random(f"{seed}/{trajectory.trajectory_id}")
            pairs, asked = with_questions(trajectory, every, scaffold.window, rng)
            counts["questions"] += asked
        else:
            pairs = [(s["observation"], reply(s)) for s in trajectory.steps]
        made = chats(trajectory, mix, scaffold, pairs)
        examples += made
        counts["trajectories"] += 1
        counts["learned replies"] += sum(sum(e.train) for e in made)
    counts["chats"] = len(examples)
    return examples, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", required=True, help="JSONL file from core.sft.thoughts")
    ap.add_argument("--mix", required=True, choices=MIXES)
    ap.add_argument("--out", required=True, help="JSONL file of training chats")
    ap.add_argument("--window", type=int, default=40, help="past turns the scaffold keeps; as in the run configs")
    ap.add_argument("--question-every", type=int, default=8, help="state mix: a question every this many steps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    trajectories = [from_record(SftTrajectory, r) for r in store.read(args.trajectories)]
    examples, counts = render(trajectories, args.mix, ReAct(window=args.window), args.question_every, args.seed)
    if store.read(args.out):
        raise SystemExit(f"{args.out} already has chats; write to a new file")
    store.append(args.out, examples)
    print(f"{args.mix}: {dict(counts)}; chats in {args.out}")


if __name__ == "__main__":
    main()
