"""ReAct with a check: before each thought the agent judges from the observation whether its last action worked, and
when it did not, writes a new plan.

The scaffold is meant to help the agent notice failures and get back on track (error recovery). It makes one model
call per step, like ReAct: the check and the plan are lines of the same reply, `Check:`, `Plan:` (only after a
failed check), `Thought:`, `Action:`, and stay in the history like the thoughts do.

Small models copy the format of their own earlier replies more than they follow the system prompt: in a pilot with only
the system prompt asking for it, granite-4.1-3b and gemma-4-E2B almost never wrote a check. So the newest message ends
with a one-line reminder of the format, and the first turn has a check too ("none").
"""

import re

from core.scaffolds.react import ReAct

SYSTEM = """You are an agent in a text-based environment. At each turn you receive an observation and reply in exactly
this format:

Check: <did your last action do what you meant it to do? Answer "worked" or "failed", then say why, judging from the
observation. On the first turn, write "Check: none".>
Plan: <only when the check says failed: what you will do instead to get back on track. Leave this line out otherwise.>
Thought: <one or two sentences of reasoning>
Action: <one action>

Actions follow these templates, where OBJ is an object name as it appears in observations:
{templates}

Reply with one action per turn and nothing after the Action line."""

CHECK_RE = re.compile(r"^[ \t]*Check:[ \t]*(.*)$", re.IGNORECASE | re.MULTILINE)
# a `Plan:` block runs until the next `Thought:` or `Action:` line, or the end of the reply
PLAN_RE = re.compile(
    r"^[ \t]*Plan:[ \t]*(.*?)(?=^[ \t]*(?:Thought|Action):|\Z)", re.IGNORECASE | re.DOTALL | re.MULTILINE
)


FORMAT = (
    "Reply with Check: (worked or failed, and why), then Plan: (only if the check failed), then Thought:, then Action:."
)


class Verify(ReAct):
    name = "verify"
    system = SYSTEM

    def prompt(self, state: dict, observation: str) -> list[dict]:
        msgs = super().prompt(state, observation)
        msgs[-1] = {"role": "user", "content": f"{msgs[-1]['content']}\n\n{FORMAT}"}
        return msgs

    def record(self, state: dict) -> dict:
        """The verdict of the last reply's check (worked, failed, or None when there is none) and its plan, if any."""
        if not state["history"]:
            return {"check": None, "plan": None}
        completion = state["history"][-1][1]
        checks = CHECK_RE.findall(completion)
        plans = [p.strip() for p in PLAN_RE.findall(completion)]
        return {"check": verdict(checks[0]) if checks else None, "plan": (plans[0] or None) if plans else None}


def verdict(check: str) -> str | None:
    """`failed` or `worked` from the start of a check line, else None (no verdict, or "none" on the first turn)."""
    words = re.findall(r"[a-z]+", check.lower())
    first = words[0] if words else ""
    if first in ("failed", "fail", "no"):
        return "failed"
    if first in ("worked", "work", "yes", "succeeded", "success"):
        return "worked"
    return None
