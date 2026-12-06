"""ReAct with a notepad: the agent rewrites its notes every turn and sees them at every turn.

The notes are the only part of an episode that outlasts the history window, so the scaffold is meant to help the
agent keep track of what it found and did long ago (state tracking). The reply format is `Thought:`, `Notes:`,
`Action:`. The notes appear once, at the end of the newest user message; past replies are kept without their notes,
so the prompt holds one copy of the notes and earlier turns stay unchanged from step to step.
"""

import re

from core.scaffolds.react import ReAct

SYSTEM = """You are an agent in a text-based environment. At each turn you receive an observation and your notes, and
reply with one thought, your updated notes and one action, in exactly this format:

Thought: <one or two sentences of reasoning>
Notes: <everything you will need later to finish the task: what you have found, where things are, what is done and
what is left. This replaces your previous notes.>
Action: <one action>

Older turns are dropped from view as the task goes on, but your notes are always shown, so keep in them whatever you
will need later. Keep them under {cap} characters.

Actions follow these templates, where OBJ is an object name as it appears in observations:
{{templates}}

Reply with one action per turn and nothing after the Action line."""

# a `Notes:` block runs until the next `Thought:` or `Action:` line, or the end of the reply
NOTES_RE = re.compile(
    r"^[ \t]*Notes:[ \t]*(.*?)(?=^[ \t]*(?:Thought|Action):|\Z)", re.IGNORECASE | re.DOTALL | re.MULTILINE
)


class Notepad(ReAct):
    name = "notepad"

    def __init__(self, window: int = 40, notes_cap: int = 1000):
        super().__init__(window)
        self.notes_cap = notes_cap  # longest notes kept, in characters
        self.system = SYSTEM.format(cap=notes_cap)

    def start(self, task_text: str, templates: list[str]) -> dict:
        return super().start(task_text, templates) | {"notes": ""}

    def prompt(self, state: dict, observation: str) -> list[dict]:
        msgs = super().prompt(state, observation)
        notes = state["notes"] or "(none yet)"
        msgs[-1] = {"role": "user", "content": f"{msgs[-1]['content']}\n\nYour notes:\n{notes}"}
        return msgs

    def parse(self, state: dict, observation: str, completion: str) -> str:
        """Keep the reply's notes (the old ones if it has none) and the reply without them; return the action."""
        found = [n.strip() for n in NOTES_RE.findall(completion)]
        if found and found[-1]:
            self._keep(state, found[-1])
        return super().parse(state, observation, NOTES_RE.sub("", completion).strip())

    def notes_prompt(self, state: dict, observation: str, action: str) -> list[dict]:
        """The prompt for one step of a replayed probe prefix, whose action is given: asks only for updated notes."""
        msgs = self.prompt(state, observation)
        ask = (
            f"\n\nYour action this turn is already chosen: {action}\n"
            "Reply with only your updated notes, in the form:\nNotes: <your notes>"
        )
        msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + ask}
        return msgs

    def add_prefix_step(self, state: dict, observation: str, action: str, completion: str) -> None:
        """Add one replayed prefix step: the notes the reply to `notes_prompt` wrote (all of it, when it has no
        `Notes:` line; nothing, when it is empty) and the given action."""
        found = [n.strip() for n in NOTES_RE.findall(completion)]
        notes = found[-1] if found else completion.strip()
        if notes:
            self._keep(state, notes)
        state["history"].append((observation, f"Action: {action}"))

    def from_prefix(self, task_text: str, templates: list[str], prefix: list) -> dict:
        """The prefix with empty notes. The probe runner instead rebuilds the notes, one call per prefix step."""
        state = self.start(task_text, templates)
        for observation, action in prefix:
            self.add_prefix_step(state, observation, action, "")
        return state

    def record(self, state: dict) -> dict:
        return {"notes": state["notes"]}

    def _keep(self, state: dict, notes: str) -> None:
        if len(notes) > self.notes_cap:
            notes = notes[: self.notes_cap] + " [cut]"
        state["notes"] = notes
