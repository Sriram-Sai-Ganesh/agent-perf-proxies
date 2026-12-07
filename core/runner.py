"""Run one episode, answer one probe, or answer one plain test question, producing step rows."""

from dataclasses import replace

from core.env import Environment, replay
from core.llm import Client, Sampling
from core.probes.compounding import remaining_gold
from core.scaffolds import Scaffold
from core.schema import ProbeItem, StaticItem, StepRow, TaskRow
from core.static.score import build_prompt, extract_answer, is_correct


def _call(client: Client, prompt: list[dict], seed: int, sampling: Sampling, thinking: bool):
    # always sent: Granite 4.2's template defaults enable_thinking to true; templates without the variable ignore it
    extra = {"chat_template_kwargs": {"enable_thinking": thinking}}
    reply = client.chat(prompt, seed=seed, sampling=sampling, extra=extra)
    if not (thinking and reply.raw.get("finish_reason") == "length"):
        return reply
    # Thinking that fills the output budget is almost always a loop restating one action, and leaves no action.
    # Ask again with thinking off so the step gets one; the step is charged for both calls.
    retry = client.chat(
        prompt, seed=seed, sampling=sampling, extra={"chat_template_kwargs": {"enable_thinking": False}}
    )
    return replace(
        retry,
        prompt_tokens=reply.prompt_tokens + retry.prompt_tokens,
        completion_tokens=reply.completion_tokens + retry.completion_tokens,
        cached_tokens=reply.cached_tokens + retry.cached_tokens,
        latency_s=reply.latency_s + retry.latency_s,
        reasoning=reply.reasoning,
        raw={**retry.raw, "retried_without_thinking": True},
    )


def _scaffold_state(reply) -> dict:
    """The thinking text, and whether it was cut off and the step retried without thinking."""
    state = {"reasoning": reply.reasoning} if reply.reasoning else {}
    if reply.raw.get("retried_without_thinking"):
        state["retried_without_thinking"] = True
    return state


def run_episode(
    client: Client,
    agent_id: str,
    thinking: bool,
    scaffold: Scaffold,
    env: Environment,
    task: TaskRow,
    seed: int,
    sampling: Sampling,
    run_id: str,
    max_steps: int = 100,
    invalid_streak: int = 5,
) -> list[StepRow]:
    observation = env.reset(task.task_id)
    state = scaffold.start(task.description, env.action_templates())
    rows: list[StepRow] = []
    invalid = 0
    stop = "step_cap"
    for step in range(max_steps):
        prompt = scaffold.prompt(state, observation)
        reply = _call(client, prompt, seed * 100003 + step, sampling, thinking)
        action = scaffold.parse(state, observation, reply.text)
        result = env.step(action)
        rows.append(
            StepRow(
                run_id=run_id,
                agent_id=agent_id,
                kind="episode",
                item_id=task.task_id,
                seed=seed,
                step=step,
                observation=observation,
                prompt=prompt,
                completion=reply.text,
                action=action,
                valid=result.valid,
                reward=result.reward,
                score=result.score,
                done=result.done,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                cached_tokens=reply.cached_tokens,
                latency_s=reply.latency_s,
                scaffold_state=_scaffold_state(reply) | scaffold.record(state),
            )
        )
        invalid = 0 if result.valid else invalid + 1
        observation = result.observation
        if result.done:
            stop = "done"
            break
        if invalid >= invalid_streak:
            stop = "invalid_streak"
            break
    rows[-1].meta["stop_reason"] = stop
    return rows


def run_probe(
    client: Client,
    agent_id: str,
    thinking: bool,
    scaffold: Scaffold,
    env: Environment,
    item: ProbeItem,
    seed: int,
    sampling: Sampling,
    run_id: str,
    continuation: int = 0,
) -> list[StepRow]:
    """Replay the prefix, let the agent act for `meta.free_steps` steps (default 0), then score the next action.

    One step is scored (`meta.scored`), by exact match against the gold actions still untaken and by whether the
    environment score moved. With `continuation` > 0 the agent then keeps acting for that many steps, and the scored
    row also records `correct_progress_within`: whether the score rose above `score_before` at any point from the
    scored step to the end of the continuation. An item with `meta.question` has that question shown after the
    observation of the scored step. Returns one row per step taken.

    A scaffold that keeps notes (Notepad) first rebuilds them over the prefix with one call per prefix step, so the
    agent has the notes it would have written; those calls come first in the returned rows (see `_rebuild_notes`).
    """
    taken = [a for _, a in item.prefix]
    if hasattr(scaffold, "notes_prompt"):
        state, before, rebuilt = _rebuild_notes(client, agent_id, thinking, scaffold, env, item, seed, sampling, run_id)
    else:
        before = replay(env, item.source_task_id, taken)
        state = scaffold.from_prefix(item.task_text, env.action_templates(), item.prefix)
        rebuilt = []
    free = int(item.meta.get("free_steps", 0))
    rows: list[StepRow] = []
    observation = before.observation
    for step in range(free + 1 + continuation):
        if step == free and item.meta.get("question"):
            observation = f"{observation}\n\n{item.meta['question']}"
        prompt = scaffold.prompt(state, observation)
        reply = _call(client, prompt, seed * 100003 + step, sampling, thinking)
        action = scaffold.parse(state, observation, reply.text)
        after = env.step(action)
        scored = step == free
        gold_left = remaining_gold(item.gold_actions, taken[len(item.prefix) :]) if scored else []
        rows.append(
            StepRow(
                run_id=run_id,
                agent_id=agent_id,
                kind="probe",
                item_id=item.probe_id,
                seed=seed,
                step=step,
                observation=observation,
                prompt=prompt,
                completion=reply.text,
                action=action,
                valid=after.valid,
                reward=after.reward,
                score=after.score,
                done=after.done,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                cached_tokens=reply.cached_tokens,
                latency_s=reply.latency_s,
                scaffold_state=_scaffold_state(reply) | scaffold.record(state),
                meta={
                    "family": item.family,
                    "scored": scored,
                    "correct_exact": action in gold_left if scored else None,
                    "correct_progress": after.score > before.score if scored else None,
                    "score_before": before.score,
                    **item.meta,
                },
            )
        )
        taken.append(action)
        observation, before = after.observation, after
        if after.done:
            break
    if len(rows) > free:
        rows[free].meta["continuation"] = continuation
        rows[free].meta["correct_progress_within"] = max(r.score for r in rows[free:]) > rows[free].meta["score_before"]
    return rebuilt + rows


REBUILD_SEED = 50000  # added to the seed of note rebuild calls, apart from the agent's own steps (0, 1, 2, ...)


def _rebuild_notes(client, agent_id, thinking, scaffold, env, item: ProbeItem, seed, sampling, run_id):
    """Replay a probe prefix for a scaffold that keeps notes, asking the agent at each prefix step for its updated notes
    (the action is the prefix's). Returns the scaffold state, the environment's state after the prefix, and one row per
    prefix step. The rows are marked `note_rebuild` and numbered from -len(prefix) to -1, before the agent's own steps;
    their tokens count toward the probe's cost."""
    state = scaffold.from_prefix(item.task_text, env.action_templates(), [])
    before = replay(env, item.source_task_id, [])
    rows = []
    for i, (observation, action) in enumerate(item.prefix):
        prompt = scaffold.notes_prompt(state, observation, action)
        reply = _call(client, prompt, seed * 100003 + REBUILD_SEED + i, sampling, thinking)
        scaffold.add_prefix_step(state, observation, action, reply.text)
        before = env.step(action)
        rows.append(
            StepRow(
                run_id=run_id,
                agent_id=agent_id,
                kind="probe",
                item_id=item.probe_id,
                seed=seed,
                step=i - len(item.prefix),
                observation=observation,
                prompt=prompt,
                completion=reply.text,
                action=action,
                valid=before.valid,
                reward=before.reward,
                score=before.score,
                done=before.done,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                cached_tokens=reply.cached_tokens,
                latency_s=reply.latency_s,
                scaffold_state=_scaffold_state(reply) | scaffold.record(state),
                meta={"family": item.family, "scored": False, "note_rebuild": True},
            )
        )
    return state, before, rows


def run_static(
    client: Client,
    agent_id: str,
    thinking: bool,
    item: StaticItem,
    seed: int,
    sampling: Sampling,
    run_id: str,
) -> list[StepRow]:
    """Ask one plain test question, with no scaffold and no environment. Returns one row: the extracted answer and
    whether it is correct (reward and score are 1.0 or 0.0)."""
    prompt = build_prompt(item)
    reply = _call(client, prompt, seed * 100003, sampling, thinking)
    extracted = extract_answer(reply.text, item.answer_type)
    correct = is_correct(item, extracted)
    return [
        StepRow(
            run_id=run_id,
            agent_id=agent_id,
            kind="static",
            item_id=item.item_id,
            seed=seed,
            step=0,
            observation=item.question,
            prompt=prompt,
            completion=reply.text,
            action=extracted or "",
            valid=extracted is not None,
            reward=1.0 if correct else 0.0,
            score=1.0 if correct else 0.0,
            done=True,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            cached_tokens=reply.cached_tokens,
            latency_s=reply.latency_s,
            scaffold_state=_scaffold_state(reply),
            meta={
                "source": item.source,
                "subset": item.subset,
                "answer_type": item.answer_type,
                "gold": item.answer,
                "extracted": extracted,
                "correct": correct,
                "finish_reason": reply.raw.get("finish_reason"),
            },
        )
    ]
