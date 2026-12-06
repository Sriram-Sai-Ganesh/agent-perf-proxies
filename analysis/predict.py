"""Predict each agent's long-task score from each cheap method, with agents held out, for the meta-evaluation.

python -m analysis.predict --truth-steps $DATA_ROOT/runs/sw_long_*/steps.parquet \
    --tasks $DATA_ROOT/catalogs/scienceworld.parquet --features $DATA_ROOT/features \
    --out $DATA_ROOT/predict/predictions.parquet

The true score of an agent is its mean progress (best score per episode) over its long episodes. It is computed over
all tasks, and over the tasks in each band of gold-path length (for the question of whether a method's advantage grows
with task length); each of these is a separate target.

For every method, budget share (beta), random draw of the method's feature, target and kind of held-out set (split),
the agents in each held-out set are predicted from a fit on the other agents only:
- S1 holds out one agent at a time; S2 one base model with all its variants; S3 one pair of agents that share a base
  model and differ in exactly one of scaffold, adapter or thinking.
- B2 and B3 are fitted by ridge regression of the true score on the feature, standardized on the training agents, with
  the ridge strength chosen by leave-one-out over the training agents (`fit_ridge`).
- B3-PACE chooses its 100 questions in each fold from the training agents' answers and true scores
  (`analysis.pace.choose_questions`), then is fitted like B3.
- B1 needs no fit: its feature is a mean long-task progress already. It is drawn from one seed's episodes, so it is
  checked against the agent's true score over the other seeds only, never the seed it was drawn from.
- "seed-to-seed" predicts one seed's true score with another seed's: how far apart two full evaluations are, the
  floor that no cheap method can be expected to beat.

Writes one row per prediction (`analysis.metrics` turns them into the meta-evaluation's numbers). A prediction is
empty when the method gives no number for that agent at that budget, or when fewer than MIN_TRAIN training agents
have one.
"""

import argparse
import os
from collections import defaultdict
from itertools import combinations, pairwise

import numpy as np
import pyarrow.parquet as pq

from analysis import pace
from core import provenance, store
from core.agent import AgentSpec, load_agents

MIN_TRAIN = 3  # fewest training agents a fit uses
STRENGTHS = (0.01, 0.1, 1.0, 10.0, 100.0)  # ridge strengths tried, on standardized features
BANDS = (30, 50, 80)  # gold-path length bands 30-49, 50-79 and 80 or more steps
ALL = "all tasks"
PACE_QUESTIONS = 100


# ---- the true scores ----


def read_episodes(paths: list[str]) -> list[dict]:
    """One record per long episode: agent, task, seed and progress (its best score). Reads only the columns needed."""
    best: dict[tuple, float] = {}
    for path in paths:
        table = pq.read_table(path, columns=["kind", "agent_id", "item_id", "seed", "score"])
        for r in table.to_pylist():
            if r["kind"] != "episode":
                continue
            key = (r["agent_id"], r["item_id"], r["seed"])
            best[key] = max(best.get(key, 0.0), r["score"])
    return [{"agent_id": a, "item_id": i, "seed": s, "progress": p} for (a, i, s), p in best.items()]


def band_of(gold_len: int, bands: tuple[int, ...]) -> str | None:
    """The label of the length band a gold path falls in, such as "gold 30-49"; None below the first band."""
    if gold_len < bands[0]:
        return None
    for lo, hi in pairwise(bands):
        if lo <= gold_len < hi:
            return f"gold {lo}-{hi - 1}"
    return f"gold {bands[-1]}+"


def target_names(bands: tuple[int, ...]) -> list[str]:
    return [ALL] + [band_of(b, bands) for b in bands]


class Truth:
    """Each agent's episodes, by target, giving its true score over all seeds or over all but one."""

    def __init__(self, episodes: list[dict], gold_len: dict[str, int], bands: tuple[int, ...] = BANDS):
        self.targets = target_names(bands)
        self.progress: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
        for ep in episodes:
            self.progress[(ep["agent_id"], ALL)].append((ep["seed"], ep["progress"]))
            band = band_of(gold_len[ep["item_id"]], bands) if ep["item_id"] in gold_len else None
            if band:
                self.progress[(ep["agent_id"], band)].append((ep["seed"], ep["progress"]))
        self.agents = sorted({a for a, _ in self.progress})

    def score(self, agent: str, target: str, without_seed: int | None = None) -> float | None:
        """Mean progress over the agent's episodes for the target, leaving out one seed's if asked."""
        values = [p for s, p in self.progress.get((agent, target), []) if s != without_seed]
        return float(np.mean(values)) if values else None

    def seed_score(self, agent: str, target: str, seed: int) -> float | None:
        values = [p for s, p in self.progress.get((agent, target), []) if s == seed]
        return float(np.mean(values)) if values else None

    def seeds(self, agent: str) -> list[int]:
        return sorted({s for s, _ in self.progress.get((agent, ALL), [])})


# ---- held-out sets ----


def held_out_sets(split: str, agents: list[str], specs: dict[str, AgentSpec]) -> list[tuple[str, list[str]]]:
    """The folds of a split as (name, agents held out)."""
    if split == "S1":
        return [(a, [a]) for a in agents]
    if split == "S2":
        by_base = defaultdict(list)
        for a in agents:
            by_base[specs[a].base].append(a)
        return sorted(by_base.items())
    if split == "S3":
        return [(f"{a} | {b}", [a, b]) for a, b in variant_pairs(agents, specs)]
    raise ValueError(f"unknown split {split!r}")


def variant_pairs(agents: list[str], specs: dict[str, AgentSpec]) -> list[tuple[str, str]]:
    """Pairs of agents with the same base model that differ in exactly one of scaffold, adapter or thinking."""
    pairs = []
    for a, b in combinations(sorted(agents), 2):
        sa, sb = specs[a], specs[b]
        if sa.base != sb.base:
            continue
        differences = (sa.scaffold != sb.scaffold) + (sa.adapter != sb.adapter) + (sa.thinking != sb.thinking)
        if differences == 1:
            pairs.append((a, b))
    return pairs


# ---- the fit ----


def fit_ridge(x: np.ndarray, y: np.ndarray, strengths: tuple[float, ...] = STRENGTHS):
    """Ridge regression of y on the columns of x, standardized; the strength is the one with the lowest leave-one-out
    squared error over these rows (the smallest on a tie). Returns a function from feature rows to predictions."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0  # a constant feature gets no weight, since its standardized values are all 0
    z = (x - mean) / scale

    def solve(zz: np.ndarray, yy: np.ndarray, strength: float) -> tuple[np.ndarray, float]:
        zc = zz - zz.mean(axis=0)
        coef = np.linalg.solve(zc.T @ zc + strength * np.eye(zz.shape[1]), zc.T @ (yy - yy.mean()))
        return coef, float(yy.mean() - zz.mean(axis=0) @ coef)

    def loo_error(strength: float) -> float:
        errors = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            coef, intercept = solve(z[keep], y[keep], strength)
            errors.append((z[i] @ coef + intercept - y[i]) ** 2)
        return float(np.mean(errors))

    best = min(strengths, key=lambda s: (round(loo_error(s), 12), s))
    coef, intercept = solve(z, y, best)
    return lambda rows: ((np.asarray(rows, dtype=float) - mean) / scale) @ coef + intercept


def predict_fold(
    features: dict[str, list[float] | None], truth: dict[str, float], held_out: list[str]
) -> dict[str, float | None]:
    """Fit on the agents not held out that have a feature and a true score; predict the held-out ones."""
    train = [a for a in truth if a not in held_out and features.get(a) is not None]
    out = {a: None for a in held_out}
    if len(train) < MIN_TRAIN:
        return out
    model = fit_ridge(np.array([features[a] for a in train], dtype=float), np.array([truth[a] for a in train]))
    for a in held_out:
        if features.get(a) is not None:
            out[a] = float(model([features[a]])[0])
    return out


# ---- the methods ----


def read_features(directory: str) -> dict[tuple, dict[str, dict]]:
    """Per (method, beta, draw), per agent: the feature and, for B1, the seed it was drawn from.

    Reads b1.parquet, b2.parquet and b3.parquet as `analysis.features` writes them, where they exist. A B1 draw is
    named "<seed>/<draw>", since B1 draws within one seed.
    """
    out: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for name in ("b1", "b2", "b3"):
        path = os.path.join(directory, f"{name}.parquet")
        if not os.path.exists(path):
            continue
        for r in store.read_parquet(path):
            seed = r.get("episode_seed")
            draw = f"{seed}/{r['draw']}" if seed is not None else str(r["draw"])
            out[(r["method"], r["beta"], draw)][r["agent_id"]] = {
                "feature": r["feature"],
                "episode_seed": seed,
                "c_full": r["c_full"],
            }
    return out


def pace_feature(
    items: dict[str, dict[str, tuple[bool, int]]], train_scores: dict[str, float], budget: dict[str, float]
) -> dict[str, list[float] | None]:
    """B3-PACE for one fold: the 100 questions chosen from the training agents, and each agent's accuracy on them; none
    for an agent whose answers to them cost more than its budget."""
    correct = {a: {q: c for q, (c, _) in answers.items()} for a, answers in items.items()}
    chosen = pace.choose_questions({a: correct[a] for a in train_scores}, train_scores, PACE_QUESTIONS)
    out = {}
    for a, answers in items.items():
        spent = sum(answers[q][1] for q in chosen if q in answers)
        accuracy = pace.accuracy_on(correct[a], chosen)
        out[a] = [accuracy] if accuracy is not None and spent <= budget.get(a, float("inf")) else None
    return out


def read_items(directory: str) -> dict[str, dict[str, tuple[bool, int]]]:
    """Per agent, per B3 question: right or wrong, and the tokens spent (b3_items.parquet)."""
    path = os.path.join(directory, "b3_items.parquet")
    out: dict[str, dict[str, tuple[bool, int]]] = defaultdict(dict)
    if os.path.exists(path):
        for r in store.read_parquet(path):
            out[r["agent_id"]][r["item_id"]] = (bool(r["correct"]), int(r["tokens"]))
    return out


def row(method, beta, draw, split, fold, target, agent, y_true, y_pred) -> dict:
    return {
        "method": method,
        "beta": beta,
        "draw": draw,
        "split": split,
        "fold": fold,
        "target": target,
        "agent_id": agent,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def predictions(
    truth: Truth,
    features: dict[tuple, dict[str, dict]],
    items: dict[str, dict[str, tuple[bool, int]]],
    specs: dict[str, AgentSpec],
    splits: tuple[str, ...] = ("S1", "S2", "S3"),
) -> list[dict]:
    """Every prediction of every method, budget, draw, target, split and fold."""
    agents = [a for a in truth.agents if a in specs]
    folds = {split: held_out_sets(split, agents, specs) for split in splits}
    rows = []
    for target in truth.targets:
        y = {a: truth.score(a, target) for a in agents}
        y = {a: v for a, v in y.items() if v is not None}
        for (method, beta, draw), by_agent in sorted(features.items(), key=lambda kv: str(kv[0])):
            for split, sets in folds.items():
                for fold, held_out in sets:
                    if method == "B1":
                        for a in held_out:
                            f = by_agent.get(a)
                            y_other = truth.score(a, target, without_seed=f["episode_seed"]) if f else None
                            if y_other is None:
                                continue  # one seed only: B1 has nothing it was not drawn from to be checked against
                            rows.append(row(method, beta, draw, split, fold, target, a, y_other, f["feature"]))
                        continue
                    feats = {a: ([f["feature"]] if f["feature"] is not None else None) for a, f in by_agent.items()}
                    predicted = predict_fold(feats, y, held_out)
                    rows += [
                        row(method, beta, draw, split, fold, target, a, y.get(a), p)
                        for a, p in predicted.items()
                        if a in y
                    ]
            if method == "B3" and items:
                rows += pace_rows(truth, target, y, by_agent, items, beta, folds)
        rows += seed_to_seed_rows(truth, target, agents, folds)
    return rows


def pace_rows(truth, target, y, b3_by_agent, items, beta, folds) -> list[dict]:
    """B3-PACE at one budget: the questions are chosen again in every fold, from the training agents only."""
    budget = {a: beta * f["c_full"] for a, f in b3_by_agent.items()}
    rows = []
    for split, sets in folds.items():
        for fold, held_out in sets:
            train = {a: v for a, v in y.items() if a not in held_out and a in items}
            if len(train) < max(MIN_TRAIN, pace.MIN_AGENTS):
                rows += [row("B3-PACE", beta, "0", split, fold, target, a, y.get(a), None) for a in held_out if a in y]
                continue
            feats = pace_feature({a: items[a] for a in items if a in y}, train, budget)
            predicted = predict_fold(feats, y, held_out)
            rows += [
                row("B3-PACE", beta, "0", split, fold, target, a, y.get(a), p) for a, p in predicted.items() if a in y
            ]
    return rows


def seed_to_seed_rows(truth: Truth, target: str, agents: list[str], folds) -> list[dict]:
    """Each seed's true score as the prediction of the score over the other seeds: the noise floor."""
    rows = []
    for split, sets in folds.items():
        for fold, held_out in sets:
            for a in held_out:
                for seed in truth.seeds(a):
                    pred = truth.seed_score(a, target, seed)
                    other = truth.score(a, target, without_seed=seed)
                    if pred is not None and other is not None:
                        rows.append(row("seed-to-seed", None, str(seed), split, fold, target, a, other, pred))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth-steps", nargs="+", required=True, help="steps files of the long evaluation")
    ap.add_argument("--tasks", required=True, help="task catalog Parquet file, for the gold-path lengths")
    ap.add_argument("--features", required=True, help="folder with b1, b2, b3 and b3_items Parquet files")
    ap.add_argument("--agents-file", default="configs/agents.yaml", help="the agent pool, for base models and pairs")
    ap.add_argument("--out", required=True, help="predictions Parquet file")
    ap.add_argument("--bands", default=",".join(map(str, BANDS)), help="gold-path length band starts")
    args = ap.parse_args()
    out_dir = os.path.dirname(args.out) or "."
    record = provenance.start(out_dir, vars(args), name="provenance_predict.json")
    gold_len = {
        t["task_id"]: t["gold_len"] for t in pq.read_table(args.tasks, columns=["task_id", "gold_len"]).to_pylist()
    }
    truth = Truth(read_episodes(args.truth_steps), gold_len, tuple(int(b) for b in args.bands.split(",")))
    specs = {a.id: a for a in load_agents(args.agents_file)}
    missing = [a for a in truth.agents if a not in specs]
    if missing:
        print(f"skipped agents not in {args.agents_file}: {', '.join(missing)}")
    rows = predictions(truth, read_features(args.features), read_items(args.features), specs)
    store.write_parquet(rows, args.out)
    print(f"wrote {len(rows)} predictions for {len([a for a in truth.agents if a in specs])} agents to {args.out}")
    provenance.finish(out_dir, record)


if __name__ == "__main__":
    main()
