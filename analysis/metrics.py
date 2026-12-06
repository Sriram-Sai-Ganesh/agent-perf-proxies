"""The meta-evaluation's numbers, from the predictions `analysis.predict` writes.

python -m analysis.metrics --predictions $DATA_ROOT/predict/predictions.parquet --out $DATA_ROOT/predict/metrics.parquet

For each method, budget share (beta), target and split:
- S1 and S2 (agents held out one at a time, or one base model at a time): the mean absolute error and the root mean
  squared error of the predicted true scores, and Kendall's tau (tau-b) between the predicted and the true order.
- S3 (pairs of variants of one base model, held out together): the share of pairs where the better agent is predicted
  better (pairs with no true difference are left out), and the mean absolute error of the predicted gap.
- S1 also gives the smallest reliable gap, the minimum detectable ability difference (MDAD) of Yauney et al. (2026,
  "How reliable is language model micro-benchmarking?", section 3): every pair of agents, in every draw, is put in a
  bucket by the difference between their true scores; a bucket's agreement is the share of its cases the predictions
  order the same way (a predicted tie counts as wrong); the gap is the centre of the bucket where agreement reaches
  RELIABLE (0.8, as in the paper) and stays there for every larger bucket (`smallest_reliable_gap` says why). The agreement of every bucket is written too ("agreement" rows, by "gap"),
  for the agreement-against-gap curve. As in the paper the buckets are [0, w/2), [w/2, 3w/2), ...; they are BUCKET wide
  here, 2.5 score points, against the paper's 0.5 accuracy points, because 14 to 30 agents give about 90 to 435 pairs
  where the paper had 1,225 per trial, and narrower buckets would hold one or two pairs each.

Each number is computed per random draw of the method's feature and averaged over the draws; the spread over draws is
kept too. The 95% interval comes from resampling the held-out agents (or pairs) with replacement, averaging over the
draws in each resample. A prediction left empty (no number at that budget) is left out, and the share of predictions
that were made is reported, so a method that answers for few agents is visible.
"""

import argparse
import os
import warnings
from collections import defaultdict

import numpy as np

from core import provenance, store

RELIABLE = 0.8  # agreement a bucket of pairs needs for its gap to count as reliably ranked (Yauney et al. 2026)
BUCKET = 0.025  # width of the buckets of true score difference, on the 0-1 progress scale
RESAMPLES = 10000
CHUNK = 500  # resamples computed at once


def matrices(rows: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Units (agents, or pairs' agents) by draw: true and predicted scores, NaN where there is no prediction."""
    draws = sorted({r["draw"] for r in rows})
    units = sorted({r["agent_id"] for r in rows})
    di = {d: k for k, d in enumerate(draws)}
    ui = {u: k for k, u in enumerate(units)}
    y = np.full((len(draws), len(units)), np.nan)
    p = np.full((len(draws), len(units)), np.nan)
    for r in rows:
        y[di[r["draw"]], ui[r["agent_id"]]] = r["y_true"]
        if r["y_pred"] is not None:
            p[di[r["draw"]], ui[r["agent_id"]]] = r["y_pred"]
    return units, y, p


def tau_b(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Kendall's tau-b between the last axis of y and of p, over pairs where both are known; NaN with no such pair.
    Works on any leading axes (draws, resamples)."""
    dy = y[..., :, None] - y[..., None, :]
    dp = p[..., :, None] - p[..., None, :]
    n = y.shape[-1]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    known = upper & ~np.isnan(dy) & ~np.isnan(dp)
    sy, sp = np.where(known, np.sign(np.nan_to_num(dy)), 0), np.where(known, np.sign(np.nan_to_num(dp)), 0)
    concordance = (sy * sp).sum(axis=(-1, -2))
    denominator = np.sqrt((sy != 0).sum(axis=(-1, -2)) * (sp != 0).sum(axis=(-1, -2)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, concordance / denominator, np.nan)


def errors(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """Per draw (or resample and draw): mean absolute error, root mean squared error and tau-b."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a draw with no predictions gives NaN, which is kept
        return {
            "mae": np.nanmean(np.abs(p - y), axis=-1),
            "rmse": np.sqrt(np.nanmean((p - y) ** 2, axis=-1)),
            "kendall_tau": tau_b(y, p),
        }


def summarize(per_draw: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation over draws, ignoring draws with no value."""
    values = per_draw[~np.isnan(per_draw)]
    if not len(values):
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std())


def bootstrap(y: np.ndarray, p: np.ndarray, measure, resamples: int, seed: int) -> dict[str, tuple[float, float]]:
    """95% intervals of each measure (averaged over draws), resampling the units (last axis) with replacement."""
    rng = np.random.default_rng(seed)
    n = y.shape[-1]
    collected = defaultdict(list)
    for start in range(0, resamples, CHUNK):
        idx = rng.integers(0, n, size=(min(CHUNK, resamples - start), n))
        for name, values in measure(y[:, idx].transpose(1, 0, 2), p[:, idx].transpose(1, 0, 2)).items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                collected[name].append(np.nanmean(values, axis=-1))
    out = {}
    for name, chunks in collected.items():
        values = np.concatenate(chunks)
        values = values[~np.isnan(values)]
        out[name] = (
            (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))) if len(values) else (None, None)
        )
    return out


def bucket_of(gap: float, width: float = BUCKET) -> int:
    """The bucket of a true gap: [0, width/2), [width/2, 3 width/2), [3 width/2, 5 width/2), ..."""
    return 0 if gap < width / 2 else int((gap - width / 2) // width) + 1


def bucket_centre(k: int, width: float = BUCKET) -> float:
    """The middle of bucket k: width/4 for the first, half as wide as the others; k times width after it."""
    return width / 4 if k == 0 else k * width


def agreement_by_gap(y: np.ndarray, p: np.ndarray, width: float = BUCKET) -> list[tuple[float, int, int, float]]:
    """Per bucket of true gap: its centre, the number of agent pairs in it, the number of (pair, draw) cases, and the
    share of those cases the predictions order the same way as the true scores.

    Every pair of units (agents) in every draw that predicts both is one case, put in the bucket of its true gap. A
    case with no true difference is left out; a case the predictions tie counts as ordered wrongly.
    """
    n = y.shape[-1]
    cases, right, pairs = defaultdict(int), defaultdict(int), defaultdict(set)
    for i in range(n):
        for j in range(i + 1, n):
            true_gap, pred_gap = y[:, i] - y[:, j], p[:, i] - p[:, j]
            for d in np.flatnonzero(~np.isnan(true_gap) & ~np.isnan(pred_gap) & (true_gap != 0)):
                k = bucket_of(abs(float(true_gap[d])), width)
                cases[k] += 1
                right[k] += bool(np.sign(pred_gap[d]) == np.sign(true_gap[d]))
                pairs[k].add((i, j))
    return [(bucket_centre(k, width), len(pairs[k]), cases[k], right[k] / cases[k]) for k in sorted(cases)]


def smallest_reliable_gap(y: np.ndarray, p: np.ndarray, reliable: float = RELIABLE, width: float = BUCKET):
    """The minimum detectable ability difference of Yauney et al. (2026): the centre of the bucket of true gap where the
    agreement curve crosses `reliable` for good, that is, the lowest bucket such that it and every larger bucket reach
    `reliable`; None if the largest does not.

    The paper takes the lowest bucket that reaches the threshold; its curves, over about 1,225 pairs per trial, rise
    smoothly, so the two agree there. With our few pairs per bucket the curve is jagged, and an early bucket can reach
    the threshold by chance; requiring every larger bucket too keeps such a bucket from counting."""
    gap = None
    for centre, _, _, share in reversed(agreement_by_gap(y, p, width)):
        if share < reliable:
            break
        gap = centre
    return gap


def pair_measures(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """For S3, with units as (first, second) columns side by side: per draw, the share of pairs whose better agent is
    predicted better, and the mean absolute error of the predicted gap."""
    true_gap = y[..., 0::2] - y[..., 1::2]
    pred_gap = p[..., 0::2] - p[..., 1::2]
    known = ~np.isnan(pred_gap) & ~np.isnan(true_gap) & (true_gap != 0)
    right = np.where(known, np.sign(pred_gap) == np.sign(true_gap), False)
    with np.errstate(invalid="ignore", divide="ignore"):
        accuracy = np.where(known.sum(-1) > 0, right.sum(-1) / known.sum(-1), np.nan)
        gap_error = np.where(
            known.sum(-1) > 0, np.where(known, np.abs(pred_gap - true_gap), 0).sum(-1) / known.sum(-1), np.nan
        )
    return {"pair_accuracy": accuracy, "gap_error": gap_error}


def pair_matrices(rows: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """S3 rows as draws by (first, second, first, second, ...) columns, one pair per fold."""
    draws = sorted({r["draw"] for r in rows})
    folds = sorted({r["fold"] for r in rows})
    di = {d: k for k, d in enumerate(draws)}
    y = np.full((len(draws), 2 * len(folds)), np.nan)
    p = np.full((len(draws), 2 * len(folds)), np.nan)
    for k, fold in enumerate(folds):
        first = fold.split(" | ")[0]
        for r in rows:
            if r["fold"] != fold:
                continue
            col = 2 * k + (0 if r["agent_id"] == first else 1)
            y[di[r["draw"]], col] = r["y_true"]
            if r["y_pred"] is not None:
                p[di[r["draw"]], col] = r["y_pred"]
    return folds, y, p


def pair_bootstrap(y: np.ndarray, p: np.ndarray, resamples: int, seed: int) -> dict[str, tuple[float, float]]:
    """95% intervals of the pair measures, resampling pairs (column pairs) with replacement."""
    rng = np.random.default_rng(seed)
    n = y.shape[-1] // 2
    collected = defaultdict(list)
    for start in range(0, resamples, CHUNK):
        idx = rng.integers(0, n, size=(min(CHUNK, resamples - start), n))
        cols = np.stack([2 * idx, 2 * idx + 1], axis=-1).reshape(idx.shape[0], -1)
        for name, values in pair_measures(y[:, cols].transpose(1, 0, 2), p[:, cols].transpose(1, 0, 2)).items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                collected[name].append(np.nanmean(values, axis=-1))
    out = {}
    for name, chunks in collected.items():
        values = np.concatenate(chunks)
        values = values[~np.isnan(values)]
        out[name] = (
            (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))) if len(values) else (None, None)
        )
    return out


def metrics(rows: list[dict], resamples: int = RESAMPLES, seed: int = 0) -> list[dict]:
    """One row per method, beta, target, split and measure."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["beta"], r["target"], r["split"])].append(r)
    out = []
    for (method, beta, target, split), g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        answered = sum(r["y_pred"] is not None for r in g) / len(g)
        base = {"method": method, "beta": beta, "target": target, "split": split, "answered": answered}
        if split == "S3":
            folds, y, p = pair_matrices(g)
            per_draw = pair_measures(y, p)
            intervals = pair_bootstrap(y, p, resamples, seed) if resamples else {}
            units = len(folds)
        else:
            _, y, p = matrices(g)
            per_draw = errors(y, p)
            intervals = bootstrap(y, p, errors, resamples, seed) if resamples else {}
            units = y.shape[-1]
        for name, values in per_draw.items():
            mean, spread = summarize(values)
            low, high = intervals.get(name, (None, None))
            out.append(
                base
                | {
                    "measure": name,
                    "value": mean,
                    "sd_over_draws": spread,
                    "ci_low": low,
                    "ci_high": high,
                    "n_units": units,
                    "n_draws": y.shape[0],
                }
            )
        if split == "S1":
            empty = {"sd_over_draws": None, "ci_low": None, "ci_high": None, "n_draws": y.shape[0]}
            out.append(
                base
                | empty
                | {"measure": "smallest_reliable_gap", "value": smallest_reliable_gap(y, p), "n_units": y.shape[-1]}
            )
            out += [
                base | empty | {"measure": "agreement", "gap": centre, "value": share, "n_units": n_pairs, "n_cases": n}
                for centre, n_pairs, n, share in agreement_by_gap(y, p)
            ]
    return [{"gap": None, "n_cases": None} | r for r in out]


def print_table(rows: list[dict], target: str) -> None:
    """The main numbers for one target: tau and error for S1 and S2, pair accuracy for S3, by method and beta."""
    shown = {"S1": "kendall_tau", "S2": "kendall_tau", "S3": "pair_accuracy"}
    print(f"\ntarget: {target}")
    print(
        f"{'method':14} {'beta':>6}  " + "  ".join(f"{s + ' ' + m:>26}" for s, m in shown.items()) + f"  {'S1 MAE':>8}"
    )
    keys = sorted({(r["method"], r["beta"]) for r in rows if r["target"] == target}, key=str)
    for method, beta in keys:
        cells = []
        for split, measure in shown.items():
            r = next(
                (
                    r
                    for r in rows
                    if (r["method"], r["beta"], r["target"], r["split"], r["measure"])
                    == (method, beta, target, split, measure)
                ),
                None,
            )
            if r is None or r["value"] is None or np.isnan(r["value"]):
                cells.append(f"{'-':>26}")
            elif r["ci_low"] is None:
                cells.append(f"{r['value']:26.2f}")
            else:
                cells.append(f"{r['value']:6.2f} [{r['ci_low']:5.2f}, {r['ci_high']:5.2f}]".rjust(26))
        mae = next(
            (
                r["value"]
                for r in rows
                if (r["method"], r["beta"], r["target"], r["split"], r["measure"])
                == (method, beta, target, "S1", "mae")
            ),
            None,
        )
        print(f"{method:14} {beta!s:>6}  " + "  ".join(cells) + (f"  {mae:8.3f}" if mae is not None else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="predictions Parquet file from analysis.predict")
    ap.add_argument("--out", required=True, help="metrics Parquet file")
    ap.add_argument("--resamples", type=int, default=RESAMPLES, help="bootstrap resamples; 0 for none")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = os.path.dirname(args.out) or "."
    record = provenance.start(out_dir, vars(args), name="provenance_metrics.json")
    rows = metrics(store.read_parquet(args.predictions), args.resamples, args.seed)
    store.write_parquet(rows, args.out)
    for target in sorted({r["target"] for r in rows}):
        print_table(rows, target)
    provenance.finish(out_dir, record)


if __name__ == "__main__":
    main()
