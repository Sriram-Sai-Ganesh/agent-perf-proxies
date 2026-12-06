import numpy as np
import pytest

from analysis import metrics, predict
from analysis.predict import ALL, Truth, band_of, held_out_sets, predict_fold, predictions, variant_pairs
from core.agent import AgentSpec


def spec(agent_id: str, base: str, scaffold: str = "react", adapter: str | None = None, thinking: bool = False):
    return AgentSpec(agent_id, base, f"hub/{base}", adapter, None, scaffold, thinking)


SPECS = {
    s.id: s
    for s in [
        spec("m/none/react", "m"),
        spec("m/none/notepad", "m", "notepad"),
        spec("m/a1/react", "m", adapter="a1"),
        spec("m/a2/react", "m", adapter="a2"),
        spec("m/a1/notepad", "m", "notepad", adapter="a1"),
        spec("m/none/react-think", "m", thinking=True),
        spec("n/none/react", "n"),
        spec("n/none/verify", "n", "verify"),
        spec("k/none/react", "k"),
    ]
}
SCORES = {a: 0.1 * (k + 1) for k, a in enumerate(sorted(SPECS))}  # true score of each agent, all different


def episodes(scores: dict[str, float], seeds=(0, 1), tasks=("t30", "t60", "t90")) -> list[dict]:
    """Episodes whose mean progress is the agent's score; seed 1 a little above seed 0."""
    out = []
    for a, s in scores.items():
        for seed in seeds:
            for t in tasks:
                out.append({"agent_id": a, "item_id": t, "seed": seed, "progress": s + 0.01 * seed})
    return out


GOLD = {"t30": 35, "t60": 60, "t90": 95}


def features_rows(values: dict[str, float | None], method="B2", beta=0.05, draw="0", seed=None) -> dict:
    return {(method, beta, draw): {a: {"feature": v, "episode_seed": seed, "c_full": 1e6} for a, v in values.items()}}


def test_band_of_and_truth_by_band_and_seed():
    assert band_of(29, (30, 50, 80)) is None
    assert band_of(30, (30, 50, 80)) == "gold 30-49" and band_of(79, (30, 50, 80)) == "gold 50-79"
    assert band_of(500, (30, 50, 80)) == "gold 80+"
    truth = Truth(episodes({"x": 0.5}), GOLD)
    assert truth.targets == [ALL, "gold 30-49", "gold 50-79", "gold 80+"]
    assert truth.score("x", ALL) == pytest.approx(0.505)
    assert truth.score("x", ALL, without_seed=1) == pytest.approx(0.5)
    assert truth.seed_score("x", "gold 80+", 1) == pytest.approx(0.51)


def test_variant_pairs_differ_in_exactly_one_way_within_a_base_model():
    pairs = set(variant_pairs(sorted(SPECS), SPECS))
    assert ("m/none/notepad", "m/none/react") in pairs  # scaffold
    assert ("m/a1/react", "m/none/react") in pairs and ("m/a1/react", "m/a2/react") in pairs  # adapter, adapter mix
    assert ("m/none/react", "m/none/react-think") in pairs  # thinking
    assert ("m/a1/notepad", "m/a1/react") in pairs
    assert ("m/a1/notepad", "m/none/react") not in pairs  # two differences
    assert ("n/none/react", "m/none/react") not in pairs and ("k/none/react", "n/none/react") not in pairs
    assert ("n/none/react", "n/none/verify") in pairs


def test_s2_holds_out_every_variant_of_a_base_model():
    folds = dict(held_out_sets("S2", sorted(SPECS), SPECS))
    assert sorted(folds) == ["k", "m", "n"] and len(folds["m"]) == 6


def test_a_perfect_feature_predicts_the_true_scores():
    feats = {a: [s] for a, s in SCORES.items()}
    for a, s in SCORES.items():
        assert predict_fold(feats, SCORES, [a])[a] == pytest.approx(s, abs=0.02)


def test_the_held_out_agents_never_enter_the_fit(monkeypatch):
    seen = []
    real = predict.fit_ridge

    def spy(x, y, strengths=predict.STRENGTHS):
        seen.append({float(v) for v in x[:, 0]})
        return real(x, y, strengths)

    monkeypatch.setattr(predict, "fit_ridge", spy)
    feats = {a: [s + 1000 * (a == "m/a2/react")] for a, s in SCORES.items()}  # a marked value for one agent
    out = predict_fold(feats, SCORES, ["m/a2/react", "n/none/react"])
    assert set(out) == {"m/a2/react", "n/none/react"} and all(v is not None for v in out.values())
    assert seen and all(SCORES["n/none/react"] not in xs and max(xs) < 1000 for xs in seen)


def test_no_prediction_without_a_feature_or_enough_training_agents():
    feats = {a: [s] for a, s in SCORES.items()}
    feats["k/none/react"] = None
    assert predict_fold(feats, SCORES, ["k/none/react"]) == {"k/none/react": None}
    first, *_ = few = {a: SCORES[a] for a in list(SCORES)[:3]}
    assert predict_fold(feats, few, [first]) == {first: None}


def test_b1_is_checked_against_the_other_seed_only():
    truth = Truth(episodes(SCORES), GOLD)
    feats = features_rows({a: s for a, s in SCORES.items()}, method="B1", draw="0/0", seed=0)
    rows = [r for r in predictions(truth, feats, {}, SPECS, splits=("S1",)) if r["method"] == "B1"]
    assert rows and all(r["target"] in truth.targets for r in rows)
    for r in rows:
        assert r["y_true"] == pytest.approx(truth.score(r["agent_id"], r["target"], without_seed=0))
        assert r["y_pred"] == SCORES[r["agent_id"]]


def test_pace_chooses_its_questions_from_the_training_agents_only(monkeypatch):
    chosen_from = []
    real = predict.pace.choose_questions

    def spy(correct, scores, n=100):
        chosen_from.append(set(scores))
        return real(correct, scores, n)

    monkeypatch.setattr(predict.pace, "choose_questions", spy)
    rng = np.random.default_rng(0)
    items = {a: {f"q{i}": (bool(rng.random() < s + 0.2), 10) for i in range(30)} for a, s in SCORES.items()}
    truth = Truth(episodes(SCORES), GOLD)
    feats = features_rows({a: 0.5 for a in SCORES}, method="B3", beta=0.1)
    rows = [r for r in predictions(truth, feats, items, SPECS, splits=("S1", "S3")) if r["method"] == "B3-PACE"]
    assert rows and any(r["y_pred"] is not None for r in rows)
    # one choice per fold, in the order the folds are run; each from exactly the agents not held out
    held = [
        set(h) for _ in truth.targets for split in ("S1", "S3") for _, h in held_out_sets(split, sorted(SCORES), SPECS)
    ]
    assert len(chosen_from) == len(held)
    assert all(c == set(SCORES) - h for c, h in zip(chosen_from, held, strict=True))


def test_seed_to_seed_rows_are_the_noise_floor():
    truth = Truth(episodes(SCORES), GOLD)
    rows = [r for r in predictions(truth, {}, {}, SPECS, splits=("S1",)) if r["method"] == "seed-to-seed"]
    assert len(rows) == 2 * len(SCORES) * len(truth.targets)
    assert all(abs(r["y_pred"] - r["y_true"]) == pytest.approx(0.01) for r in rows)


def test_tau_b_matches_hand_counts():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.tau_b(y, y) == pytest.approx(1.0)
    assert metrics.tau_b(y, -y) == pytest.approx(-1.0)
    assert metrics.tau_b(y, np.array([1.0, 3.0, 2.0, 4.0])) == pytest.approx(4 / 6)  # 5 agree, 1 disagrees
    assert np.isnan(metrics.tau_b(y, np.array([np.nan, np.nan, np.nan, 1.0])))
    assert metrics.tau_b(y, np.array([1.0, 2.0, np.nan, 4.0])) == pytest.approx(1.0)  # pairs with a gap are left out


def test_pair_measures_and_smallest_reliable_gap():
    # two pairs as (first, second) columns: the first pair right, the second wrong
    y = np.array([[0.5, 0.3, 0.2, 0.4]])
    p = np.array([[0.6, 0.1, 0.3, 0.1]])
    out = metrics.pair_measures(y, p)
    assert out["pair_accuracy"][0] == 0.5 and out["gap_error"][0] == pytest.approx((0.3 + 0.4) / 2)
    # three agents, three draws: the pair 0.6 apart is always right, the pair 0.2 apart right in 2 of 3
    y3 = np.tile([0.1, 0.3, 0.7], (3, 1))
    p3 = np.array([[0.1, 0.3, 0.7], [0.3, 0.1, 0.7], [0.1, 0.3, 0.7]])
    assert metrics.smallest_reliable_gap(y3, p3, reliable=0.95) == pytest.approx(0.4)
    assert metrics.smallest_reliable_gap(y3, p3, reliable=0.6) == pytest.approx(0.2)


def test_metrics_end_to_end_on_a_perfect_and_a_useless_method():
    truth = Truth(episodes(SCORES), GOLD)
    rng = np.random.default_rng(1)
    feats = features_rows(dict(SCORES)) | features_rows({a: float(rng.random()) for a in SCORES}, method="B3")
    rows = metrics.metrics(predictions(truth, feats, {}, SPECS), resamples=50)
    get = {(r["method"], r["target"], r["split"], r["measure"]): r for r in rows}
    assert get[("B2", ALL, "S1", "kendall_tau")]["value"] > 0.9
    assert get[("B2", ALL, "S3", "pair_accuracy")]["value"] == 1.0
    assert get[("B2", ALL, "S1", "kendall_tau")]["ci_low"] is not None
    assert get[("B3", ALL, "S1", "kendall_tau")]["value"] < get[("B2", ALL, "S1", "kendall_tau")]["value"]
    assert get[("seed-to-seed", ALL, "S1", "mae")]["value"] == pytest.approx(0.01)
    assert get[("B2", ALL, "S1", "smallest_reliable_gap")]["value"] is not None


def test_figures_render_from_metrics(tmp_path):
    from analysis import figures

    truth = Truth(episodes(SCORES), GOLD)
    feats = features_rows(dict(SCORES)) | features_rows(dict(SCORES), beta=0.1)
    rows = metrics.metrics(predictions(truth, feats, {}, SPECS), resamples=20)
    figs = [("by_budget", figures.by_budget(rows)), ("by_length", figures.by_length(rows, 0.05))]
    for name, fig in [*figs, ("by_gap", figures.by_gap(rows, 0.05))]:
        fig.savefig(tmp_path / f"{name}.png")
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_gap_buckets_follow_the_paper():
    # buckets [0, w/2), [w/2, 3w/2), ...; centres w/4, w, 2w, ...
    assert metrics.bucket_of(0.0, 1.0) == 0 and metrics.bucket_of(0.49, 1.0) == 0
    assert metrics.bucket_of(0.5, 1.0) == 1 and metrics.bucket_of(1.49, 1.0) == 1 and metrics.bucket_of(1.5, 1.0) == 2
    assert metrics.bucket_centre(0, 1.0) == 0.25 and metrics.bucket_centre(3, 1.0) == 3.0


def test_agreement_pools_pairs_and_draws_in_a_bucket_and_counts_ties_as_wrong():
    # two draws; agents 0 and 1 are 0.1 apart, 1 and 2 also 0.1 apart, 0 and 2 0.2 apart
    y = np.tile([0.1, 0.2, 0.3], (2, 1))
    p = np.array([[0.1, 0.2, 0.3], [0.2, 0.2, 0.25]])  # second draw: a tie on (0, 1), (1, 2) and (0, 2) right
    curve = {round(c, 6): (pairs, cases, share) for c, pairs, cases, share in metrics.agreement_by_gap(y, p, 0.1)}
    assert curve[0.1] == (2, 4, 0.75)  # 4 cases of the two 0.1 pairs; the tie is wrong
    assert curve[0.2] == (1, 2, 1.0)
    assert metrics.smallest_reliable_gap(y, p, reliable=0.8, width=0.1) == pytest.approx(0.2)
    assert metrics.smallest_reliable_gap(y, p, reliable=0.7, width=0.1) == pytest.approx(0.1)


def test_a_bucket_that_reaches_the_threshold_by_chance_does_not_count():
    # true scores 0, 0.1, 0.3: gaps 0.1, 0.2, 0.3; two of five draws swap the agents 0.2 apart
    y = np.tile([0.0, 0.1, 0.3], (5, 1))
    p = np.array([[0, 1, 2]] * 3 + [[0, 2, 1]] * 2, dtype=float)
    curve = [(round(c, 6), s) for c, _, _, s in metrics.agreement_by_gap(y, p, 0.1)]
    assert curve == [(0.1, 1.0), (0.2, 0.6), (0.3, 1.0)]
    # the 0.1 bucket reaches 0.8, but the curve only stays above it from 0.3
    assert metrics.smallest_reliable_gap(y, p, reliable=0.8, width=0.1) == pytest.approx(0.3)
