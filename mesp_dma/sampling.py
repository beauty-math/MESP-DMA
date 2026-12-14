"""Self-paced sampling, Supplement S2.

The term ``negative`` is retained only when describing the SCSMDA paper/code.
Within this module, label-0 examples are treated as unlabeled candidates.
"""

from __future__ import annotations

from dataclasses import dataclass


import numpy as np


@dataclass(frozen=True)
class SamplingDiagnostics:
    mode: str
    epoch_index: int
    alpha: float
    candidate_count: int
    target_count: int
    k_bins: int
    bin_edges: tuple[float, ...]
    bin_populations: tuple[int, ...]
    bin_mean_hardness: tuple[float, ...]
    bin_raw_weight: tuple[float, ...]
    bin_candidate_probability: tuple[float, ...]
    bin_selected_count: tuple[int, ...]
    fallback: str


def _as_unique_pairs(pairs: np.ndarray, n_drugs: int, n_microbes: int, name: str) -> np.ndarray:
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n,2), got {pairs.shape}")
    if len(pairs) and (
        (pairs[:, 0] < 0).any()
        or (pairs[:, 0] >= n_drugs).any()
        or (pairs[:, 1] < 0).any()
        or (pairs[:, 1] >= n_microbes).any()
    ):
        raise ValueError(f"{name} contains an illegal entity ID")
    if len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError(f"{name} contains duplicate pairs")
    return pairs


def build_training_candidate_pool(
    n_drugs: int,
    n_microbes: int,
    train_positive_pairs: np.ndarray,
    validation_pair_ids: np.ndarray,
    outer_test_pair_ids: np.ndarray,
) -> np.ndarray:
    """Build the legal training-only unlabeled candidate universe.

    Only pair IDs are accepted for validation/test exclusions. No labels or model
    scores are arguments, which makes score/label leakage structurally impossible.
    """
    train_positive_pairs = _as_unique_pairs(
        train_positive_pairs, n_drugs, n_microbes, "train_positive_pairs"
    )
    validation_pair_ids = _as_unique_pairs(
        validation_pair_ids, n_drugs, n_microbes, "validation_pair_ids"
    )
    outer_test_pair_ids = _as_unique_pairs(
        outer_test_pair_ids, n_drugs, n_microbes, "outer_test_pair_ids"
    )
    blocked = np.zeros(n_drugs * n_microbes, dtype=bool)
    for arr in (train_positive_pairs, validation_pair_ids, outer_test_pair_ids):
        if len(arr):
            blocked[arr[:, 0] * n_microbes + arr[:, 1]] = True
    flat = np.flatnonzero(~blocked)
    return np.column_stack((flat // n_microbes, flat % n_microbes)).astype(np.int64)


def validate_fixed_unlabeled(
    fixed_unlabeled_pairs: np.ndarray,
    candidate_pool: np.ndarray,
    n_drugs: int,
    n_microbes: int,
) -> np.ndarray:
    fixed = _as_unique_pairs(fixed_unlabeled_pairs, n_drugs, n_microbes, "fixed_unlabeled_pairs")
    pool = _as_unique_pairs(candidate_pool, n_drugs, n_microbes, "candidate_pool")
    pool_flat = set((pool[:, 0] * n_microbes + pool[:, 1]).tolist())
    fixed_flat = (fixed[:, 0] * n_microbes + fixed[:, 1]).tolist()
    if not all(x in pool_flat for x in fixed_flat):
        raise ValueError(
            "fixed original unlabeled pairs are not a subset of the legal candidate pool"
        )
    return fixed


def alpha_schedule(epoch_index: int, n_epochs: int) -> float:
    if n_epochs < 2:
        return 0.0
    if not 0 <= epoch_index < n_epochs:
        raise ValueError("epoch_index must satisfy 0 <= epoch_index < n_epochs")
    return float(np.tan(np.pi * 0.5 * (epoch_index / max(n_epochs - 1, 1))))


def _uniform_sample(pool: np.ndarray, n_target: int, rng: np.random.Generator) -> np.ndarray:
    if n_target < 1:
        raise ValueError("n_target must be positive")
    if n_target > len(pool):
        raise ValueError("candidate pool is smaller than requested sample")
    return np.asarray(pool[rng.choice(len(pool), size=n_target, replace=False)], dtype=np.int64)


def select_unlabeled(
    mode: str,
    candidate_pool: np.ndarray,
    n_target: int,
    rng: np.random.Generator,
    *,
    epoch_index: int,
    n_epochs: int,
    candidate_scores: np.ndarray | None = None,
    fixed_original_unlabeled: np.ndarray | None = None,
    k_bins: int = 10,
) -> tuple[np.ndarray, SamplingDiagnostics]:
    """Select an equal-sized unlabeled training set.

    ``scsmda_self_paced`` follows the official source implementation rather
    than the paper's informal "borderline around 0.5" description:

    - hardness for y=0 is ``abs(probability)``;
    - ``np.histogram(..., bins=k)`` uses the observed score range;
    - raw bin weight is ``1/(mean_hardness + alpha)``;
    - candidate probability is proportional to target-bin-count/population;
    - sampling is without replacement.

    Empty/equal-score/non-finite edge cases are made explicit and deterministic.
    """
    pool = np.asarray(candidate_pool, dtype=np.int64)
    if mode == "uniform_original":
        if fixed_original_unlabeled is None:
            raise ValueError("uniform_original requires fixed_original_unlabeled")
        fixed = np.asarray(fixed_original_unlabeled, dtype=np.int64)
        if len(fixed) != n_target:
            raise ValueError("fixed original unlabeled count must equal n_target")
        diag = SamplingDiagnostics(
            mode,
            epoch_index,
            0.0,
            len(pool),
            n_target,
            0,
            (),
            (),
            (),
            (),
            (),
            (),
            "fixed_historical_train_unlabeled",
        )
        return fixed.copy(), diag
    if mode != "scsmda_self_paced":
        raise ValueError(f"Unknown sampling mode: {mode}")
    if n_target < 1 or n_target > len(pool):
        raise ValueError("Invalid sample size for candidate pool")
    if k_bins < 2:
        raise ValueError("k_bins must be at least 2")
    scores = (
        np.asarray(candidate_scores, dtype=np.float64) if candidate_scores is not None else None
    )
    if scores is None or scores.shape != (len(pool),):
        raise ValueError("candidate_scores must contain one score per candidate")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("candidate_scores must be finite probabilities in [0,1]")
    alpha = alpha_schedule(epoch_index, n_epochs)
    if len(scores) == 0:
        raise ValueError("empty candidate pool")
    if np.all(scores == scores[0]):
        chosen = _uniform_sample(pool, n_target, rng)
        diag = SamplingDiagnostics(
            mode,
            epoch_index,
            alpha,
            len(pool),
            n_target,
            k_bins,
            (),
            (),
            (),
            (),
            (),
            (),
            "equal_scores_uniform",
        )
        return chosen, diag

    hardness = np.abs(scores)  # official Eq. 27 with candidate label y=0
    populations, edges = np.histogram(hardness, bins=k_bins)
    bin_index = np.searchsorted(edges, hardness, side="right") - 1
    bin_index = np.clip(bin_index, 0, k_bins - 1)
    contributions = np.zeros(k_bins, dtype=np.float64)
    for b in range(k_bins):
        if populations[b] > 0:
            contributions[b] = hardness[bin_index == b].mean()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        raw_weights = 1.0 / (contributions + alpha)
    raw_weights[~np.isfinite(raw_weights)] = 0.0
    raw_weights[populations == 0] = 0.0
    if raw_weights.sum() <= 0:
        chosen = _uniform_sample(pool, n_target, rng)
        diag = SamplingDiagnostics(
            mode,
            epoch_index,
            alpha,
            len(pool),
            n_target,
            k_bins,
            tuple(map(float, edges)),
            tuple(map(int, populations)),
            tuple(map(float, contributions)),
            tuple(map(float, raw_weights)),
            (),
            (),
            "invalid_weights_uniform",
        )
        return chosen, diag

    desired = n_target * raw_weights / raw_weights.sum()
    # Official source applies integer truncation then +1 to every bin. We retain
    # that relative weighting, then normalize at candidate level before drawing
    # exactly n_target samples without replacement.
    desired = desired.astype(np.int64) + 1
    desired[populations == 0] = 0
    per_bin_candidate_weight = np.divide(
        desired, populations, out=np.zeros(k_bins, float), where=populations > 0
    )
    probability = per_bin_candidate_weight[bin_index].astype(np.float64)
    if not np.isfinite(probability).all() or probability.sum() <= 0 or n_target > len(pool):
        chosen = _uniform_sample(pool, n_target, rng)
        fallback = "candidate_probability_invalid_uniform"
        selected_bins = np.zeros(k_bins, dtype=int)
    else:
        probability /= probability.sum()
        chosen_idx = rng.choice(len(pool), size=n_target, replace=False, p=probability)
        chosen = pool[chosen_idx]
        selected_bins = np.bincount(bin_index[chosen_idx], minlength=k_bins)
        fallback = "none"
    diag = SamplingDiagnostics(
        mode,
        epoch_index,
        alpha,
        len(pool),
        n_target,
        k_bins,
        tuple(map(float, edges)),
        tuple(map(int, populations)),
        tuple(map(float, contributions)),
        tuple(map(float, raw_weights)),
        tuple(map(float, per_bin_candidate_weight)),
        tuple(map(int, selected_bins)),
        fallback,
    )
    if len(np.unique(chosen, axis=0)) != len(chosen):
        raise AssertionError("sampling without replacement produced duplicate pairs")
    return np.asarray(chosen, dtype=np.int64), diag


def diagnostics_rows(diag: SamplingDiagnostics) -> list[dict]:
    if not diag.bin_selected_count:
        return [
            {
                "mode": diag.mode,
                "epoch_index": diag.epoch_index,
                "alpha": diag.alpha,
                "candidate_count": diag.candidate_count,
                "target_count": diag.target_count,
                "bin": -1,
                "fallback": diag.fallback,
            }
        ]
    rows = []
    for b in range(diag.k_bins):
        rows.append(
            {
                "mode": diag.mode,
                "epoch_index": diag.epoch_index,
                "alpha": diag.alpha,
                "candidate_count": diag.candidate_count,
                "target_count": diag.target_count,
                "bin": b + 1,
                "edge_left": diag.bin_edges[b],
                "edge_right": diag.bin_edges[b + 1],
                "population": diag.bin_populations[b],
                "mean_hardness": diag.bin_mean_hardness[b],
                "raw_bin_weight": diag.bin_raw_weight[b],
                "per_candidate_weight": diag.bin_candidate_probability[b],
                "selected_count": diag.bin_selected_count[b],
                "fallback": diag.fallback,
            }
        )
    return rows
