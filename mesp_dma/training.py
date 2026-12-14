"""Full-batch training followed by separate frozen-model scoring."""

from __future__ import annotations
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from .features import build_features
from .metrics import metric, choose_threshold
from .model import MESPDMA
from .sampling import (
    build_training_candidate_pool,
    diagnostics_rows,
    select_unlabeled,
    validate_fixed_unlabeled,
)

# Supplement S1. Each tuple stores the run ID, feature set, identity flag and self-paced flag.
SETTINGS = {
    "MESP-DMA": ("A3", "text_only", True, True),
    "MESP-Orig": ("A2", "text_only", True, False),
    "Full-Orig": ("A0", "full", False, False),
    "Full-SP": ("A1", "full", False, True),
    "BLB-Orig": ("B4", "blb", True, False),
    "BLB-SP": ("B5", "blb", True, True),
    "Full-IdAdj-SP": ("A6", "full", True, True),
    "Full-NoText-SP": ("A7", "no_text", False, True),
}
IDS = ["drug_idx0", "microbe_idx0"]


def variant_spec(label):
    vid, mode, identity, sp = SETTINGS[label]
    return dict(
        id=vid,
        label=label,
        feature=mode,
        adj="identity" if identity else "graph",
        sampling="scsmda_self_paced" if sp else "uniform_original",
    )


def make_context(root, spec, fold, label, device):
    variant = variant_spec(label)
    directory = root / "folds" / f"fold_{fold}"
    train = pd.read_csv(directory / "train.csv")
    pos = pd.read_csv(directory / "train_pos.csv")
    val = pd.read_csv(directory / "val.csv")
    test_ids = pd.read_csv(directory / "test.csv", usecols=IDS)
    seen = set()
    for table in (train, val, test_ids):
        pairs = set(map(tuple, table[IDS].to_numpy()))
        if len(pairs) != len(table) or seen.intersection(pairs):
            raise ValueError("Duplicate pairs or split overlap")
        seen.update(pairs)
    if set(map(tuple, pos[IDS].values)) != set(map(tuple, train.loc[train.label == 1, IDS].values)):
        raise ValueError("Training positives disagree")
    features = build_features(root, spec, pos, variant["feature"], variant["adj"] == "identity")
    inputs = tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in features)
    dd, md = inputs[0].shape[1], inputs[1].shape[1]
    model = MESPDMA(dd, md, spec["hidden"], spec["dropout"]).to(device)
    return dict(
        model=model,
        encode=lambda: model.encode(*inputs),
        logits=lambda encoded, pair: model(*encoded, pair),
        train=train,
        train_pos=pos,
        val=val,
        test_pair_ids=test_ids,
        dimensions=dict(drug_input_dim=dd, microbe_input_dim=md),
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(array: np.ndarray, dtype=np.int64) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(array, dtype=dtype)).tobytes()
    ).hexdigest()


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def score_pairs(context, encoded, pairs_np, device, chunk_size=65536):
    values = []
    with torch.no_grad():
        for start in range(0, len(pairs_np), chunk_size):
            pair = torch.as_tensor(
                pairs_np[start : start + chunk_size], dtype=torch.long, device=device
            )
            values.append(torch.sigmoid(context["logits"](encoded, pair)).cpu().numpy())
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)


def train_one(root, spec, fold, label, device, out, max_epochs):
    variant = variant_spec(label)
    variant_id = variant["id"]
    SEED = spec["seed"]
    dataset = spec["dataset"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best_validation_checkpoint.pt").exists():
        raise FileExistsError(f"Choose a fresh output directory, checkpoint exists in {out}")
    seed = SEED + fold
    set_seed(seed)
    context = make_context(root, spec, fold, label, device)
    model = context["model"]
    initial_hash = state_hash(model)
    parameter_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    train = context["train"]
    val = context["val"]
    train_positive = train.loc[train.label.eq(1), ["drug_idx0", "microbe_idx0"]].to_numpy(np.int64)
    fixed_unlabeled = train.loc[train.label.eq(0), ["drug_idx0", "microbe_idx0"]].to_numpy(np.int64)
    if len(train_positive) != len(fixed_unlabeled):
        raise AssertionError("training partition is not 1:1")
    val_pairs_np = val[["drug_idx0", "microbe_idx0"]].to_numpy(np.int64)
    test_ids_np = context["test_pair_ids"][["drug_idx0", "microbe_idx0"]].to_numpy(np.int64)
    pool = build_training_candidate_pool(
        spec["n_drugs"], spec["n_microbes"], train_positive, val_pairs_np, test_ids_np
    )
    validate_fixed_unlabeled(fixed_unlabeled, pool, spec["n_drugs"], spec["n_microbes"])
    pool_flat = pool[:, 0] * spec["n_microbes"] + pool[:, 1]
    pool_lookup = np.full(spec["n_drugs"] * spec["n_microbes"], -1, dtype=np.int64)
    pool_lookup[pool_flat] = np.arange(len(pool))
    original_pairs = train[["drug_idx0", "microbe_idx0"]].to_numpy(np.int64)
    original_labels = train.label.to_numpy(np.float32)
    current_unlabeled = fixed_unlabeled.copy()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"]
    )
    best_aupr, best_state, best_epoch, bad = -1.0, None, 0, 0
    stop_epoch = max_epochs
    curves, sample_rows, bin_rows = [], [], []
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.perf_counter()
        if variant["sampling"] == "uniform_original" or epoch == 1:
            pairs_np, labels_np = original_pairs, original_labels
        else:
            pairs_np = np.vstack([train_positive, current_unlabeled])
            labels_np = np.r_[
                np.ones(len(train_positive), np.float32),
                np.zeros(len(current_unlabeled), np.float32),
            ]
            rng = np.random.default_rng(SEED + spec["offset"] + fold * 100000 + epoch * 2)
            order = rng.permutation(len(pairs_np))
            pairs_np, labels_np = pairs_np[order], labels_np[order]
        pair = torch.as_tensor(pairs_np, dtype=torch.long, device=device)
        target = torch.as_tensor(labels_np, dtype=torch.float32, device=device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        encoded = context["encode"]()
        logits = context["logits"](encoded, pair)
        loss = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=torch.tensor([1.0], device=device)
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), spec["clip_norm"])
        optimizer.step()

        evaluate_now = epoch == 1 or epoch % spec["eval_every"] == 0
        needs_update = variant["sampling"] == "scsmda_self_paced" and epoch < max_epochs
        vm = {
            key: np.nan for key in ("aupr", "auc", "accuracy", "precision", "recall", "f1", "brier")
        }
        if evaluate_now or needs_update:
            model.eval()
            with torch.no_grad():
                encoded_post = context["encode"]()
        if evaluate_now:
            val_score = score_pairs(context, encoded_post, val_pairs_np, device)
            vm = metric(val.label.to_numpy(), val_score, spec["threshold"])
            if vm["aupr"] > best_aupr:
                best_aupr, best_epoch, bad = vm["aupr"], epoch, 0
                best_state = {
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                }
            else:
                bad += spec["eval_every"]

        selected_score = torch.sigmoid(logits.detach()[target.eq(0)]).cpu().numpy()
        fallback, alpha, jaccard = "fixed_historical_train_unlabeled", np.nan, 1.0
        if needs_update:
            candidate_scores = score_pairs(context, encoded_post, pool, device, spec["chunk_size"])
            rng = np.random.default_rng(SEED + spec["offset"] + fold * 100000 + epoch + 1)
            next_unlabeled, diag = select_unlabeled(
                "scsmda_self_paced",
                pool,
                len(train_positive),
                rng,
                epoch_index=epoch,
                n_epochs=spec["epochs"],
                candidate_scores=candidate_scores,
                k_bins=spec["bins"],
            )
            prev = set(map(tuple, current_unlabeled.tolist()))
            nxt = set(map(tuple, next_unlabeled.tolist()))
            jaccard = len(prev & nxt) / len(prev | nxt)
            selected_idx = pool_lookup[
                next_unlabeled[:, 0] * spec["n_microbes"] + next_unlabeled[:, 1]
            ]
            selected_score = candidate_scores[selected_idx]
            current_unlabeled = next_unlabeled
            fallback, alpha = diag.fallback, diag.alpha
            for row in diagnostics_rows(diag):
                bin_rows.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "variant_id": variant_id,
                        "source_epoch": epoch,
                        "target_epoch": epoch + 1,
                        **row,
                    }
                )
        if len(current_unlabeled) != len(train_positive) or len(
            np.unique(current_unlabeled, axis=0)
        ) != len(current_unlabeled):
            raise AssertionError("invalid selected unlabeled set")
        sample_rows.append(
            {
                "dataset": dataset,
                "fold": fold,
                "variant_id": variant_id,
                "sampling_mode": variant["sampling"],
                "epoch": epoch,
                "candidate_count": len(pool),
                "selected_unlabeled_count": len(current_unlabeled),
                "selected_score_mean": float(np.mean(selected_score)),
                "selected_score_sd": float(np.std(selected_score, ddof=1)),
                "selected_score_q10": float(np.quantile(selected_score, 0.1)),
                "selected_score_q50": float(np.quantile(selected_score, 0.5)),
                "selected_score_q90": float(np.quantile(selected_score, 0.9)),
                "jaccard_previous": jaccard,
                "alpha": alpha,
                "fallback": fallback,
                "selected_pair_sha256": array_hash(
                    current_unlabeled[
                        np.lexsort((current_unlabeled[:, 1], current_unlabeled[:, 0]))
                    ]
                ),
            }
        )
        curves.append(
            {
                "dataset": dataset,
                "fold": fold,
                "variant_id": variant_id,
                "sampling_mode": variant["sampling"],
                "seed": SEED,
                "epoch": epoch,
                "train_loss": float(loss.item()),
                **{f"validation_{key}": value for key, value in vm.items()},
                "epoch_seconds": time.perf_counter() - epoch_start,
                "optimizer_steps": 1,
            }
        )
        if evaluate_now:
            print(
                f"PROGRESS {dataset} fold={fold} {variant_id} epoch={epoch} val_aupr={vm['aupr']:.6f} best={best_aupr:.6f} bad={bad}"
            )
        if bad >= spec["patience"]:
            stop_epoch = epoch
            break

    total_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("no validation checkpoint selected")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        encoded = context["encode"]()
    val_score = score_pairs(context, encoded, val_pairs_np, device)
    val_metrics = metric(val.label.to_numpy(), val_score, spec["threshold"])
    checkpoint = out / "best_validation_checkpoint.pt"
    metadata = {
        "variant_id": variant_id,
        "dataset": dataset,
        "fold": fold,
        "seed": SEED,
        "best_epoch": best_epoch,
        "feature_mode": variant["feature"],
        "adjacency": variant["adj"],
        "sampling_mode": variant["sampling"],
        "maximum_epochs": max_epochs,
    }
    (out / "config.json").write_text(
        json.dumps(dict(spec, variant=label, run_epochs=max_epochs), indent=2)
    )
    torch.save({"state_dict": best_state, "metadata": metadata}, checkpoint)
    pd.DataFrame(
        {
            "drug_idx0": val.drug_idx0,
            "microbe_idx0": val.microbe_idx0,
            "label": val.label,
            "score": val_score,
        }
    ).to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "training_curves.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(out / "sampling_diagnostics.csv", index=False)
    if bin_rows:
        pd.DataFrame(bin_rows).to_csv(out / "sampling_bin_weights.csv", index=False)
    result = {
        "dataset": dataset,
        "fold": fold,
        "variant_id": variant_id,
        "model_variant": variant["label"],
        "sampling_mode": variant["sampling"],
        "seed": SEED,
        "best_epoch": best_epoch,
        "early_stopping_epoch": stop_epoch,
        "epochs_completed": len(curves),
        "optimizer_steps": len(curves),
        **{f"validation_{key}": value for key, value in val_metrics.items()},
        "model_parameter_count": parameter_count,
        **context["dimensions"],
        "total_training_seconds": total_seconds,
        "mean_epoch_seconds": float(np.mean([x["epoch_seconds"] for x in curves])),
        "peak_gpu_memory_mb": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda"
            else None
        ),
        "checkpoint_path": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint),
        "initial_state_sha256": initial_hash,
        "validation_pair_sha256": array_hash(
            val[["drug_idx0", "microbe_idx0", "label"]].to_numpy()
        ),
        "train_positive_sha256": array_hash(train_positive),
        "test_labels_loaded": False,
        "outer_test_evaluated": False,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"COMPLETE {dataset} fold={fold} {variant_id} val_aupr={val_metrics['aupr']:.6f} seconds={total_seconds:.2f}"
    )
    return result


@torch.no_grad()
def frozen(root, spec, fold, label, device, out):
    checkpoint = out / "best_validation_checkpoint.pt"
    report = json.loads((out / "metrics.json").read_text())
    if sha256(checkpoint) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = saved["metadata"]
    if (meta["dataset"], meta["fold"], meta["variant_id"]) != (
        spec["dataset"],
        fold,
        SETTINGS[label][0],
    ):
        raise ValueError("Wrong dataset, fold or configuration")
    context = make_context(root, spec, fold, label, device)
    context["model"].load_state_dict(saved["state_dict"])
    context["model"].eval()
    return context, context["encode"]()


@torch.no_grad()
def evaluate(root, spec, fold, label, device, out):
    context, encoded = frozen(root, spec, fold, label, device, out)
    val = context["val"]
    cut, best = choose_threshold(val.label, score_pairs(context, encoded, val[IDS].values, device))
    test = pd.read_csv(root / "folds" / f"fold_{fold}" / "test.csv")
    score = score_pairs(context, encoded, test[IDS].values, device)
    test[IDS + ["label"]].assign(score=score).to_csv(out / "test_predictions.csv", index=False)
    fixed = metric(test.label, score, spec["threshold"])
    chosen = metric(test.label, score, cut)
    row = dict(
        dataset=spec["dataset"],
        configuration=label,
        variant_id=SETTINGS[label][0],
        fold=fold,
        aupr=fixed["aupr"],
        auroc=fixed["auc"],
        brier=fixed["brier"],
        validation_selected_threshold=cut,
        validation_best_f1=best,
    )
    for name, metrics in [("0_5", fixed), ("val_threshold", chosen)]:
        for key in ["precision", "recall", "f1", "accuracy"]:
            row[key + "_" + name] = metrics[key]
    report = json.loads((out / "metrics.json").read_text())
    row.update(
        model_parameter_count=report["model_parameter_count"],
        training_seconds=report["total_training_seconds"],
        peak_gpu_MiB=report["peak_gpu_memory_mb"],
        best_epoch=report["best_epoch"],
        epochs_completed=report["epochs_completed"],
    )
    (out / "test_metrics.json").write_text(json.dumps(row, indent=2))
    return row
