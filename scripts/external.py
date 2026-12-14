"""Table S9a,b transfer and S5 ranking, from trained models."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from mesp_dma.data import read_names, load_config
from mesp_dma.transfer import source_scaled, transfer_representations

ROOT = Path(__file__).resolve().parents[1]
IDS = ["drug_idx0", "microbe_idx0"]


def new_scores(folder, pairs, runs, device):
    import torch
    from mesp_dma.training import frozen, score_pairs

    cfg = load_config(ROOT / "configs" / (folder.lower() + ".json"))
    source = ROOT / "data" / folder
    if folder == "MDAD2470":
        target = ROOT / "data/aBiofilm"
        dst_cfg = load_config(ROOT / "configs/abiofilm.json")
        spaces = [source_scaled(source, target, cfg, dst_cfg, e) for e in ("drug", "microbe")]
    scores = []
    for fold in range(1, 6):
        ctx, encoded = frozen(
            source, cfg, fold, "MESP-DMA", device, runs / folder / "MESP-DMA" / f"fold_{fold}"
        )
        if folder == "MDAD2470":
            transferred = []
            for (src, dst, src_names, dst_names), rep in zip(spaces, encoded):
                transferred_np, _ = transfer_representations(
                    src, dst, rep.cpu().numpy(), src_names, dst_names, k=10, temperature=0.1
                )
                transferred.append(torch.as_tensor(transferred_np, device=device))
            encoded = transferred
        scores.append(score_pairs(ctx, encoded, pairs, device))
    return np.column_stack(scores)


def ranking(out, runs, device):
    root = ROOT / "data/IMDAD/processed"
    drugs = np.array(read_names(root / "drug_names.txt"))
    microbes = np.array(read_names(root / "microbe_names.txt"))
    known = pd.read_csv(root / "positive_associations.csv")
    eligible = np.ones((len(drugs), len(microbes)), dtype=bool)
    eligible[known.drug_idx0, known.microbe_idx0] = False
    pairs = np.argwhere(eligible)
    scores = new_scores("IMDAD", pairs, runs, device)
    if scores.shape != (205680, 5):
        raise ValueError("Expected 205680 candidates scored by five IMDAD models")
    result = pd.DataFrame(pairs, columns=IDS)
    result["drug_name"] = drugs[pairs[:, 0]]
    result["microbe_name"] = microbes[pairs[:, 1]]
    for i in range(5):
        result[f"score_fold_{i+1}"] = scores[:, i]
    result["mean_score"] = np.ascontiguousarray(scores).mean(axis=1)
    result["mean_rank"] = pd.DataFrame(scores).rank(method="average", ascending=False).mean(axis=1)
    result["rank_by_mean_score"] = result.mean_score.rank(method="min", ascending=False).astype(int)
    result["rank_by_mean_rank"] = result.mean_rank.rank(method="min").astype(int)
    a = result.nsmallest(10, "rank_by_mean_score")
    b = result.nsmallest(10, "rank_by_mean_rank")
    rho = spearmanr(result.mean_score, -result.mean_rank).statistic
    overlap = len(a.index.intersection(b.index))
    print(f"IMDAD {len(result)} pairs, Spearman {rho:.6f}, shared Top 10 {overlap}")
    a.to_csv(out / "top10_mean_score.csv", index=False)
    b.to_csv(out / "top10_mean_rank.csv", index=False)
    result.sort_values("rank_by_mean_score").to_csv(
        out / "imdad_all.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1}
    )


def transfer(out, runs, device):
    target = pd.read_csv(ROOT / "data/transfer.csv", keep_default_na=False)
    pairs = target[IDS].values
    if len(target) != 1500 or target.label.sum() != 750 or target.duplicated(IDS).any():
        raise ValueError("Invalid transfer set")
    scores = new_scores("MDAD2470", pairs, runs, device)
    rows = []

    def metrics(model, group, y, s):
        rows.append(
            dict(
                model=model,
                category=group,
                n=len(y),
                positive=int(y.sum()),
                aupr=average_precision_score(y, s),
                auroc=roc_auc_score(y, s),
            )
        )

    for i in range(5):
        metrics(i + 1, "all", target.label, scores[:, i])
        target[f"score_fold_{i+1}"] = scores[:, i]
    target["ensemble"] = scores.T.copy().mean(axis=0)
    metrics("ensemble", "all", target.label, target.ensemble)
    for category, g in target.groupby("category"):
        metrics("ensemble", category, g.label, g.ensemble)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(out / "transfer_metrics.csv", index=False)
    target.to_csv(out / "transfer_predictions.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("runs/complete"),
        help="Root of fresh MESP-DMA training outputs",
    )
    parser.add_argument("--task", choices=["ranking", "transfer", "both"], default="both")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/external"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.task != "ranking":
        transfer(out, args.runs, args.device)
    if args.task != "transfer":
        ranking(out, args.runs, args.device)


if __name__ == "__main__":
    main()
