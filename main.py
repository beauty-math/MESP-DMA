"""Train and evaluate the eight configurations in Supplementary Table S1."""

import argparse
from pathlib import Path
import pandas as pd
import torch
from mesp_dma.data import load_config
from mesp_dma.training import train_one, evaluate, SETTINGS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/imdad.json"))
    parser.add_argument("--data-root", type=Path, help="Directory of one dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--variant", choices=[*SETTINGS, "all"])
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6))
    parser.add_argument(
        "--epochs",
        type=int,
        help="Shorten training for testing. Keep the original sampling schedule.",
    )
    parser.add_argument("--stage", choices=["both", "train", "evaluate"], default="both")
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    spec = load_config(args.config)
    device = torch.device(args.device)
    root = args.data_root or Path("data") / spec["folder"]
    folds = args.folds or spec["folds"]
    chosen = args.variant or spec["variant"]
    labels = list(SETTINGS) if chosen == "all" else [chosen]
    epochs = args.epochs if args.epochs is not None else spec["epochs"]
    if not 1 <= epochs <= spec["epochs"] or len(set(folds)) != len(folds):
        parser.error("Invalid epoch budget or duplicate fold")
    summary = args.output_dir / spec["folder"]
    plan = [
        (root, spec, k, label, device, summary / label / f"fold_{k}")
        for label in labels
        for k in folds
    ]
    if args.stage != "evaluate":
        for job in plan:
            train_one(*job, epochs)
    if args.stage != "train":
        rows = pd.DataFrame([evaluate(*job) for job in plan])
        print(
            rows.groupby("configuration")[["aupr", "auroc"]].agg(["mean", "std"])
            if len(folds) > 1
            else rows[["configuration", "fold", "aupr", "auroc"]].to_string(index=False)
        )
        rows.to_csv(summary / (chosen + "_folds.csv"), index=False)


if __name__ == "__main__":
    main()
