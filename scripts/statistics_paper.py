"""Recalculate Table 2 and Tables S2–S4 and S6–S8."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


METHODS = ["PCMDA", "HGBHAN", "SMMDA", "VAE-GANMDA", "DHCLHAM", "MFLP", "KNDM", "KAMDA"]
PAIRS = [
    ("A3", "A2"),
    ("A1", "A0"),
    ("B5", "B4"),
    ("A3", "B5"),
    ("A2", "B4"),
    ("A1", "A3"),
    ("A1", "A6"),
    ("A1", "A7"),
]
FOLDERS = ["IMDAD", "aBiofilm", "MDAD2470"]


def holm(p):
    order = np.argsort(p)
    q = np.empty(len(p))
    q[order] = np.minimum(1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1)))
    return q


def contrast(d):
    idx = np.random.default_rng(20260707).integers(0, 5, (20000, 5))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return dict(
        mean=d.mean(),
        low=lo,
        high=hi,
        positive=(d > 0).sum(),
        **{f"fold_{k+1}": x for k, x in enumerate(d)},
    )


def summarize(df, groups, fields):
    result = df.groupby(groups, sort=False)[fields].agg(["mean", "std"])
    result.columns = ["_".join(c) for c in result.columns]
    return result.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("runs/complete"),
        help="Read three all_folds.csv files from a complete fresh run",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/tables"))
    parser.add_argument(
        "--baselines", type=Path, help="Optional matched-fold CSV for Tables 2 and S2"
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(args.runs / f / "all_folds.csv") for f in FOLDERS])
    if len(df) != 120 or df.duplicated(["dataset", "fold", "variant_id"]).any():
        raise ValueError("Expected three datasets × eight configurations × five matched folds")
    baseline = pd.read_csv(args.baselines, float_precision="round_trip") if args.baselines else None
    main = df[df.variant_id == "A3"].rename(columns={"configuration": "method"})
    fields = ["aupr", "auroc"]
    summary = summarize(
        pd.concat([baseline, main]) if args.baselines else main, ["dataset", "method"], fields
    )
    summary.to_csv(out / ("table_2.csv" if args.baselines else "mesp_summary.csv"), index=False)
    print(summary[summary.method == "MESP-DMA"].to_string(index=False))
    keys = ["dataset", "configuration"]
    costs = summarize(df, keys, fields + ["training_seconds"])
    costs.merge(
        df.groupby(keys, as_index=False)[["model_parameter_count", "peak_gpu_MiB"]].max(), on=keys
    ).to_csv(out / "table_s3.csv", index=False)
    diagnostic = [
        "brier",
        "precision_0_5",
        "recall_0_5",
        "f1_0_5",
        "precision_val_threshold",
        "recall_val_threshold",
        "f1_val_threshold",
    ]
    cuts = df.pivot(index=keys, columns="fold", values="validation_selected_threshold").add_prefix(
        "threshold_fold_"
    )
    summarize(df, keys, diagnostic).merge(cuts.reset_index(), on=keys).to_csv(
        out / "tables_s6_s8.csv", index=False
    )
    names = df.set_index("variant_id").configuration.to_dict()
    paired = []
    variants = []
    for dataset, g in df.groupby("dataset", sort=False):
        for field in fields:
            table = g.pivot(index="fold", columns="variant_id", values=field).sort_index()
            if table.index.tolist() != [1, 2, 3, 4, 5] or table.isna().any().any():
                raise ValueError("Incomplete matched folds")
            if args.baselines:
                controls = (
                    baseline[baseline.dataset == dataset]
                    .pivot(index="fold", columns="method", values=field)
                    .sort_index()
                )
                if (
                    table.index.tolist() != [1, 2, 3, 4, 5]
                    or not controls.index.equals(table.index)
                    or table.isna().any().any()
                    or controls.isna().any().any()
                ):
                    raise ValueError("Incomplete matched folds")
                p = [ttest_rel(table.A3, controls[m]).pvalue for m in METHODS]
                for m, raw, adj in zip(METHODS, p, holm(p)):
                    paired.append(
                        dict(
                            dataset=dataset,
                            metric=field,
                            method=m,
                            p=raw,
                            p_holm=adj,
                            **contrast((table.A3 - controls[m]).values),
                        )
                    )
            for l, r in PAIRS:
                variants.append(
                    dict(
                        dataset=dataset,
                        metric=field,
                        comparison=names[l] + " minus " + names[r],
                        **contrast((table[l] - table[r]).values),
                    )
                )
            interaction = (table.A3 - table.A2) - (table.B5 - table.B4)
            variants.append(
                dict(
                    dataset=dataset,
                    metric=field,
                    comparison="Encoder x sampling",
                    **contrast(interaction.values),
                )
            )
    if paired:
        pd.DataFrame(paired).to_csv(out / "table_s2.csv", index=False)
    pd.DataFrame(variants).to_csv(out / "table_s4.csv", index=False)


if __name__ == "__main__":
    main()
