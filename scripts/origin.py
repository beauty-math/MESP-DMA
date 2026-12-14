"""Table S9c. Database-origin scores under four frozen candidate spaces."""

import argparse
from pathlib import Path

import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
SEED = 20260810
N_BOOTSTRAP = 2000


def normalize_name(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def read_names(path):
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]


def pair_key(data, drug, microbe):
    return f"{data['drug_keys'][int(drug)]}||{data['microbe_keys'][int(microbe)]}"


def relation_features(data, frame):
    drug = data["drug_embedding"][frame.drug_idx0.to_numpy(dtype=int)]
    microbe = data["microbe_embedding"][frame.microbe_idx0.to_numpy(dtype=int)]
    return np.concatenate([drug, microbe, drug * microbe, np.abs(drug - microbe)], axis=1).astype(
        np.float32
    )


def grouped_bootstrap(labels, scores, groups):
    labels = np.asarray(labels, dtype=int)
    groups = np.asarray(groups, dtype=object)
    unique = np.unique(groups)
    idx = np.searchsorted(unique, groups)
    indices = np.split(np.argsort(idx, kind="stable"), np.cumsum(np.bincount(idx))[:-1])
    rng = np.random.default_rng(SEED)
    aucs = []
    for _ in range(N_BOOTSTRAP):
        sampled = rng.choice(len(unique), len(unique), replace=True)
        rows = np.concatenate([indices[group] for group in sampled])
        if np.unique(labels[rows]).size == 2:
            aucs.append(roc_auc_score(labels[rows], scores[rows]))
    return float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975)), float(np.median(aucs))


def fit_one_fold(features, labels, groups, fold, train_index, test_index):
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=3000,
                    random_state=SEED + fold,
                ),
            ),
        ]
    )
    model.fit(features[train_index], labels[train_index])
    score = model.predict_proba(features[test_index])[:, 1]
    return (
        fold,
        test_index,
        score,
        {
            "fold": fold,
            "auc": float(roc_auc_score(labels[test_index], score)),
            "n_train": len(train_index),
            "n_test": len(test_index),
            "test_mdad": int(np.sum(labels[test_index] == 0)),
            "test_abiofilm": int(np.sum(labels[test_index] == 1)),
            "test_groups": int(np.unique(groups[test_index]).size),
        },
    )


def run(environment, out):
    frames = []
    features = []
    for domain, (folder, suffix) in enumerate([("MDAD2470", "mdad"), ("aBiofilm", "abiofilm")]):
        root = BASE / "data" / folder
        frame = pd.read_csv(BASE / "data/origin" / f"{environment}_{suffix}_pairs.csv")
        data = {}
        for entity in ["drug", "microbe"]:
            names = read_names(root / "processed" / f"{entity}_names.txt")
            data[entity + "_keys"] = [normalize_name(v) for v in names]
            data[entity + "_embedding"] = np.load(root / "embeddings" / f"biolinkbert_{entity}.npy")
        keys = [pair_key(data, d, m) for d, m in frame.iloc[:, :2].values]
        if keys != frame.pair_key.tolist():
            raise ValueError("Wrong pair keys for " + environment)
        frames.append(frame.assign(domain=domain))
        features.append(relation_features(data, frame))
    both = pd.concat(frames, ignore_index=True)
    labels = both.domain.values
    groups = both.pair_key.values
    X = np.vstack(features)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = np.full(len(labels), np.nan)
    for fold, (train, test) in enumerate(splitter.split(X, labels, groups), 1):
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Group leakage")
        _, _, scores[test], _ = fit_one_fold(X, labels, groups, fold, train, test)
    both.assign(score_abiofilm=scores).to_csv(out / f"{environment}_oof.csv", index=False)
    lo, hi, _ = grouped_bootstrap(labels, scores, groups)
    row = dict(
        environment=environment,
        domain_auc_oof=roc_auc_score(labels, scores),
        ci_lower_95=lo,
        ci_upper_95=hi,
        n_unique_pair_groups=len(set(groups)),
    )
    print(row, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=Path("runs/origin"), type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    spaces = ["native_uniform", "native_degree_matched", "shared_independent", "shared_identical"]
    rows = pd.DataFrame([run(env, out) for env in spaces])
    rows.to_csv(out / "origin.csv", index=False)


if __name__ == "__main__":
    main()
