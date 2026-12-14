"""Assemble standardized names or training-only structural controls."""

import numpy as np
from sklearn.preprocessing import StandardScaler
from .similarity import norm_sim, gip, snf2, topk_adj


def raw_views(root, config, entity):
    arrays = []
    for key, width in zip(config["text_keys"], [768, 768, 768, 2560], strict=True):
        path = root / config["embedding_dir"] / f"{key}_{entity}.npy"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run python scripts/extract_embeddings.py --config configs/{config['folder'].lower()}.json"
            )
        a = np.load(path, allow_pickle=False)
        if a.shape != (config[f"n_{entity}s"], width) or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} {entity} matrix")
        arrays.append(a)
    return np.hstack(arrays).astype(np.float32)


def build_features(root, config, train_pos, mode, identity):
    association = None
    if mode in {"full", "no_text"}:
        association = np.zeros((config["n_drugs"], config["n_microbes"]), np.float32)
        association[train_pos.drug_idx0, train_pos.microbe_idx0] = 1
    features = []
    adj = []
    for entity, profile in zip(
        ("drug", "microbe"), (association, None if association is None else association.T)
    ):
        parts = []
        n = config[f"n_{entity}s"]
        if profile is not None:
            static = []
            for file in config[entity + "_static_similarities"]:
                with np.load(root / file, allow_pickle=False) as z:
                    static.append(norm_sim(z["matrix"]))
            sim = snf2(np.mean(static, axis=0), gip(profile), config["top_k"], config["snf_steps"])
            parts.extend([sim, profile])
        if mode != "no_text":
            text = StandardScaler().fit_transform(raw_views(root, config, entity))
            parts.append(text[:, 1536:2304] if mode == "blb" else text)
        features.append(np.hstack(parts).astype(np.float32))
        adj.append(np.eye(n, dtype=np.float32) if identity else topk_adj(sim, config["top_k"]))
    return (*features, *adj)
