"""Representation transfer from MDAD-2470 into the aBiofilm catalogue."""

import re
import unicodedata
import numpy as np
from sklearn.preprocessing import StandardScaler
from .features import raw_views
from .data import read_names


def normalize_name(value):
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    value = re.sub(r"\s+", " ", value)
    return re.sub(r"\s*([,;:/()\-])\s*", r"\1", value)


def transfer_representations(
    train_sem, external_sem, train_repr, train_names, external_names, k=10, temperature=0.1
):
    train_sem = train_sem / np.maximum(np.linalg.norm(train_sem, axis=1, keepdims=True), 1e-8)
    external_sem = external_sem / np.maximum(
        np.linalg.norm(external_sem, axis=1, keepdims=True), 1e-8
    )
    name_to_idx = {}
    for idx, name in enumerate(train_names):
        name_to_idx.setdefault(normalize_name(name), idx)
    output = np.zeros((len(external_names), train_repr.shape[1]), dtype=np.float32)
    exact = np.zeros(len(external_names), dtype=bool)
    for start in range(0, len(external_names), 128):
        stop = min(start + 128, len(external_names))
        sims = external_sem[start:stop] @ train_sem.T
        for local, external_idx in enumerate(range(start, stop)):
            matched = name_to_idx.get(normalize_name(external_names[external_idx]))
            if matched is not None:
                output[external_idx] = train_repr[matched]
                exact[external_idx] = True
                continue
            neighbor = np.argpartition(sims[local], -k)[-k:]
            values = sims[local, neighbor] / temperature
            values = values - values.max()
            weights = np.exp(values)
            weights = weights / weights.sum()
            output[external_idx] = weights @ train_repr[neighbor]
    return output, exact


def source_scaled(source, target, src_cfg, dst_cfg, entity):
    scaler = StandardScaler()
    src = scaler.fit_transform(raw_views(source, src_cfg, entity))
    dst = scaler.transform(raw_views(target, dst_cfg, entity))
    return (
        src,
        dst,
        read_names(source / src_cfg[entity + "_names"]),
        read_names(target / dst_cfg[entity + "_names"]),
    )
