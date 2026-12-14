"""Verify degree-matched and shared sets against the six frozen pair lists."""

import pandas as pd
import numpy as np
from origin import BASE, SEED, pair_key, read_names, normalize_name


def add_keys(data, frame):
    frame = frame.copy()
    frame["pair_key"] = [
        pair_key(data, drug, microbe)
        for drug, microbe in frame[["drug_idx0", "microbe_idx0"]].itertuples(index=False, name=None)
    ]
    frame["drug_key"] = [data["drug_keys"][int(value)] for value in frame.drug_idx0]
    frame["microbe_key"] = [data["microbe_keys"][int(value)] for value in frame.microbe_idx0]
    frame["domain"] = data["domain"]
    frame["domain_name"] = data["name"]
    return frame


def degree_bins(degree):
    # Rank-based quartiles remain defined even when many entities have degree one.
    ranks = pd.Series(degree).rank(method="first").to_numpy()
    return np.minimum((4 * (ranks - 1) / len(ranks)).astype(int), 3)


def degree_matched_negatives(data, union_positive_keys, rng):
    positive = data["positive"]
    drug_degree = np.bincount(positive.drug_idx0, minlength=len(data["drug_names"]))
    microbe_degree = np.bincount(positive.microbe_idx0, minlength=len(data["microbe_names"]))
    drug_bin = degree_bins(drug_degree)
    microbe_bin = degree_bins(microbe_degree)
    target = (
        pd.DataFrame(
            {
                "drug_bin": drug_bin[positive.drug_idx0.to_numpy(dtype=int)],
                "microbe_bin": microbe_bin[positive.microbe_idx0.to_numpy(dtype=int)],
            }
        )
        .value_counts()
        .to_dict()
    )
    own_positive = set(map(tuple, positive.to_numpy(dtype=int)))
    candidates = {}
    for drug in range(len(data["drug_names"])):
        for microbe in range(len(data["microbe_names"])):
            if (drug, microbe) in own_positive or pair_key(
                data, drug, microbe
            ) in union_positive_keys:
                continue
            candidates.setdefault((drug_bin[drug], microbe_bin[microbe]), []).append(
                (drug, microbe)
            )
    selected = []
    exact = 0
    used = set()
    for bin_key, count in target.items():
        pool = np.asarray(candidates.get(bin_key, []), dtype=int)
        if len(pool) >= count:
            chosen = pool[rng.choice(len(pool), count, replace=False)]
        else:
            chosen = pool
        exact += len(chosen)
        if len(chosen) == 0:
            continue
        for pair in np.atleast_2d(chosen):
            used.add((int(pair[0]), int(pair[1])))
            selected.append((int(pair[0]), int(pair[1])))
    if len(selected) < len(positive):
        all_candidates = [
            pair for values in candidates.values() for pair in values if pair not in used
        ]
        extra_indices = rng.choice(
            len(all_candidates), len(positive) - len(selected), replace=False
        )
        selected.extend(all_candidates[index] for index in extra_indices)
    frame = pd.DataFrame(selected[: len(positive)], columns=["drug_idx0", "microbe_idx0"])
    frame = add_keys(data, frame)
    return frame, exact / len(positive)


def shared_entity_maps(mdad, abio):
    mdad_drug = {key: index for index, key in enumerate(mdad["drug_keys"])}
    abio_drug = {key: index for index, key in enumerate(abio["drug_keys"])}
    mdad_microbe = {key: index for index, key in enumerate(mdad["microbe_keys"])}
    abio_microbe = {key: index for index, key in enumerate(abio["microbe_keys"])}
    drugs = sorted(set(mdad_drug) & set(abio_drug))
    microbes = sorted(set(mdad_microbe) & set(abio_microbe))
    return mdad_drug, abio_drug, mdad_microbe, abio_microbe, drugs, microbes


def rebuild():
    def catalogue(name, folder, domain):
        directory = BASE / "data" / folder / "processed"
        result = dict(
            name=name,
            domain=domain,
            positive=pd.read_csv(directory / "positive_associations.csv")[
                ["drug_idx0", "microbe_idx0"]
            ],
        )
        for entity in ["drug", "microbe"]:
            names = read_names(directory / f"{entity}_names.txt")
            result[entity + "_names"] = names
            result[entity + "_keys"] = [normalize_name(x) for x in names]
        return result

    mdad = catalogue("MDAD", "MDAD2470", 0)
    abio = catalogue("aBiofilm", "aBiofilm", 1)
    positive_keys = set(add_keys(mdad, mdad["positive"]).pair_key) | set(
        add_keys(abio, abio["positive"]).pair_key
    )
    rng = np.random.default_rng(SEED)
    degree_mdad, exact_mdad = degree_matched_negatives(mdad, positive_keys, rng)
    degree_abio, exact_abio = degree_matched_negatives(abio, positive_keys, rng)

    mdad_drug, abio_drug, mdad_microbe, abio_microbe, shared_drugs, shared_microbes = (
        shared_entity_maps(mdad, abio)
    )
    shared_candidates = [
        (drug, microbe)
        for drug in shared_drugs
        for microbe in shared_microbes
        if f"{drug}||{microbe}" not in positive_keys
    ]
    shared_count = len(mdad["positive"])
    identical_keys = [
        shared_candidates[index]
        for index in rng.choice(len(shared_candidates), shared_count, replace=False)
    ]
    shared_identical_mdad = pd.DataFrame(
        [(mdad_drug[d], mdad_microbe[m]) for d, m in identical_keys],
        columns=["drug_idx0", "microbe_idx0"],
    )
    shared_identical_abio = pd.DataFrame(
        [(abio_drug[d], abio_microbe[m]) for d, m in identical_keys],
        columns=["drug_idx0", "microbe_idx0"],
    )
    independent_mdad_keys = [
        shared_candidates[index]
        for index in rng.choice(len(shared_candidates), shared_count, replace=False)
    ]
    independent_abio_keys = [
        shared_candidates[index]
        for index in rng.choice(len(shared_candidates), shared_count, replace=False)
    ]
    shared_independent_mdad = pd.DataFrame(
        [(mdad_drug[d], mdad_microbe[m]) for d, m in independent_mdad_keys],
        columns=["drug_idx0", "microbe_idx0"],
    )
    shared_independent_abio = pd.DataFrame(
        [(abio_drug[d], abio_microbe[m]) for d, m in independent_abio_keys],
        columns=["drug_idx0", "microbe_idx0"],
    )

    environments = {
        "native_degree_matched": (degree_mdad, degree_abio),
        "shared_independent": (shared_independent_mdad, shared_independent_abio),
        "shared_identical": (shared_identical_mdad, shared_identical_abio),
    }

    for env, parts in environments.items():
        for suffix, frame in zip(["mdad", "abiofilm"], parts):
            columns = ["drug_idx0", "microbe_idx0"]
            ref = pd.read_csv(BASE / "data/origin" / f"{env}_{suffix}_pairs.csv")
            np.testing.assert_array_equal(ref[columns], frame[columns])
        print("Verified", env)


if __name__ == "__main__":
    rebuild()
