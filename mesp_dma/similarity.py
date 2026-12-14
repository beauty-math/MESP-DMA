"""Fold-specific fusion and propagation for Full controls only."""

import numpy as np


def norm_sim(S):
    S = np.nan_to_num(S.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    S = (S + S.T) / 2.0
    mn, mx = float(S.min()), float(S.max())
    if mx > mn:
        S = (S - mn) / (mx - mn)
    np.fill_diagonal(S, 1.0)
    return S.astype(np.float32)


def gip(X):
    X = X.astype(np.float32)
    sq = (X * X).sum(1)
    gamma = 1.0 / (sq.mean() + 1e-8)
    D = sq[:, None] + sq[None, :] - 2 * (X @ X.T)
    return norm_sim(np.exp(-gamma * np.maximum(D, 0)))


def topk_adj(S, k=20):
    n = S.shape[0]
    A = np.zeros_like(S, dtype=np.float32)
    for i in range(n):
        idx = np.argsort(S[i])[-(k + 1) :]
        idx = idx[idx != i]
        if len(idx) > k:
            idx = idx[-k:]
        A[i, idx] = S[i, idx]
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 1.0)
    d = A.sum(1)
    D = 1.0 / np.sqrt(d + 1e-8)
    return (D[:, None] * A * D[None, :]).astype(np.float32)


def snf2(S1, S2, k=20, steps=8):
    S1, S2 = norm_sim(S1), norm_sim(S2)

    def P(S):
        Pm = S / (2 * ((S.sum(1) - np.diag(S))[:, None] + 1e-8))
        np.fill_diagonal(Pm, 0.5)
        return Pm.astype(np.float32)

    def K(S):
        out = np.zeros_like(S, dtype=np.float32)
        for i in range(S.shape[0]):
            idx = np.argsort(S[i])[-(k + 1) :]
            idx = idx[idx != i]
            if len(idx) > k:
                idx = idx[-k:]
            out[i, idx] = S[i, idx] / (S[i, idx].sum() + 1e-8)
        return out

    Ps = [P(S1), P(S2)]
    Ks = [K(S1), K(S2)]
    for _ in range(steps):
        Ps = [P(norm_sim(Ks[0] @ Ps[1] @ Ks[0].T)), P(norm_sim(Ks[1] @ Ps[0] @ Ks[1].T))]
    return norm_sim((Ps[0] + Ps[1]) / 2)
