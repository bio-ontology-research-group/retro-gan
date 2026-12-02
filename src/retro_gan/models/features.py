"""Deterministic compositional controls, fit without looking at labels."""
from itertools import product
import math
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
RNA = "ACGU"


def sequence_features(sequences, kind):
    alphabet, max_k = (AA, 2) if kind == "rt" else (RNA, 3)
    vocabulary = ["".join(t) for k in range(1, max_k+1) for t in product(alphabet, repeat=k)]
    index = {k: i for i, k in enumerate(vocabulary)}
    out = np.zeros((len(sequences), len(index)+2), dtype=np.float64)
    for row, seq in enumerate(sequences):
        if not seq:
            raise ValueError("Empty sequence")
        for k in range(1, max_k+1):
            denominator = max(1, len(seq)-k+1)
            for j in range(len(seq)-k+1):
                term = seq[j:j+k]
                if term in index:
                    out[row, index[term]] += 1./denominator
        out[row, -2] = math.log1p(len(seq)) / 10.
        out[row, -1] = sum(c not in alphabet for c in seq)/len(seq)
    return out


def unit_rows(matrix):
    matrix = np.asarray(matrix, dtype=float)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


class RidgePairScorer:
    """Regress RT features onto average observed partner features.

    Repeated provenance rows do not alter target weight. This fits observed
    associations only; no unmeasured swapped pair receives a negative label.
    """
    def __init__(self, alpha=1.):
        if alpha <= 0:
            raise ValueError("Ridge penalty must be positive")
        self.alpha = alpha

    def fit(self, rt_features, rna_features, observed):
        x, y = np.asarray(rt_features), np.asarray(rna_features)
        observed = np.asarray(observed, dtype=bool)
        if observed.shape != (len(x), len(y)) or not observed.any(axis=1).all():
            raise ValueError("Each RT needs an observed RNA association")
        self.xmean = x.mean(axis=0)
        self.xscale = np.maximum(x.std(axis=0), 1e-4)
        x = (x-self.xmean)/self.xscale
        target = observed @ y / observed.sum(axis=1, keepdims=True)
        self.ymean = target.mean(axis=0)
        target = target-self.ymean
        # Dual solve scales with number of RTs, not foundation embedding width.
        self.weights = x.T @ np.linalg.solve(x @ x.T + self.alpha*np.eye(len(x)), target)
        return self

    def predict(self, rt_features, rna_features):
        transformed = (np.asarray(rt_features)-self.xmean)/self.xscale
        pred = transformed @ self.weights + self.ymean
        return unit_rows(pred) @ unit_rows(rna_features).T


def neighbor_scores(train_rt, train_rna, train_observed, query_rt, candidate_rna):
    """Transfer the closest training RT's RNA profile, then score RNA similarity."""
    similarity = unit_rows(query_rt) @ unit_rows(train_rt).T
    # Average all exact feature ties rather than using input order as a signal.
    tied = np.isclose(similarity, similarity.max(axis=1, keepdims=True), atol=1e-10, rtol=0)
    profile = np.asarray(train_observed, dtype=float)
    profile /= profile.sum(axis=1, keepdims=True)
    targets = (tied / tied.sum(axis=1, keepdims=True)) @ profile @ train_rna
    return unit_rows(targets) @ unit_rows(candidate_rna).T
