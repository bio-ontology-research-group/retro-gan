"""Native association retrieval metrics with multiple positives and exact tie expectations."""
import math
import numpy as np


def query_metrics(scores, positives, ks=(1, 5, 10)):
    scores = np.asarray(scores, dtype=float)
    pos = np.asarray(positives, dtype=bool)
    if scores.ndim != 1 or pos.shape != scores.shape or not pos.any():
        raise ValueError("Need one finite score per candidate and at least one observed positive")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    best = scores[pos].max()
    better = int(np.sum(scores > best))
    tied = scores == best
    n = int(tied.sum())
    m = int((tied & pos).sum())
    denominator = math.comb(n, m)
    reciprocal = sum(math.comb(n-j, m-1)/denominator/(better+j) for j in range(1, n-m+2))
    out = {"mrr": reciprocal}
    for k in ks:
        available = min(n, max(0, k-better))
        miss = math.comb(n-available, m)/denominator if n-available >= m else 0.
        out[f"hit@{k}"] = 1.-miss
        # Expected recall of all observed positives, including lower-scored ones.
        recall = 0.
        for score in np.unique(scores[pos]):
            high = int(np.sum(scores > score))
            tie = scores == score
            frac = min(int(tie.sum()), max(0, k-high))/int(tie.sum())
            recall += int((tie & pos).sum())*frac/int(pos.sum())
        out[f"recall@{k}"] = recall
    return out


def evaluate_retrieval(scores, positives, query_groups=None):
    scores, positives = np.asarray(scores), np.asarray(positives)
    if scores.ndim != 2 or positives.shape != scores.shape or min(scores.shape) < 2:
        raise ValueError("Retrieval requires at least two queries and two candidates")
    if query_groups is not None and len(query_groups) != len(scores):
        raise ValueError("query_groups length differs from query count")
    per_query = [query_metrics(s, p) for s, p in zip(scores, positives)]
    result = {key: float(np.mean([r[key] for r in per_query])) for key in per_query[0]}
    result.update({"n_queries": len(scores), "n_candidates": scores.shape[1],
                   "tie_policy": "exact_expectation_under_uniform_tie_order",
                   "task": "observed_native_association_retrieval_not_binding"})
    if query_groups is not None:
        groups = {}
        for group, metrics in zip(query_groups, per_query):
            if group not in (None, ""):
                groups.setdefault(str(group), []).append(metrics)
        if groups:
            result["family_macro"] = {key: float(np.mean([
                np.mean([r[key] for r in rows]) for rows in groups.values()]))
                for key in per_query[0]}
            result["n_annotated_query_groups"] = len(groups)
    return result
