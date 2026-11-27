"""Shared evaluation: turn a fitted model into ranking metrics against held-out ratings."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .metrics import catalog_coverage, mean_popularity_percentile, per_user_metrics, topn_from_scores

K = 10
POSITIVE = 4.0  # a held-out rating of 4.0 or more counts as "the user liked it"


def relevant_matrix(index, held_out) -> sparse.csr_matrix:
    liked = held_out[held_out["rating"] >= POSITIVE]
    return index.matrix(liked, values=None)


def evaluate_scores(scores, seen, relevant, item_pop, k: int = K) -> dict:
    recs = topn_from_scores(scores, seen, k)
    pu = per_user_metrics(recs, relevant, k)
    summary = {name: float(np.nanmean(v)) for name, v in pu.items()}
    summary["coverage"] = catalog_coverage(recs, scores.shape[1])
    summary["popularity_percentile"] = mean_popularity_percentile(recs, item_pop)
    summary["users_scored"] = int((~np.isnan(pu["ndcg"])).sum())
    return {"summary": summary, "per_user": pu, "recs": recs}
