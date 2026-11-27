"""Ranking metrics for top-N recommendation, computed per user."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def topn_from_scores(scores: np.ndarray, seen: sparse.csr_matrix, k: int) -> np.ndarray:
    """Return the top-k item columns per user, never recommending an already-seen item.

    scores: (n_users, n_items) dense. seen: sparse mask of items to exclude.
    """
    s = scores.astype(np.float64, copy=True)
    coo = seen.tocoo()
    s[coo.row, coo.col] = -np.inf
    part = np.argpartition(-s, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(s, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def per_user_metrics(recs: np.ndarray, relevant: sparse.csr_matrix, k: int) -> dict[str, np.ndarray]:
    """Precision, recall, NDCG, MAP and hit rate at k for each user.

    recs: (n_users, >=k) ranked item columns. relevant: binary (n_users, n_items).
    Users with no relevant item get NaN so they drop out of averages.
    """
    recs = recs[:, :k]
    n_users = recs.shape[0]
    rel = relevant.tocsr()
    hits = np.zeros((n_users, k))
    for u in range(n_users):
        row = rel.indices[rel.indptr[u] : rel.indptr[u + 1]]
        hits[u] = np.isin(recs[u], row)
    n_rel = np.asarray(rel.sum(axis=1)).ravel()
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discounts).sum(axis=1)
    ideal_counts = np.minimum(n_rel, k).astype(int)
    idcg_table = np.concatenate([[0.0], np.cumsum(discounts)])
    idcg = idcg_table[ideal_counts]
    cum_hits = np.cumsum(hits, axis=1)
    precision_at_i = cum_hits / np.arange(1, k + 1)
    ap = (precision_at_i * hits).sum(axis=1) / np.maximum(np.minimum(n_rel, k), 1)
    valid = n_rel > 0
    out = {
        "precision": hits.sum(axis=1) / k,
        "recall": hits.sum(axis=1) / np.maximum(n_rel, 1),
        "ndcg": dcg / np.maximum(idcg, 1e-12),
        "map": ap,
        "hit_rate": (hits.sum(axis=1) > 0).astype(float),
    }
    for name in out:
        out[name] = np.where(valid, out[name], np.nan)
    return out


def catalog_coverage(recs: np.ndarray, n_items: int) -> float:
    """Share of the catalogue that appears in at least one user's list."""
    return len(np.unique(recs)) / n_items


def mean_popularity_percentile(recs: np.ndarray, item_pop: np.ndarray) -> float:
    """Average popularity percentile (0 = rarest, 1 = most popular) of recommended items.

    Higher means the model leans on blockbusters; a model that surfaces the long tail scores lower.
    """
    order = item_pop.argsort(kind="stable").argsort()
    pct = order / max(len(item_pop) - 1, 1)
    return float(pct[recs].mean())


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile CI over users (NaN users ignored)."""
    v = values[~np.isnan(values)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Mean of (a - b) over users with a 95% CI. Use to check one model really beats another."""
    mask = ~(np.isnan(a) | np.isnan(b))
    return bootstrap_ci((a - b)[mask], n_boot=n_boot, seed=seed)
