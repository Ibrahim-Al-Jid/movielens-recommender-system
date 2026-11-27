import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from recsys.data import Index, temporal_split
from recsys.metrics import (bootstrap_ci, catalog_coverage, per_user_metrics, topn_from_scores)
from recsys.models import ALS, ItemKNN, Popularity, zscore_rows


def toy_ratings(n_users=30, n_items=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_users + 1):
        items = rng.choice(np.arange(1, n_items + 1), size=15, replace=False)
        for t, m in enumerate(items):
            rows.append((u, int(m), float(rng.integers(1, 6)), 1000 + t))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_split_is_chronological_and_disjoint():
    r = toy_ratings()
    s = temporal_split(r)
    assert len(s.train) + len(s.val) + len(s.test) == len(r)
    for u, g in r.groupby("userId"):
        tr = s.train[s.train.userId == u].timestamp.max()
        va = s.val[s.val.userId == u]
        te = s.test[s.test.userId == u]
        assert tr <= va.timestamp.min() <= va.timestamp.max() <= te.timestamp.min()
        assert len(va) >= 1 and len(te) >= 1


def test_split_keeps_tiny_users_in_train():
    r = pd.DataFrame({"userId": [1, 1, 1], "movieId": [1, 2, 3], "rating": [5, 4, 3], "timestamp": [1, 2, 3]})
    s = temporal_split(r)
    assert len(s.train) == 3 and s.test.empty and s.val.empty


def test_metrics_match_hand_computation():
    recs = np.array([[2, 0, 1]])
    rel = sparse.csr_matrix(np.array([[1, 0, 1, 0]]))  # relevant: items 0 and 2
    m = per_user_metrics(recs, rel, k=3)
    assert m["precision"][0] == pytest.approx(2 / 3)
    assert m["recall"][0] == pytest.approx(1.0)
    dcg = 1 / np.log2(2) + 1 / np.log2(3)  # hits at rank 1 and 2
    idcg = 1 / np.log2(2) + 1 / np.log2(3)
    assert m["ndcg"][0] == pytest.approx(dcg / idcg)
    assert m["map"][0] == pytest.approx((1 / 1 + 2 / 2) / 2)
    assert m["hit_rate"][0] == 1.0


def test_users_without_relevant_items_are_nan():
    recs = np.array([[0, 1]])
    rel = sparse.csr_matrix((1, 4))
    assert np.isnan(per_user_metrics(recs, rel, 2)["ndcg"][0])


def test_topn_never_returns_seen_items():
    scores = np.array([[0.9, 0.8, 0.7, 0.1]])
    seen = sparse.csr_matrix(np.array([[1, 0, 0, 0]]))
    assert list(topn_from_scores(scores, seen, 2)[0]) == [1, 2]


def test_coverage_and_bootstrap():
    assert catalog_coverage(np.array([[0, 1], [1, 2]]), 10) == 0.3
    mean, lo, hi = bootstrap_ci(np.array([1.0, 0.0, 1.0, 0.0] * 25))
    assert lo <= mean <= hi and mean == pytest.approx(0.5)


def test_popularity_ranks_most_liked_first():
    X = sparse.csr_matrix(np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=float))
    s = Popularity().fit(X).score_all()
    assert list(np.argsort(-s[0])) == [0, 1, 2]


def test_itemknn_recommends_cooccurring_item():
    # item 0 and item 1 always appear together; item 2 is separate
    X = sparse.csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float))
    m = ItemKNN(k=2, shrink=0.0).fit(X)
    s = m.score_all()
    assert s[4, 1] > s[4, 2]  # user who has item 0 is pushed toward item 1, not 2


def test_als_loss_decreases_and_recovers_structure():
    rng = np.random.default_rng(1)
    block = np.zeros((40, 30))
    block[:20, :15] = 1
    block[20:, 15:] = 1
    mask = rng.random(block.shape) < 0.6
    X = sparse.csr_matrix(block * mask)
    m = ALS(factors=4, reg=1.0, alpha=10.0, iterations=8, seed=0).fit(X)
    assert all(b <= a + 1e-6 for a, b in zip(m.loss_history, m.loss_history[1:]))
    S = m.score_all()
    # held-out cells of the same block should outscore cells of the other block
    in_block = S[:20, :15][~mask[:20, :15]].mean()
    out_block = S[:20, 15:].mean()
    assert in_block > out_block + 0.2


def test_zscore_rows_zero_mean_unit_sd():
    z = zscore_rows(np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]]))
    assert z[0].mean() == pytest.approx(0) and z[0].std() == pytest.approx(1)
    assert np.all(z[1] == 0)


def test_index_matrix_shape_and_values():
    r = toy_ratings()
    idx = Index(r)
    M = idx.matrix(r)
    assert M.shape == (idx.n_users, idx.n_items) and M.nnz == len(r)
