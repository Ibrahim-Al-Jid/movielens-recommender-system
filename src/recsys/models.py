"""Recommenders. Each exposes fit(train_matrix, ...) and score_all() -> (n_users, n_items) scores."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class Random:
    name = "Random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X: sparse.csr_matrix) -> "Random":
        self.shape = X.shape
        return self

    def score_all(self) -> np.ndarray:
        return np.random.default_rng(self.seed).random(self.shape)


class Popularity:
    """Every user gets the items with the most positive interactions."""

    name = "Popularity"

    def fit(self, X: sparse.csr_matrix) -> "Popularity":
        self.pop = np.asarray((X > 0).sum(axis=0)).ravel().astype(float)
        self.n_users = X.shape[0]
        return self

    def score_all(self) -> np.ndarray:
        return np.tile(self.pop, (self.n_users, 1))


class ItemKNN:
    """Item-item collaborative filtering with cosine similarity, keeping the k nearest neighbours.

    A user's score for item j is the summed similarity between j and the items the user liked.
    """

    name = "ItemKNN"

    def __init__(self, k: int = 50, shrink: float = 10.0):
        self.k = k
        self.shrink = shrink  # damps similarities that rest on few co-raters

    def fit(self, X: sparse.csr_matrix) -> "ItemKNN":
        B = (X > 0).astype(np.float64).tocsc()
        norms = np.sqrt(np.asarray(B.sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        co = (B.T @ B).tocsr()  # co-occurrence counts (items x items)
        n_items = B.shape[1]
        rows, cols, vals = [], [], []
        chunk = 1000
        for start in range(0, n_items, chunk):
            block = co[start : start + chunk].toarray()
            sim = block / (norms[start : start + chunk, None] * norms[None, :] + self.shrink)
            for i in range(sim.shape[0]):
                sim[i, start + i] = 0.0
            kk = min(self.k, n_items - 1)
            idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
            top = np.take_along_axis(sim, idx, axis=1)
            keep = top > 0
            r = np.repeat(np.arange(start, start + sim.shape[0]), kk).reshape(-1, kk)
            rows.append(r[keep])
            cols.append(idx[keep])
            vals.append(top[keep])
        self.sim = sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_items, n_items),
        )
        self.B = B.tocsr()
        return self

    def score_all(self) -> np.ndarray:
        return np.asarray((self.B @ self.sim.T).todense())


class ALS:
    """Implicit-feedback matrix factorisation (Hu, Koren, Volinsky 2008) fitted by alternating
    least squares. Preference p = 1 where the matrix is positive, confidence c = 1 + alpha * value.
    """

    name = "ALS"

    def __init__(self, factors: int = 64, reg: float = 10.0, alpha: float = 20.0,
                 iterations: int = 15, seed: int = 0):
        self.factors, self.reg, self.alpha = factors, reg, alpha
        self.iterations, self.seed = iterations, seed
        self.loss_history: list[float] = []

    @staticmethod
    def _solve_side(C: sparse.csr_matrix, Y: np.ndarray, reg: float) -> np.ndarray:
        """Solve for the user (or item) factors given the other side Y. C holds alpha * value."""
        f = Y.shape[1]
        YtY = Y.T @ Y
        out = np.zeros((C.shape[0], f))
        eye = reg * np.eye(f)
        for u in range(C.shape[0]):
            lo, hi = C.indptr[u], C.indptr[u + 1]
            if lo == hi:
                continue
            idx = C.indices[lo:hi]
            conf = C.data[lo:hi]  # c - 1
            Yu = Y[idx]
            A = YtY + (Yu.T * conf) @ Yu + eye
            b = (Yu * (1.0 + conf)[:, None]).sum(axis=0)
            out[u] = np.linalg.solve(A, b)
        return out

    def _loss(self, C: sparse.csr_matrix) -> float:
        P = self.U @ self.V.T
        coo = C.tocoo()
        pred_obs = P[coo.row, coo.col]
        conf_obs = 1.0 + coo.data
        # observed entries: c * (1 - p)^2 ; unobserved: p^2 (c = 1). Sum both without double counting.
        total = (P**2).sum() - (pred_obs**2).sum()
        total += (conf_obs * (1.0 - pred_obs) ** 2).sum()
        total += self.reg * ((self.U**2).sum() + (self.V**2).sum())
        return float(total)

    def fit(self, X: sparse.csr_matrix) -> "ALS":
        rng = np.random.default_rng(self.seed)
        C = (X > 0).astype(np.float64) * self.alpha
        C = C.tocsr()
        Ct = C.T.tocsr()
        self.U = rng.normal(0, 0.01, (X.shape[0], self.factors))
        self.V = rng.normal(0, 0.01, (X.shape[1], self.factors))
        self.loss_history = []
        for _ in range(self.iterations):
            self.U = self._solve_side(C, self.V, self.reg)
            self.V = self._solve_side(Ct, self.U, self.reg)
            self.loss_history.append(self._loss(C))
        return self

    def score_all(self) -> np.ndarray:
        return self.U @ self.V.T


class ContentBased:
    """Content model from genres and user tags: TF-IDF item vectors, a user profile that is the
    mean of the liked items' vectors, score = cosine(profile, item). Works for items with no ratings.
    """

    name = "Content"

    def __init__(self, item_ids: np.ndarray, movies: pd.DataFrame, tags: pd.DataFrame,
                 tag_weight: float = 1.0):
        text = movies.set_index("movieId")["genres"].str.replace("|", " ", regex=False)
        text = text.str.replace("(no genres listed)", "nogenre", regex=False)
        tag_text = (
            tags.assign(tag=tags["tag"].astype(str).str.lower().str.replace(r"\W+", "_", regex=True))
            .groupby("movieId")["tag"].apply(" ".join)
        )
        genres = text.reindex(item_ids).fillna("")
        tagtxt = tag_text.reindex(item_ids).fillna("")
        g = TfidfVectorizer(token_pattern=r"[^ ]+", lowercase=True).fit_transform(genres)
        t = TfidfVectorizer(token_pattern=r"[^ ]+", min_df=2).fit_transform(tagtxt)
        self.items = normalize(sparse.hstack([g, tag_weight * t]).tocsr())

    def fit(self, X: sparse.csr_matrix) -> "ContentBased":
        B = normalize((X > 0).astype(np.float64), norm="l1")
        self.profiles = normalize(B @ self.items)
        return self

    def score_all(self) -> np.ndarray:
        return np.asarray((self.profiles @ self.items.T).todense())


def zscore_rows(S: np.ndarray) -> np.ndarray:
    """Standardise each user's scores so models on different scales can be blended."""
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (S - mu) / sd


class Hybrid:
    """Weighted blend of per-user z-scored scores from other fitted models."""

    name = "Hybrid"

    def __init__(self, models: list, weights: list[float]):
        self.models, self.weights = models, weights

    def fit(self, X: sparse.csr_matrix) -> "Hybrid":
        return self

    def score_all(self) -> np.ndarray:
        return sum(w * zscore_rows(m.score_all()) for m, w in zip(self.models, self.weights))
