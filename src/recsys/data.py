"""Download, load and split the MovieLens "latest-small" dataset."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data"


def download(data_dir: Path = DEFAULT_DIR) -> Path:
    """Download and unzip MovieLens latest-small once. Returns the folder with the CSVs."""
    target = Path(data_dir) / "ml-latest-small"
    if (target / "ratings.csv").exists():
        return target
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(data_dir)
    return target


def load(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (ratings, movies, tags)."""
    folder = Path(folder)
    ratings = pd.read_csv(folder / "ratings.csv")
    movies = pd.read_csv(folder / "movies.csv")
    tags = pd.read_csv(folder / "tags.csv")
    return ratings, movies, tags


@dataclass
class Split:
    """Per-user chronological split. All frames keep userId/movieId/rating/timestamp."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def temporal_split(
    ratings: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.2
) -> Split:
    """For every user, sort by time: the oldest ratings train, the next block validates,
    the newest block tests. Models never see a user's future when ranking for that user.

    Every user with at least 5 ratings gets at least one validation and one test rating.
    """
    df = ratings.sort_values(["userId", "timestamp", "movieId"], kind="mergesort").copy()
    df["_rank"] = df.groupby("userId").cumcount()
    df["_n"] = df.groupby("userId")["movieId"].transform("size")
    n_test = np.maximum(1, np.floor(df["_n"] * test_frac)).astype(int)
    n_val = np.maximum(1, np.floor(df["_n"] * val_frac)).astype(int)
    from_end = df["_n"] - df["_rank"]  # 1 = newest rating
    is_test = from_end <= n_test
    is_val = (~is_test) & (from_end <= n_test + n_val)
    enough = df["_n"] >= 5
    # users with fewer than 5 ratings stay entirely in train
    is_test &= enough
    is_val &= enough
    cols = ["userId", "movieId", "rating", "timestamp"]
    return Split(
        train=df.loc[~is_test & ~is_val, cols].reset_index(drop=True),
        val=df.loc[is_val, cols].reset_index(drop=True),
        test=df.loc[is_test, cols].reset_index(drop=True),
    )


class Index:
    """Dense row/column ids for users and items, fixed from the full ratings table."""

    def __init__(self, ratings: pd.DataFrame):
        self.user_ids = np.sort(ratings["userId"].unique())
        self.item_ids = np.sort(ratings["movieId"].unique())
        self.u2i = {u: i for i, u in enumerate(self.user_ids)}
        self.m2i = {m: i for i, m in enumerate(self.item_ids)}

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def matrix(self, df: pd.DataFrame, values: str | None = "rating") -> sparse.csr_matrix:
        rows = df["userId"].map(self.u2i).to_numpy()
        cols = df["movieId"].map(self.m2i).to_numpy()
        vals = np.ones(len(df), dtype=np.float64) if values is None else df[values].to_numpy(float)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(self.n_users, self.n_items))
