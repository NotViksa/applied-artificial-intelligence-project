"""Loading and splitting the MovieLens 100k dataset."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import GENRES, ML100K_DIR, ML100K_URL, RANDOM_SEED, RATING_MAX, RATING_MIN

RATING_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]
ITEM_COLUMNS = ["item_id", "title", "release_date", "video_release", "imdb_url", *GENRES]
_YEAR = re.compile(r"\((\d{4})\)\s*$")


class DataError(RuntimeError):
    """Raised when the dataset is missing or malformed."""


@dataclass(frozen=True)
class Dataset:
    ratings: pd.DataFrame
    items: pd.DataFrame

    @property
    def n_users(self) -> int:
        return int(self.ratings["user_id"].nunique())

    @property
    def n_items(self) -> int:
        return int(self.items["item_id"].nunique())

    @property
    def titles(self) -> dict[int, str]:
        return self.items.set_index("item_id")["title"].to_dict()

    @property
    def mean_rating(self) -> float:
        return float(self.ratings["rating"].mean())

    def sparsity(self) -> float:
        cells = self.n_users * self.n_items
        return 1.0 - len(self.ratings) / cells if cells else 0.0


def ensure_ml100k(target: Path = ML100K_DIR, url: str = ML100K_URL) -> Path:
    """Download and extract ml-100k if it is not already on disk."""
    target = Path(target)
    if (target / "u.data").exists():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(
            url, timeout=60, headers={"User-Agent": "cinematch/0.1"}
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DataError(
            f"Could not download MovieLens 100k from {url}. "
            f"Download it manually and extract to {target}."
        ) from exc

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(target.parent)
    if not (target / "u.data").exists():
        raise DataError(f"Archive did not contain {target.name}/u.data")
    return target


def load_ratings(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(f"Missing ratings file: {path}")
    frame = pd.read_csv(path, sep="\t", names=RATING_COLUMNS, encoding="latin-1")
    frame = frame.astype({"user_id": int, "item_id": int, "rating": float, "timestamp": int})
    _validate_ratings(frame)
    return frame.sort_values(["user_id", "timestamp"]).reset_index(drop=True)


def load_items(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(f"Missing items file: {path}")
    frame = pd.read_csv(
        path,
        sep="|",
        names=ITEM_COLUMNS,
        encoding="latin-1",
        engine="python",
    )
    frame["title"] = frame["title"].astype(str).str.strip()
    frame["year"] = frame["title"].str.extract(_YEAR, expand=False).astype("Int64")
    frame["title"] = frame["title"].str.replace(_YEAR, "", regex=True).str.strip()
    genre_flags = frame[list(GENRES)].fillna(0).astype(int)
    frame["genres"] = genre_flags.apply(
        lambda row: "|".join(name for name in GENRES if row[name] == 1), axis=1
    )
    keep = ["item_id", "title", "year", "genres", *GENRES]
    frame = frame[keep].astype({"item_id": int})
    return frame.sort_values("item_id").reset_index(drop=True)


def load_dataset(data_dir: Path | str = ML100K_DIR, download: bool = True) -> Dataset:
    data_dir = Path(data_dir)
    if download:
        ensure_ml100k(data_dir)
    dataset = Dataset(
        ratings=load_ratings(data_dir / "u.data"),
        items=load_items(data_dir / "u.item"),
    )
    missing = set(dataset.ratings["item_id"]) - set(dataset.items["item_id"])
    if missing:
        raise DataError(f"{len(missing)} rated items have no metadata entry")
    return dataset


def genre_matrix(items: pd.DataFrame) -> pd.DataFrame:
    """One-hot genres, indexed by item_id, normalised per row."""
    matrix = items.set_index("item_id")[list(GENRES)].astype(float)
    norms = matrix.sum(axis=1).replace(0, 1.0)
    return matrix.div(norms, axis=0)


def kfold_splits(n_rows: int, folds: int = 5, seed: int = RANDOM_SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (train, test) positional indices for k-fold cross-validation."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if n_rows < folds:
        raise ValueError("not enough rows for the requested number of folds")
    order = np.random.default_rng(seed).permutation(n_rows)
    chunks = np.array_split(order, folds)
    return [
        (
            np.sort(np.concatenate([chunk for j, chunk in enumerate(chunks) if j != i])),
            np.sort(chunks[i]),
        )
        for i in range(folds)
    ]


def leave_n_out(
    ratings: pd.DataFrame, n: int = 10, min_ratings: int = 20
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Hold out each user's n most recent ratings.

    Users with fewer than `min_ratings` interactions are dropped from the test
    set entirely so that the ranking evaluation is not dominated by near-empty
    profiles.
    """
    counts = ratings.groupby("user_id")["item_id"].transform("size")
    eligible = ratings[counts >= min_ratings].copy()
    eligible = eligible.sort_values(["user_id", "timestamp"])
    rank_from_end = eligible.groupby("user_id").cumcount(ascending=False)
    test = eligible[rank_from_end < n]
    train = ratings.drop(index=test.index)
    users = test["user_id"].unique()
    return train.reset_index(drop=True), test.reset_index(drop=True), users


def _validate_ratings(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise DataError("Ratings table is empty")
    invalid = ~frame["rating"].between(RATING_MIN, RATING_MAX)
    if invalid.any():
        raise DataError(f"{int(invalid.sum())} ratings fall outside {RATING_MIN}..{RATING_MAX}")
