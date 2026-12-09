"""The service layer used by the app: fits models once, answers queries."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from .base import Recommendation, Recommender
from .config import ML100K_DIR
from .data import Dataset, load_dataset
from .hybrid import GenreRecommender
from .memory import ItemKNN
from .model_svd import SVDRecommender

MODEL_LABELS = {
    "item-knn": "Item-to-item",
    "svd": "Latent factors",
    "genre": "Genre profile",
}


@dataclass(frozen=True)
class SeenFilm:
    item_id: int
    title: str
    year: int | None
    rating: float


@dataclass(frozen=True)
class UserProfile:
    n_ratings: int
    mean_rating: float
    top_genres: list[str]
    recent: list[SeenFilm]


@dataclass
class Service:
    dataset: Dataset
    item_knn: ItemKNN
    svd: SVDRecommender
    genre: GenreRecommender

    @property
    def models(self) -> dict[str, Recommender]:
        return {"item-knn": self.item_knn, "svd": self.svd, "genre": self.genre}

    def recommend(self, user_id: int, model: str = "svd", k: int = 10) -> list[Recommendation]:
        if model not in self.models:
            raise KeyError(f"Unknown model {model!r}; choose from {sorted(self.models)}")
        picks = self.models[model].recommend(user_id, k=k)
        if model == "svd":
            picks = [
                replace(rec, reason=self.item_knn.explain(user_id, rec.item_id))
                for rec in picks
            ]
        return picks

    def recommend_new(
        self, genres: list[str], k: int = 10, adventure: float = 0.55
    ) -> list[Recommendation]:
        return self.genre.recommend_for_genres(genres, k=k, adventure=adventure)

    def profile(self, user_id: int) -> UserProfile | None:
        ratings = self.dataset.ratings
        rows = ratings[ratings["user_id"] == user_id]
        if rows.empty:
            return None

        items = self.dataset.items.set_index("item_id")
        genre_scores: Counter[str] = Counter()
        for row in rows.itertuples(index=False):
            if row.rating < 4.0:
                continue
            for genre in items.at[row.item_id, "genres"].split("|"):
                if genre:
                    genre_scores[genre] += 1

        recent = rows.sort_values("timestamp", ascending=False).head(3)
        films = [
            SeenFilm(
                item_id=int(row.item_id),
                title=str(items.at[row.item_id, "title"]),
                year=None if pd.isna(items.at[row.item_id, "year"]) else int(items.at[row.item_id, "year"]),
                rating=float(row.rating),
            )
            for row in recent.itertuples(index=False)
        ]
        return UserProfile(
            n_ratings=len(rows),
            mean_rating=float(rows["rating"].mean()),
            top_genres=[genre for genre, _ in genre_scores.most_common(3)],
            recent=films,
        )

    def movie(self, item_id: int) -> dict[str, object] | None:
        items = self.dataset.items
        row = items[items["item_id"] == item_id]
        if row.empty:
            return None
        record = row.iloc[0]
        return {
            "item_id": int(record["item_id"]),
            "title": str(record["title"]),
            "year": None if pd.isna(record["year"]) else int(record["year"]),
            "genres": [genre for genre in str(record["genres"]).split("|") if genre],
        }


def build_service(data_dir: Path | str = ML100K_DIR, download: bool = True) -> Service:
    dataset = load_dataset(data_dir, download=download)
    ratings, items = dataset.ratings, dataset.items
    return Service(
        dataset=dataset,
        item_knn=ItemKNN().fit(ratings, items),
        svd=SVDRecommender().fit(ratings, items),
        genre=GenreRecommender().fit(ratings, items),
    )
