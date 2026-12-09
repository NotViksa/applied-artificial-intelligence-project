"""Genre-based recommendations for cold-start users and content blending."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import CatalogModel, Recommendation
from .config import GENRES
from .data import genre_matrix


class GenreRecommender(CatalogModel):
    """Scores unseen films by genre overlap plus a popularity prior.

    A new user has no rating history, so collaborative signals cannot help.
    Their selected genres become a profile, and `adventure` controls how far
    the ranking leans towards niche matches instead of crowd favourites.
    """

    name = "genre"

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> "GenreRecommender":
        self._load_catalog(ratings, items)
        matrix = genre_matrix(items).reindex(self._all_items).fillna(0.0).to_numpy()
        self._matrix = matrix

        counts = ratings.groupby("item_id").size().reindex(self._all_items, fill_value=0)
        popularity = np.log1p(counts.to_numpy(dtype=float))
        self._popularity = popularity / popularity.max() if popularity.max() else popularity
        return self

    def profile_from_genres(self, genres: list[str] | tuple[str, ...]) -> np.ndarray | None:
        indexes = [GENRES.index(genre) for genre in genres if genre in GENRES]
        if not indexes:
            return None
        profile = np.zeros(len(GENRES))
        profile[indexes] = 1.0
        return profile / profile.sum()

    def profile_from_history(self, user_id: int, min_rating: float = 4.0) -> np.ndarray | None:
        profile = np.zeros(len(GENRES))
        for item_id in self._seen_for(user_id):
            rating = self._rating_lookup.get((user_id, item_id))
            position = self._item_positions.get(item_id)
            if rating is None or position is None or rating < min_rating:
                continue
            profile += (rating - 2.5) * self._matrix[position]
        total = profile.sum()
        return profile / total if total > 0 else None

    def _scores(self, profile: np.ndarray | None, adventure: float) -> np.ndarray:
        if profile is None:
            combined = self._popularity
        else:
            content = self._matrix @ profile
            combined = adventure * content + (1.0 - adventure) * self._popularity
        return np.clip(1.0 + 4.0 * combined, 1.0, 5.0)

    def _reason(self, profile: np.ndarray | None, item_id: int) -> str:
        if profile is None:
            return "Popular with the club."
        weights = {genre: profile[index] for index, genre in enumerate(GENRES)}
        matches = [genre for genre in self._genres.get(item_id, "").split("|") if weights.get(genre, 0) > 0]
        if not matches:
            return "Popular with the club."
        matches.sort(key=lambda genre: weights[genre], reverse=True)
        return f"Matches your interest in {' and '.join(matches[:2])}."

    def recommend_for_genres(
        self,
        genres: list[str] | tuple[str, ...],
        k: int = 10,
        adventure: float = 0.55,
    ) -> list[Recommendation]:
        profile = self.profile_from_genres(genres)
        scores = self._scores(profile, adventure)
        return self._recommend_from_scores(
            -1, scores, k, reason=lambda _, item_id: self._reason(profile, item_id)
        )

    def recommend_for_user(
        self,
        user_id: int,
        k: int = 10,
        adventure: float = 0.55,
        min_rating: float = 4.0,
    ) -> list[Recommendation]:
        profile = self.profile_from_history(user_id, min_rating)
        scores = self._scores(profile, adventure)
        return self._recommend_from_scores(
            user_id, scores, k, reason=lambda _, item_id: self._reason(profile, item_id)
        )

    def predict(self, user_id: int, item_id: int) -> float:
        profile = self.profile_from_history(user_id)
        position = self._item_positions.get(item_id)
        if position is None:
            return self._global_mean
        return float(self._scores(profile, 0.55)[position])

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        return self.recommend_for_user(user_id, k)
