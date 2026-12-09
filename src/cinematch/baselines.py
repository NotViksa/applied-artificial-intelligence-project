"""Non-personalised reference models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import CatalogModel, Recommendation


class GlobalMean(CatalogModel):
    """Predicts the dataset average and recommends what everyone watches."""

    name = "global-mean"

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> "GlobalMean":
        self._load_catalog(ratings, items)
        counts = ratings.groupby("item_id").size().reindex(self._all_items, fill_value=0)
        self._popularity = counts.to_numpy(dtype=float)
        self._item_means = self._item_mean_array(ratings)
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        return self._global_mean

    def predict_many(self, pairs: pd.DataFrame) -> np.ndarray:
        return np.full(len(pairs), self._global_mean)

    def score_items(self, user_id: int) -> np.ndarray:
        return np.full(len(self._all_items), self._global_mean)

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        seen = self._seen_for(user_id)
        order = np.argsort(-self._popularity, kind="stable")
        picks: list[Recommendation] = []
        for index in order:
            item_id = int(self._all_items[index])
            if item_id in seen:
                continue
            picks.append(
                Recommendation(
                    item_id=item_id,
                    title=self._titles.get(item_id, str(item_id)),
                    score=float(self._item_means[index]),
                    reason="What the whole club is watching.",
                )
            )
            if len(picks) == k:
                break
        return picks


class ItemMean(CatalogModel):
    """Item averages with a small prior towards the global mean."""

    name = "item-mean"

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> "ItemMean":
        self._load_catalog(ratings, items)
        self._means = self._item_mean_array(ratings)
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        position = self._item_positions.get(item_id)
        return float(self._means[position]) if position is not None else self._global_mean

    def predict_many(self, pairs: pd.DataFrame) -> np.ndarray:
        positions = pairs["item_id"].map(self._item_positions).fillna(-1).to_numpy(dtype=int)
        return np.where(positions >= 0, self._means[positions], self._global_mean)

    def score_items(self, user_id: int) -> np.ndarray:
        return self._means.copy()

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        return self._recommend_from_scores(
            user_id, self._means, k, reason=lambda *_: "Rated well by the people who saw it."
        )


class Popularity(CatalogModel):
    """Ranks by number of ratings; predicted rating is the item average."""

    name = "popularity"

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> "Popularity":
        self._load_catalog(ratings, items)
        counts = ratings.groupby("item_id").size().reindex(self._all_items, fill_value=0)
        self._popularity = counts.to_numpy(dtype=float)
        self._means = self._item_mean_array(ratings)
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        position = self._item_positions.get(item_id)
        return float(self._means[position]) if position is not None else self._global_mean

    def predict_many(self, pairs: pd.DataFrame) -> np.ndarray:
        positions = pairs["item_id"].map(self._item_positions).fillna(-1).to_numpy(dtype=int)
        return np.where(positions >= 0, self._means[positions], self._global_mean)

    def score_items(self, user_id: int) -> np.ndarray:
        return self._means.copy()

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        seen = self._seen_for(user_id)
        order = np.argsort(-self._popularity, kind="stable")
        picks: list[Recommendation] = []
        for index in order:
            item_id = int(self._all_items[index])
            if item_id in seen:
                continue
            picks.append(
                Recommendation(
                    item_id=item_id,
                    title=self._titles.get(item_id, str(item_id)),
                    score=float(self._means[index]),
                    reason="The most-watched film among members.",
                )
            )
            if len(picks) == k:
                break
        return picks
