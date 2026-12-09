"""Shared types and catalogue helpers for recommenders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Recommendation:
    item_id: int
    title: str
    score: float
    reason: str = ""


@runtime_checkable
class Recommender(Protocol):
    """The contract every model in this project implements.

    Models are fitted on training ratings only. `recommend` must never return
    an item the user has already rated in that training set.
    """

    name: str

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> "Recommender": ...

    def predict(self, user_id: int, item_id: int) -> float: ...

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]: ...


class CatalogModel:
    """Small mixin for models that score the whole catalogue."""

    name = "model"

    def _load_catalog(self, ratings: pd.DataFrame, items: pd.DataFrame) -> None:
        self._titles: dict[int, str] = items.set_index("item_id")["title"].to_dict()
        self._genres: dict[int, str] = items.set_index("item_id")["genres"].to_dict()
        self._all_items: np.ndarray = np.sort(items["item_id"].unique())
        self._item_positions: dict[int, int] = {
            int(item_id): index for index, item_id in enumerate(self._all_items)
        }
        self._global_mean: float = float(ratings["rating"].mean())
        self._user_means: dict[int, float] = (
            ratings.groupby("user_id")["rating"].mean().to_dict()
        )
        self._seen: dict[int, set[int]] = (
            ratings.groupby("user_id")["item_id"].agg(set).to_dict()
        )
        self._rating_lookup: dict[tuple[int, int], float] = (
            ratings.set_index(["user_id", "item_id"])["rating"].to_dict()
        )

    def _seen_for(self, user_id: int) -> set[int]:
        return self._seen.get(user_id, set())

    def _mean_for(self, user_id: int) -> float:
        return self._user_means.get(user_id, self._global_mean)

    def _recommend_from_scores(
        self,
        user_id: int,
        scores: np.ndarray,
        k: int,
        reason: Callable[[int, int], str] | None = None,
        display_scores: np.ndarray | None = None,
    ) -> list[Recommendation]:
        seen = self._seen_for(user_id)
        order = np.argsort(-scores, kind="stable")
        picks: list[Recommendation] = []
        for index in order:
            item_id = int(self._all_items[index])
            if item_id in seen:
                continue
            shown = display_scores[index] if display_scores is not None else scores[index]
            picks.append(
                Recommendation(
                    item_id=item_id,
                    title=self._titles.get(item_id, str(item_id)),
                    score=float(shown),
                    reason=reason(user_id, item_id) if reason else "",
                )
            )
            if len(picks) == k:
                break
        return picks

    def _item_mean_array(self, ratings: pd.DataFrame, prior: float = 10.0) -> np.ndarray:
        grouped = ratings.groupby("item_id")["rating"].agg(["sum", "count"])
        smoothed = (grouped["sum"] + prior * self._global_mean) / (grouped["count"] + prior)
        return self._aligned(smoothed)

    def _aligned(self, series: pd.Series) -> np.ndarray:
        return series.reindex(self._all_items).fillna(self._global_mean).to_numpy(dtype=float)

    def _aligned_zero(self, series: pd.Series) -> np.ndarray:
        return series.reindex(self._all_items, fill_value=0.0).to_numpy(dtype=float)

    def predict_many(self, pairs: pd.DataFrame) -> np.ndarray:
        return np.array(
            [
                self.predict(int(user), int(item))
                for user, item in pairs[["user_id", "item_id"]].itertuples(index=False)
            ],
            dtype=float,
        )

    def score_items(self, user_id: int) -> np.ndarray:
        """Predicted rating for every catalogue item, aligned with `_all_items`."""
        raise NotImplementedError
