"""Memory-based collaborative filtering: item-item and user-user KNN."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .base import CatalogModel, Recommendation


class _KNNBase(CatalogModel):
    def __init__(
        self, max_neighbours: int = 300, shrinkage: float = 20.0, prior: float = 10.0, min_common: int = 1
    ):
        self.max_neighbours = max_neighbours
        self.shrinkage = shrinkage
        self.prior = prior
        if min_common < 1:
            raise ValueError("min_common must be at least 1")
        self.min_common = min_common

    def _top_k(self, similarity: np.ndarray, axis: int) -> np.ndarray:
        size = similarity.shape[axis]
        k = min(self.max_neighbours, size - 1)
        if k < 1:
            return np.zeros_like(similarity)
        partitioned = np.argpartition(similarity, -k, axis=axis)
        top = np.take(partitioned, np.arange(-k, 0), axis=axis)
        masked = np.zeros_like(similarity)
        np.put_along_axis(masked, top, np.take_along_axis(similarity, top, axis=axis), axis=axis)
        return masked

    def _format_rating(self, rating: float | None) -> str:
        return f"{rating:.0f}/5" if rating is not None else "highly"

    def _genre_explanation(self, user_id: int, item_id: int) -> str | None:
        target = set(self._genres.get(item_id, "").split("|"))
        best: tuple[float, int] | None = None
        for rated_id in self._seen_for(user_id):
            overlap = len(target & set(self._genres.get(rated_id, "").split("|")))
            if overlap == 0:
                continue
            score = float(overlap) + self._rating_lookup.get((user_id, rated_id), 0.0) / 10.0
            if best is None or score > best[0]:
                best = (score, rated_id)
        if best is None:
            return None
        rated_id = best[1]
        title = self._titles.get(rated_id, str(rated_id))
        rating = self._rating_lookup.get((user_id, rated_id))
        return f"Shares a genre with {title}, which you rated {self._format_rating(rating)}."


class ItemKNN(_KNNBase):
    """Item similarity from item-mean-centred ratings, with shrinkage.

    Each item vector is centred by its own mean before the cosine is taken,
    and the prediction adds that mean back. Keeping the full neighbourhood
    (with a mild shrinkage) works better than a small top-N on MovieLens 100k.
    """

    name = "item-knn"

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> "ItemKNN":
        self._load_catalog(ratings, items)
        users = np.sort(ratings["user_id"].unique())
        user_codes = {int(user): index for index, user in enumerate(users)}
        rows = ratings["user_id"].map(user_codes).to_numpy(dtype=int)
        cols = ratings["item_id"].map(self._item_positions).to_numpy(dtype=int)
        values = ratings["rating"].to_numpy(dtype=float)

        self._item_means = self._item_mean_array(ratings, prior=0.0)
        item_means_per_row = (
            ratings["item_id"].map(pd.Series(self._item_means, index=self._all_items)).to_numpy(dtype=float)
        )

        shape = (len(users), len(self._all_items))
        binary = sparse.csr_matrix((np.ones(len(ratings)), (rows, cols)), shape=shape)
        centered = sparse.csr_matrix((values - item_means_per_row, (rows, cols)), shape=shape)
        preference = sparse.csr_matrix((values - 2.5, (rows, cols)), shape=shape)

        norms = np.sqrt(np.asarray(centered.multiply(centered).sum(axis=0))).ravel()
        similarity = (centered.T @ centered).toarray()
        outer = np.outer(norms, norms)
        similarity = similarity / np.where(outer > 0, outer, 1.0)

        co_counts = (binary.T @ binary).toarray().astype(float)
        similarity *= co_counts / (co_counts + self.shrinkage)
        similarity[co_counts < self.min_common] = 0.0
        similarity = np.maximum(similarity, 0.0)
        np.fill_diagonal(similarity, 0.0)

        self._users = users
        self._user_codes = user_codes
        self._binary = binary
        self._centered = centered
        self._preference = preference
        self.similarity = self._top_k(similarity, axis=0)
        return self

    def _ranking_scores(self, user_id: int) -> np.ndarray:
        """Sum of item similarity to the films the member liked.

        Rating prediction and top-N ranking want different scores. The
        predicted rating is the right number to show, but ranking by it
        pushes obscure high-average films to the top; the similarity mass
        over rated films ranks much better.
        """
        user_code = self._user_codes.get(user_id)
        if user_code is None:
            return self._item_means.copy()
        preference = np.asarray(self._preference[user_code].todense()).ravel()
        return self.similarity @ preference

    def _scores_for(self, user_id: int, positions: np.ndarray | None = None) -> np.ndarray:
        if positions is None:
            positions = np.arange(len(self._all_items))
        fallback = self._item_means[positions]
        user_code = self._user_codes.get(user_id)
        if user_code is None:
            return fallback.copy()

        rated = self._binary[user_code].indices
        if len(rated) == 0:
            return fallback.copy()

        centered = np.asarray(self._centered[user_code].todense()).ravel()
        submatrix = self.similarity[np.ix_(positions, rated)]
        numerator = submatrix @ centered[rated]
        denominator = np.abs(submatrix).sum(axis=1)
        scores = fallback + np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-9
        )
        scores = np.where(denominator > 1e-9, scores, fallback)
        return np.clip(scores, 1.0, 5.0)

    def predict(self, user_id: int, item_id: int) -> float:
        position = self._item_positions.get(item_id)
        if position is None:
            return self._global_mean
        return float(self._scores_for(user_id, np.array([position]))[0])

    def score_items(self, user_id: int) -> np.ndarray:
        return self._scores_for(user_id)

    def predict_many(self, pairs: pd.DataFrame) -> np.ndarray:
        positions = pairs["item_id"].map(self._item_positions).fillna(-1).to_numpy(dtype=int)
        predictions = np.full(len(pairs), self._global_mean)
        for user_id, rows in pairs.groupby("user_id").indices.items():
            item_positions = positions[rows]
            valid = item_positions >= 0
            if valid.any():
                predictions[rows[valid]] = self._scores_for(int(user_id), item_positions[valid])
        return predictions

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        return self._recommend_from_scores(
            user_id,
            self._ranking_scores(user_id),
            k,
            reason=self.explain,
            display_scores=self.score_items(user_id),
        )

    def explain(self, user_id: int, item_id: int) -> str:
        user_code = self._user_codes.get(user_id)
        position = self._item_positions.get(item_id)
        if user_code is None or position is None:
            return "Popular with the club."
        rated = self._binary[user_code].indices
        if len(rated) == 0:
            return "Popular with the club."

        similarities = self.similarity[position, rated]
        if similarities.max() > 0:
            rated_id = int(self._all_items[rated[int(np.argmax(similarities))]])
            rating = self._rating_lookup.get((user_id, rated_id))
            title = self._titles.get(rated_id, str(rated_id))
            return f"Because you rated {title} {self._format_rating(rating)}."
        return self._genre_explanation(user_id, item_id) or "Popular with the club."


class UserKNN(_KNNBase):
    """Adjusted-cosine user similarity with top-N neighbours."""

    name = "user-knn"

    def __init__(
        self, max_neighbours: int = 50, shrinkage: float = 20.0, prior: float = 10.0, min_common: int = 1
    ):
        super().__init__(
            max_neighbours=max_neighbours, shrinkage=shrinkage, prior=prior, min_common=min_common
        )

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> "UserKNN":
        self._load_catalog(ratings, items)
        users = np.sort(ratings["user_id"].unique())
        user_codes = {int(user): index for index, user in enumerate(users)}
        rows = ratings["user_id"].map(user_codes).to_numpy(dtype=int)
        cols = ratings["item_id"].map(self._item_positions).to_numpy(dtype=int)
        values = ratings["rating"].to_numpy(dtype=float)
        user_means = ratings["user_id"].map(self._user_means).to_numpy(dtype=float)

        shape = (len(users), len(self._all_items))
        binary = sparse.csr_matrix((np.ones(len(ratings)), (rows, cols)), shape=shape)
        centered = sparse.csr_matrix((values - user_means, (rows, cols)), shape=shape)

        norms = np.sqrt(np.asarray(centered.multiply(centered).sum(axis=1))).ravel()
        similarity = (centered @ centered.T).toarray()
        outer = np.outer(norms, norms)
        similarity = similarity / np.where(outer > 0, outer, 1.0)

        co_counts = (binary @ binary.T).toarray().astype(float)
        similarity *= co_counts / (co_counts + self.shrinkage)
        similarity[co_counts < self.min_common] = 0.0
        similarity = np.maximum(similarity, 0.0)
        np.fill_diagonal(similarity, 0.0)

        self._users = users
        self._user_codes = user_codes
        self._binary = binary
        self._centered = centered
        self._item_means = self._item_mean_array(ratings, self.prior)
        self.similarity = self._top_k(similarity, axis=1)

        counts = ratings.groupby("item_id").size().reindex(self._all_items, fill_value=0)
        popularity = np.log1p(counts.to_numpy(dtype=float))
        self._popularity = popularity / popularity.max() if popularity.max() else popularity
        return self

    def _ranking_scores(self, user_id: int) -> np.ndarray:
        """Similarity mass from the member's nearest neighbours."""
        user_code = self._user_codes.get(user_id)
        if user_code is None:
            return self._popularity.copy()
        neighbours = np.flatnonzero(self.similarity[user_code] > 0)
        if len(neighbours) == 0:
            return self._popularity.copy()
        weights = self.similarity[user_code, neighbours]
        return weights @ self._binary[neighbours].toarray()

    def _scores_for(self, user_id: int) -> np.ndarray:
        user_code = self._user_codes.get(user_id)
        if user_code is None:
            return self._item_means.copy()

        neighbours = np.flatnonzero(self.similarity[user_code] > 0)
        if len(neighbours) == 0:
            return self._item_means.copy()

        weights = self.similarity[user_code, neighbours]
        neighbour_matrix = self._centered[neighbours].toarray()
        numerator = weights @ neighbour_matrix
        denominator = np.abs(weights) @ (neighbour_matrix != 0)
        scores = self._mean_for(user_id) + np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-9
        )
        scores = np.where(denominator > 1e-9, scores, self._item_means)
        return np.clip(scores, 1.0, 5.0)

    def predict(self, user_id: int, item_id: int) -> float:
        position = self._item_positions.get(item_id)
        if position is None:
            return self._global_mean
        return float(self._scores_for(user_id)[position])

    def score_items(self, user_id: int) -> np.ndarray:
        return self._scores_for(user_id)

    def predict_many(self, pairs: pd.DataFrame) -> np.ndarray:
        positions = pairs["item_id"].map(self._item_positions).fillna(-1).to_numpy(dtype=int)
        predictions = np.full(len(pairs), self._global_mean)
        for user_id, rows in pairs.groupby("user_id").indices.items():
            scores = self._scores_for(int(user_id))
            item_positions = positions[rows]
            valid = item_positions >= 0
            predictions[rows[valid]] = scores[item_positions[valid]]
        return predictions

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        user_code = self._user_codes.get(user_id)

        def reason(*_) -> str:
            if user_code is None:
                return "Popular with the club."
            return "Loved by members whose ratings look like yours."

        return self._recommend_from_scores(
            user_id,
            self._ranking_scores(user_id),
            k,
            reason=reason,
            display_scores=self._scores_for(user_id),
        )
