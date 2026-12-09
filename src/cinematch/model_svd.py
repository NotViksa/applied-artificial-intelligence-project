"""Matrix factorisation with biases, fitted through truncated SVD."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

from .base import CatalogModel, Recommendation


class SVDRecommender(CatalogModel):
    """r_hat(u, i) = mu + b_u + b_i + p_u . q_i.

    Biases are estimated first; the truncated SVD then reconstructs the
    residual matrix. This is the "PureSVD" variant, which behaves well on
    MovieLens-sized data without an external recommender library.
    """

    name = "svd"
    popularity_weight = 2.0

    def __init__(self, n_factors: int = 32, reg: float = 10.0, seed: int = 42):
        self.n_factors = n_factors
        self.reg = reg
        self.seed = seed

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> "SVDRecommender":
        self._load_catalog(ratings, items)
        users = np.sort(ratings["user_id"].unique())
        self._user_codes = {int(user): index for index, user in enumerate(users)}

        mu = self._global_mean
        item_stats = ratings.groupby("item_id")["rating"].agg(["sum", "count"])
        item_bias = (item_stats["sum"] - item_stats["count"] * mu) / (
            item_stats["count"] + self.reg
        )
        self._item_bias = self._aligned_zero(item_bias)
        item_bias_map = item_bias.to_dict()

        user_residual = ratings["rating"] - mu - ratings["item_id"].map(item_bias_map).fillna(0.0)
        user_stats = pd.DataFrame(
            {"user_id": ratings["user_id"], "residual": user_residual}
        ).groupby("user_id")["residual"].agg(["sum", "count"])
        user_bias = user_stats["sum"] / (user_stats["count"] + self.reg)
        bias_by_user = user_bias.to_dict()
        self._user_bias = np.array([bias_by_user.get(int(user), 0.0) for user in users])

        rows = ratings["user_id"].map(self._user_codes).to_numpy(dtype=int)
        cols = ratings["item_id"].map(self._item_positions).to_numpy(dtype=int)
        residual = (
            ratings["rating"].to_numpy(dtype=float)
            - mu
            - ratings["item_id"].map(item_bias_map).fillna(0.0).to_numpy(dtype=float)
            - ratings["user_id"].map(bias_by_user).fillna(0.0).to_numpy(dtype=float)
        )
        matrix = sparse.csr_matrix(
            (residual, (rows, cols)),
            shape=(len(users), len(self._all_items)),
        )

        k = min(self.n_factors, min(matrix.shape) - 1)
        if k >= 1 and matrix.nnz > k:
            try:
                u, s, vt = svds(matrix, k=k, random_state=self.seed)
            except TypeError:
                u, s, vt = svds(matrix, k=k, rng=self.seed)
            self.user_factors = u * s
            self.item_factors = vt.T
        else:
            self.user_factors = np.zeros((len(users), 1))
            self.item_factors = np.zeros((len(self._all_items), 1))

        counts = ratings.groupby("item_id").size().reindex(self._all_items, fill_value=0)
        popularity = np.log1p(counts.to_numpy(dtype=float))
        self._popularity = popularity / popularity.max() if popularity.max() else popularity
        return self

    def _ranking_scores(self, user_id: int) -> np.ndarray:
        """Latent preference plus a popularity prior.

        A pure dot product on a sparse 100k matrix over-ranks obscure films.
        A small popularity term keeps the top-10 from drifting into the tail
        without turning the model into a popularity chart.
        """
        scores = self.popularity_weight * self._popularity
        code = self._user_codes.get(user_id)
        if code is not None:
            scores = scores + self.item_factors @ self.user_factors[code]
        return scores

    def _scores_for(self, user_id: int) -> np.ndarray:
        scores = self._global_mean + self._item_bias
        code = self._user_codes.get(user_id)
        if code is not None:
            scores = scores + self._user_bias[code] + self.item_factors @ self.user_factors[code]
        return np.clip(scores, 1.0, 5.0)

    def predict(self, user_id: int, item_id: int) -> float:
        position = self._item_positions.get(item_id)
        if position is None:
            return self._global_mean
        return float(self._scores_for(user_id)[position])

    def score_items(self, user_id: int) -> np.ndarray:
        return self._scores_for(user_id)

    def predict_many(self, pairs: pd.DataFrame) -> np.ndarray:
        user_codes = pairs["user_id"].map(self._user_codes).fillna(-1).to_numpy(dtype=int)
        item_codes = pairs["item_id"].map(self._item_positions).fillna(-1).to_numpy(dtype=int)

        predictions = np.full(len(pairs), self._global_mean)
        valid = item_codes >= 0
        predictions[valid] = self._global_mean + self._item_bias[item_codes[valid]]

        known_users = valid & (user_codes >= 0)
        predictions[known_users] += self._user_bias[user_codes[known_users]]
        predictions[known_users] += np.einsum(
            "ij,ij->i",
            self.user_factors[user_codes[known_users]],
            self.item_factors[item_codes[known_users]],
        )
        return np.clip(predictions, 1.0, 5.0)

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        return self._recommend_from_scores(
            user_id,
            self._ranking_scores(user_id),
            k,
            reason=lambda *_: "A close fit for the pattern in your ratings.",
            display_scores=self._scores_for(user_id),
        )
