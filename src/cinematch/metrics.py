"""Ranking and rating accuracy metrics."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


def rmse(actual: Iterable[float], predicted: Iterable[float]) -> float:
    diff = np.asarray(list(actual), dtype=float) - np.asarray(list(predicted), dtype=float)
    return float(np.sqrt(np.mean(np.square(diff))))


def mae(actual: Iterable[float], predicted: Iterable[float]) -> float:
    diff = np.asarray(list(actual), dtype=float) - np.asarray(list(predicted), dtype=float)
    return float(np.mean(np.abs(diff)))


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(recommended[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    hits = [1.0 if item in relevant else 0.0 for item in recommended[:k]]
    if not hits:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    dcg = float(np.dot(hits, discounts))
    ideal = float(np.sum(discounts[: min(len(relevant), k)]))
    return dcg / ideal if ideal else 0.0


def catalog_coverage(recommendations: Iterable[Sequence[int]], n_items: int) -> float:
    if n_items <= 0:
        raise ValueError("n_items must be positive")
    seen: set[int] = set()
    for row in recommendations:
        seen.update(row)
    return len(seen) / n_items


def aggregate_ranking(
    recommendations: dict[int, Sequence[int]],
    relevant: dict[int, set[int]],
    n_items: int,
    k: int = 10,
) -> dict[str, float]:
    """Average per-user ranking metrics over users that have relevant items."""
    users = [uid for uid, items in relevant.items() if items and uid in recommendations]
    if not users:
        return {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "coverage": 0.0, "users": 0}
    return {
        "precision": float(np.mean([precision_at_k(recommendations[u], relevant[u], k) for u in users])),
        "recall": float(np.mean([recall_at_k(recommendations[u], relevant[u], k) for u in users])),
        "ndcg": float(np.mean([ndcg_at_k(recommendations[u], relevant[u], k) for u in users])),
        "coverage": catalog_coverage((recommendations[u] for u in users), n_items),
        "users": float(len(users)),
    }


def relevance_by_user(test: pd.DataFrame, threshold: float = 4.0) -> dict[int, set[int]]:
    liked = test[test["rating"] >= threshold]
    return liked.groupby("user_id")["item_id"].agg(set).to_dict()
