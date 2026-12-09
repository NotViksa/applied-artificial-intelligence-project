from __future__ import annotations

import pytest

from cinematch.metrics import (
    aggregate_ranking,
    catalog_coverage,
    mae,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    relevance_by_user,
    rmse,
)


def test_rmse_and_mae():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0
    assert rmse([1, 3], [3, 1]) == 2
    assert mae([1, 3], [2, 2]) == 1


def test_precision_and_recall_at_k():
    recommended = [4, 5, 6, 7]
    relevant = {4, 7, 9}

    assert precision_at_k(recommended, relevant, 2) == 0.5
    assert recall_at_k(recommended, relevant, 4) == pytest.approx(2 / 3)
    assert recall_at_k(recommended, set(), 4) == 0.0


def test_ndcg_rewards_early_hits():
    relevant = {1, 2}
    perfect = ndcg_at_k([1, 2, 3], relevant, 3)
    late = ndcg_at_k([3, 4, 1], relevant, 3)

    assert perfect == pytest.approx(1.0)
    assert 0 < late < perfect


def test_coverage():
    assert catalog_coverage([[1, 2], [2, 3]], n_items=4) == 0.75


def test_aggregate_ranking_ignores_users_without_relevant_items():
    scores = aggregate_ranking(
        recommendations={1: [1, 2], 2: [3, 4]},
        relevant={1: {2}, 2: set()},
        n_items=10,
        k=2,
    )

    assert scores["users"] == 1
    assert scores["precision"] == 0.5
    assert scores["recall"] == 1.0


def test_relevance_by_user():
    from pandas import DataFrame

    test = DataFrame(
        {"user_id": [1, 1, 2], "item_id": [10, 11, 12], "rating": [5.0, 3.0, 4.0]}
    )
    assert relevance_by_user(test) == {1: {10}, 2: {12}}
