"""Regression tests for recommender hyperparameters."""

import numpy as np
import pandas as pd
import pytest

from cinematch.memory import ItemKNN, UserKNN
from cinematch.model_svd import SVDRecommender


@pytest.fixture
def sample_data():
    ratings = pd.DataFrame(
        [
            (1, 1, 5.0),
            (1, 2, 1.0),
            (1, 3, 4.0),
            (2, 1, 5.0),
            (2, 2, 1.0),
            (2, 3, 4.0),
            (3, 1, 4.0),
            (3, 2, 2.0),
            (3, 4, 5.0),
        ],
        columns=["user_id", "item_id", "rating"],
    )

    items = pd.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "title": ["Film A", "Film B", "Film C", "Film D"],
            "genres": ["Action", "Drama", "Action", "Comedy"],
        }
    )

    return ratings, items


@pytest.mark.parametrize("model_class", [UserKNN, ItemKNN])
def test_invalid_min_common(model_class):
    with pytest.raises(ValueError):
        model_class(min_common=0)


@pytest.mark.parametrize("model_class", [UserKNN, ItemKNN])
def test_default_min_common(model_class, sample_data):
    ratings, items = sample_data

    default = model_class().fit(ratings, items)
    explicit = model_class(min_common=1).fit(ratings, items)

    np.testing.assert_allclose(
        default.similarity,
        explicit.similarity,
    )


@pytest.mark.parametrize("model_class", [UserKNN, ItemKNN])
def test_min_common_filters_similarity(model_class, sample_data):
    ratings, items = sample_data

    model = model_class(min_common=4).fit(ratings, items)

    assert np.count_nonzero(model.similarity) == 0


@pytest.mark.parametrize("model_class", [UserKNN, ItemKNN])
def test_rating_bounds(model_class, sample_data):
    ratings, items = sample_data

    model = model_class(
        max_neighbours=2,
        shrinkage=20,
        min_common=1,
    ).fit(ratings, items)

    scores = model.predict_many(ratings)

    assert np.isfinite(scores).all()
    assert ((scores >= 1) & (scores <= 5)).all()


def test_svd_popularity_does_not_change_predictions(sample_data):
    ratings, items = sample_data

    model = SVDRecommender(
        n_factors=2,
        reg=10,
        seed=42,
    ).fit(ratings, items)

    model.popularity_weight = 0.0
    before = model.predict_many(ratings)

    model.popularity_weight = 3.0
    after = model.predict_many(ratings)

    np.testing.assert_allclose(before, after)


@pytest.mark.parametrize(
    "model",
    [UserKNN(), ItemKNN(), SVDRecommender(n_factors=2)],
)
def test_recommendations_exclude_seen_items(model, sample_data):
    ratings, items = sample_data
    model.fit(ratings, items)

    seen = set(ratings.loc[ratings.user_id == 1, "item_id"])

    recommendations = model.recommend(1, k=1)

    assert len(recommendations) == 1
    assert all(rec.item_id not in seen for rec in recommendations)
