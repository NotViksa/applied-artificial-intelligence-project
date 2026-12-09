from __future__ import annotations

import pytest

from cinematch.baselines import GlobalMean, ItemMean, Popularity
from cinematch.hybrid import GenreRecommender
from cinematch.memory import ItemKNN, UserKNN
from cinematch.model_svd import SVDRecommender

MODELS = [GlobalMean, ItemMean, Popularity, ItemKNN, UserKNN, SVDRecommender]
MODEL_IDS = [model.name for model in MODELS]


@pytest.mark.parametrize("model_class", MODELS, ids=MODEL_IDS)
def test_model_contract(model_class, toy_ratings, toy_items):
    model = model_class().fit(toy_ratings, toy_items)
    seen = set(toy_ratings[toy_ratings["user_id"] == 1]["item_id"])

    prediction = model.predict(1, 2)
    picks = model.recommend(1, k=5)

    assert 1.0 <= prediction <= 5.0
    assert len(picks) == 5
    assert not seen & {pick.item_id for pick in picks}
    assert all(pick.title for pick in picks)
    assert [pick.item_id for pick in picks] == [pick.item_id for pick in model.recommend(1, k=5)]


@pytest.mark.parametrize("model_class", MODELS, ids=MODEL_IDS)
def test_predict_many_shape(model_class, toy_ratings, toy_items):
    model = model_class().fit(toy_ratings, toy_items)
    pairs = toy_ratings.head(12)[["user_id", "item_id"]]

    predictions = model.predict_many(pairs)

    assert predictions.shape == (12,)
    assert ((predictions >= 1.0) & (predictions <= 5.0)).all()


def test_unknown_user_and_item_fall_back(toy_ratings, toy_items):
    model = ItemKNN().fit(toy_ratings, toy_items)

    assert 1.0 <= model.predict(999, 1) <= 5.0
    assert 1.0 <= model.predict(1, 999) <= 5.0


def test_item_knn_never_recommends_seen_items(toy_ratings, toy_items):
    model = ItemKNN().fit(toy_ratings, toy_items)

    for user_id in toy_ratings["user_id"].unique():
        seen = set(toy_ratings[toy_ratings["user_id"] == user_id]["item_id"])
        recommended = {pick.item_id for pick in model.recommend(user_id, k=10)}
        assert not seen & recommended


def test_genre_recommender_uses_requested_genres(toy_ratings, toy_items):
    model = GenreRecommender().fit(toy_ratings, toy_items)
    picks = model.recommend_for_genres(["Action"], k=3, adventure=1.0)

    assert len(picks) == 3
    assert all("Action" in pick.reason for pick in picks)


def test_svd_handles_a_single_rating(toy_ratings, toy_items):
    single = toy_ratings[toy_ratings["user_id"] == 3].head(1)
    user_id, item_id = single.iloc[0][["user_id", "item_id"]]
    model = SVDRecommender(n_factors=8).fit(single, toy_items)

    assert 1.0 <= model.predict(user_id, item_id) <= 5.0
