from __future__ import annotations

import pandas as pd
import pytest

from cinematch.data import DataError, kfold_splits, leave_n_out, load_dataset, load_ratings


def test_load_dataset_contract(toy_dir):
    dataset = load_dataset(toy_dir, download=False)

    assert list(dataset.ratings.columns) == ["user_id", "item_id", "rating", "timestamp"]
    assert dataset.n_users == 10
    assert dataset.n_items == 14
    assert dataset.items["title"].iloc[0] == "Action One"
    assert dataset.items["year"].iloc[0] == 1995
    assert dataset.items["genres"].iloc[0] == "Action"
    assert 0 < dataset.sparsity() < 1


def test_kfold_splits_cover_each_row_once():
    folds = kfold_splits(n_rows=20, folds=4, seed=1)

    assert len(folds) == 4
    all_test = sorted(index for _, test in folds for index in test)
    assert all_test == list(range(20))
    for train, test in folds:
        assert len(test) == 5
        assert set(train) & set(test) == set()


def test_leave_n_out_keeps_recent_ratings(toy_ratings):
    train, test, users = leave_n_out(toy_ratings, n=2, min_ratings=5)

    assert len(users) == 10
    assert len(test) == 20
    for user_id in users:
        expected = (
            toy_ratings[toy_ratings["user_id"] == user_id]
            .sort_values("timestamp")
            .tail(2)["item_id"]
            .tolist()
        )
        assert test[test["user_id"] == user_id]["item_id"].tolist() == expected
    pairs_train = set(zip(train["user_id"], train["item_id"]))
    pairs_test = set(zip(test["user_id"], test["item_id"]))
    assert not pairs_train & pairs_test


def test_invalid_rating_raises(tmp_path):
    path = tmp_path / "u.data"
    pd.DataFrame({"u": [1], "i": [1], "r": [9.0], "t": [1]}).to_csv(
        path, sep="\t", header=False, index=False
    )
    with pytest.raises(DataError, match="outside"):
        load_ratings(path)
