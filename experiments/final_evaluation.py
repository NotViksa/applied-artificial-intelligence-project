"""Held-out evaluation of selected model configurations."""

import numpy as np
import pandas as pd

from cinematch.config import REPORTS_DIR
from cinematch.data import kfold_splits, load_dataset
from cinematch.memory import ItemKNN, UserKNN
from cinematch.metrics import (
    aggregate_ranking,
    mae,
    relevance_by_user,
    rmse,
)
from cinematch.model_svd import SVDRecommender


def main():
    dataset = load_dataset()

    train_idx, test_idx = kfold_splits(
        len(dataset.ratings),
        folds=5,
        seed=42,
    )[0]

    train = dataset.ratings.iloc[train_idx].copy()
    test = dataset.ratings.iloc[test_idx].copy()

    assert not set(train_idx) & set(test_idx)

    relevant = relevance_by_user(test)

    users = np.array(sorted(relevant))

    rng = np.random.default_rng(42)

    if len(users) > 200:
        users = rng.choice(users, size=200, replace=False)

    relevance = {int(user): relevant[int(user)] for user in users}

    configurations = [
        ("user-knn", "original", UserKNN()),
        (
            "user-knn",
            "optimized-rating",
            UserKNN(max_neighbours=300),
        ),
        (
            "user-knn",
            "optimized-ranking",
            UserKNN(max_neighbours=50, shrinkage=50),
        ),
        ("item-knn", "original", ItemKNN()),
        (
            "item-knn",
            "optimized-ranking",
            ItemKNN(max_neighbours=50),
        ),
        ("svd", "original", SVDRecommender()),
        (
            "svd",
            "optimized",
            SVDRecommender(n_factors=8, reg=10),
        ),
    ]

    records = []

    for name, version, model in configurations:
        model.fit(train, dataset.items)

        predictions = model.predict_many(test)
        actual = test.rating.to_numpy()

        recommendations = {
            int(user): [rec.item_id for rec in model.recommend(int(user), k=10)] for user in users
        }

        ranking = aggregate_ranking(
            recommendations,
            relevance,
            n_items=dataset.n_items,
            k=10,
        )

        row = {
            "model": name,
            "version": version,
            "rmse": rmse(actual, predictions),
            "mae": mae(actual, predictions),
            **ranking,
        }

        records.append(row)

        print(
            f"{name} | {version} | RMSE={row['rmse']:.4f} | NDCG={row['ndcg']:.4f}",
            flush=True,
        )

    results = pd.DataFrame(records)

    results.to_csv(
        REPORTS_DIR / "final_evaluation.csv",
        index=False,
    )

    print("\nINDEPENDENT EVALUATION")
    print("Training ratings:", len(train))
    print("Test ratings:", len(test))
    print("Ranking users:", len(users))

    print("\nFULL RESULTS:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
