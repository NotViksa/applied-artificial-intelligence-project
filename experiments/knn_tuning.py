"""Hyperparameter experiments for collaborative filtering."""

import pandas as pd

from cinematch.config import REPORTS_DIR
from cinematch.data import Dataset, kfold_splits, load_dataset
from cinematch.evaluate import evaluate_ranking, evaluate_rating
from cinematch.memory import ItemKNN, UserKNN


def main():
    dataset = load_dataset()

    dev_idx, _ = kfold_splits(len(dataset.ratings), folds=5, seed=42)[0]

    development = Dataset(
        ratings=dataset.ratings.iloc[dev_idx].reset_index(drop=True),
        items=dataset.items,
    )

    records = []

    for name, model_class, default_k in [
        ("user-knn", UserKNN, 50),
        ("item-knn", ItemKNN, 300),
    ]:
        configurations = {(default_k, 20, 1)}

        configurations.update((k, 20, 1) for k in [20, 50, 100, 200, 300])

        configurations.update((default_k, s, 1) for s in [5, 10, 20, 50, 100])

        configurations.update((default_k, 20, m) for m in [1, 3, 5, 10])

        for k, shrinkage, min_common in sorted(configurations):

            def factory(cls=model_class, neighbours=k, shrink=shrinkage, common=min_common):
                return cls(
                    max_neighbours=neighbours,
                    shrinkage=shrink,
                    min_common=common,
                )

            rating = evaluate_rating(development, factory, folds=3)

            ranking = evaluate_ranking(development, factory, sample_users=100)

            row = {
                "model": name,
                "neighbours": k,
                "shrinkage": shrinkage,
                "min_common": min_common,
                "rmse": rating["rmse"],
                "mae": rating["mae"],
                **ranking,
            }

            records.append(row)

            pd.DataFrame(records).to_csv(REPORTS_DIR / "knn_tuning.csv", index=False)

            print(
                f"{name} | k={k} | shrinkage={shrinkage} | "
                f"common={min_common} | "
                f"RMSE={rating['rmse']:.4f} | "
                f"NDCG={ranking['ndcg']:.4f}",
                flush=True,
            )

    results = pd.DataFrame(records)

    print("\nBEST CONFIGURATIONS BY RMSE:")
    print(results.sort_values("rmse").head(10).to_string(index=False))

    print("\nBEST CONFIGURATIONS BY NDCG:")
    print(results.sort_values("ndcg", ascending=False).head(10).to_string(index=False))

    print("\nResults saved to reports/knn_tuning.csv")


if __name__ == "__main__":
    main()
