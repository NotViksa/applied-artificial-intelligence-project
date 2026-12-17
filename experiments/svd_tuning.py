"""SVD hyperparameter optimization."""

import pandas as pd

from cinematch.config import REPORTS_DIR
from cinematch.data import Dataset, kfold_splits, load_dataset
from cinematch.evaluate import evaluate_ranking, evaluate_rating
from cinematch.model_svd import SVDRecommender


def main():
    dataset = load_dataset()

    dev_idx, _ = kfold_splits(len(dataset.ratings), folds=5, seed=42)[0]

    development = Dataset(
        ratings=dataset.ratings.iloc[dev_idx].reset_index(drop=True),
        items=dataset.items,
    )

    configurations = {(32, 10, 2.0)}

    configurations.update((f, 10, 2.0) for f in [8, 16, 32, 64, 128])

    configurations.update((32, r, 2.0) for r in [5, 10, 20, 50])

    configurations.update((32, 10, w) for w in [0, 0.5, 1, 2, 3])

    records = []
    rating_cache = {}

    for factors, reg, weight in sorted(configurations):

        def factory(f=factors, r=reg, w=weight):
            model = SVDRecommender(
                n_factors=f,
                reg=r,
                seed=42,
            )
            model.popularity_weight = w
            return model

        key = (factors, reg)

        if key not in rating_cache:
            rating_cache[key] = evaluate_rating(development, factory, folds=3)

        rating = rating_cache[key]

        ranking = evaluate_ranking(development, factory, sample_users=100)

        row = {
            "n_factors": factors,
            "regularization": reg,
            "popularity_weight": weight,
            "rmse": rating["rmse"],
            "mae": rating["mae"],
            **ranking,
        }

        records.append(row)

        pd.DataFrame(records).to_csv(
            REPORTS_DIR / "svd_tuning.csv",
            index=False,
        )

        print(
            f"SVD | factors={factors} | reg={reg} | "
            f"popularity={weight} | "
            f"RMSE={rating['rmse']:.4f} | "
            f"NDCG={ranking['ndcg']:.4f}",
            flush=True,
        )

    results = pd.DataFrame(records)

    print("\nBEST CONFIGURATIONS BY RMSE:")
    print(results.sort_values("rmse").head(5).to_string(index=False))

    print("\nBEST CONFIGURATIONS BY NDCG:")
    print(results.sort_values("ndcg", ascending=False).head(5).to_string(index=False))

    print("\nResults saved to reports/svd_tuning.csv")


if __name__ == "__main__":
    main()
