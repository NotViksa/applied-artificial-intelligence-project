"""Compare rating-based and model-specific ranking."""

import numpy as np
import pandas as pd

from cinematch.config import REPORTS_DIR
from cinematch.data import kfold_splits, leave_n_out, load_dataset
from cinematch.memory import ItemKNN, UserKNN
from cinematch.metrics import aggregate_ranking, relevance_by_user
from cinematch.model_svd import SVDRecommender


def main():
    dataset = load_dataset()

    dev_idx, _ = kfold_splits(len(dataset.ratings), folds=5, seed=42)[0]

    development = dataset.ratings.iloc[dev_idx].reset_index(drop=True)

    train, test, users = leave_n_out(development)

    rng = np.random.default_rng(42)

    if len(users) > 100:
        users = rng.choice(np.sort(users), size=100, replace=False)

    relevant = relevance_by_user(test)

    relevance = {int(user): relevant.get(int(user), set()) for user in users}

    models = {
        "user-knn": UserKNN(),
        "item-knn": ItemKNN(),
        "svd": SVDRecommender(),
    }

    records = []

    for name, model in models.items():
        model.fit(train, dataset.items)

        rating_recommendations = {}
        ranking_recommendations = {}

        for user in users:
            user = int(user)

            predicted = model.score_items(user)

            rating_recommendations[user] = [
                rec.item_id for rec in model._recommend_from_scores(user, predicted, 10)
            ]

            ranking_recommendations[user] = [rec.item_id for rec in model.recommend(user, k=10)]

        for method, recommendations in [
            ("predicted-rating", rating_recommendations),
            ("specialized-ranking", ranking_recommendations),
        ]:
            scores = aggregate_ranking(
                recommendations,
                relevance,
                n_items=dataset.n_items,
                k=10,
            )

            scores.pop("users", None)

            row = {
                "model": name,
                "method": method,
                **scores,
            }

            records.append(row)

            print(
                f"{name} | {method} | Precision={scores['precision']:.4f} | NDCG={scores['ndcg']:.4f}",
                flush=True,
            )

    results = pd.DataFrame(records)

    results.to_csv(
        REPORTS_DIR / "ranking_comparison.csv",
        index=False,
    )

    print("\nFULL COMPARISON:")
    print(results.to_string(index=False))

    print("\nResults saved to reports/ranking_comparison.csv")


if __name__ == "__main__":
    main()
