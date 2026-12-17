"""Quantitative evaluation of new-user cold start."""

import numpy as np
import pandas as pd

from cinematch.baselines import Popularity
from cinematch.config import GENRES, REPORTS_DIR
from cinematch.data import load_dataset
from cinematch.hybrid import GenreRecommender
from cinematch.metrics import aggregate_ranking


def main():
    dataset = load_dataset()
    ratings = dataset.ratings
    items = dataset.items

    rng = np.random.default_rng(42)

    users = np.sort(ratings.user_id.unique())

    cold_users = rng.choice(users, size=200, replace=False)

    original_cold_users = cold_users.copy()

    remaining_users = np.setdiff1d(users, original_cold_users)

    cold_users = np.random.default_rng(2026).choice(remaining_users, size=200, replace=False)

    assert not set(cold_users) & set(original_cold_users)

    train = ratings[~ratings.user_id.isin(cold_users)].copy()

    hidden = ratings[ratings.user_id.isin(cold_users)].copy()

    assert not set(train.user_id) & set(cold_users)

    popularity = Popularity().fit(train, items)
    genre_model = GenreRecommender().fit(train, items)

    metadata = items.set_index("item_id")

    profiles = {}
    relevance = {}
    onboarding_items = {}

    for user in cold_users:
        user = int(user)

        history = hidden[hidden.user_id == user].sort_values(["timestamp", "item_id"])

        onboarding = history.head(5)
        test = history.iloc[5:]

        liked = onboarding[onboarding.rating >= 4]

        genre_counts = {}

        for item_id in liked.item_id:
            for genre in GENRES:
                if genre == "unknown":
                    continue

                if metadata.loc[item_id, genre] == 1:
                    genre_counts[genre] = genre_counts.get(genre, 0) + 1

        selected = sorted(
            genre_counts,
            key=lambda g: (-genre_counts[g], g),
        )[:3]

        profiles[user] = selected

        onboarding_items[user] = set(onboarding.item_id)

        relevance[user] = set(test.loc[test.rating >= 4, "item_id"])

        assert not (onboarding_items[user] & relevance[user])

    records = []

    for method, weight in [
        ("popularity", 0.0),
        ("genre-hybrid", 0.25),
        ("genre-hybrid", 0.50),
        ("genre-hybrid", 0.55),
        ("genre-hybrid", 0.75),
        ("genre-hybrid", 1.0),
    ]:
        recommendations = {}

        for user in profiles:
            if method == "popularity":
                candidates = popularity.recommend(user, k=15)
            else:
                candidates = genre_model.recommend_for_genres(
                    profiles[user],
                    k=15,
                    adventure=weight,
                )

            recommendations[user] = [
                rec.item_id for rec in candidates if rec.item_id not in onboarding_items[user]
            ][:10]

            assert len(recommendations[user]) == 10

        scores = aggregate_ranking(
            recommendations,
            relevance,
            n_items=dataset.n_items,
            k=10,
        )

        records.append(
            {
                "method": method,
                "genre_weight": weight,
                **scores,
            }
        )

        print(
            f"{method} | weight={weight:.2f} | "
            f"Precision={scores['precision']:.4f} | "
            f"NDCG={scores['ndcg']:.4f} | "
            f"Coverage={scores['coverage']:.4f}",
            flush=True,
        )

    results = pd.DataFrame(records)

    results.to_csv(
        REPORTS_DIR / "cold_start_confirmation.csv",
        index=False,
    )

    print("\nCOLD START PROTOCOL")
    print("Training users:", train.user_id.nunique())
    print("Cold-start users:", len(cold_users))
    print("Training ratings:", len(train))
    print("Hidden ratings:", len(hidden))
    print("Onboarding ratings per user: 5")

    print(
        "Users with genre preferences:",
        sum(bool(p) for p in profiles.values()),
    )

    print("\nFULL RESULTS:")
    print(results.to_string(index=False))

    print("\nResults saved to reports/cold_start_confirmation.csv")


if __name__ == "__main__":
    main()
