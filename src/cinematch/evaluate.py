"""Run rating and ranking evaluation for every model, and write the results."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import GlobalMean, ItemMean, Popularity
from .config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from .data import Dataset, kfold_splits, leave_n_out, load_dataset
from .memory import ItemKNN, UserKNN
from .metrics import aggregate_ranking, mae, relevance_by_user, rmse
from .model_svd import SVDRecommender

ModelFactory = Callable[[], object]

MODELS: dict[str, ModelFactory] = {
    "global-mean": GlobalMean,
    "item-mean": ItemMean,
    "popularity": Popularity,
    "user-knn": UserKNN,
    "item-knn": ItemKNN,
    "svd": SVDRecommender,
}


def evaluate_rating(
    dataset: Dataset, factory: ModelFactory, folds: int = 5, seed: int = RANDOM_SEED
) -> dict[str, float]:
    actual: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    ratings = dataset.ratings

    for train_idx, test_idx in kfold_splits(len(ratings), folds=folds, seed=seed):
        train = ratings.iloc[train_idx]
        test = ratings.iloc[test_idx]
        model = factory().fit(train, dataset.items)
        actual.append(test["rating"].to_numpy(dtype=float))
        predicted.append(model.predict_many(test))

    y_true = np.concatenate(actual)
    y_pred = np.concatenate(predicted)
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred), "n": float(len(y_true))}


def evaluate_ranking(
    dataset: Dataset,
    factory: ModelFactory,
    k: int = 10,
    sample_users: int = 200,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    train, test, users = leave_n_out(dataset.ratings)
    model = factory().fit(train, dataset.items)
    relevant = relevance_by_user(test)
    rng = np.random.default_rng(seed)
    if len(users) > sample_users:
        users = rng.choice(np.sort(users), size=sample_users, replace=False)

    recommendations = {
        int(user): [rec.item_id for rec in model.recommend(int(user), k=k)] for user in users
    }
    scores = aggregate_ranking(
        recommendations,
        {int(user): relevant.get(int(user), set()) for user in users},
        n_items=dataset.n_items,
        k=k,
    )
    scores.pop("users", None)
    return scores


def run(
    model_names: list[str],
    folds: int = 5,
    k: int = 10,
    sample_users: int = 200,
    ranking: bool = True,
    seed: int = RANDOM_SEED,
    output: Path = REPORTS_DIR / "metrics.csv",
    data_dir: Path | str | None = None,
) -> pd.DataFrame:
    dataset = load_dataset(data_dir) if data_dir else load_dataset()
    records: list[dict[str, object]] = []

    for name in model_names:
        factory = MODELS[name]
        rating = evaluate_rating(dataset, factory, folds=folds, seed=seed)
        for metric in ("rmse", "mae"):
            records.append(
                {
                    "model": name,
                    "split": f"{folds}-fold-cv",
                    "metric": metric,
                    "value": round(rating[metric], 4),
                    "k": None,
                    "n": int(rating["n"]),
                    "dataset": "ml-100k",
                    "seed": seed,
                }
            )
        print(
            f"{name:<12} rmse {rating['rmse']:.4f}   mae {rating['mae']:.4f}",
            flush=True,
        )

        if not ranking:
            continue
        ranking_scores = evaluate_ranking(
            dataset, factory, k=k, sample_users=sample_users, seed=seed
        )
        for metric in ("precision", "recall", "ndcg", "coverage"):
            records.append(
                {
                    "model": name,
                    "split": "leave-10-out",
                    "metric": metric,
                    "value": round(ranking_scores[metric], 4),
                    "k": k,
                    "n": sample_users,
                    "dataset": "ml-100k",
                    "seed": seed,
                }
            )
        print(
            f"{'':<12} precision@{k} {ranking_scores['precision']:.4f}   "
            f"ndcg@{k} {ranking_scores['ndcg']:.4f}",
            flush=True,
        )

    results = pd.DataFrame.from_records(records)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    _plot(results)
    return results


def _plot(results: pd.DataFrame) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ink = "#1c1a17"
    accent = "#8a3a2f"

    rating = results[results["metric"] == "rmse"].sort_values("value", ascending=False)
    if not rating.empty:
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
        ax.barh(rating["model"], rating["value"], color=accent, height=0.62)
        ax.set_xlabel("RMSE (lower is better)")
        low = max(0.0, float(rating["value"].min()) - 0.08)
        high = float(rating["value"].max()) + 0.06
        ax.set_xlim(low, high)
        ax.invert_yaxis()
        for y, value in enumerate(rating["value"]):
            ax.text(value + 0.004, y, f"{value:.3f}", va="center", fontsize=8, color=ink)
        ax.set_title("Rating prediction", loc="left", fontsize=11, color=ink)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "rating_comparison.png", facecolor="white")
        plt.close(fig)

    precision = results[(results["metric"] == "precision")].sort_values("value", ascending=False)
    if not precision.empty:
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
        ax.bar(precision["model"], precision["value"], color=ink, width=0.55)
        ax.set_ylabel("Precision@10")
        ax.set_title("Top-10 ranking", loc="left", fontsize=11, color=ink)
        ax.tick_params(axis="x", rotation=20)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "ranking_comparison.png", facecolor="white")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        default="all",
        help="comma-separated model names, or 'all' (default)",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--sample-users", type=int, default=200)
    parser.add_argument("--no-ranking", action="store_true")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "metrics.csv")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()

    names = list(MODELS) if args.models == "all" else [name.strip() for name in args.models.split(",")]
    unknown = set(names) - set(MODELS)
    if unknown:
        parser.error(f"unknown models: {', '.join(sorted(unknown))}")

    run(
        names,
        folds=args.folds,
        k=args.k,
        sample_users=args.sample_users,
        ranking=not args.no_ranking,
        output=args.output,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()
