from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cinematch.config import GENRES

TOY_ITEMS = [
    (1, "Action One", "Action"),
    (2, "Action Two", "Action|Sci-Fi"),
    (3, "Thriller One", "Action|Thriller"),
    (4, "Space One", "Sci-Fi"),
    (5, "Drama One", "Drama"),
    (6, "Romance One", "Drama|Romance"),
    (7, "Romance Two", "Romance"),
    (8, "Comedy One", "Comedy"),
    (9, "Comedy Two", "Comedy|Drama"),
    (10, "Horror One", "Horror"),
    (11, "Horror Two", "Horror|Thriller"),
    (12, "Kids One", "Animation|Children's"),
    (13, "Doc One", "Documentary"),
    (14, "Western One", "Western"),
]


def build_items() -> pd.DataFrame:
    rows = []
    for item_id, title, genres in TOY_ITEMS:
        flags = {genre: int(genre in genres.split("|")) for genre in GENRES}
        rows.append(
            {
                "item_id": item_id,
                "title": title,
                "year": 1995,
                "genres": genres,
                **flags,
            }
        )
    return pd.DataFrame(rows)


def build_ratings() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    preferences = {
        1: {1, 2, 3, 4},
        2: {1, 2, 4},
        3: {2, 3, 4},
        4: {1, 3, 4},
        5: {5, 6, 7},
        6: {5, 6, 9},
        7: {6, 7, 8},
        8: {5, 7, 8},
        9: {1, 2, 5, 6},
        10: {3, 4, 9, 10},
    }
    rows = []
    timestamp = 100
    for user_id, favourites in preferences.items():
        chosen = rng.choice(np.arange(1, 15), size=9, replace=False)
        for item_id in sorted(chosen):
            rating = 5 if int(item_id) in favourites else int(rng.integers(1, 4))
            rows.append(
                {
                    "user_id": user_id,
                    "item_id": int(item_id),
                    "rating": float(rating),
                    "timestamp": timestamp,
                }
            )
            timestamp += 1
    return pd.DataFrame(rows)


@pytest.fixture
def toy_items() -> pd.DataFrame:
    return build_items()


@pytest.fixture
def toy_ratings() -> pd.DataFrame:
    return build_ratings()


@pytest.fixture
def toy_dir(tmp_path: Path) -> Path:
    ratings = build_ratings()
    items = build_items()
    data_dir = tmp_path / "ml-100k"
    data_dir.mkdir()

    ratings.to_csv(data_dir / "u.data", sep="\t", header=False, index=False)
    lines = []
    for record in items.to_dict("records"):
        fields = [
            str(record["item_id"]),
            f'{record["title"]} (1995)',
            "01-Jan-1995",
            "",
            "http://example.invalid",
            *["1" if record[genre] else "0" for genre in GENRES],
        ]
        lines.append("|".join(fields))
    (data_dir / "u.item").write_text("\n".join(lines), encoding="latin-1")
    return data_dir
