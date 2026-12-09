"""Project-wide constants and paths."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ML100K_DIR = DATA_DIR / "ml-100k"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

RANDOM_SEED = 42
RATING_MIN = 1.0
RATING_MAX = 5.0

# Column order of u.item, positions 5..23.
GENRES = (
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)
