"""Streamlit demo for the CineMatch recommender."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from style import apply

from cinematch.config import GENRES
from cinematch.data import DataError
from cinematch.recommend import MODEL_LABELS, Service, build_service

PACE = {"Широка публика": 0.15, "Балансирано": 0.55, "Нестандартни": 0.9}
MODEL_TEXT = {
    "Item-to-item": "Филм до филм",
    "Latent factors": "Латентни фактори",
    "Genre profile": "Жанров профил",
}
MODEL_OPTIONS = {MODEL_TEXT[label]: key for key, label in MODEL_LABELS.items()}

st.set_page_config(page_title="CineMatch", layout="wide")
apply()


@st.cache_resource(show_spinner="Зареждане на моделите...")
def get_service() -> Service:
    return build_service()


def to_table(service: Service, recommendations) -> pd.DataFrame:
    rows = []
    for rank, rec in enumerate(recommendations, start=1):
        movie = service.movie(rec.item_id) or {}
        rows.append(
            {
                "Ранг": rank,
                "Заглавие": rec.title,
                "Година": movie.get("year"),
                "Жанрове": " / ".join(movie.get("genres") or []),
                "Резултат": round(rec.score, 2),
                "Защо": rec.reason,
            }
        )
    return pd.DataFrame(rows)


def show_table(frame: pd.DataFrame) -> None:
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        height=38 * len(frame) + 40,
        column_config={
            "Ранг": st.column_config.NumberColumn(width="small"),
            "Година": st.column_config.NumberColumn(format="%d", width="small"),
            "Резултат": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Защо": st.column_config.TextColumn(width="large"),
        },
    )


def recent_table(profile) -> None:
    recent = pd.DataFrame(
        [
            {"Заглавие": film.title, "Година": film.year, "Оценка": film.rating}
            for film in profile.recent
        ]
    )
    st.dataframe(
        recent,
        hide_index=True,
        width="stretch",
        column_config={
            "Година": st.column_config.NumberColumn(format="%d", width="small"),
            "Оценка": st.column_config.NumberColumn(format="%.0f", width="small"),
        },
    )


st.title("CineMatch")

try:
    service = get_service()
except DataError as exc:
    st.error(f"Данните не са налични: {exc}")
    st.code('python -c "from cinematch.data import ensure_ml100k; ensure_ml100k()"')
    st.stop()

ratings = service.dataset.ratings
member_tab, new_tab = st.tabs(["Потребители", "Нов потребител"])

with member_tab:
    controls, results = st.columns([1, 2.7], gap="large")

    with controls:
        counts = ratings.groupby("user_id").size()
        members = counts.index.tolist()
        default = members.index(42) if 42 in members else 0

        user_id = st.selectbox(
            "Потребител",
            members,
            index=default,
            format_func=lambda uid: f"Потребител {uid:03d} - {counts[uid]} оценки",
        )
        model_label = st.radio("Модел", list(MODEL_OPTIONS))
        model_key = MODEL_OPTIONS[model_label]
        k = st.slider("Филми", min_value=5, max_value=12, value=8, key="member_k")

        profile = service.profile(user_id)
        if profile and profile.recent:
            with st.expander("Последно оценени"):
                recent_table(profile)

    with results:
        if profile:
            genres = ", ".join(profile.top_genres) or "без ясно предпочитание"
            st.caption(f"Средна оценка {profile.mean_rating:.1f}/5, обикновено харесва {genres}.")
        show_table(to_table(service, service.recommend(user_id, model=model_key, k=k)))

with new_tab:
    controls, results = st.columns([1, 2.7], gap="large")

    with controls:
        genres = st.multiselect(
            "Жанрове",
            [genre for genre in GENRES if genre != "unknown"],
            default=["Drama", "Comedy"],
        )
        pace = st.select_slider("Баланс", options=list(PACE), value="Балансирано")
        k_new = st.slider("Филми", min_value=5, max_value=12, value=8, key="new_k")

    with results:
        if genres:
            recommendations = service.recommend_new(genres, k=k_new, adventure=PACE[pace])
            show_table(to_table(service, recommendations))
        else:
            st.info("Изберете поне един жанр.")
