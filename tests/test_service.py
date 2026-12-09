from __future__ import annotations

from cinematch.recommend import build_service


def test_service_end_to_end(toy_dir):
    service = build_service(toy_dir, download=False)

    picks = service.recommend(1, model="svd", k=5)
    assert len(picks) == 5
    assert all(pick.reason for pick in picks)

    profile = service.profile(1)
    assert profile is not None
    assert profile.n_ratings == 9
    assert profile.top_genres

    cold = service.recommend_new(["Action", "Sci-Fi"], k=5)
    assert len(cold) == 5
    assert sum(
        "Action" in pick.reason or "Sci-Fi" in pick.reason for pick in cold
    ) >= 4

    movie = service.movie(picks[0].item_id)
    assert movie is not None
    assert movie["title"] == picks[0].title


def test_service_unknown_user(toy_dir):
    service = build_service(toy_dir, download=False)

    assert service.profile(999) is None
    picks = service.recommend(999, model="item-knn", k=3)
    assert len(picks) == 3
