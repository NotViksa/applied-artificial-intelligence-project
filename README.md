# CineMatch - Recommender Systems Collaborative Filtering

Курсов проект на двама души върху препоръчващи системи с **колаборативна филтрация**.
Участник А (аз) + Участник Б (Надежда).

Препоръчваща система, изградена върху MovieLens 100k: KNN, базиран на паметта, SVD
матрична факторизация, жанров fallback за студен старт и малко Streamlit демо.

## Какво е реализирано

- **Данни** - изтегля и парсва ml-100k, валидира схемата, построява жанровата матрица
  и предоставя 5-fold и leave-10-out разделяния.
- **Модели** - глобална средна, средна за филм, популярност, потребител-потребител KNN,
  филм-филм KNN, SVD с потребителски и филмови bias-и (32 латентни фактора) и жанров
  препоръчващ модел за нови потребители.
- **Оценка** - RMSE и MAE при 5-кратна кръстосана валидация; Precision@10, Recall@10,
  NDCG@10 и покритие на каталога при leave-10-out разделяне.
- **Демо** - препоръки за потребители с обяснения, плюс cold-start поток само по жанрове.

Прогнозирането на оценки и top-N класирането използват различни резултати. Модел, който
добре прогнозира звезди, не произвежда автоматично добър top-10, което е едно от
заключенията в доклада.

## Резултати

MovieLens 100k. Метриките за оценки са от 5-кратна кръстосана валидация; метриките за
класиране - от leave-10-out върху 200 случайно избрани потребители.

| Модел           |       RMSE |        MAE | Precision@10 | NDCG@10 |
| --------------- | ---------: | ---------: | -----------: | ------: |
| Глобална средна |     1.1257 |     0.9447 |       0.0632 |  0.0953 |
| Средна за филм  |     1.0257 |     0.8202 |       0.0321 |  0.0384 |
| Популярност     |     1.0257 |     0.8202 |       0.0632 |  0.0953 |
| Потребител KNN  |     0.9639 |     0.7470 |       0.0889 |  0.1559 |
| Филм KNN        | **0.9203** | **0.7193** |       0.0800 |  0.1286 |
| SVD             |     0.9307 |     0.7345 |       0.0621 |  0.0930 |

Възпроизвеждане с `python -m cinematch.evaluate --models all`. Скриптът записва
`reports/metrics.csv` и сравнителни графики в `reports/figures/`.

## Бърз старт

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest -q
python -m ruff check src app tests
python -m cinematch.evaluate --models all
streamlit run app/streamlit_app.py
```

Първото стартиране изтегля ml-100k (~5 MB) в `data/`, която е игнорирана от git. За
офлайн машина разархивирайте `ml-100k.zip` ръчно в `data/ml-100k`.

## Структура

```
src/cinematch/   данни, модели, метрики, оценка, service слой
app/             Streamlit демо
notebooks/       EDA notebook
tests/           pytest тестове
reports/         генерирани метрики и графики (игнорирани от git)
```

## Надежда част

Референтните реализации на алгоритмите вече са в репото (`baselines.py`, `memory.py`,
`metrics.py`, `model_svd.py`, `hybrid.py`), така че демото работи.

- [ ] Преглед и настройка на KNN: брой съседи, shrinkage, минимален брой общи оценки.
- [ ] Настройка на SVD: брой латентни фактори, регуляризация на bias-ите, тежест на
      популярността при класиране. По желание кръстосана проверка със Surprise.
- [ ] Проверка на ranking score-овете (similarity mass / latent + popularity) спрямо
      класиране по прогнозна оценка и документиране защо двете са различни.
- [ ] Количествен протокол за cold start: скриване на всички оценки на избрани
      потребители и сравнение на жанровия fallback с популярностния baseline.
- [ ] Ноутбуци 02-04: baselines/KNN, SVD tuning, cold start.
- [ ] Теоретични секции в `reports/report.md`: матрична факторизация, cold start и
      метрики за оценка; слайдове за теорията.
- [ ] Code review на UI-а и evaluation harness-а (частта на Участник А).


## Extended experimental evaluation

### Completed work

- 24 KNN hyperparameter configurations.
- 12 SVD hyperparameter configurations.
- 6 ranking comparison configurations.
- 12 cold-start configurations across two cohorts.
- 7 held-out evaluation configurations.
- 12 additional regression tests.

Total: 61 experimental configurations.
All 40 automated tests passed.

### Key findings

- User KNN rating RMSE improved by 2.45%.
- SVD RMSE improved by 0.64%.
- SVD NDCG improved by 17.67%.
- Cold-start hybrid recommendations improved precision and catalogue coverage.
- Item KNN ranking optimization did not improve held-out performance.
- Statistical significance has not been established.

### Reproduce the experiments

    python experiments/knn_tuning.py
    python experiments/svd_tuning.py
    python experiments/ranking_comparison.py
    python experiments/cold_start.py
    python experiments/cold_start_confirmation.py
    python experiments/final_evaluation.py
    python -m pytest -v

### Notebooks

- notebooks/01_eda.ipynb
- notebooks/02_baselines_knn.ipynb
- notebooks/03_svd_tuning.ipynb
- notebooks/04_cold_start.ipynb

### Documentation

- reports/report.md
- reports/extended_evaluation.md
- reports/code_review.md

### Notebook dependencies

    python -m pip install jupyterlab ipykernel
