# CineMatch: Collaborative Filtering on MovieLens 100k

## Abstract

We compare six recommender models on the MovieLens 100k dataset: three non-personalised
baselines, user-based and item-based nearest-neighbour collaborative filtering, and a matrix
factorisation model fitted with truncated SVD. Rating accuracy is measured with 5-fold
cross-validation (RMSE, MAE); top-10 quality is measured on a leave-10-out split
(precision, recall, NDCG, catalogue coverage). Item KNN gives the best rating accuracy
(RMSE 0.9203), while user KNN gives the best top-10 ranking (precision@10 0.0889,
NDCG@10 0.1559). The SVD model is close behind on rating accuracy (RMSE 0.9307) but does not
beat the popularity baseline on ranking unless a popularity prior is added. The result
illustrates a practical point: optimising predicted stars and producing a good top-10 are
different problems. A genre-based fallback handles users with no rating history, and a small
Streamlit app exposes both flows.

## 1. Introduction

Collaborative filtering predicts preferences from collective behaviour - ratings, purchases,
clicks, or watch history - rather than from item descriptions. The central assumption is that
members who agreed in the past will probably agree again. Two families are common:

- **Memory-based** methods use the observed rating matrix directly. User–user KNN finds similar
  members; item–item KNN finds films that tend to be rated similarly.
- **Model-based** methods compress the sparse matrix into latent factors. Matrix factorisation
  learns a vector for each member and each film so that their dot product approximates the
  observed rating.

The project implements both families, adds the baselines needed to judge them, evaluates
rating accuracy and top-N quality separately, and provides a cold-start path for new members.
MovieLens 100k is small enough to iterate quickly but sparse enough to expose the usual
problems: 93.7% of the user–item matrix is empty.

## 2. Data

MovieLens 100k contains 100,000 explicit ratings from 943 members on 1,682 films, on a 1–5
integer scale. Mean rating is 3.53. The catalogue is a long tail: the top 10% of films hold
42.9% of all ratings, while the median film has only 27 ratings. Member activity also varies
from 20 to 737 ratings.

Two splits are used:

- **5-fold cross-validation** over all 100,000 ratings for RMSE and MAE.
- **Leave-10-out per member** for top-N evaluation: each member's 10 most recent ratings are
  held out and the rest are used for training. Members with fewer than 20 ratings are excluded
  from this split, leaving 943 members; 200 are sampled with a fixed seed for the reported
  ranking numbers.

The EDA notebook (`notebooks/01_eda.ipynb`) reproduces the sparsity, rating distribution,
long-tail, member-activity and genre figures.

## 3. Methods

### 3.1 Baselines

- **Global mean** predicts the training average for every pair.
- **Item mean** uses a film's average with a prior of 10 ratings towards the global mean.
- **Popularity** recommends the most-rated unseen films (the predicted score shown in the app
  is still the film's average rating).

These set the floor: any personalised model should beat them on at least one dimension.

### 3.2 Item–item KNN

Each film is represented by its ratings centred by the film's own mean. Similarity is the
cosine between these centred vectors, shrunk by the number of co-ratings:

```
sim(i, j) = (sum_u (r_ui - mean_i)(r_uj - mean_j))
            / (||i|| ||j||) * n_ij / (n_ij + lambda)
```

with `lambda = 20` and the 300 strongest neighbours kept per film. A rating is predicted as

```
r_hat(u, i) = mean_i + sum_j sim(i, j)(r_uj - mean_j) / sum_j |sim(i, j)|
```

For top-N ranking we use a different score: the similarity mass over the member's ratings,
weighted by `r - 2.5`. Ranking by predicted rating over-ranks obscure films with high averages
and few ratings, which is visible in the results (precision@10 falls from 0.0800 to 0.0021
without the change).

### 3.3 User–user KNN

Members are compared with adjusted cosine similarity on user-mean-centred ratings, shrunk by
co-rated counts. Predictions add the target member's mean to a similarity-weighted average of
neighbour residuals. For ranking, films are scored by the similarity mass of the neighbours who
rated them; this performed substantially better than ranking by predicted rating
(precision@10 0.0889 vs 0.0032).

### 3.4 SVD matrix factorisation

The rating model is

```
r_hat(u, i) = mu + b_u + b_i + p_u . q_i
```

where `mu` is the global mean, `b_u` and `b_i` are regularised member and film biases, and
`p_u`, `q_i` are 32-dimensional latent vectors. Biases are estimated first, then a truncated SVD
of the residual matrix is computed with `scipy.sparse.linalg.svds`. The implementation is
PureSVD with explicit biases; it needs no compiled recommender library.

For ranking, the latent dot product is combined with a small popularity prior
(`2 * normalised log count`), because the raw latent score drifts towards the long tail.
Rating prediction and ranking therefore use different scores while sharing the same factors.

### 3.5 Cold start

A new member has no ratings, so collaborative signals do not exist. The fallback builds a
genre profile from the selected genres, scores every film by the dot product of normalized genre vectors,
and blends the result with a popularity prior. A single control moves the balance from
crowd-pleasers to deep cuts. The same profile can be built from a member's highly rated films
and used as a content-based comparison point.

### 3.6 Explanations

Every recommendation carries a reason. For item KNN, the app names the member's rated film with
the strongest similarity to the recommendation. If no co-rating exists, it falls back to the
strongest genre overlap. Genre recommendations name the genres that matched the profile.
Recommendations from the SVD are explained through the same item-similarity index so the
reason stays concrete rather than "the model said so".

## 4. Evaluation protocol

- **Rating accuracy:** RMSE and MAE, pooled over the five test folds. Seed 42.
- **Top-N:** leave-10-out; a held-out rating counts as relevant if it is at least 4.
  Recommendations exclude films already in the training profile.
- **Metrics:** precision@10, recall@10, NDCG@10 (binary relevance), and catalogue coverage
  (share of all 1,682 films that appear in at least one top-10 list).
- **Sample:** 200 members drawn with seed 42 from the 943 eligible members.
- **Reproducibility:** `python -m cinematch.evaluate --models all` writes
  `reports/metrics.csv` and the comparison plots.

## 5. Results

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Global mean | 1.1257 | 0.9447 | 0.0632 | 0.1169 | 0.0953 | 3.75% |
| Item mean | 1.0257 | 0.8202 | 0.0321 | 0.0461 | 0.0384 | 2.32% |
| Popularity | 1.0257 | 0.8202 | 0.0632 | 0.1169 | 0.0953 | 3.75% |
| User KNN | 0.9639 | 0.7470 | **0.0889** | **0.1588** | **0.1559** | 11.24% |
| Item KNN | **0.9203** | **0.7193** | 0.0800 | 0.1395 | 0.1286 | **15.52%** |
| SVD (32 factors) | 0.9307 | 0.7345 | 0.0621 | 0.1113 | 0.0930 | 11.06% |

**Rating accuracy.** Item KNN is the strongest model: it beats the best baseline by about
0.105 RMSE. SVD is close (0.9307) and slightly ahead of user KNN, which shows that 32 latent
factors are enough to capture the main structure without overfitting.

**Top-10 quality.** The ordering changes. User KNN has the best precision, recall and NDCG, and
item KNN is second; both clearly beat popularity. SVD is roughly level with popularity on
precision (0.0621 vs 0.0632) and slightly behind on NDCG. Its coverage is much higher (11.1%
vs 3.75%), so it is not simply reproducing the same popular list - it is surfacing different
films, just not the ones in the held-out recent ratings often enough.

This is the main lesson of the project. RMSE rewards close star predictions; top-N rewards
putting a relevant film near the top. A model can be good at one and mediocre at the other.
Ranking by predicted rating was especially bad for item KNN (precision@10 0.0021), because a
5.0 average from a handful of ratings beats a 4.5 average from hundreds. Switching to a
similarity-mass ranking score fixed most of the gap.

**Coverage.** Item KNN covers 15.5% of the catalogue, user KNN 11.2%, SVD 11.1%, and the
popularity baseline only 3.75%. Popularity is therefore a strong but narrow baseline: it wins
on the most popular films and ignores the rest of the catalogue.

## 6. Demo

`streamlit run app/streamlit_app.py` opens two flows:

1. **I have a history** - choose a member, a model (item KNN, SVD, or genre profile), and the
   number of films. The app shows a compact table with title, year, genres, predicted score,
   and a one-line reason. A member summary and recent ratings are available in an expander.
2. **I'm new here** - choose genres and a crowd-pleasers/deep-cuts balance. The genre fallback
   returns a top-10 without any rating history.

The interface is deliberately plain Streamlit with a warm palette and one serif heading style;
the focus is on the recommendations and the numbers.

## 7. Limitations and future work

- **Dataset size.** 100k ratings is enough for coursework but small for latent models. MovieLens
  1M would give a more stable comparison.
- **Explicit feedback only.** Implicit signals (views, watch time, skips) are more abundant but
  noisier; the `implicit` library or Spark MLlib ALS would be the next step at scale.
- **Initial cold-start evaluation.** A proper protocol would hide all ratings for a
  held-out set of members and evaluate their top-10 lists, as noted in the project risks.
- **Initial hyperparameter configuration.** The neighbour counts, shrinkage and SVD factor
  count were chosen from a small grid; a full search would need a validation split.
- **No significance testing.** Differences between neighbouring models (for example SVD vs
  popularity on precision) are small and should not be over-interpreted.
- **Ranking protocol.** Leave-10-out on recent ratings favours popular films. A random
  leave-out or a temporal split with a popularity correction would give a different picture.

## 8. Conclusion

The project implements the full path from raw ratings to a working demo: data loading and
splits, three baseline families, memory-based and model-based collaborative filtering, separate
ranking scores, a cold-start fallback, and a reproducible evaluation harness. Item KNN gives
the best rating accuracy, user KNN the best top-10 ranking, and SVD a compact latent
representation with broader catalogue coverage. The gap between rating accuracy and ranking
quality is the most useful finding, and it shaped both the implementation and the app.

## 9. Extended experimental evaluation



### 9.1 Research objectives

The second stage of CineMatch investigates hyperparameter
optimization, ranking objectives and new-user cold start.

The experiments extend the original implementation without
replacing the existing recommendation architecture.

### 9.2 KNN optimization

Twenty-four configurations were evaluated.

The investigated parameters were neighbourhood size,
similarity shrinkage and minimum common ratings.

A minimum common ratings parameter was added to both
User KNN and Item KNN.

Similarities supported by fewer observations than the
specified threshold are set to zero.

Development experiments used 80% of MovieLens 100k.
Rating prediction used three-fold cross-validation,
while ranking used leave-10-out evaluation.

The best development configurations were:

| Model | Objective | Neighbours | Shrinkage | Min common |
|---|---|---:|---:|---:|
| User KNN | RMSE | 300 | 20 | 1 |
| User KNN | NDCG | 50 | 50 | 1 |
| Item KNN | RMSE | 300 | 20 | 1 |
| Item KNN | NDCG | 50 | 20 | 1 |

Larger neighbourhoods improved rating prediction.
However, smaller neighbourhoods sometimes improved ranking.

### 9.3 Matrix factorization

Matrix factorization represents users and items through
low-dimensional latent vectors.

The predicted rating is:

r_hat(u,i) = mu + b_u + b_i + p_u dot q_i

The global mean and regularized user and item biases
capture systematic differences in rating behaviour.

Latent factors capture residual interaction patterns.

CineMatch uses truncated singular value decomposition
of a sparse residual matrix through SciPy.

This differs from the Surprise SVD implementation,
which learns factor vectors using stochastic gradient
descent on observed ratings.

Twelve configurations were evaluated.

The best tested development configuration used:

- 8 latent factors
- Bias regularization of 10
- Popularity weight of 2

Development RMSE decreased from 0.945399 to 0.941061.
NDCG increased from 0.060315 to 0.064005.

Popularity weighting improved ranking in the tested
32-factor configurations while reducing catalogue coverage.
It did not affect predicted ratings.

### 9.4 Ranking objectives

Six configurations compared predicted-rating ordering
against model-specific ranking scores.

| Model | Rating NDCG | Specialized NDCG |
|---|---:|---:|
| User KNN | 0.002082 | 0.090063 |
| Item KNN | 0.002448 | 0.086764 |
| SVD | 0.028815 | 0.060315 |

Specialized ranking outperformed rating-based ordering
for all three models under this evaluation protocol.

Accurate rating prediction and relevant recommendations
are therefore distinct optimization objectives.

### 9.5 Evaluation metrics

RMSE is the square root of the mean squared prediction error.
It penalizes larger prediction errors more strongly.

MAE is the mean absolute difference between predicted
and actual ratings.

Precision@10 measures the fraction of the ten recommended
items that are relevant.

Recall@10 measures the fraction of relevant test items
retrieved by the recommendation list.

NDCG@10 rewards relevant items placed near the top of
the recommendation list.

Catalogue coverage measures the fraction of the catalogue
appearing across evaluated recommendation lists.

A rating of at least four stars defines relevance.

### 9.6 Cold-start evaluation

Two non-overlapping cohorts of 200 users were evaluated.

All ratings belonging to the respective cold-start users
were excluded from model training.

The first five ratings simulated onboarding preferences.
Remaining ratings were used for relevance evaluation.

The genre model combines normalized genre compatibility
with normalized popularity.

S(u,i) = w * C(u,i) + (1-w) * P(i)

The genre compatibility component is a dot product
of normalized genre vectors.

Six weights were evaluated in each cohort.

| Cohort | Method | Precision | Recall | NDCG | Coverage |
|---|---|---:|---:|---:|---:|
| 1 | Popularity | 0.2940 | 0.080842 | 0.329219 | 0.008918 |
| 1 | Hybrid 25% | 0.3065 | 0.076823 | 0.323596 | 0.038644 |
| 2 | Popularity | 0.2940 | 0.076116 | 0.329322 | 0.008323 |
| 2 | Hybrid 25% | 0.3105 | 0.073217 | 0.311843 | 0.036861 |

The selected hybrid configuration improved precision
and catalogue coverage in both cohorts.

However, recall and NDCG decreased.

The findings demonstrate a trade-off rather than
universal superiority of the hybrid model.

### 9.7 Held-out evaluation

Selected configurations were evaluated using 80,000
training ratings and 20,000 held-out ratings.

Ranking metrics were evaluated over 200 users.

| Model | Configuration | RMSE | MAE | NDCG |
|---|---|---:|---:|---:|
| User KNN | Original | 0.960451 | 0.744624 | 0.277549 |
| User KNN | Rating optimized | 0.936948 | 0.732332 | 0.262177 |
| User KNN | Ranking optimized | 0.957388 | 0.742256 | 0.276447 |
| Item KNN | Original | 0.918749 | 0.719119 | 0.220298 |
| Item KNN | Ranking optimized | 0.955049 | 0.738501 | 0.210170 |
| SVD | Original | 0.929693 | 0.734490 | 0.157509 |
| SVD | Optimized | 0.923772 | 0.730729 | 0.185339 |

User KNN rating optimization reduced RMSE by 2.45%.

SVD optimization reduced RMSE by 0.64% and increased
NDCG by approximately 17.67%.

The Item KNN ranking optimization did not improve
held-out performance.

The original Item KNN remained the strongest model
for rating prediction.

### 9.8 Reproducibility

Experimental scripts are located in experiments/.

Results are stored as CSV files in reports/.

Notebooks:

- 02_baselines_knn.ipynb
- 03_svd_tuning.ipynb
- 04_cold_start.ipynb

The extended evaluation contains 61 experimental
configurations, excluding the original benchmark.

Twelve regression tests were added.

All 40 automated tests passed in the local environment.

### 9.9 Limitations

The initial baseline benchmark used the full dataset.
The held-out ratings were excluded from hyperparameter
selection but were not globally unseen.

Development and held-out ranking protocols differ.

Cold-start cohorts do not overlap as test users,
but their training populations overlap.

Onboarding preferences were simulated using historical
ratings rather than collected from actual new users.

Catalogue coverage is not equivalent to individual
recommendation diversity.

No statistical significance testing was performed.

The hyperparameter search varied one parameter at a time
and was not exhaustive.

### 9.10 Conclusion

The experiments demonstrate the importance of separating
rating prediction from recommendation ranking.

The original Item KNN remains competitive.

Reducing the SVD factor count improved both rating
prediction and ranking in the held-out experiment.

Genre-based cold-start personalization increased
catalogue coverage and precision at the cost of
some recall and ranking quality.

Hyperparameter tuning should therefore consider
multiple evaluation objectives.


## References

1. F. M. Harper and J. A. Konstan. The MovieLens Datasets: History and Context.
   *ACM Transactions on Interactive Intelligent Systems*, 2015.
2. Y. Koren, R. Bell, and C. Volinsky. Matrix Factorization Techniques for Recommender Systems.
   *Computer*, 42(8), 2009.
3. B. Sarwar, G. Karypis, J. Konstan, and J. Riedl. Item-Based Collaborative Filtering
   Recommendation Algorithms. *WWW*, 2001.
4. P. Cremonesi, Y. Koren, and R. Turrin. Performance of Recommender Algorithms on Top-N
   Recommendation Tasks. *RecSys*, 2010.
5. N. Hug. Surprise: A Python library for recommender systems. *Journal of Open Source
   Software*, 2020.
