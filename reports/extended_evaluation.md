# Extended Experimental Evaluation

## 1. Research objectives

The second stage of CineMatch investigates hyperparameter
optimization, ranking objectives and new-user cold start.

The experiments extend the original implementation without
replacing the existing recommendation architecture.

## 2. KNN optimization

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

## 3. Matrix factorization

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

## 4. Ranking objectives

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

## 5. Evaluation metrics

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

## 6. Cold-start evaluation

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

## 7. Held-out evaluation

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

## 8. Reproducibility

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

## 9. Limitations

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

## 10. Conclusion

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
