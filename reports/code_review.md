# CineMatch - Code Review

## Scope

Reviewed components:

- Streamlit user interface
- Recommendation service
- Evaluation harness
- KNN implementations
- SVD implementation
- Cold-start genre recommender
- Ranking metrics

## Strengths

- Clear separation between models, data and UI.
- Consistent recommender interfaces.
- Reproducible experiments with fixed random seeds.
- Cached model initialization in Streamlit.
- Exclusion of previously rated items.
- Separate rating and ranking objectives.
- Graceful handling of missing datasets.

## Findings

| Priority | Component | Finding |
|---|---|---|
| Medium | User KNN | Zero-centered ratings may be excluded from the prediction denominator. |
| Medium | Evaluation | Requested sample size may differ from the actual evaluated user count. |
| Medium | UI | Genre compatibility scores and predicted ratings share the same result column. |
| Medium | Explainability | SVD explanations are derived from Item KNN and are approximate explanations. |
| Low | UI | Bulgarian interface contains English recommendation explanations. |
| Low | UI | User KNN is evaluated but is not exposed as a selectable model. |
| Low | Cold start | The empty-genre popularity fallback is not accessible through the UI. |
| Low | Documentation | Genre compatibility is a normalized dot product, not cosine similarity. |

## Validation

- Original benchmark reproduced successfully.
- 40 automated tests passed.
- Ruff checks passed.
- Streamlit application launched successfully.
- Three experimental notebooks executed successfully.
- 61 experimental configurations evaluated.

## Recommendations

Keep the original implementations stable for reproducibility.

Expose model configuration choices in a future UI revision.

Distinguish predicted ratings from recommendation scores.

Report actual evaluated sample sizes.

Add confidence intervals and significance testing.

The existing findings are documented rather than silently
changing algorithms after experimental evaluation.
