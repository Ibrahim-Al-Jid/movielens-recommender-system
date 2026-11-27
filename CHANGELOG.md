# Changelog

**English** | [العربية](CHANGELOG.ar.md)

## 1.0.0 - 2026-11-27

First release.

- Per-user chronological split (oldest 70% train, next 10% validation, newest 20% test).
- Models: Random, Popularity, ItemKNN (cosine, shrinkage, top-k neighbours), implicit-feedback ALS written from scratch, genre and tag content model, and a z-score Hybrid.
- Metrics: Precision, Recall, NDCG, MAP, hit rate at 10, catalogue coverage, popularity percentile, bootstrap confidence intervals and paired bootstrap differences.
- Grid search on the validation block only. Final models refit on train plus validation and scored once on test.
- 11 unit tests, GitHub Actions workflow, saved results, figures and sample recommendations.
- English and Arabic documentation.
