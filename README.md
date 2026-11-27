# MovieLens Recommender System

**English** | [العربية](README.ar.md)

[![tests](https://github.com/Ibrahim-Al-Jid/movielens-recommender-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Ibrahim-Al-Jid/movielens-recommender-system/actions)

Top-10 movie recommendations on the MovieLens "latest-small" data (100,836 ratings, 610 users, 9,724 films). Five recommenders are built and compared on a **time-aware split**: popularity, item-based collaborative filtering, an implicit-feedback matrix factorisation (ALS, written from scratch), a genre and tag content model, and a hybrid blend. Every number below comes from `results/metrics.json`, produced by `python -m recsys.run`.

![Model comparison](assets/model_comparison.png)

## Result

The question: for each user, can we rank the films they will rate 4.0 or higher **after** the moment the model stops looking? Each user's newest 20% of ratings are hidden. 591 of the 610 users have at least one liked film in that hidden block and are scored.

| Model | NDCG@10 (95% CI) | Recall@10 | Precision@10 | MAP@10 | Hit rate@10 | Coverage | Pop. percentile |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 0.002 (0.001-0.004) | 0.002 | 0.002 | 0.001 | 0.022 | 0.470 | 0.498 |
| Popularity | 0.079 (0.067-0.091) | 0.051 | 0.060 | 0.039 | 0.320 | 0.009 | 0.999 |
| ItemKNN | 0.112 (0.099-0.125) | 0.087 | 0.089 | 0.054 | 0.457 | 0.041 | 0.991 |
| ALS | 0.114 (0.101-0.128) | 0.094 | 0.089 | 0.056 | 0.470 | 0.061 | 0.985 |
| Content (genres + tags) | 0.007 (0.004-0.011) | 0.006 | 0.005 | 0.003 | 0.052 | 0.192 | 0.552 |
| **Hybrid** | **0.121 (0.107-0.135)** | **0.096** | **0.095** | **0.060** | **0.482** | 0.057 | 0.986 |

Coverage is the share of the 9,724 films that appear in at least one user's list. "Pop. percentile" is the average popularity rank (0 = rarest, 1 = most watched) of the recommended films.

What the numbers support:

- **Personalisation helps.** ALS beats the popularity baseline by 0.035 NDCG@10 (paired bootstrap 95% CI 0.023 to 0.049), and the hybrid by 0.042 (0.030 to 0.055). Nearly half of the users (48%) get at least one liked film in their top 10 from the hybrid, against 32% from popularity.
- **ItemKNN and ALS are tied.** Their difference is 0.002 NDCG with a CI of -0.007 to 0.011. Do not read the ranking between them as real.
- **The hybrid gain over ALS is small.** +0.007 NDCG, CI 0.0003 to 0.014. The CI only just excludes zero, and the blend weights were chosen on the validation block, so treat it as a modest improvement, not a clear win.
- **The content model alone is weak** (0.007, but still above random 0.002). Genres and tags describe a film coarsely, and the cosine profile favours obscure films that share a user's genre mix. Inside the blend it still earns weight 0.5 on validation, probably because it pulls the list away from pure blockbusters.
- **All personalised models still lean on popular films** (popularity percentile about 0.99) and reach only 4 to 6% of the catalogue. Accuracy on this data and diversity pull in different directions, and this project does not solve that.

![NDCG by user activity](assets/ndcg_by_activity.png)

Light users (under 50 ratings in train plus validation) gain most in relative terms: ALS reaches 0.102 against 0.058 for popularity. Heavy users (150 or more) have the highest scores for every model.

## How the evaluation is set up

- **Per-user chronological split.** For each user, the oldest 70% of ratings train, the next 10% validate, the newest 20% test (at least one rating each for every user with 5 or more ratings). The data is 71,078 train, 9,818 validation and 19,940 test ratings. A random split would let a model train on a user's future ratings.
- **Relevant = a held-out rating of 4.0 or more.** Lower-rated films the user watched are not counted as hits.
- **Seen films are never recommended.** Training films (and validation films at test time) are removed from every list.
- **Tuning uses validation only.** The test block is scored once, after the models are refit on train plus validation.
- **Confidence intervals** resample users (2,000 draws). Model differences use a paired bootstrap on per-user NDCG.
- **Unreachable films.** 9.6% of test ratings are for films nobody rated in the training period. Collaborative models cannot recommend them. Only the content model can, and it is not good enough to benefit.

## The models

| Model | Idea | Tuned on validation |
| --- | --- | --- |
| Random | Random scores. Sanity floor. | none |
| Popularity | Films with the most positive ratings. | none |
| ItemKNN | Cosine similarity between films, shrinkage for rare co-ratings, keep k nearest neighbours. | k in {20, 50, 100}, shrinkage in {0, 10, 50}, min rating in {0.5, 4.0}. Best: k=100, shrinkage 50, ratings of 4.0+ |
| ALS | Implicit-feedback matrix factorisation (Hu, Koren, Volinsky 2008), exact alternating least squares in NumPy. | factors in {32, 64}, regularisation in {10, 40}, alpha in {10, 40}, min rating in {0.5, 4.0}. Best: 64 factors, reg 40, alpha 10, ratings of 4.0+ |
| Content | TF-IDF of genres and tags, a user profile averaged from liked films, cosine scoring. | tag weight in {0, 0.5, 1}. Best: genres only |
| Hybrid | Per-user z-scored blend of ALS, ItemKNN and Content. | weights on a 0.25 grid. Best: ALS 0.25, ItemKNN 0.25, Content 0.5 |

The full grid with validation scores is in `results/tuning_validation.csv`. A short test, `tests/test_recsys.py`, checks that the ALS loss never goes up and that it recovers a planted two-block structure.

![Accuracy against popularity](assets/accuracy_vs_popularity.png)

## Sample output

For user 414 (who rates *Batman Begins*, *The Departed*, *The Prestige* and *Hotel Rwanda* highly) popularity returns *The Dark Knight, Inception, WALL-E...* for everyone. The hybrid returns *12 Angry Men, Life Is Beautiful, Harold and Maude, Seven Samurai...* The full lists are in `results/sample_recommendations.md`. Whether the second list is better for this person cannot be judged offline.

## Limits

- Offline ranking on one small dataset. It says nothing about click-through or satisfaction in a live product.
- Ratings come from users who chose to rate, so the data is skewed toward films people already wanted to see.
- Hyperparameter grids are small. A larger search or other model families (BPR, neural models) could change the order of the top models.
- Hybrid weights are tuned on the same validation block that picked the individual models, so its validation numbers are slightly optimistic. The test numbers are not affected.

## Run it

```bash
pip install -r requirements.txt
pytest -q                          # 11 tests
PYTHONPATH=src python -m recsys.run          # downloads the data, about 2 minutes, writes results/ and assets/
PYTHONPATH=src python -m recsys.report       # rebuilds results/metrics.md
```

Add `--quick` to `recsys.run` for a ten-second smoke test with a tiny grid (this overwrites `results/` with the smoke-test numbers, so rerun without `--quick` afterwards).

```
src/recsys/   data.py (download, split)  models.py  metrics.py  evaluate.py  run.py  plots.py  report.py
tests/        test_recsys.py
results/      metrics.json  metrics.md  tuning_validation.csv  sample_recommendations.md
assets/       figures and social preview
```

## Data

MovieLens latest-small, GroupLens Research, University of Minnesota: F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015. The data is downloaded from [grouplens.org](https://grouplens.org/datasets/movielens/latest/) at run time and is not stored in this repository, because its licence does not allow redistribution. The small dataset is meant for development, not for reporting benchmark results in papers.

## License

Code released under the [MIT License](LICENSE).

By [Ibrahim Hamdy](https://github.com/Ibrahim-Al-Jid).
