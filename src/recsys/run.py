"""End-to-end experiment: download data, tune on validation, evaluate once on test, save results.

    python -m recsys.run            # full run (about 5-8 minutes on a laptop)
    python -m recsys.run --quick    # tiny grid, for a smoke test
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .evaluate import K, evaluate_scores, relevant_matrix
from .metrics import bootstrap_ci, paired_bootstrap_diff
from .models import ALS, ContentBased, Hybrid, ItemKNN, Popularity, Random, zscore_rows

ROOT = Path(__file__).resolve().parents[2]


def positives(df: pd.DataFrame, thr: float) -> pd.DataFrame:
    return df[df["rating"] >= thr]


def main(quick: bool = False, out: Path = ROOT / "results") -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    folder = data.download()
    ratings, movies, tags = data.load(folder)
    index = data.Index(ratings)
    split = data.temporal_split(ratings)
    train, val, test = split.train, split.val, split.test

    stats = {
        "ratings": int(len(ratings)), "users": index.n_users, "items": index.n_items,
        "density": float(len(ratings) / (index.n_users * index.n_items)),
        "train": int(len(train)), "val": int(len(val)), "test": int(len(test)),
        "test_positive_pairs": int((test["rating"] >= 4).sum()),
        "test_items_never_in_train": float((~test["movieId"].isin(train["movieId"])).mean()),
    }
    print(stats)

    # ---------- tuning on validation (train -> val) ----------
    seen_tr = index.matrix(train, values=None)
    rel_val = relevant_matrix(index, val)
    pop_tr = np.asarray(index.matrix(positives(train, 4.0), values=None).sum(axis=0)).ravel()
    rows: list[dict] = []

    def val_ndcg(model, X):
        model.fit(X)
        s = model.score_all()
        return s, evaluate_scores(s, seen_tr, rel_val, pop_tr)["summary"]

    def log(model_name, params, summ):
        rows.append({"model": model_name, **params, "val_ndcg@10": summ["ndcg"],
                     "val_recall@10": summ["recall"]})

    Xs = {thr: index.matrix(positives(train, thr)) for thr in (0.5, 4.0)}
    knn_grid = [(20, 0.0, 4.0)] if quick else list(itertools.product((20, 50, 100), (0.0, 10.0, 50.0), (0.5, 4.0)))
    best = {}
    for k, shrink, thr in knn_grid:
        _, s = val_ndcg(ItemKNN(k, shrink), Xs[thr])
        log("ItemKNN", {"k": k, "shrink": shrink, "min_rating": thr}, s)
    als_grid = [(16, 10.0, 10.0, 4.0)] if quick else list(
        itertools.product((32, 64), (10.0, 40.0), (10.0, 40.0), (0.5, 4.0)))
    for f, reg, alpha, thr in als_grid:
        _, s = val_ndcg(ALS(f, reg, alpha, iterations=6 if quick else 12), Xs[thr])
        log("ALS", {"factors": f, "reg": reg, "alpha": alpha, "min_rating": thr}, s)
    for tw in ((1.0,) if quick else (0.0, 0.5, 1.0)):
        cb = ContentBased(index.item_ids, movies, tags, tag_weight=tw)
        _, s = val_ndcg(cb, Xs[4.0])
        log("Content", {"tag_weight": tw, "min_rating": 4.0}, s)
    tune = pd.DataFrame(rows)
    for name in ("ItemKNN", "ALS", "Content"):
        sub = tune[tune["model"] == name]
        best[name] = sub.sort_values("val_ndcg@10", ascending=False).iloc[0].dropna().to_dict()
    print({k: v for k, v in best.items()})

    def build(name, params, X_by_thr):
        thr = params["min_rating"]
        if name == "ItemKNN":
            return ItemKNN(int(params["k"]), params["shrink"]), X_by_thr[thr]
        if name == "ALS":
            return (ALS(int(params["factors"]), params["reg"], params["alpha"],
                        iterations=6 if quick else 15), X_by_thr[thr])
        return ContentBased(index.item_ids, movies, tags, params["tag_weight"]), X_by_thr[thr]

    # Hybrid weights on validation
    parts = {}
    for name in ("ALS", "ItemKNN", "Content"):
        m, X = build(name, best[name], Xs)
        m.fit(X)
        parts[name] = m
    zs = {n: zscore_rows(m.score_all()) for n, m in parts.items()}
    grid = [w for w in itertools.product((0, .25, .5, .75, 1), repeat=3) if abs(sum(w) - 1) < 1e-9]
    hyb_rows = []
    for w in grid:
        s = sum(wi * zs[n] for wi, n in zip(w, ("ALS", "ItemKNN", "Content")))
        e = evaluate_scores(s, seen_tr, rel_val, pop_tr)["summary"]
        hyb_rows.append({"model": "Hybrid", "w_ALS": w[0], "w_ItemKNN": w[1], "w_Content": w[2],
                         "val_ndcg@10": e["ndcg"], "val_recall@10": e["recall"]})
    tune = pd.concat([tune, pd.DataFrame(hyb_rows)], ignore_index=True)
    bh = max(hyb_rows, key=lambda r: r["val_ndcg@10"])
    best["Hybrid"] = bh
    tune.to_csv(out / "tuning_validation.csv", index=False)

    # ---------- final: refit on train + val, test once ----------
    full = pd.concat([train, val], ignore_index=True)
    seen_full = index.matrix(full, values=None)
    rel_test = relevant_matrix(index, test)
    pop_full = np.asarray(index.matrix(positives(full, 4.0), values=None).sum(axis=0)).ravel()
    Xf = {thr: index.matrix(positives(full, thr)) for thr in (0.5, 4.0)}

    final = {}
    final["Random"] = Random(0).fit(Xf[4.0])
    final["Popularity"] = Popularity().fit(Xf[4.0])
    for name in ("ItemKNN", "ALS", "Content"):
        m, X = build(name, best[name], Xf)
        final[name] = m.fit(X)
    final["Hybrid"] = Hybrid([final["ALS"], final["ItemKNN"], final["Content"]],
                             [bh["w_ALS"], bh["w_ItemKNN"], bh["w_Content"]])

    results, per_user, recs = {}, {}, {}
    for name, m in final.items():
        e = evaluate_scores(m.score_all(), seen_full, rel_test, pop_full)
        results[name] = e["summary"]
        per_user[name] = e["per_user"]
        recs[name] = e["recs"]
        lo_hi = bootstrap_ci(e["per_user"]["ndcg"])
        results[name]["ndcg_ci95"] = [lo_hi[1], lo_hi[2]]
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in results[name].items()
                     if k != "ndcg_ci95"})

    ranking = sorted((n for n in results if n != "Random"), key=lambda n: -results[n]["ndcg"])
    comparisons = {}
    for a, b in (("ALS", "Popularity"), ("ItemKNN", "Popularity"), ("Hybrid", "ALS"),
                 ("Hybrid", "Popularity"), ("ALS", "ItemKNN")):
        mean, lo, hi = paired_bootstrap_diff(per_user[a]["ndcg"], per_user[b]["ndcg"])
        comparisons[f"{a} - {b}"] = {"ndcg_diff": mean, "ci95": [lo, hi],
                                      "significant": bool(lo > 0 or hi < 0)}

    # NDCG by how active the user is (number of training ratings)
    n_train = np.asarray(index.matrix(full, values=None).sum(axis=1)).ravel()
    bands = {"under 50 ratings": (0, 50), "50-149 ratings": (50, 150), "150+ ratings": (150, 10**9)}
    by_activity = {}
    for band, (lo, hi) in bands.items():
        mask = (n_train >= lo) & (n_train < hi)
        by_activity[band] = {"users": int(mask.sum())}
        for name in ("Popularity", "ItemKNN", "ALS", "Hybrid"):
            v = per_user[name]["ndcg"][mask]
            by_activity[band][name] = float(np.nanmean(v)) if np.isfinite(v).any() else None

    payload = {
        "dataset": stats, "k": K, "relevance": "held-out rating >= 4.0",
        "best_params": best, "test": results, "ranking_by_ndcg": ranking,
        "paired_comparisons": comparisons, "ndcg_by_user_activity": by_activity,
        "seconds": round(time.time() - t0, 1), "quick": quick,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, default=float))

    # sample recommendations for one user with a clear taste
    user = 414 if 414 in index.u2i else int(index.user_ids[0])
    ui = index.u2i[user]
    liked = full[(full["userId"] == user) & (full["rating"] >= 4.5)].merge(movies, on="movieId")
    title = movies.set_index("movieId")["title"]
    lines = [f"# Sample recommendations for user {user}", "",
             "Highest-rated films in this user's history (train + validation):", ""]
    for _, r in liked.sort_values("timestamp").tail(8).iterrows():
        lines.append(f"- {r['title']} ({r['genres']})")
    for name in ("Popularity", "Hybrid"):
        lines += ["", f"Top 10 from {name}:", ""]
        for j in recs[name][ui]:
            lines.append(f"- {title.get(index.item_ids[j], index.item_ids[j])}")
    (out / "sample_recommendations.md").write_text("\n".join(lines) + "\n")

    if not quick:
        from .plots import make_plots
        make_plots(payload, tune, final["ALS"].loss_history, out.parent / "assets")
    print(f"done in {time.time() - t0:.0f}s")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
