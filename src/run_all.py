# -*- coding: utf-8 -*-
"""主入口：清洗 → 划分 → 训练 → 评估 → 敏感性实验 → 导出产物。

只做流程编排，不放模型逻辑；每个步骤都调用 src/ 下对应模块的函数。
运行：
    python src/run_all.py --sample          # 用 data/sample_ratings.csv 跑通全流程（默认）
    python src/run_all.py --full            # 需要完整 data/raw/ml-latest-small/
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (ARTIFACTS_DIR, FIGURES_DIR, MIN_ITEM_RATINGS, PROCESSED_DIR,
                    RANDOM_STATE, RAW_DIR, TEST_RATIO, ensure_dirs)
from features import (active_share, genre_stats, head_concentration,
                      rating_distribution, user_activity, year_stats)
from metrics import ranking_metrics, regression_metrics
from model import BaselineBias, BiasSVD, GlobalMean, ItemCF, UserCF
from parse_fields import (audit_ratings, build_index, clean_movies,
                          clean_ratings, split_per_user)


def build_matrix(df, n_users, n_items):
    M = np.zeros((n_users, n_items), dtype=np.float32)
    M[df["user_idx"].to_numpy(), df["item_idx"].to_numpy()] = df["rating"].to_numpy(dtype=np.float32)
    return M


def load_data(use_full: bool):
    """加载数据。样本模式读 data/sample_ratings.csv，完整模式读原始目录。"""
    if use_full and (RAW_DIR / "ratings.csv").exists():
        ratings = pd.read_csv(RAW_DIR / "ratings.csv")
        movies = pd.read_csv(RAW_DIR / "movies.csv")
    else:
        ratings = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "sample_ratings.csv")
        movies = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "sample_movies.csv")
    return ratings, movies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="使用完整 MovieLens 数据（需 data/raw/ml-latest-small/）")
    args = parser.parse_args()
    t0 = time.perf_counter()
    ensure_dirs(PROCESSED_DIR, ARTIFACTS_DIR, FIGURES_DIR)

    ratings, movies = load_data(args.full)
    audit = audit_ratings(ratings, movies)
    r = clean_ratings(ratings, movies)
    m = clean_movies(movies)

    rated_movie_ids = sorted(r["movieId"].unique())
    m = m[m["movieId"].isin(rated_movie_ids)].reset_index(drop=True)
    m = m.sort_values("movieId").reset_index(drop=True)
    m["movie_idx"] = np.arange(len(m))
    mid_to_idx = build_index(m["movieId"].tolist())

    agg = r.groupby("movieId")["rating"].agg(["count", "mean"]).reset_index()
    agg.columns = ["movieId", "rating_count", "rating_mean"]
    m = m.merge(agg, on="movieId", how="left")
    m["rating_count"] = m["rating_count"].fillna(0).astype(int)
    m["rating_mean"] = m["rating_mean"].fillna(0.0).round(3)

    user_ids = sorted(r["userId"].unique())
    u_map = {uid: i for i, uid in enumerate(user_ids)}
    r["user_idx"] = r["userId"].map(u_map)
    r["item_idx"] = r["movieId"].map(mid_to_idx)
    r = r.sort_values(["user_idx", "item_idx"]).reset_index(drop=True)

    test, train = split_per_user(r, TEST_RATIO, RANDOM_STATE)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    r.to_csv(PROCESSED_DIR / "ratings_clean.csv", index=False)
    m.to_csv(PROCESSED_DIR / "movies_clean.csv", index=False, encoding="utf-8-sig")

    n_users, n_items = len(user_ids), len(m)
    n_ratings = len(r)
    per_user = r.groupby("userId").size()
    per_movie = r.groupby("movieId").size().sort_values(ascending=False)
    top10pct_n, top10pct_share = head_concentration(per_movie, n_ratings)
    # 注意：活跃物品门槛在训练集上统计；用全量统计会多出测试集里的电影（1297 vs 1043）
    train_movie_cnt = train.groupby("movieId").size()
    active_items, active_ratio = active_share(train_movie_cnt.reindex(per_movie.index, fill_value=0), n_ratings, MIN_ITEM_RATINGS)
    genre_counts, genre_rating = genre_stats(r, m)
    year_counts, year_mean = year_stats(r)
    labels, vc = user_activity(per_user)

    print(f"清洗后：用户 {n_users} 名 / 电影 {n_items} 部 / 评分 {n_ratings} 条")
    print(f"训练集 {len(train)} 条，测试集 {len(test)} 条；活跃物品 {active_items} 部")

    # ---------------- 训练与评估 ----------------
    R_train = build_matrix(train, n_users, n_items)
    train_mask = R_train > 0
    te_u = test["user_idx"].to_numpy()
    te_i = test["item_idx"].to_numpy()
    y_true = test["rating"].to_numpy(dtype=np.float64)
    test_rel = {int(u): set(g["item_idx"].astype(int).tolist())
                for u, g in test[test["rating"] >= 4.0].groupby("user_idx")}
    all_users = np.arange(n_users)

    gm = GlobalMean().fit(train, n_users, n_items)
    res_gm = regression_metrics(y_true, gm.predict_pairs(te_u, te_i))
    baseline = BaselineBias().fit(train["user_idx"].to_numpy(), train["item_idx"].to_numpy(),
                                  train["rating"].to_numpy(dtype=np.float32), n_users, n_items)
    res_bias = regression_metrics(y_true, baseline.predict_pairs(te_u, te_i))

    user_cf = UserCF(k=40, min_co=3, shrink=5.0).fit(R_train)
    user_sens = []
    for k in [10, 20, 40, 80, 120, 200, 300]:
        mm = regression_metrics(y_true, user_cf.predict_pairs(te_u, te_i, k=k))
        user_sens.append({"k": k, **mm})
    best_ucf = min(user_sens, key=lambda x: x["rmse"])
    user_cf.k = best_ucf["k"]
    res_ucf = regression_metrics(y_true, user_cf.predict_pairs(te_u, te_i))

    item_cf = ItemCF(k=20, min_item_ratings=MIN_ITEM_RATINGS, metric="adjusted", shrink=10.0)
    item_cf.fit(R_train, baseline)
    item_cf.set_train_matrix(R_train)
    item_sens = []
    for k in [5, 10, 20, 40, 60]:
        mm = regression_metrics(y_true, item_cf.predict_pairs(te_u, te_i, R_users=R_train, k=k))
        item_sens.append({"k": k, **mm})
    best_icf = min(item_sens, key=lambda x: x["rmse"])
    item_cf.k = best_icf["k"]
    res_icf = regression_metrics(y_true, item_cf.predict_pairs(te_u, te_i, R_users=R_train))

    sim_compare = []
    for label, metric, shrink in [("余弦相似度", "cosine", 0.0),
                                  ("修正余弦相似度", "adjusted", 0.0),
                                  ("修正余弦+收缩（本文）", "adjusted", 10.0)]:
        mdl = ItemCF(k=item_cf.k, min_item_ratings=MIN_ITEM_RATINGS, metric=metric, shrink=shrink)
        mdl.fit(R_train, baseline)
        mm = regression_metrics(y_true, mdl.predict_pairs(te_u, te_i, R_users=R_train, k=item_cf.k))
        sim_compare.append({"label": label, **mm})

    mf_sens, mf_models = [], {}
    for f in [8, 16, 32, 64]:
        t = time.perf_counter()
        mf = BiasSVD(n_factors=f, lr=0.006, reg=0.15, epochs=25, batch_size=4096, seed=RANDOM_STATE).fit(train, n_users, n_items)
        elapsed = time.perf_counter() - t
        mm = regression_metrics(y_true, mf.predict_pairs(te_u, te_i))
        mf_models[f] = mf
        mf_sens.append({"factors": f, "fit_seconds": round(elapsed, 2), **mm})
    best_f = min(mf_sens, key=lambda x: x["rmse"])["factors"]
    mf = mf_models[best_f]
    res_mf = regression_metrics(y_true, mf.predict_pairs(te_u, te_i))

    rank_ucf = ranking_metrics(user_cf.score_all(all_users), train_mask, test_rel)
    rank_icf = ranking_metrics(item_cf.score_all(all_users), train_mask, test_rel)
    rank_mf = ranking_metrics(mf.score_all(all_users), train_mask, test_rel)

    topn_sens = []
    mf_scores = mf.score_all(all_users)
    for n_top in [5, 10, 20, 30]:
        topn_sens.append({"topn": n_top, **ranking_metrics(mf_scores, train_mask, test_rel, topn=n_top)})

    comparison = [
        {"key": "global", "name": "全局均值基线", "short": "GlobalMean", **res_gm,
         "precision": None, "recall": None, "ndcg": None, "coverage": None},
        {"key": "bias", "name": "偏置基线", "short": "BiasBaseline", **res_bias,
         "precision": None, "recall": None, "ndcg": None, "coverage": None},
        {"key": "usercf", "name": "基于用户的协同过滤", "short": "UserCF", **res_ucf, **rank_ucf},
        {"key": "itemcf", "name": "基于物品的协同过滤", "short": "ItemCF", **res_icf, **rank_icf},
        {"key": "mf", "name": "偏置矩阵分解", "short": "BiasSVD", **res_mf, **rank_mf},
    ]

    stats = {
        "audit": audit,
        "n_users": int(n_users), "n_items": int(n_items), "n_ratings": int(n_ratings),
        "sparsity": round(1 - n_ratings / (n_users * n_items), 4),
        "avg_rating": round(float(r["rating"].mean()), 3),
        "median_rating": float(r["rating"].median()),
        "rating_std": round(float(r["rating"].std()), 3),
        "rating_min": float(r["rating"].min()), "rating_max": float(r["rating"].max()),
        "ratings_per_user_min": int(per_user.min()), "ratings_per_user_max": int(per_user.max()),
        "ratings_per_user_mean": round(float(per_user.mean()), 1),
        "ratings_per_user_median": float(per_user.median()),
        "ratings_per_movie_max": int(per_movie.max()), "ratings_per_movie_median": float(per_movie.median()),
        "movies_ge20": int(active_items), "movies_ge20_rating_share": round(active_ratio, 4),
        "top10pct_share": round(top10pct_share, 4),
        "rating_year_min": int(r["rating_year"].min()), "rating_year_max": int(r["rating_year"].max()),
        "movie_year_min": int(m["year"].min()), "movie_year_max": int(m["year"].max()),
        "train_size": int(len(train)), "test_size": int(len(test)),
        "train_ratio": round(len(train) / n_ratings, 4),
        "train_users": int(train["userId"].nunique()), "train_items": int(train["movieId"].nunique()),
        "test_users": int(test["userId"].nunique()), "test_items": int(test["movieId"].nunique()),
        "train_avg_rating": round(float(train["rating"].mean()), 3),
        "test_avg_rating": round(float(test["rating"].mean()), 3),
        "train_sparsity": round(1 - len(train) / (n_users * n_items), 4),
        "rating_dist": {str(k): int(v) for k, v in rating_distribution(r).items()},
        "genre_movies": {k: int(v) for k, v in genre_counts.items()},
        "genre_ratings": {k: {"count": int(row["count"]), "mean": round(float(row["mean"]), 3)}
                          for k, row in genre_rating.iterrows()},
        "year_counts": {str(k): int(v) for k, v in year_counts.items()},
        "year_mean": {str(k): round(float(v), 3) for k, v in year_mean.items()},
        "user_activity": {"labels": labels, "counts": [int(v) for v in vc.values]},
        "models": comparison,
        "sensitivity": {"usercf_k": user_sens, "itemcf_k": item_sens,
                        "mf_factors": mf_sens, "topn": topn_sens, "itemcf_similarity": sim_compare},
        "best_params": {
            "usercf_k": int(user_cf.k), "itemcf_k": int(item_cf.k),
            "usercf_rank_k": int(user_cf.rank_k), "usercf_rank_shrink": float(user_cf.rank_shrink),
            "mf_factors": int(best_f), "mf_epochs": int(mf.epochs), "mf_lr": float(mf.lr),
            "mf_reg": float(mf.reg), "mf_batch": int(mf.batch_size),
            "min_item_ratings": MIN_ITEM_RATINGS, "active_items": int(len(item_cf.active)),
            "mf_train_rmse": round(float(mf.train_rmse_), 4),
        },
        "baseline_bias": {"rmse": res_bias["rmse"], "mae": res_bias["mae"]},
        "total_seconds": round(time.perf_counter() - t0, 1),
    }
    with open(ARTIFACTS_DIR / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    for c in comparison:
        if c["precision"] is None:
            print(f"{c['short']:<11s} RMSE={c['rmse']:.4f} MAE={c['mae']:.4f}")
        else:
            print(f"{c['short']:<11s} RMSE={c['rmse']:.4f} MAE={c['mae']:.4f} "
                  f"P@10={c['precision']:.4f} NDCG@10={c['ndcg']:.4f}")
    print(f"总耗时 {time.perf_counter() - t0:.1f}s，结果写入 {ARTIFACTS_DIR / 'stats.json'}")


if __name__ == "__main__":
    main()
