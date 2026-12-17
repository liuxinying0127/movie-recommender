# -*- coding: utf-8 -*-
"""探索性特征与统计口径。

这里的每个统计量都会被 stats.json 存成版本，README 里的数字必须能回溯到这里。
把"评分最多的前 10% 电影贡献的评分占比"这类口径写死成函数，
是为了避免报告、PPT、网页三处各算各的。
"""
import numpy as np
import pandas as pd


def rating_distribution(r: pd.DataFrame) -> pd.Series:
    """评分取值分布（0.5 一档，共 10 档）。"""
    return r["rating"].value_counts().sort_index()


def user_activity(per_user: pd.Series):
    """按评分条数给用户分桶，返回 (标签, 各桶人数)。"""
    bins = [20, 40, 60, 100, 150, 250, 500, 1000, 3000]
    labels = ["20-39", "40-59", "60-99", "100-149", "150-249", "250-499", "500-999", "≥1000"]
    cut = pd.cut(per_user, bins=bins, right=False, labels=labels)
    cut.iloc[(per_user >= 1000).values] = "≥1000"
    vc = cut.value_counts().reindex(labels)
    return labels, vc


def head_concentration(per_movie: pd.Series, n_ratings: int):
    """头部集中度：评分最多的前 10% 电影贡献了多少比例的评分。"""
    top10pct_n = int(np.ceil(len(per_movie) * 0.1))
    share = float(per_movie.iloc[:top10pct_n].sum() / n_ratings)
    return top10pct_n, share


def active_share(per_movie: pd.Series, n_ratings: int, min_item_ratings: int):
    """评分数 >= 门槛的活跃物品数量与评分覆盖比例（门槛取训练集还是全量见调用处）。"""
    mask = per_movie >= min_item_ratings
    return int(mask.sum()), float(per_movie[mask].sum() / n_ratings)


def genre_stats(r: pd.DataFrame, m: pd.DataFrame):
    """类型分布：电影数按类型计数，评分按 explode 后的类型计数。"""
    genre_counts = m.explode("genre_list").groupby("genre_list")["movieId"].count().sort_values(ascending=False)
    joined = r.merge(m[["movieId", "genre_list"]].explode("genre_list"), on="movieId")
    genre_rating = joined.groupby("genre_list")["rating"].agg(["count", "mean"]).sort_values("count", ascending=False)
    return genre_counts, genre_rating


def year_stats(r: pd.DataFrame):
    """评分行为年度：每年的评分条数与平均分。"""
    return r.groupby("rating_year").size(), r.groupby("rating_year")["rating"].mean()
