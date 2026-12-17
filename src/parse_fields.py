# -*- coding: utf-8 -*-
"""字段解析与数据质量审计。

为什么单独成文件：MovieLens 的 title 把年份写在括号里
（"Shawshank Redemption, The (1994)"），清洗时必须把年份拆出来，
拆不出来的行要标记而不是丢弃——丢弃会悄悄改变样本量。
"""
import re

import numpy as np
import pandas as pd

_TITLE_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def parse_year(title: str):
    """从片名末尾的 "(1994)" 提取年份；匹配不到返回 NaN（保留该行，不丢）。"""
    m = _TITLE_YEAR_RE.search(str(title))
    return int(m.group(1)) if m else np.nan


def audit_ratings(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """在清洗前记录数据质量，供 README 的"为什么做"一节引用。"""
    return {
        "raw_rating_rows": int(len(ratings)),
        "raw_movie_rows": int(len(movies)),
        "missing_cells": int(ratings.isna().sum().sum() + movies.isna().sum().sum()),
        "duplicate_pairs": int(ratings.duplicated(subset=["userId", "movieId"]).sum()),
        "duplicate_movie_ids": int(movies["movieId"].duplicated().sum()),
        "rating_min": float(ratings["rating"].min()),
        "rating_max": float(ratings["rating"].max()),
        "out_of_range_ratings": int(((ratings["rating"] < 0.5) | (ratings["rating"] > 5.0)).sum()),
    }


def clean_ratings(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """去重 → 合法区间 → 时间戳转年份 → 只留能关联到电影条目的评分。"""
    r = ratings.drop_duplicates(subset=["userId", "movieId"], keep="first").copy()
    r = r[(r["rating"] >= 0.5) & (r["rating"] <= 5.0)]
    r["rating_time"] = pd.to_datetime(r["timestamp"], unit="s")
    r["rating_year"] = r["rating_time"].dt.year
    r = r[r["movieId"].isin(movies["movieId"])].reset_index(drop=True)
    return r


def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """去重电影、补全缺失类型、拆出年份与类型列表。"""
    m = movies.drop_duplicates(subset=["movieId"], keep="first").copy()
    m["year"] = m["title"].map(parse_year)
    m["genres"] = m["genres"].fillna("(no genres listed)")
    m["genre_list"] = m["genres"].str.split("|")
    m["primary_genre"] = m["genre_list"].str[0]
    return m


def build_index(movie_ids):
    """电影按 movieId 升序编号，这个顺序在训练、评估、网页导出三处必须一致。"""
    return {int(mid): i for i, mid in enumerate(movie_ids)}


def split_per_user(r: pd.DataFrame, test_ratio=0.2, seed=42):
    """按用户 8:2 留出。

    为什么按用户而不是全局随机：推荐系统的评估单元是"某个用户的留出项"，
    全局随机会让部分用户在测试集里几乎没有记录，排序指标被拉平。
    """
    rng = np.random.default_rng(seed)
    test_positions = []
    for _, idx in r.groupby("user_idx").groups.items():
        idx = np.asarray(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        test_positions.extend(rng.choice(idx, size=n_test, replace=False).tolist())
    r = r.copy()
    r["is_test"] = False
    r.loc[sorted(test_positions), "is_test"] = True
    return r[r["is_test"]].reset_index(drop=True), r[~r["is_test"]].reset_index(drop=True)
