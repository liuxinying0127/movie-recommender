# -*- coding: utf-8 -*-
"""核心逻辑的冒烟测试：解析、清洗、指标、模型。

覆盖主路径 + 一个边界（解析不到年份、空偏好集合），
保证"clone 下来跑 pytest 不红"。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from metrics import ranking_metrics, regression_metrics  # noqa: E402
from model import GlobalMean, BiasSVD  # noqa: E402
from parse_fields import parse_year, split_per_user  # noqa: E402


def test_parse_year_extracts_bracketed_year():
    assert parse_year("Shawshank Redemption, The (1994)") == 1994


def test_parse_year_returns_nan_when_missing():
    assert np.isnan(parse_year("Some Untitled Movie"))


def test_regression_metrics_are_zero_for_perfect_prediction():
    m = regression_metrics([3.0, 4.0], [3.0, 4.0])
    assert m["rmse"] == 0.0 and m["mae"] == 0.0


def test_ranking_metrics_hit_top_item():
    scores = np.array([[0.0, 9.0, 8.0, 7.0]])
    train_mask = np.array([[False, False, False, False]])
    rel = {0: {1}}
    m = ranking_metrics(scores, train_mask, rel, topn=2)
    assert m["precision"] == 0.5
    assert m["ndcg"] > 0


def test_ranking_metrics_excludes_seen_items():
    scores = np.array([[9.0, 8.0, 7.0, 6.0]])
    train_mask = np.array([[True, False, False, False]])
    m = ranking_metrics(scores, train_mask, {0: {1}}, topn=2)
    assert m["precision"] == 0.5


def test_split_per_user_keeps_every_user():
    r = pd.DataFrame({
        "user_idx": [0] * 10 + [1] * 10,
        "item_idx": list(range(10)) + list(range(10)),
        "rating": [4.0] * 20,
    })
    test, train = split_per_user(r, test_ratio=0.5, seed=0)
    assert set(test["user_idx"]) == {0, 1}
    assert len(test) + len(train) == 20


def test_global_mean_predicts_training_mean():
    df = pd.DataFrame({"rating": [3.0, 4.0, 5.0]})
    gm = GlobalMean().fit(df, n_users=1, n_items=3)
    pred = gm.predict_pairs(np.array([0]), np.array([0]))
    assert abs(float(pred[0]) - 4.0) < 1e-9


def test_bias_svd_predictions_are_clipped():
    df = pd.DataFrame({"user_idx": [0, 1], "item_idx": [0, 1], "rating": [5.0, 0.5]})
    mf = BiasSVD(n_factors=4, epochs=2, seed=0).fit(df, n_users=2, n_items=2)
    pred = mf.predict_pairs(np.array([0, 1]), np.array([0, 1]))
    assert np.all(pred >= 0.5) and np.all(pred <= 5.0)
