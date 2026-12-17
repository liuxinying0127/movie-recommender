# -*- coding: utf-8 -*-
"""离线评估指标：回归误差与 Top-N 排序质量。

为什么两套指标都保留：评分预测（RMSE/MAE）和推荐排序（P@K / NDCG@K）
回答的是两个不同问题。BiasSVD 的 RMSE 最低，但 UserCF 的 P@10 是它的 2.3 倍，
只看其中一套会得出相反结论。report 里"评分预测精度高 != 排序质量好"的判断就来自这里。
"""
import numpy as np


def regression_metrics(y_true, y_pred):
    """RMSE 与 MAE，四舍五入到 4 位（stats.json 与报告统一取 4 位）。"""
    err = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return {
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
    }


def ranking_metrics(scores, train_mask, test_rel, topn=10):
    """Top-N 排序指标。

    scores： (n_users, n_items) 预测分矩阵；
    train_mask： 已交互物品布尔矩阵，推荐时必须剔除（否则等于"推荐看过的"）；
    test_rel： {用户: 测试集里评分 >= 4 的物品集合}，作为相关性判定标准。
    """
    n_users, n_items = scores.shape
    prec, rec, ndcg = [], [], []
    uniq = set()
    for u in range(n_users):
        s = scores[u].astype(np.float64).copy()
        s[train_mask[u]] = -np.inf
        cand = np.argpartition(-s, topn - 1)[:topn]
        top = cand[np.argsort(-s[cand])]
        rel = test_rel.get(u, set())
        hits = sum(1 for it in top if it in rel)
        prec.append(hits / topn)
        rec.append(hits / len(rel) if rel else 0.0)
        dcg = sum(1.0 / np.log2(rank + 2) for rank, it in enumerate(top) if it in rel)
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(topn, len(rel))))
        ndcg.append(dcg / idcg if idcg > 0 else 0.0)
        uniq.update(top.tolist())
    return {
        "precision": round(float(np.mean(prec)), 4),
        "recall": round(float(np.mean(rec)), 4),
        "ndcg": round(float(np.mean(ndcg)), 4),
        "coverage": round(float(len(uniq) / n_items), 4),
    }
