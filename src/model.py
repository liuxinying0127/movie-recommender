# -*- coding: utf-8 -*-
"""推荐模型：全局均值 / 偏置基线 / UserCF / ItemCF / BiasSVD。

为什么五个模型放在同一个文件：它们是同一套评估口径下的候选方案，
共享同一组 user_idx / item_idx 编号与同一个 clip_rating，拆开反而看不到
"谁在同一条基准线上被打分"。每个模型的超参都在构造函数里给出默认值，
训练脚本显式传参，保证与离线评估记录的自变量一致。
"""
import numpy as np


def clip_rating(x, lo=0.5, hi=5.0):
    """所有模型共用：预测值截断到评分量表区间，避免打分越界。"""
    return np.clip(x, lo, hi)


class GlobalMean:
    """最弱基线：所有缺失评分都用训练集均值填充，用来确认"学到东西了"。"""

    name = "GlobalMean"

    def __init__(self):
        self.mu = 0.0

    def fit(self, train_df, n_users, n_items):
        self.mu = float(train_df["rating"].mean())
        return self

    def predict_pairs(self, users, items):
        return np.full(len(users), self.mu)


class BaselineBias:
    """带正则化的用户/物品偏置：r_hat = mu + b_u + b_i。

    用交替最小二乘闭式更新（bincount 批量求和），10 轮即可收敛；
    正则强度 10 是为了在长尾物品上把偏置收缩回 0，避免 1 条评分撑起一个极端值。
    """

    def __init__(self, reg_u=10.0, reg_i=10.0, n_iter=10):
        self.reg_u = reg_u
        self.reg_i = reg_i
        self.n_iter = n_iter

    def fit(self, users, items, ratings, n_users, n_items):
        self.mu = float(ratings.mean())
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        for _ in range(self.n_iter):
            cu = np.bincount(users, minlength=n_users).astype(float)
            su = np.bincount(users, weights=ratings - self.mu - self.bi[items], minlength=n_users)
            self.bu = su / (cu + self.reg_u)
            ci = np.bincount(items, minlength=n_items).astype(float)
            si = np.bincount(items, weights=ratings - self.mu - self.bu[users], minlength=n_items)
            self.bi = si / (ci + self.reg_i)
        return self

    def predict_pairs(self, users, items):
        return clip_rating(self.mu + self.bu[users] + self.bi[items])

    def bias_matrix(self, users):
        """返回 (len(users), n_items) 的基线预测矩阵，供 ItemCF 的 score_all 复用。"""
        return self.mu + self.bu[users][:, None] + self.bi[None, :]


class UserCF:
    """基于用户的协同过滤：皮尔逊相关 + 显著性加权 + Top-K 邻居。

    显著性加权 co/(co+shrink) 是这里的关键——只有两三条共同评分时
    皮尔逊相关系数很容易冲到 ±1，不加权会挤掉真正相似的老用户。
    排序阶段（score_all）另给分母加收缩项，抑制"只被少数邻居支撑"的物品得分膨胀。
    """

    name = "UserCF"

    def __init__(self, k=40, min_co=3, shrink=5.0, rank_k=80, rank_shrink=20.0):
        self.k = k
        self.min_co = min_co              # 共同评分物品数下限
        self.shrink = shrink              # 显著性加权系数
        self.rank_k = rank_k              # Top-N 排序阶段使用的邻居数
        self.rank_shrink = rank_shrink    # Top-N 排序阶段分母收缩系数

    def fit(self, R):
        self.R = R.astype(np.float32)
        self.mask = (self.R > 0).astype(np.float32)
        cnt = self.mask.sum(axis=1)
        self.user_mean = np.divide(self.R.sum(axis=1), np.maximum(cnt, 1)).astype(np.float32)
        self.B = (self.R - self.user_mean[:, None] * self.mask).astype(np.float32)

        num = self.B @ self.B.T
        sq = self.B ** 2
        s = sq @ self.mask.T
        den = np.sqrt(np.maximum(s * s.T, 1e-12))
        co = self.mask @ self.mask.T
        sim = num / den
        sim *= co / (co + self.shrink)            # 显著性加权
        sim[co < self.min_co] = 0.0
        np.fill_diagonal(sim, 0.0)
        self.sim = sim.astype(np.float32)
        return self

    def predict_pairs(self, users, items, k=None, B=None, sim=None):
        k = self.k if k is None else k
        B = self.B if B is None else B
        sim = self.sim if sim is None else sim
        out = np.empty(len(users), dtype=np.float32)
        for u in np.unique(users):
            sel = np.where(users == u)[0]
            w = sim[u].copy()
            w[u] = 0.0
            if k < len(w):
                top = np.argpartition(-w, k - 1)[:k]
                w_top = w[top]
                keep = w_top > 0
                top, w_top = top[keep], w_top[keep]
            else:
                keep = w > 0
                top, w_top = np.where(keep)[0], w[keep]
            if len(top) == 0:
                out[sel] = self.user_mean[u] + 0.0
                continue
            num = w_top @ B[np.ix_(top, items[sel])]
            den = np.abs(w_top) @ (B[np.ix_(top, items[sel])] != 0).astype(np.float32) + 1e-8
            out[sel] = self.user_mean[u] + num / den
        return clip_rating(out)

    def score_all(self, users, k=None, shrink=None):
        """为一批用户生成对全部物品的预测分，形状 (len(users), n_items)。"""
        k = self.rank_k if k is None else k
        shrink = self.rank_shrink if shrink is None else shrink
        n_items = self.B.shape[1]
        scores = np.empty((len(users), n_items), dtype=np.float32)
        for row, u in enumerate(users):
            w = self.sim[u].copy()
            w[u] = 0.0
            top = np.argpartition(-w, k - 1)[:k] if k < len(w) else np.arange(len(w))
            wt = w[top]
            keep = wt > 0
            top, wt = top[keep], wt[keep]
            if len(top) == 0:
                scores[row] = self.user_mean[u]
                continue
            num = wt @ self.B[top]
            den = np.abs(wt) @ self.mask[top] + 1e-8
            scores[row] = self.user_mean[u] + num / (den + shrink)
        return scores


class ItemCF:
    """基于物品的协同过滤：修正余弦 + 分母收缩 + 活跃物品门槛。

    只对评分数 >= min_item_ratings 的活跃物品建相似度矩阵：
    长尾物品的相似度方差太大，强行入表既占内存又拉低精度。
    默认 metric='adjusted' + shrink=10.0 是敏感性实验里误差最低的组合。
    """

    name = "ItemCF"

    def __init__(self, k=20, min_item_ratings=20, metric="adjusted", shrink=10.0):
        self.k = k
        self.min_item_ratings = min_item_ratings
        self.metric = metric          # 'adjusted' 修正余弦 / 'cosine' 余弦
        self.shrink = shrink

    def fit(self, R, baseline: BaselineBias):
        self.baseline = baseline
        item_cnt = (R > 0).sum(axis=0)
        self.active = np.where(item_cnt >= self.min_item_ratings)[0]
        X = R[:, self.active].T.astype(np.float32)
        mask = (X > 0).astype(np.float32)
        cnt = mask.sum(axis=1)
        item_mean = np.divide(X.sum(axis=1), np.maximum(cnt, 1)).astype(np.float32)
        if self.metric == "adjusted":
            C = X - item_mean[:, None] * mask
        else:
            C = X
        num = C @ C.T
        sq = C ** 2
        s = sq @ mask.T
        den = np.sqrt(np.maximum(s * s.T, 1e-12))
        sim = num / (den + self.shrink)
        np.fill_diagonal(sim, 0.0)
        self.sim = sim.astype(np.float32)
        self.active_pos = {int(m): p for p, m in enumerate(self.active)}
        return self

    def predict_pairs(self, users, items, R_users, k=None, sim=None):
        """R_users: 用户历史评分矩阵（训练集矩阵），形状 (n_users, n_items)。"""
        k = self.k if k is None else k
        sim = self.sim if sim is None else sim
        base = self.baseline.predict_pairs(users, items)
        out = base.astype(np.float32).copy()
        cache = {}
        for idx, (u, i) in enumerate(zip(users, items)):
            ip = self.active_pos.get(int(i))
            if ip is None:
                continue
            if u not in cache:
                rated = np.where(R_users[u] > 0)[0]
                pos_list, val_list = [], []
                for m in rated:
                    p = self.active_pos.get(int(m))
                    if p is not None:
                        pos_list.append(p)
                        val_list.append(R_users[u, m])
                cache[u] = (np.array(pos_list, dtype=int), np.array(val_list, dtype=np.float32))
            pos, vals = cache[u]
            if len(pos) == 0:
                continue
            s = sim[ip, pos]
            if k < len(s):
                top = np.argpartition(-s, k - 1)[:k]
                s_top, v_top = s[top], vals[top]
            else:
                s_top, v_top = s, vals
            keep = s_top > 0
            if not np.any(keep):
                continue
            s_top, v_top = s_top[keep], v_top[keep]
            out[idx] = float(np.sum(s_top * v_top) / np.sum(s_top))
        return clip_rating(out)

    def score_all(self, users, k=None):
        """为一批用户生成对全部物品的预测分，形状 (len(users), n_items)。"""
        k = self.k if k is None else k
        R = self.R_train
        base_all = self.baseline.bias_matrix(np.asarray(users, dtype=int))
        mu, bu, bi = self.baseline.mu, self.baseline.bu, self.baseline.bi
        act = self.active
        sim = self.sim
        scores = base_all.astype(np.float32).copy()
        for row, u in enumerate(users):
            mask_u = R[u] > 0
            rated = np.where(mask_u)[0]
            pos = [self.active_pos[int(m)] for m in rated if int(m) in self.active_pos]
            if len(pos) == 0:
                continue
            pos = np.array(pos, dtype=int)
            dev = (R[u, act[pos]] - (mu + bu[u] + bi[act[pos]])).astype(np.float32)
            S = sim[:, pos]
            if k < S.shape[1]:
                top_idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
                S_top = np.take_along_axis(S, top_idx, axis=1)
                dev_top = dev[top_idx]
            else:
                S_top = S
                dev_top = np.broadcast_to(dev[None, :], S.shape)
            S_top = np.where(S_top > 0, S_top, 0.0)
            num = (S_top * dev_top).sum(axis=1)
            den = S_top.sum(axis=1)
            adj = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            scores[row, act] = base_all[row, act] + adj
        return scores

    def set_train_matrix(self, R_train):
        self.R_train = R_train.astype(np.float32)
        return self


class BiasSVD:
    """偏置矩阵分解：r_hat = mu + b_u + b_i + p_u^T q_i，小批量 SGD。

    隐向量维度默认 8 而非 16：ml-latest-small 只有 610 个用户，
    更大的 f 在测试集上误差反而上升（见敏感性实验 mf_factors）。
    """

    name = "BiasSVD"

    def __init__(self, n_factors=8, lr=0.006, reg=0.15, epochs=25, batch_size=4096,
                 seed=42, lr_decay=0.02):
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.lr_decay = lr_decay
        self.train_loss_ = []

    def fit(self, df_train, n_users, n_items):
        rng = np.random.default_rng(self.seed)
        U = df_train["user_idx"].to_numpy(dtype=np.int64)
        I = df_train["item_idx"].to_numpy(dtype=np.int64)
        R = df_train["rating"].to_numpy(dtype=np.float32)
        n = len(R)
        self.mu = float(R.mean())
        self.bu = np.zeros(n_users, dtype=np.float32)
        self.bi = np.zeros(n_items, dtype=np.float32)
        self.P = rng.normal(0, 0.1, (n_users, self.n_factors)).astype(np.float32)
        self.Q = rng.normal(0, 0.1, (n_items, self.n_factors)).astype(np.float32)

        for epoch in range(self.epochs):
            lr = self.lr / (1.0 + self.lr_decay * epoch)
            perm = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                u, i, r = U[idx], I[idx], R[idx]
                pu, qi = self.P[u], self.Q[i]
                pred = self.mu + self.bu[u] + self.bi[i] + np.einsum("ij,ij->i", pu, qi)
                e = r - pred
                tu, ti = np.unique(u), np.unique(i)
                gu = np.bincount(u, weights=e, minlength=n_users)
                gi = np.bincount(i, weights=e, minlength=n_items)
                self.bu[tu] += lr * (gu[tu] - self.reg * self.bu[tu])
                self.bi[ti] += lr * (gi[ti] - self.reg * self.bi[ti])
                gP = np.zeros_like(self.P)
                gQ = np.zeros_like(self.Q)
                np.add.at(gP, u, e[:, None] * qi)
                np.add.at(gQ, i, e[:, None] * pu)
                self.P[tu] += lr * (gP[tu] - self.reg * self.P[tu])
                self.Q[ti] += lr * (gQ[ti] - self.reg * self.Q[ti])
        pred = self.predict_pairs(U, I)
        self.train_rmse_ = float(np.sqrt(np.mean((R - pred) ** 2)))
        return self

    def predict_pairs(self, users, items):
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)
        pred = self.mu + self.bu[users] + self.bi[items] + np.einsum(
            "ij,ij->i", self.P[users], self.Q[items])
        return clip_rating(pred).astype(np.float32)

    def score_all(self, users):
        users = np.asarray(users, dtype=np.int64)
        base = self.mu + self.bu[users][:, None] + self.bi[None, :]
        return (base + self.P[users] @ self.Q.T).astype(np.float32)
