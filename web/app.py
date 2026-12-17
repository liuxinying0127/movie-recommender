# -*- coding: utf-8 -*-
"""电影推荐系统 Web 端（Flask）。

启动：python web/app.py  （默认 http://127.0.0.1:5000）
页面：数据看板 / 个性化推荐 / 相似电影 / 评分预测 / 模型评估
"""
import json
import sys
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
sys.path.insert(0, str(ROOT / "src"))

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["JSON_AS_ASCII"] = False


def _load_json(name):
    with open(ART / name, "r", encoding="utf-8") as f:
        return json.load(f)


print("正在加载离线产物……")
STATS = _load_json("stats.json")
MOVIES = _load_json("movies.json")
USERS = _load_json("users.json")
RECS = _load_json("recommendations.json")
SIMILAR = _load_json("similar.json")
POPULAR = _load_json("popular.json")
ITEMCF_BASE = _load_json("itemcf_baseline.json")

MOVIE_BY_ID = {m["id"]: m for m in MOVIES}
MOVIE_ID_TO_IDX = {m["id"]: i for i, m in enumerate(MOVIES)}
USER_LIST = [{"idx": int(k), "count": v["count"], "mean": v["mean"]} for k, v in sorted(USERS.items(), key=lambda kv: int(kv[0]))]

_MF = np.load(ART / "mf_model.npz")
MF_MU = float(_MF["mu"])
MF_BU = _MF["bu"].astype(np.float64)
MF_BI = _MF["bi"].astype(np.float64)
MF_P = _MF["P"].astype(np.float64)
MF_Q = _MF["Q"].astype(np.float64)

_ICF = np.load(ART / "itemcf_model.npz")
ICF_ACTIVE_IDS = [int(x) for x in _ICF["active_movie_ids"].tolist()]
ICF_POS = {mid: p for p, mid in enumerate(ICF_ACTIVE_IDS)}
ICF_SIM = _ICF["sim"].astype(np.float64)
ICF_USER_MEAN = _ICF["user_mean"].astype(np.float64)
BASE_MU = float(ITEMCF_BASE["mu"])
BASE_BU = np.array(ITEMCF_BASE["bu"], dtype=np.float64)
BASE_BI = np.array(ITEMCF_BASE["bi"], dtype=np.float64)

# 首页热门电影（按加权评分）
POP_IDS = [p["movieId"] for p in POPULAR]
HOT_IDS = sorted(MOVIE_BY_ID.keys(), key=lambda i: -MOVIE_BY_ID[i]["count"])[:120]
POPULAR_MOVIES = [{"id": mid, "title": MOVIE_BY_ID[mid]["title"], "year": MOVIE_BY_ID[mid]["year"],
                   "genres": MOVIE_BY_ID[mid]["genres"], "count": MOVIE_BY_ID[mid]["count"],
                   "mean": MOVIE_BY_ID[mid]["mean"]}
                  for mid in POP_IDS if mid in MOVIE_BY_ID]
TOP_GENRES = [g for g in STATS["genre_movies"].keys()][:10]


def clip(x, lo=0.5, hi=5.0):
    return float(min(max(x, lo), hi))


@app.context_processor
def inject_globals():
    return {"site": {"name": "影荐 MovieRec", "author": "刘欣颖"}}


@app.route("/")
def page_index():
    return render_template("index.html", page="index", stats=STATS, popular=POPULAR_MOVIES)


@app.route("/recommend")
def page_recommend():
    return render_template("recommend.html", page="recommend", stats=STATS)


@app.route("/similar")
def page_similar():
    hot_movies = [{"id": i, "title": MOVIE_BY_ID[i]["title"]} for i in HOT_IDS[:200]]
    return render_template("similar.html", page="similar", stats=STATS, hot_movies=hot_movies)


@app.route("/predict")
def page_predict():
    return render_template("predict.html", page="predict", stats=STATS)


@app.route("/evaluation")
def page_evaluation():
    return render_template("evaluation.html", page="evaluation", stats=STATS)


# ----------------------------- API -----------------------------
@app.route("/api/stats")
def api_stats():
    return jsonify(STATS)


@app.route("/api/users")
def api_users():
    return jsonify(USER_LIST)


@app.route("/api/movies/all")
def api_movies_all():
    return jsonify([{"id": m["id"], "title": m["title"], "genres": m["genres"]} for m in MOVIES])


@app.route("/api/movies/hot")
def api_hot_movies():
    return jsonify([{"id": i, "title": MOVIE_BY_ID[i]["title"], "genres": MOVIE_BY_ID[i]["genres"]} for i in HOT_IDS])


@app.route("/api/user/<int:uid>")
def api_user(uid):
    if str(uid) not in USERS:
        return jsonify({"error": "用户不存在"}), 404
    user = dict(USERS[str(uid)])
    user["top_rated_meta"] = [
        {"id": m, "rating": r, "title": MOVIE_BY_ID[m]["title"], "year": MOVIE_BY_ID[m]["year"],
         "genres": MOVIE_BY_ID[m]["genres"]}
        for m, r in user["top_rated"][:10] if m in MOVIE_BY_ID
    ]
    return jsonify(user)


@app.route("/api/recommend/<int:uid>")
def api_recommend(uid):
    if str(uid) not in USERS:
        return jsonify({"error": "用户不存在"}), 404
    return jsonify(RECS[str(uid)])


@app.route("/api/similar/<int:mid>")
def api_similar(mid):
    meta = MOVIE_BY_ID.get(mid)
    if meta is None:
        return jsonify({"error": "电影不存在"}), 404
    items = []
    for sid, score in SIMILAR.get(str(mid), []):
        m = MOVIE_BY_ID.get(sid)
        if m:
            items.append({"id": sid, "title": m["title"], "year": m["year"], "genres": m["genres"],
                          "mean": m["mean"], "count": m["count"], "score": round(float(score), 4)})
    return jsonify({"movie": {k: meta[k] for k in ("id", "title", "year", "genres", "genres_text", "count", "mean")},
                    "items": items,
                    "mode": "itemcf" if mid in ICF_POS else "genre"})


@app.route("/api/coldstart", methods=["POST"])
def api_coldstart():
    data = request.get_json(silent=True) or {}
    picks = [int(x) for x in data.get("movie_ids", [])][:3]
    picks = [p for p in picks if p in MOVIE_BY_ID]
    if not picks:
        return jsonify({"error": "请至少选择一部喜欢的电影"}), 400
    agg, src = {}, {}
    for pid in picks:
        lst = SIMILAR.get(str(pid), [])[:12]
        if not lst:
            continue
        top_s = max(s for _, s in lst) or 1.0
        for sid, s in lst:
            if sid in picks:
                continue
            rel = float(s) / top_s
            agg[sid] = agg.get(sid, 0.0) + rel
            src.setdefault(sid, []).append((pid, rel))
    ranked = sorted(agg.items(), key=lambda kv: (-kv[1], -MOVIE_BY_ID[kv[0]]["count"]))[:8]
    result = []
    for sid, total in ranked:
        m = MOVIE_BY_ID[sid]
        best_pid, best_rel = max(src[sid], key=lambda x: x[1])
        avg = total / len(picks)
        result.append({"id": sid, "title": m["title"], "year": m["year"], "genres": m["genres"],
                       "mean": m["mean"], "count": m["count"],
                       "score": round(float(avg), 3),
                       "match": int(np.clip(round(avg * 100), 55, 99)),
                       "reason": f"与《{MOVIE_BY_ID[best_pid]['title']}》较为相似"})
    return jsonify({"picks": picks, "items": result})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        uid, mid = int(data.get("user_id")), int(data.get("movie_id"))
    except (TypeError, ValueError):
        return jsonify({"error": "请输入合法的用户编号与电影编号"}), 400
    if str(uid) not in USERS or mid not in MOVIE_BY_ID:
        return jsonify({"error": "用户或电影不存在"}), 404
    uidx = USERS[str(uid)]["idx"]
    iidx = MOVIE_ID_TO_IDX[mid]
    user = USERS[str(uid)]
    meta = MOVIE_BY_ID[mid]

    # 偏置基线
    base_raw = BASE_MU + BASE_BU[uidx] + BASE_BI[iidx]
    base_pred = clip(base_raw)

    # BiasSVD
    mf_raw = MF_MU + MF_BU[uidx] + MF_BI[iidx] + float(MF_P[uidx] @ MF_Q[iidx])
    mf_pred = clip(mf_raw)

    # ItemCF
    hist = user["history"]
    pos_target = ICF_POS.get(mid)
    icf_pred, icf_mode, nbr = None, "baseline", 0
    if pos_target is not None:
        sims = []
        for h_mid, h_rating in hist:
            p = ICF_POS.get(h_mid)
            if p is not None and ICF_SIM[pos_target, p] > 0:
                sims.append((ICF_SIM[pos_target, p], h_mid, h_rating))
        sims.sort(key=lambda x: -x[0])
        sims = sims[:20]
        if sims:
            wsum = sum(s[0] for s in sims)
            icf_pred = clip(sum(s[0] * s[2] for s in sims) / wsum)
            icf_mode = "itemcf"
            nbr = len(sims)
    if icf_pred is None:
        icf_pred = base_pred

    actual = next((r for m, r in hist if m == mid), None)
    diff = round(mf_pred - user["mean"], 2)
    if actual is not None:
        comment = f"该用户历史上已为这部电影评过{actual:g}分，BiasSVD预测值为{mf_pred:.2f}分，两者相差{abs(mf_pred - actual):.2f}分。"
    else:
        trend = "高于" if diff >= 0 else "低于"
        comment = f"预测评分{mf_pred:.2f}分，{trend}该用户的历史平均评分{user['mean']:.2f}分（{abs(diff):.2f}分），说明模型认为这部电影与其口味较为契合。"
    if meta["count"] < 20:
        comment += "该电影评分数较少，ItemCF已退回偏置基线，预测结果主要依据BiasSVD与偏置基线。"

    return jsonify({
        "user": {"idx": uidx, "count": user["count"], "mean": user["mean"]},
        "movie": {k: meta[k] for k in ("id", "title", "year", "genres", "genres_text", "count", "mean")},
        "predictions": {
            "bias": round(base_pred, 2), "itemcf": round(icf_pred, 2), "mf": round(mf_pred, 2),
        },
        "details": {
            "mu": round(MF_MU, 3), "bu": round(float(MF_BU[uidx]), 3), "bi": round(float(MF_BI[iidx]), 3),
            "interaction": round(mf_raw - (MF_MU + MF_BU[uidx] + MF_BI[iidx]), 3),
            "icf_mode": icf_mode, "icf_neighbors": nbr, "actual": actual,
        },
        "comment": comment,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
