# 평균 오차를 낮추는 후처리 시험: 가장자리에서 거리 모델 비중 올리기, 중심에서 바깥으로 되늘리기, 여러 모델 섞기
# 좌표 하나씩 빼고 만든 예측(output/oof_accurate_mine.pkl, git에 올리지 않음)으로 비교합니다.
# 설정값은 시험 좌표를 뺀 나머지 24곳에서만 골라서(중첩 검증) 시험 좌표에 적용합니다. 그래야 고른 값에 속지 않습니다.
# 실행: python blend_experiment.py [collect]    collect를 붙이면 예측부터 새로 만듭니다. (몇 분 걸림)
import itertools
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_zoo  # noqa: E402
import preprocess as pre  # noqa: E402

MODE = "accurate"
CACHE = HERE / "output" / "oof_accurate_mine.pkl"
ROOM = np.array([7.0, 8.0])
CENTER = ROOM / 2


def collect():
    _, _, coords = model_zoo.load(MODE)
    n = len(pre.fold_ids(coords)[1])
    with ProcessPoolExecutor(12) as pool:
        folds = list(pool.map(model_zoo.fold_predictions, [(i, MODE, "mine") for i in range(n)]))
    for f in folds:
        f.pop("x_test")
    CACHE.write_bytes(pickle.dumps(folds))


def stack(folds, key):
    return np.vstack([f["guess"][key] if key in f["guess"] else f[key] for f in folds])


def err(p, truth):
    return np.linalg.norm(np.clip(p, 0, ROOM) - truth, axis=1)


def edge_score(p, margin):
    """0(안쪽) ~ 1(벽에 붙음): 위치가 벽에서 margin(m) 안이면 벽에 가까울수록 커짐."""
    wall = np.minimum(np.minimum(p, ROOM - p), 1e9).min(axis=1)
    return np.clip((margin - wall) / margin, 0, 1)[:, None]


def nested(folds_id, candidates, predict):
    """각 좌표를 시험으로 빼고, 나머지 좌표에서 오차가 가장 작은 설정을 골라 그 좌표에 적용. 전체 오차를 돌려줌."""
    out = np.zeros(len(folds_id))
    for i in np.unique(folds_id):
        rest = folds_id != i
        best = min(candidates, key=lambda c: predict(c, rest).mean())
        out[~rest] = predict(best, ~rest)
    return out


def main():
    folds = pickle.loads(CACHE.read_bytes())
    ids = np.concatenate([[f["i"]] * len(f["truth"]) for f in folds])
    truth = np.vstack([f["truth"] for f in folds])
    dist = np.vstack([f["distance"] for f in folds])
    g = {k: stack(folds, k) for k in folds[0]["guess"]}
    dnn = g["dnn_64_32"]
    points = np.array([f["truth"][0] for f in folds])
    inside = np.array([Delaunay(np.delete(points, i, 0)).find_simplex(points[i]) >= 0 for i in range(len(points))])
    is_inside = inside[ids]

    def report(name, e):
        by = pd.Series(e).groupby(ids).mean()
        return {"방법": name, "평균 오차 (m)": e.mean(), "안쪽 21곳 (m)": e[is_inside].mean(), "모서리 4곳 (m)": e[~is_inside].mean(),
                "서비스 방식보다 좋아진 좌표": int((by < pd.Series(base).groupby(ids).mean() - 0.02).sum())}

    base = err((dnn + dist) / 2, truth)
    rows = [report("서비스 방식 (모델과 거리 모델 반씩)", base)]
    rows.append(report("모델만", err(dnn, truth)))
    rows.append(report("거리 모델만", err(dist, truth)))

    # 1) 거리 모델 비중을 전체에서 하나로
    weights = np.round(np.arange(0, 1.01, 0.1), 2)
    rows.append(report("거리 모델 비중 하나로 (좌표 빼고 고름)", nested(ids, list(weights), lambda w, m: err((1 - w) * dnn[m] + w * dist[m], truth[m]))))

    # 2) 가장자리에서만 거리 모델 비중 올리기: 안쪽 비중 w_in, 벽에 붙으면 w_edge, 벽에서 margin m 안에서 서서히
    grid = list(itertools.product([0.3, 0.5, 0.7], [0.5, 0.7, 0.9, 1.0], [1.0, 1.5, 2.0, 3.0]))

    def edge_blend(c, m, ref=None):
        w_in, w_edge, margin = c
        ref = dnn if ref is None else ref
        e = edge_score(ref[m], margin)
        w = w_in + (w_edge - w_in) * e
        return err((1 - w) * dnn[m] + w * dist[m], truth[m])
    rows.append(report("가장자리에서 거리 모델 비중 올리기 (모델 위치 기준)", nested(ids, grid, edge_blend)))
    rows.append(report("가장자리에서 거리 모델 비중 올리기 (거리 모델 위치 기준)", nested(ids, grid, lambda c, m: edge_blend(c, m, dist))))

    # 3) 중심에서 바깥으로 되늘리기 (모델 답이 가운데로 쏠리는 것을 보정)
    ks = [1.0, 1.05, 1.1, 1.15, 1.2, 1.3]

    def stretch(k, m, blend=True):
        p = CENTER + k * (dnn[m] - CENTER)
        return err((p + dist[m]) / 2 if blend else p, truth[m])
    rows.append(report("모델 답을 중심에서 바깥으로 되늘린 뒤 반씩 섞기", nested(ids, ks, stretch)))

    # 4) 여러 모델 평균에 거리 모델 반씩
    for name, keys in {"DNN + ExtraTrees": ["dnn_64_32", "extra_trees"], "DNN + GradientBoosting": ["dnn_64_32", "gradient_boosting"],
                       "DNN + 격자 CNN": ["dnn_64_32", "cnn_grid"], "DNN + GRU": ["dnn_64_32", "gru"],
                       "DNN + ExtraTrees + 격자 CNN": ["dnn_64_32", "extra_trees", "cnn_grid"],
                       "DNN + ExtraTrees + GradientBoosting + 격자 CNN + GRU": ["dnn_64_32", "extra_trees", "gradient_boosting", "cnn_grid", "gru"]}.items():
        rows.append(report(f"{name} 평균 + 거리 모델 반씩", err((np.mean([g[k] for k in keys], axis=0) + dist) / 2, truth)))

    # 5) 위를 합친 것: 여러 모델 평균 + 가장자리 비중
    mix = np.mean([g[k] for k in ("dnn_64_32", "extra_trees", "cnn_grid")], axis=0)

    def mix_edge(c, m):
        w_in, w_edge, margin = c
        w = w_in + (w_edge - w_in) * edge_score(mix[m], margin)
        return err((1 - w) * mix[m] + w * dist[m], truth[m])
    rows.append(report("DNN + ExtraTrees + 격자 CNN 평균, 가장자리에서 거리 모델 비중 올리기", nested(ids, grid, mix_edge)))

    out = pd.DataFrame(rows).round(3)
    out.to_csv(HERE / "output" / "blend_experiment.csv", index=False, encoding="utf-8-sig")
    print(out.to_string())


if __name__ == "__main__":
    if "collect" in sys.argv or not CACHE.exists():
        collect()
    main()
