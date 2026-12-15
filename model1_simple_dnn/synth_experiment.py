# 합성 데이터 시험: 비콘마다 학습한 "위치 -> 신호" 식으로 방 전체(모서리와 벽 근처 포함)의 가짜 신호를 만들어 학습에 보탠다.
# 좌표 하나씩 빼고 시험한다. 합성 점은 0.5 m 어긋난 격자(0.5, 1.5, ...)에 두어서 시험 좌표와 같은 자리에 합성 데이터가 있지 않게 한다.
# 합성 식은 시험 좌표를 뺀 나머지 좌표에서만 학습한다. 실행: python synth_experiment.py   결과: output/synth_experiment.csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import Delaunay

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inverse_experiment as inv  # noqa: E402
import kfold  # noqa: E402
import model_zoo  # noqa: E402
import preprocess as pre  # noqa: E402

MODE = "accurate"
ROOM = np.array([7.0, 8.0])
N = inv.N
VARIANTS = {"기본 (실제 데이터만)": 0, "합성 데이터 5개씩": 5, "합성 데이터 20개씩": 20, "합성 데이터 60개씩": 60}


def synthetic(params, per_point, seed):
    a, b, s, edge = params
    rng = np.random.default_rng(seed)
    xs, ys = np.arange(0.5, 7.0, 1.0), np.arange(0.5, 8.0, 1.0)
    pts = np.array([(x, y) for x in xs for y in ys] + [(x, y) for x in (0.1, 6.9) for y in ys] + [(x, y) for y in (0.1, 7.9) for x in xs])
    pts = np.repeat(pts, per_point, axis=0)
    logd = np.log10(np.maximum(np.linalg.norm(pts[:, None, :] - inv.BEACON_XY[None], axis=2), 0.3))
    r = a + b * logd + s * rng.standard_normal(logd.shape)
    seen = r > edge[None, :]
    value = np.where(seen, (r + 100) / 100, 0.0)
    feats = pre.add_position(np.hstack([value, seen.astype(np.float32)]).astype(np.float32))
    return feats, pts.astype(np.float32)


def task(args):
    name, i = args
    torch.set_num_threads(1)
    smooth, _, coords = model_zoo.load(MODE)
    fid, points = pre.fold_ids(coords)
    test = fid == i
    x, y = smooth[~test], coords[~test]
    if VARIANTS[name]:
        fx, fy = synthetic(inv.fit(x, y, True), VARIANTS[name], seed=i)
        x, y = np.vstack([x, fx]), np.vstack([y, fy])
    xs, ys = pre.balance(x, y)
    guesses = []
    for seed in kfold.SEEDS:
        net, mean, std = kfold.train(xs, ys, seed)
        with torch.no_grad():
            guesses.append(net(torch.from_numpy(smooth[test])).numpy() * std + mean)
    dnn = np.mean(guesses, axis=0)
    served = np.clip((dnn + pre.distance_guess(smooth[test])) / 2, 0, ROOM)
    t = coords[test]
    return name, i, float(np.linalg.norm(np.clip(dnn, 0, ROOM) - t, axis=1).mean()), float(np.linalg.norm(served - t, axis=1).mean())


if __name__ == "__main__":
    _, _, coords = model_zoo.load(MODE)
    points = pre.fold_ids(coords)[1]
    jobs = [(n, i) for n in VARIANTS for i in range(len(points))]
    with ProcessPoolExecutor(8) as pool:
        df = pd.DataFrame(list(pool.map(task, jobs, chunksize=2)), columns=["variant", "fold", "dnn_m", "served_m"])
    P = np.array(points)
    inside = {k: Delaunay(np.delete(P, k, 0)).find_simplex(P[k]) >= 0 for k in range(len(P))}
    df["inside"] = df.fold.map(inside)
    base = df[df.variant == list(VARIANTS)[0]].set_index("fold").served_m
    rows = [{"방법": n, "모델만 (m)": g.dnn_m.mean(), "서비스 방식 (m)": g.served_m.mean(), "안쪽 21곳 (m)": g[g.inside].served_m.mean(),
             "모서리 4곳 (m)": g[~g.inside].served_m.mean(), "좋아진 좌표": int((g.set_index("fold").served_m < base - 0.02).sum())} for n, g in df.groupby("variant", sort=False) for n in [n]]
    out = pd.DataFrame(rows).round(3)
    out.to_csv(HERE / "output" / "synth_experiment.csv", index=False, encoding="utf-8-sig")
    print(out.to_string())
