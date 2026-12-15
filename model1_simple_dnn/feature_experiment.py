# 실행: python feature_experiment.py   결과: output/feature_experiment.csv
# 피처 추가(개수, 표준편차, 최솟값, 중앙값, 변화량)와 규제(Dropout, AdamW)를 좌표 하나씩 빼는 방식으로 비교한다.
# 판단은 빼 둔 좌표의 오차만 본다. (선택에 시험 값을 따로 쓰지 않음: 이 방식에는 따로 남긴 시험 세트가 없다)
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import Delaunay
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kfold  # noqa: E402
import model as model_module  # noqa: E402
import preprocess as pre  # noqa: E402
import zoo  # noqa: E402
from model import SimpleDNN  # noqa: E402

MODE = "accurate"
OUT = HERE / "output"
VARIANTS = {
    "기본 (지금 쓰는 14개)": dict(extra=(), dropout=0.1, adamw=False),
    "+ 수신 횟수, 표준편차": dict(extra=("count", "std"), dropout=0.1, adamw=False),
    "+ 횟수, 표준편차, 최솟값, 중앙값": dict(extra=("count", "std", "min", "median"), dropout=0.1, adamw=False),
    "+ 변화량": dict(extra=("diff",), dropout=0.1, adamw=False),
    "기본 + Dropout 0.3, AdamW 1e-2": dict(extra=(), dropout=0.3, adamw=True),
    "+ 횟수, 표준편차, 최솟값, 중앙값, 변화량 + Dropout 0.3, AdamW 1e-2": dict(extra=("count", "std", "min", "median", "diff"), dropout=0.3, adamw=True),
}


def extras():
    """묶음마다 비콘별 통계 (횟수, 표준편차, 최솟값, 중앙값, 변화량), 평탄화 개수만큼 최근 묶음을 합침. 안 잡힌 칸은 0."""
    m = pre.mode_settings(MODE)
    rows = pre.load_rows()[0]
    size = m["window_sec"]
    groups = {}
    for time, beacon, rssi, x, y, *scanner in rows:
        key = (x, y, scanner[0] if scanner else "", int(time.timestamp() // size))
        groups.setdefault(key, {}).setdefault(beacon, []).append(rssi)
    keys = sorted(groups)
    n = len(pre.BEACONS)
    raw = {k: np.zeros((len(keys), n), dtype=np.float32) for k in ("count", "std", "min", "median", "diff", "max")}
    for i, key in enumerate(keys):
        for b, name in enumerate(pre.BEACONS):
            v = groups[key].get(name)
            if v:
                raw["count"][i, b] = len(v) / 10
                raw["std"][i, b] = (statistics.pstdev(v) if len(v) > 1 else 0.0) / 10
                raw["min"][i, b] = (min(v) + 100) / 100
                raw["median"][i, b] = (statistics.median(v) + 100) / 100
                raw["max"][i, b] = (max(v) + 100) / 100
    series = [key[:3] for key in keys]
    for i in range(len(keys)):
        if i and series[i] == series[i - 1]:
            both = (raw["max"][i] > 0) & (raw["max"][i - 1] > 0)
            raw["diff"][i] = np.where(both, (raw["max"][i] - raw["max"][i - 1]) * 5, 0)
    smooth = {k: raw[k].copy() for k in raw}
    for i in range(len(keys)):
        start = i
        while start > 0 and i - start + 1 < m["ma_size"] and series[start - 1] == series[i]:
            start -= 1
        window = slice(start, i + 1)
        for k in ("count", "std", "median"):
            seen = raw["max"][window] > 0
            smooth[k][i] = (raw[k][window] * seen).sum(0) / np.maximum(seen.sum(0), 1)
        smooth["min"][i] = np.where((raw["max"][window] > 0).any(0), np.where(raw["max"][window] > 0, raw["min"][window], 9).min(0), 0)
    return smooth


def train(x, y, seed, dropout, adamw):
    model_module.DROPOUT = dropout
    torch.manual_seed(seed)
    mean, std = y.mean(axis=0), y.std(axis=0) + 1e-6
    xt, yt = torch.from_numpy(x), torch.from_numpy(((y - mean) / std).astype(np.float32))
    net = SimpleDNN(xt.shape[1])
    wd = 1e-2 if adamw else kfold.WEIGHT_DECAY
    opt = (torch.optim.AdamW if adamw else torch.optim.Adam)(net.parameters(), lr=kfold.LR, weight_decay=wd)
    loss_fn = nn.SmoothL1Loss()
    net.train()
    for _ in range(kfold.EPOCHS):
        for picked in torch.randperm(len(xt)).split(kfold.BATCH):
            batch = xt[picked].clone()
            batch[:, :6] += kfold.NOISE * torch.randn(len(batch), 6) * (batch[:, 6:12] > 0)
            opt.zero_grad()
            loss_fn(net(batch), yt[picked]).backward()
            opt.step()
    net.eval()
    return net, mean, std


def task(args):
    name, i = args
    torch.set_num_threads(1)
    cfg = VARIANTS[name]
    smooth, _, coords = zoo_data()
    extra = extras_cache()
    x = np.hstack([smooth] + [extra[k] for k in cfg["extra"]]).astype(np.float32)
    folds, points = pre.fold_ids(coords)
    test = folds == i
    xs, ys = pre.balance(x[~test], coords[~test])
    guesses = []
    for seed in kfold.SEEDS:
        net, mean, std = train(xs, ys, seed, cfg["dropout"], cfg["adamw"])
        with torch.no_grad():
            guesses.append(net(torch.from_numpy(x[test])).numpy() * std + mean)
    dnn = np.mean(guesses, axis=0)
    served = np.clip((dnn + pre.distance_guess(x[test])) / 2, 0, [7.0, 8.0])
    dnn = np.clip(dnn, 0, [7.0, 8.0])
    truth = coords[test]
    return name, i, float(np.linalg.norm(dnn - truth, axis=1).mean()), float(np.linalg.norm(served - truth, axis=1).mean()), points[i]


_CACHE = {}


def zoo_data():
    if "z" not in _CACHE:
        import model_zoo
        _CACHE["z"] = model_zoo.load(MODE)
    return _CACHE["z"]


def extras_cache():
    if "e" not in _CACHE:
        _CACHE["e"] = extras()
    return _CACHE["e"]


if __name__ == "__main__":
    smooth, _, coords = zoo_data()
    for k, v in extras_cache().items():
        assert len(v) == len(smooth), (k, v.shape, smooth.shape)
    folds, points = pre.fold_ids(coords)
    jobs = [(name, i) for name in VARIANTS for i in range(len(points))]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(task, jobs, chunksize=2))
    df = pd.DataFrame(results, columns=["variant", "fold", "dnn_m", "served_m", "point"])
    P = np.array(points)
    inside = [Delaunay(np.delete(P, i, 0)).find_simplex(P[i]) >= 0 for i in range(len(P))]
    df["inside"] = df.fold.map(dict(enumerate(inside)))
    rows = []
    for name, g in df.groupby("variant", sort=False):
        rows.append({"variant": name, "dnn_m": g.dnn_m.mean(), "served_m": g.served_m.mean(),
                     "inside_served_m": g[g.inside].served_m.mean(), "outside_served_m": g[~g.inside].served_m.mean(),
                     "better_coordinates": int((g.set_index("fold").served_m < df[df.variant == list(VARIANTS)[0]].set_index("fold").served_m).sum())})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(OUT / "feature_experiment.csv", index=False, encoding="utf-8-sig")
    print(out.to_string())
