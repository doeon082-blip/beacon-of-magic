# 격자 CNN의 바둑판을 더 촘촘하게 하면 나아지는지 시험: 한 칸 1 m(지금)와 0.5 m를 같은 방식(좌표 하나씩 빼기)으로 비교
# 실행: python grid_experiment.py   결과: output/grid_experiment.csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kfold  # noqa: E402
import model_zoo  # noqa: E402
import preprocess as pre  # noqa: E402
import zoo  # noqa: E402
from beacon import ROOM_H, ROOM_W  # noqa: E402
from torch import nn  # noqa: E402

MODE = "accurate"
SCALES = {"1 m 한 칸 (지금)": 1, "0.5 m 한 칸": 2}


class FineGridCNN(nn.Module):
    """GridCNN과 같은 구조. 칸이 촘촘해진 만큼 그림만 커집니다."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                                  nn.AdaptiveMaxPool2d((3, 3)), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32 * 9 + 2, 64), nn.ReLU(), nn.Dropout(zoo.DROPOUT), nn.Linear(64, 2))

    def forward(self, image, pos):
        return self.head(torch.cat([self.conv(image), pos], dim=1))


def images_at(smooth: np.ndarray, scale: int) -> np.ndarray:
    n = len(pre.BEACONS)
    rows, cols = int(ROOM_H * scale) + 1, int(ROOM_W * scale) + 1
    images = np.zeros((len(smooth), 2, rows, cols), dtype=np.float32)
    for b, name in enumerate(pre.BEACONS):
        r = min(max(int(round(pre.BEACON_CONFIG[name]["y"] * scale)), 0), rows - 1)
        c = min(max(int(round(pre.BEACON_CONFIG[name]["x"] * scale)), 0), cols - 1)
        images[:, 0, r, c] = smooth[:, b]
        images[:, 1, r, c] = smooth[:, n + b]
    return images


def task(args):
    label, i = args
    torch.set_num_threads(1)
    smooth, _, coords = model_zoo.load(MODE)
    folds, points = pre.fold_ids(coords)
    test = folds == i
    images = images_at(smooth, SCALES[label])
    pick = np.flatnonzero(~test)
    train = pre.balance(pick.astype(np.float32).reshape(-1, 1), coords[pick])[0][:, 0].astype(int)  # 구역 균형을 맞춘 행 번호
    guesses = []
    for seed in kfold.SEEDS:
        net, mean, std = model_zoo.train_net(FineGridCNN, images[train], smooth[train][:, 12:14], coords[train], seed)
        guesses.append(model_zoo.net_guess(net, mean, std, images[test], smooth[test][:, 12:14]))
    alone = np.clip(np.mean(guesses, axis=0), 0, [ROOM_W, ROOM_H])
    served = np.clip((np.mean(guesses, axis=0) + pre.distance_guess(smooth[test])) / 2, 0, [ROOM_W, ROOM_H])
    truth = coords[test]
    return label, i, float(np.linalg.norm(alone - truth, axis=1).mean()), float(np.linalg.norm(served - truth, axis=1).mean())


if __name__ == "__main__":
    _, _, coords = model_zoo.load(MODE)
    points = pre.fold_ids(coords)[1]
    jobs = [(label, i) for label in SCALES for i in range(len(points))]
    with ProcessPoolExecutor(6) as pool:
        df = pd.DataFrame(list(pool.map(task, jobs, chunksize=2)), columns=["grid", "fold", "alone_m", "served_m"])
    base = df[df.grid == list(SCALES)[0]].set_index("fold").served_m
    out = pd.DataFrame([{"grid": g, "alone_m": x.alone_m.mean(), "served_m": x.served_m.mean(),
                         "better_coordinates": int((x.set_index("fold").served_m < base).sum())} for g, x in df.groupby("grid", sort=False)]).round(3)
    out.to_csv(HERE / "output" / "grid_experiment.csv", index=False, encoding="utf-8-sig")
    print(out.to_string())
