# [1번 모델] 학습 데모용: 작은 DNN을 에폭마다 오차를 기록하며 학습합니다. (앱의 "학습 방식과 데모"에서 씀)
# kfold.train과 같은 설정(Adam, 가중치 감쇠, 학습 중 잡음, SmoothL1)이고, 다른 점은 에폭마다 오차를 내보내고
# 자동 멈춤(검증 오차가 오래 안 줄면 멈추고 가장 좋았던 때로 되돌림)을 켤 수 있다는 것뿐입니다.
from collections.abc import Iterator

import numpy as np
import torch
from torch import nn

import kfold
import preprocess as pre
from model import SimpleDNN

MIN_EPOCHS = 40    # 이보다 일찍은 멈추지 않음 (초반에는 오차가 들쭉날쭉해서)
SMOOTH = 9         # 검증 오차를 이 개수만큼 평균해서 판단 (들쭉날쭉한 값에 속지 않으려고)


def _mean_error(model, mean, std, x, y) -> float:
    model.eval()
    with torch.no_grad():
        guess = model(torch.from_numpy(x)).numpy() * std + mean
    model.train()
    return float(np.linalg.norm(guess - y, axis=1).mean())


def train_with_history(x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, epochs: int = kfold.EPOCHS,
                       patience: int | None = None, seed: int = 0, hidden: tuple[int, ...] | None = None) -> Iterator[dict]:
    """에폭이 끝날 때마다 {"epoch", "train_m", "val_m", "stopped"}를 내보냅니다. 마지막에 {"done": True, "model", "mean", "std", "best_epoch"}.

    patience를 주면 자동 멈춤: 검증 오차(평균낸 값)가 patience 에폭 동안 안 좋아지면 멈추고, 가장 좋았던 때의 가중치로 되돌립니다.
    x, y는 학습용(구역 균형을 맞춘 것), x_val, y_val은 학습에 안 쓰는 좌표들입니다."""
    torch.manual_seed(seed)
    mean, std = y.mean(axis=0), y.std(axis=0) + 1e-6
    xt, yt = torch.from_numpy(x), torch.from_numpy(((y - mean) / std).astype(np.float32))
    model = SimpleDNN(xt.shape[1], hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=kfold.LR, weight_decay=kfold.WEIGHT_DECAY)
    loss_fn = nn.SmoothL1Loss()
    model.train()
    history, best, best_epoch, best_state = [], float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        for picked in torch.randperm(len(xt)).split(kfold.BATCH):
            batch = xt[picked].clone()
            batch[:, :6] += kfold.NOISE * torch.randn(len(batch), 6) * (batch[:, 6:12] > 0)
            optimizer.zero_grad()
            loss_fn(model(batch), yt[picked]).backward()
            optimizer.step()
        row = {"epoch": epoch, "train_m": _mean_error(model, mean, std, x, y), "val_m": _mean_error(model, mean, std, x_val, y_val)}
        history.append(row["val_m"])
        recent = float(np.mean(history[-SMOOTH:]))
        if recent < best - 1e-3:
            best, best_epoch = recent, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        row["stopped"] = patience is not None and epoch >= MIN_EPOCHS and epoch - best_epoch >= patience
        yield row
        if row["stopped"]:
            break
    model.load_state_dict(best_state if patience is not None and best_state is not None else model.state_dict())
    model.eval()
    yield {"done": True, "model": model, "mean": mean, "std": std, "best_epoch": best_epoch if patience is not None else epochs}


def split_pool(x: np.ndarray, y: np.ndarray, n_val: int = 4, seed: int = 0):
    """학습 후보 묶음(x, y)에서 검증 좌표 n_val곳을 따로 두고, 나머지는 구역 균형을 맞춰 학습용으로 씁니다.
    좌표 단위로 나누는 이유: 같은 좌표의 묶음이 학습과 검증에 같이 들어가면 외운 점수에 속기 때문입니다.
    (학습 x, 학습 y, 검증 x, 검증 y)"""
    points = [tuple(p) for p in np.unique(y, axis=0)]
    rng = np.random.default_rng(seed)
    val_points = {points[i] for i in rng.choice(len(points), min(n_val, len(points) - 1), replace=False)}
    val = np.array([tuple(c) in val_points for c in y])
    train = np.flatnonzero(~val)
    picked = train[pre.balance(np.arange(len(train), dtype=np.float32).reshape(-1, 1), y[train])[0][:, 0].astype(int)]
    return x[picked], y[picked], x[val], y[val]


def diagnose(history: list[dict]) -> tuple[str, str]:
    """학습 기록으로 보는 (판정, 이유). 기준은 이 프로젝트에서 잰 값에서 정한 어림값입니다.
    과소적합: 마지막 학습 오차가 1.8 m보다 크고 검증 오차도 2.2 m보다 큼 (10에폭: 2.05 / 2.48 m).
    과적합: 검증 오차가 가장 좋았던 때보다 1.5% 넘게 올랐거나, 검증과 학습 오차의 차이가 0.9 m 이상 (측정한 평균 곡선에서 240에폭이 여기에 해당)."""
    train = history[-1]["train_m"]
    series = np.array([h["val_m"] for h in history])
    smooth = np.convolve(series, np.ones(SMOOTH) / SMOOTH, mode="valid") if len(series) >= SMOOTH else np.array([series.mean()])
    best, val = float(smooth.min()), float(smooth[-1])  # 마지막 한 에폭은 들쭉날쭉하니 평균한 값으로 판단
    if train > 1.8 and val > 2.2:
        return "과소적합", f"학습한 좌표에서도 오차가 {train:.2f} m로 큽니다. 에폭을 늘려 보세요."
    if val > best * 1.015 or val - train >= 0.9:
        return "과적합", f"검증 오차가 가장 좋았을 때({best:.2f} m)보다 올랐거나 학습과 검증의 차이가 {val - train:.2f} m로 큽니다. 에폭을 줄이거나 자동 멈춤을 켜 보세요."
    return "적정", f"학습 {train:.2f} m, 검증 {val:.2f} m로 차이({val - train:.2f} m)가 크지 않고 검증 오차가 더 내려가지 않는 구간입니다."
