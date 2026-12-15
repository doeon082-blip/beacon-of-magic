# [1번 모델] 추가 검사: 좌표별 k-폴드 (처음 보는 좌표를 얼마나 맞히는지)
import csv

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn

import preprocess as pre
from beacon import ROOM_H, ROOM_W  # preprocess가 src/beacon을 경로에 추가함
from model import SimpleDNN

EPOCHS = 80       # 학습 데이터 전체를 도는 횟수
BATCH = 128
LR = 2e-3
WEIGHT_DECAY = 1e-4  # 가중치가 커지는 것을 막음 (1e-3보다 새 좌표에서 오차가 작았음)
NOISE = 0.05         # 학습 중 잡힌 RSSI에 매번 더하는 잡음 (0.05 = 5dB). 신호가 흔들려도 같은 답을 내도록
ZONES = ["오른쪽 위", "왼쪽 위", "오른쪽 아래", "왼쪽 아래"]  # (0, 0)이 오른쪽 맨 위
SEEDS = range(3)  # 초기값이 무작위라 여러 번 돌려 평균


def train(features: np.ndarray, coords: np.ndarray, seed: int, hidden: tuple[int, ...] | None = None):
    """(모델, 좌표 평균, 좌표 표준편차). 평균·표준편차는 학습 데이터로만 계산합니다. hidden은 층 크기(기본 64-32)."""
    torch.manual_seed(seed)
    mean, std = coords.mean(axis=0), coords.std(axis=0) + 1e-6
    x = torch.from_numpy(features)
    y = torch.from_numpy((coords - mean) / std)

    model = SimpleDNN(x.shape[1], hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.SmoothL1Loss()  # 튀는 표본의 영향이 MSE보다 작음

    model.train()
    for _ in range(EPOCHS):
        for picked in torch.randperm(len(x)).split(BATCH):  # 섞은 뒤 BATCH개씩 빠짐없이
            batch = x[picked].clone()
            batch[:, :6] += NOISE * torch.randn(len(batch), 6) * (batch[:, 6:12] > 0)  # 잡힌 비콘에만
            optimizer.zero_grad()
            loss_fn(model(batch), y[picked]).backward()
            optimizer.step()
    model.eval()
    return model, mean, std


def position_errors(model, mean, std, features, coords) -> np.ndarray:
    with torch.no_grad():
        guess = model(torch.from_numpy(features)).numpy() * std + mean
    return np.sqrt(((guess - coords) ** 2).sum(axis=1))


def ensemble_guess(x_train, y_train, x_test) -> tuple[np.ndarray, np.ndarray]:
    """(DNN만의 답, 서비스 답). 서비스 답 = SEEDS개 DNN 평균 → 거리 모델과 반씩 섞기 → 방 안으로 자르기"""
    guesses = []
    for seed in SEEDS:
        model, mean, std = train(x_train, y_train, seed)
        with torch.no_grad():
            guesses.append(model(torch.from_numpy(x_test)).numpy() * std + mean)
    dnn = np.mean(guesses, axis=0)
    blend = (dnn + pre.distance_guess(x_test)) / 2
    room = [ROOM_W, ROOM_H]
    return np.clip(dnn, 0, room), np.clip(blend, 0, room)


def main():
    """main.py와 같은 전처리(평탄화, 구역 균형)로, 좌표를 하나씩 빼며 평가합니다."""
    features, coords, folds, points = pre.prepare()
    if len(points) < 5:
        print("좌표가 5곳 이상 필요합니다.")
        return

    truth, dnn_guess, blend_guess, center, rows = [], [], [], [], []
    for i, point in enumerate(points):
        test = folds == i
        x_train, y_train = pre.balance(pre.add_position(pre.moving_average(features[~test], coords[~test])), coords[~test])
        x_test = pre.add_position(pre.moving_average(features[test], coords[test]))
        dnn, blend = ensemble_guess(x_train, y_train, x_test)
        middle = np.mean([p for p in points if p != point], axis=0)
        truth.append(coords[test])
        dnn_guess.append(dnn)
        blend_guess.append(blend)
        center.append(np.tile(middle, (int(test.sum()), 1)))
        rows.append((i + 1, point, float(np.linalg.norm(blend - coords[test], axis=1).mean()),
                     float(np.linalg.norm(dnn - coords[test], axis=1).mean())))
        print(f"  폴드 {i + 1:>2}  평가 좌표 ({point[0]:g}, {point[1]:g})  오차 {rows[-1][2]:.2f}m (DNN만 {rows[-1][3]:.2f}m)", flush=True)

    truth, dnn_guess, blend_guess, center = map(np.vstack, (truth, dnn_guess, blend_guess, center))
    error = np.linalg.norm(blend_guess - truth, axis=1)
    dnn_error = np.linalg.norm(dnn_guess - truth, axis=1)
    base = np.linalg.norm(center - truth, axis=1)
    print(f"\n[좌표별 k-폴드] 서비스 방식(DNN+거리 모델) 평균 오차 {error.mean():.2f}m, 중앙값 {np.median(error):.2f}m"
          f" | DNN만 {dnn_error.mean():.2f}m | 가운데만 답하기 {base.mean():.2f}m")
    for limit in (1, 2, 3):
        print(f"  {limit}m 이내: {np.mean(error <= limit):.0%} (DNN만 {np.mean(dnn_error <= limit):.0%}, 가운데만 답하기 {np.mean(base <= limit):.0%})")

    zt, zg = pre.zone_ids(truth), pre.zone_ids(blend_guess)
    precision, recall, f1, _ = precision_recall_fscore_support(zt, zg, labels=range(4), zero_division=0)
    print(f"[4구역] 정확도 {np.mean(zt == zg):.0%} (한 구역만 찍기 {np.bincount(zt).max() / len(zt):.0%})")
    for name, p, r, f in zip(ZONES, precision, recall, f1):
        print(f"  {name}: 정밀도 {p:.0%}, 재현율 {r:.0%}, F1 {f:.0%}")

    pre.OUTPUT.mkdir(exist_ok=True)
    with (pre.OUTPUT / "kfold_result.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["fold", "test_x", "test_y", "error_m", "dnn_error_m"])
        for fold, (x, y), value, dnn_value in rows:
            w.writerow([fold, x, y, round(value, 2), round(dnn_value, 2)])
        w.writerow(["평균", "", "", round(float(error.mean()), 2), round(float(dnn_error.mean()), 2)])


if __name__ == "__main__":
    main()
