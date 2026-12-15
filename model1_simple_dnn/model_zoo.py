# [1번 모델] 모델 종류 비교: DNN · 큰 DNN · 트리 · 가우시안 프로세스 · kNN · SVR · 로지스틱/kNN 분류 · 1D-CNN · GRU · LSTM · 격자 CNN, 그리고 섞기(실험)
# 모두 같은 시험(좌표를 하나씩 빼고 그 좌표를 맞히기)과 같은 전처리·균형·학습 설정(잡음, 가중치 감쇠)을 씁니다.
# 사용: python model_zoo.py [combined] [mode 이름 ...]   (mode 없으면 accurate, combined를 쓰면 통합 데이터로 학습한 결과)
#       → output/model_compare.csv, output/model_compare_by_coordinate.csv  (accurate가 아니면 파일 이름 끝에 _모드가 붙음)
# 모델 정의(구조, 설정)는 zoo.py에 있고, 여기서는 시험만 합니다. 모델을 저장하는 것은 train_zoo.py
import csv
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

import kfold
import preprocess as pre
import zoo
from zoo import ROOM, SPECS

SEEDS = range(3)
MIXES = {  # 섞기는 어디까지나 실험입니다. 화면에서 모델로 제공하지 않고, 결과 표에만 참고로 남깁니다.
    "DNN + GRU 평균": ("dnn_64_32", "gru"), "DNN + 가우시안 프로세스 평균": ("dnn_64_32", "gaussian_process"),
    "DNN + ExtraTrees 평균": ("dnn_64_32", "extra_trees"),
    "5개 평균 (DNN, ExtraTrees, 가우시안, GRU, 1D-CNN)": ("dnn_64_32", "extra_trees", "gaussian_process", "gru", "cnn_1d"),
}
HARD = {"로지스틱 분류 (한 칸만 고름)": "logistic_class", "kNN 분류 (한 칸만 고름)": "knn_class"}  # 확률이 가장 높은 칸 하나만 답함
FAMILIES = {**{spec.name: spec.family for spec in SPECS.values()}, **{name: "분류" for name in HARD}, **{name: "섞기" for name in MIXES}}


def load(mode: str | None = None):
    """(평탄화한 특징 14열, 시간 순서 특징 [n, 평탄화 개수, 12], 좌표). 모두 같은 묶음(윈도) 순서입니다."""
    inputs, coords = zoo.labelled_inputs(mode)
    return inputs.smooth, inputs.seq, coords


def train_net(make, inputs: np.ndarray, pos: np.ndarray, coords: np.ndarray, seed: int):
    """kfold.train과 같은 설정(Adam, 가중치 감쇠, 학습 중 잡음, 80에폭)으로 시간·격자 모델을 학습합니다.
    (학습한 신경망, 좌표 평균, 좌표 표준편차)를 돌려줍니다."""
    torch.manual_seed(seed)
    mean, std = coords.mean(axis=0), coords.std(axis=0) + 1e-6
    x, p = torch.from_numpy(inputs), torch.from_numpy(pos)
    y = torch.from_numpy(((coords - mean) / std).astype(np.float32))
    net = make()
    optimizer = torch.optim.Adam(net.parameters(), lr=kfold.LR, weight_decay=kfold.WEIGHT_DECAY)
    loss_fn = nn.SmoothL1Loss()
    net.train()
    for _ in range(kfold.EPOCHS):
        for picked in torch.randperm(len(x)).split(kfold.BATCH):
            batch = x[picked].clone()
            if batch.dim() == 3:   # 시간 모델: [배치, 시간, 12]
                batch[..., :6] += kfold.NOISE * torch.randn(*batch.shape[:2], 6) * (batch[..., 6:12] > 0)
            else:                  # 격자 모델: 채널 0 = 신호, 채널 1 = 잡혔는지
                batch[:, 0] += kfold.NOISE * torch.randn(*batch[:, 0].shape) * batch[:, 1]
            optimizer.zero_grad()
            loss_fn(net(batch, p[picked]), y[picked]).backward()
            optimizer.step()
    net.eval()
    return net, mean, std


def net_guess(net, mean, std, inputs: np.ndarray, pos: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.from_numpy(inputs), torch.from_numpy(pos)).numpy() * std + mean


def fold_predictions(job: tuple) -> dict:
    """job = (좌표 번호 i, 모드[, 데이터 종류]). 좌표 i를 시험으로 빼고, 모든 모델을 같은 학습 데이터로 학습해 그 좌표의 예측을 돌려줍니다.
    시험은 항상 내가 모은 그 좌표의 묶음입니다. 학습은 데이터 종류에 따라 내 데이터만 또는 통합 데이터(그 좌표는 모든 수집자에서 뺌)입니다.
    돌려주는 값: 정답, 거리 모델 답, 모델 id별 답, 분류 모델의 한 칸만 고른 답, 시험 입력"""
    i, mode, *rest = job
    data = rest[0] if rest else "mine"
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    smooth, seq, coords = load(mode)
    folds, points = pre.fold_ids(coords)
    test = folds == i
    if data == "combined":
        import combined
        pool_x, pool_seq, pool_y, _ = combined.zoo_training_set(mode, hold_out=tuple(float(v) for v in points[i]))
    else:
        pool_x, pool_seq, pool_y = smooth[~test], seq[~test], coords[~test]
    picked = pre.balance(np.arange(len(pool_x), dtype=np.float32).reshape(-1, 1), pool_y)[0][:, 0].astype(int)  # 구역별 표본 수를 맞춤
    x, y, seq_train = pool_x[picked], pool_y[picked], pool_seq[picked]
    images, images_test = zoo.grid_images(x), zoo.grid_images(smooth[test])
    truth, x_test = coords[test], smooth[test]
    pos, pos_test = x[:, 12:14], x_test[:, 12:14]
    distance = pre.distance_guess(x_test)

    guess, hard = {}, {}
    for model_id in ("dnn_64_32", "dnn_128_64_32"):
        hidden = None if model_id == "dnn_64_32" else (128, 64, 32)
        members = [kfold.train(x, y, seed, hidden) for seed in SEEDS]
        with torch.no_grad():
            guess[model_id] = np.mean([net(torch.from_numpy(x_test)).numpy() * std + mean for net, mean, std in members], axis=0)
    for model_id, spec in SPECS.items():
        if spec.kind in ("sklearn", "classifier"):
            estimator, cells = zoo.fit_estimator(model_id, x, y)
            if cells is None:
                guess[model_id] = estimator.predict(x_test)
            else:
                proba = estimator.predict_proba(x_test)
                guess[model_id] = proba @ cells
                hard[model_id] = cells[proba.argmax(axis=1)]
    for model_id, make, data, data_test in (
        ("cnn_1d", zoo.TemporalCNN, seq_train, seq[test]),
        ("gru", lambda: zoo.Recurrent("GRU"), seq_train, seq[test]),
        ("lstm", lambda: zoo.Recurrent("LSTM"), seq_train, seq[test]),
        ("cnn_grid", zoo.GridCNN, images, images_test),
    ):
        guess[model_id] = np.mean([net_guess(*train_net(make, data, pos, y, seed), data_test, pos_test) for seed in SEEDS], axis=0)

    return {"i": i, "truth": truth, "distance": distance, "guess": guess, "hard": hard, "x_test": x_test}


def run_fold(job: tuple) -> list[tuple]:
    """fold_predictions의 예측을 오차로 바꿉니다. (이름, 좌표 번호, 좌표, 모델만 오차, 서비스 방식 오차, 구역이 맞았는지)"""
    r = fold_predictions(job)
    i, truth, distance, guess, hard = r["i"], r["truth"], r["distance"], r["guess"], r["hard"]
    preds = {SPECS[m].name: g for m, g in guess.items()}
    preds.update({name: hard[m] for name, m in HARD.items()})
    preds.update({name: np.mean([guess[m] for m in members], axis=0) for name, members in MIXES.items()})

    out = []
    zone_truth = pre.zone_ids(truth)
    for name, p in preds.items():
        alone = np.linalg.norm(np.clip(p, 0, ROOM) - truth, axis=1)
        blended = np.clip((p + distance) / 2, 0, ROOM)  # 서비스와 같은 방식: 거리 모델과 반씩
        out.append((name, i, tuple(truth[0]), alone, np.linalg.norm(blended - truth, axis=1), pre.zone_ids(blended) == zone_truth))
    return out


def result_suffix(mode: str, data: str = "mine") -> str:
    """결과 파일 이름 끝: 내 데이터 + 기본 모드는 없음, 통합은 _combined, 기본 모드가 아니면 _모드."""
    return ("" if data == "mine" else f"_{data}") + ("" if mode == pre.DEFAULT_MODE else f"_{mode}")


def main(mode: str = pre.DEFAULT_MODE, data: str = "mine"):
    suffix = result_suffix(mode, data)
    print(f"=== 데이터: {zoo.DATA[data]}, 모드: {mode} {pre.MODES[mode]} ===")
    _, _, coords = load(mode)
    points = len(pre.fold_ids(coords)[1])
    with ProcessPoolExecutor(12) as pool:
        results = [row for rows in pool.map(run_fold, [(i, mode, data) for i in range(points)]) for row in rows]
    names = list(FAMILIES)
    reference = {r[1]: r[4].mean() for r in results if r[0] == names[0]}
    summary, by_point = [], []
    for name in names:
        mine = [r for r in results if r[0] == name]
        alone, mixed = np.concatenate([r[3] for r in mine]), np.concatenate([r[4] for r in mine])
        zone = np.concatenate([r[5] for r in mine])
        wins = sum(r[4].mean() < reference[r[1]] - 0.05 for r in mine)
        summary.append([name, FAMILIES[name], round(float(mixed.mean()), 3), round(float(alone.mean()), 3),
                        round(float((mixed <= 1.5).mean()), 3), round(float((mixed <= 2).mean()), 3), round(float((mixed <= 3).mean()), 3),
                        round(float(zone.mean()), 3), wins])
        by_point += [[name, p[0], p[1], round(float(m.mean()), 3), round(float(a.mean()), 3)] for _, _, p, a, m, _ in mine]
        print(f"{name:34s} 서비스 방식 {mixed.mean():.3f}m (모델만 {alone.mean():.3f}m) | 1.5m {(mixed <= 1.5).mean():.0%} 2m {(mixed <= 2).mean():.0%} "
              f"3m {(mixed <= 3).mean():.0%} | 구역 {zone.mean():.0%} | 기준보다 좋아진 좌표 {wins}")
    pre.OUTPUT.mkdir(exist_ok=True)
    for file, header, rows in (
        (f"model_compare{suffix}.csv", ["model", "family", "error_m", "alone_error_m", "within_1_5m", "within_2m", "within_3m", "zone_accuracy", "better_points"], summary),
        (f"model_compare_by_coordinate{suffix}.csv", ["model", "x", "y", "error_m", "alone_error_m"], by_point),
    ):
        with (pre.OUTPUT / file).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)


if __name__ == "__main__":
    args = sys.argv[1:]
    which = [d for d in zoo.DATA if d in args] or ["mine"]
    for source in which:
        for chosen in [w for w in args if w in pre.MODES] or [pre.DEFAULT_MODE]:
            main(chosen, source)
