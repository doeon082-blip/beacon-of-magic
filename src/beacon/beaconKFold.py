# 좌표를 하나씩 빼는 k-폴드로 "실측만"과 "실측+합성/4비콘"의 위치 오차(m)를 비교한다
# 합성·4비콘은 학습에만 넣고, 평가는 뺀 좌표의 6비콘 실측으로만 한다
import csv
import os
import random
import statistics
from datetime import datetime

import numpy as np

import beaconExcel
import beaconReport
import beaconSynthetic as syn

WINDOW_SEC = 10   # 이 시간만큼 묶어 비콘별 중앙값 하나를 만듦
MISSING = -100.0  # 그 시간 동안 안 잡힌 비콘
K = 5             # 가장 비슷한 학습 표본 몇 개로 위치를 정할지
SEEDS = range(5)  # 합성 잡음이 무작위라 여러 번 돌려 평균
CONDITIONS = ("실측만", "실측+합성", "실측+4비콘", "실측+합성+4비콘")


def windows(rows, beacons: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """rows: (시각 문자열, beacon_id, rssi, x, y) → (특징, 좌표)"""
    groups: dict = {}
    for ts, beacon_id, rssi, x, y in rows:
        second = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp()
        groups.setdefault((x, y, int(second // WINDOW_SEC)), {}).setdefault(beacon_id, []).append(rssi)
    features = [[statistics.median(g[b]) if b in g else MISSING for b in beacons] for g in groups.values()]
    return np.array(features, dtype=float), np.array([key[:2] for key in groups], dtype=float)


def knn_errors(train_x, train_y, test_x, test_y) -> np.ndarray:
    """거리 가중 k-최근접 이웃으로 좌표를 추정하고 표본별 오차(m)를 돌려줍니다."""
    distance = np.sqrt(((test_x[:, None, :] - train_x[None, :, :]) ** 2).sum(axis=2))
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :K]
    weight = 1.0 / (np.take_along_axis(distance, nearest, axis=1) + 1.0)
    guess = (train_y[nearest] * weight[:, :, None]).sum(axis=1) / weight.sum(axis=1)[:, None]
    return np.sqrt(((guess - test_y) ** 2).sum(axis=1))


def load(folders) -> list[tuple]:
    rows, _ = beaconExcel.folder_rows(folders)
    return [(r[0].strftime("%Y-%m-%d %H:%M:%S"), r[2], r[3], r[4], r[5]) for r in rows]


def extra_rows(train6: list, four: list, test_point: tuple, seed: int) -> tuple[list, list]:
    """학습 좌표만 써서 (합성 행, 채운 4비콘 행)을 만듭니다."""
    plain = [(x, y, b, rssi) for _, b, rssi, x, y in train6]
    rng = random.Random(seed)
    models, noise = syn.build_models(plain)
    made = syn.generate(models, noise, syn.target_points(plain), rng)
    synthetic = [(r[0], r[2], r[3], r[4], r[5]) for r in made]

    four_train = [(x, y, b, rssi) for _, b, rssi, x, y in four if (x, y) != test_point]
    syn.HOLDOUT = [test_point]  # 4비콘 실측에서도 평가 좌표를 제외
    try:
        filled = syn.fill_missing(four_train, models, noise, rng) if four_train else []
    finally:
        syn.HOLDOUT = []
    return synthetic, [(r[0], r[2], r[3], r[4], r[5]) for r in filled]


def print_noise(six: list):
    """합성에 넣는 잡음의 크기. 흔들림(1초마다) + 장소 오차(좌표마다)."""
    plain = [(x, y, b, rssi) for _, b, rssi, x, y in six]
    _, noise = syn.group_noise(plain)
    models = syn.interp_models(plain)
    print("\n[합성에 들어가는 잡음 (표준편차 dB)]")
    print("  비콘     흔들림  장소 오차")
    for beacon_id in sorted(models):
        print(f"  {beacon_id:<8}{statistics.pstdev(noise[beacon_id]):6.1f}{models[beacon_id][-1]:9.1f}")


def main():
    six = load(beaconReport.data_dirs("train_data"))
    four = load([beaconExcel.OLD_DIR])
    points = sorted({(r[3], r[4]) for r in six})
    if len(points) < 5:
        print("6비콘 실측 좌표가 5곳 이상 필요합니다.")
        return
    beacons = sorted({r[1] for r in six})

    print(f"좌표 {len(points)}곳 · 좌표 하나씩 빼기 · {WINDOW_SEC}초 묶음 · k={K}")
    print("\n[폴드별 평균 위치 오차 (m)]")
    print("  평가 좌표   " + " | ".join(CONDITIONS) + " | 중앙 찍기")

    per_point: dict = {name: [] for name in (*CONDITIONS, "중앙 찍기")}
    every: dict = {name: [] for name in CONDITIONS}
    table = []
    for point in points:
        train6 = [r for r in six if (r[3], r[4]) != point]
        test_x, test_y = windows([r for r in six if (r[3], r[4]) == point], beacons)

        errors: dict = {name: [] for name in CONDITIONS}
        for seed in SEEDS:
            synthetic, filled = extra_rows(train6, four, point, seed)
            training = {
                "실측만": train6,
                "실측+합성": train6 + synthetic,
                "실측+4비콘": train6 + filled,
                "실측+합성+4비콘": train6 + synthetic + filled,
            }
            for name, rows in training.items():
                errors[name].append(knn_errors(*windows(rows, beacons), test_x, test_y))

        for name in CONDITIONS:
            mean_error = np.mean(errors[name], axis=0)  # 표본별로 seed 평균
            per_point[name].append(float(mean_error.mean()))
            every[name].extend(mean_error.tolist())
        # 비교 기준: 신호를 안 보고 학습 좌표의 한가운데를 답하는 경우
        center = np.mean([p for p in points if p != point], axis=0)
        per_point["중앙 찍기"].append(float(np.hypot(*(center - np.array(point)))))

        row = [f"({point[0]:g}, {point[1]:g})"] + [round(per_point[n][-1], 2) for n in per_point]
        table.append(row)
        print(f"  {row[0]:<11}" + "".join(f"{v:>10.2f}" for v in row[1:]))

    print("\n[전체 비교 (m, 작을수록 좋음)]")
    print("  조건              평균   중앙값   실측만 대비")
    base = statistics.mean(per_point["실측만"])
    for name in per_point:
        mean = statistics.mean(per_point[name])
        median = statistics.median(every[name]) if name in every else statistics.median(per_point[name])
        better = sum(a < b - 0.05 for a, b in zip(per_point[name], per_point["실측만"]))
        note = "" if name == "실측만" else f"{mean - base:+.2f}m, {better}/{len(points)}곳 개선"
        print(f"  {name:<14}{mean:6.2f}{median:8.2f}   {note}")

    print_noise(six)

    os.makedirs(beaconReport.REPORT_DIR, exist_ok=True)
    path = os.path.join(beaconReport.REPORT_DIR, "kfold.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["test_point", *per_point])
        w.writerows(table)
        w.writerow(["평균", *[round(statistics.mean(v), 2) for v in per_point.values()]])
    print(f"\n저장: {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
