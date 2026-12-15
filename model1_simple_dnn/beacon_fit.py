# [1번 모델] 비콘 위치 차이표: 교수님이 정한 비콘 좌표·경로손실 값과, 내가 모은 신호로 거꾸로 맞춘 값을 비교해 output/beacon_fit.csv에 저장
# 신호 = p1m - 10 * n * log10(거리). 비콘마다 (x, y, p1m, n)을 내 데이터에 가장 잘 맞도록 찾는다.
import csv

import numpy as np
from scipy.optimize import least_squares

import preprocess as pre

MIN_DISTANCE = 0.5  # 비콘에 아주 가까운 값이 식을 흔들지 않게


def observed() -> dict[str, dict[tuple, float]]:
    """비콘별, 좌표별 RSSI 중앙값 (내 데이터만)."""
    groups: dict = {}
    for _, beacon, rssi, x, y, *_ in pre.load_rows()[0]:
        groups.setdefault(beacon, {}).setdefault((x, y), []).append(rssi)
    return {b: {p: float(np.median(v)) for p, v in points.items()} for b, points in groups.items()}


def model(params: np.ndarray, points: np.ndarray) -> np.ndarray:
    bx, by, p1m, n = params
    distance = np.maximum(np.hypot(points[:, 0] - bx, points[:, 1] - by), MIN_DISTANCE)
    return p1m - 10 * n * np.log10(distance)


def main():
    rows = []
    data = observed()
    for beacon in pre.BEACONS:
        config = pre.BEACON_CONFIG[beacon]
        points = np.array(list(data[beacon]), dtype=float)
        rssi = np.array(list(data[beacon].values()))
        given = np.array([config["x"], config["y"], config["p1m"], config["n"]], dtype=float)
        fit = least_squares(lambda p: model(p, points) - rssi, given,
                            bounds=([-1, -1, -70, 1.5], [8, 9, -30, 4.5]))
        rows.append([beacon, config["x"], config["y"], round(float(fit.x[0]), 2), round(float(fit.x[1]), 2),
                     round(float(np.hypot(fit.x[0] - config["x"], fit.x[1] - config["y"])), 2),
                     config["p1m"], round(float(fit.x[2]), 1), config["n"], round(float(fit.x[3]), 2),
                     len(points), round(float(np.sqrt(np.mean((model(given, points) - rssi) ** 2))), 2),
                     round(float(np.sqrt(np.mean(fit.fun ** 2))), 2)])
    pre.OUTPUT.mkdir(exist_ok=True)
    with (pre.OUTPUT / "beacon_fit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["beacon", "given_x", "given_y", "fit_x", "fit_y", "shift_m", "given_p1m", "fit_p1m", "given_n", "fit_n",
                    "points", "rmse_given_db", "rmse_fit_db"])
        w.writerows(rows)
    for r in rows:
        print(f"{r[0]}  교수님 ({r[1]}, {r[2]}) → 신호로 맞춘 ({r[3]}, {r[4]})  차이 {r[5]}m | p1m {r[6]} → {r[7]}, n {r[8]} → {r[9]} | "
              f"신호 오차 {r[11]} → {r[12]}dB (좌표 {r[10]}곳)")


if __name__ == "__main__":
    main()
