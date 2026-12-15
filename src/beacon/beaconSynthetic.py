# 실측 좌표 사이를 메워서, 안 가 본 좌표의 합성데이터를 만든다
# 결과는 실측(train_data)과 다른 synthetic_data 폴더에 저장한다
# 오차 검사: python beaconSynthetic.py --eval
import csv
import math
import os
import random
import statistics
import sys
from datetime import datetime, timedelta

import beaconExcel
import beaconReport

try:
    from beacon.beacon import BEACONS, ROOM_W, ROOM_H
except ImportError:
    from beacon import BEACONS, ROOM_W, ROOM_H

HERE = os.path.dirname(os.path.abspath(__file__))
SIX_PATH = beaconExcel.SYNTHETIC_6_PATH
FOUR_PATH = beaconExcel.SYNTHETIC_4_PATH
FILLED_PATH = beaconExcel.FILLED_PATH
HOLDOUT: list[tuple[float, float]] = []  # 평가용으로 뺄 좌표. 예: [(2.0, 2.0), (7.0, 5.0)]

GRID_STEP = 1.0          # 합성 좌표 간격(m)
SECONDS_PER_POINT = 300  # 좌표당 길이(초). 실측의 60초 x 5회와 같음
RECEPTION_RATE = 0.14    # 1초에 비콘이 잡힐 확률 (실측 9~19%)
N_RANGE = (1.5, 4.0)     # 실내에서 가능한 경로손실 지수 범위
METHOD = "interp"        # "interp": 실측 좌표 사이를 보간, "model": 거리 모델
SEED = 42                # 같은 입력이면 같은 결과


def log_distance(beacon_id: str, x: float, y: float) -> float:
    b = BEACONS[beacon_id]
    return math.log10(max(0.5, math.hypot(x - b["x"], y - b["y"])))


def fit_beacon(beacon_id: str, points: dict, verbose: bool = True) -> tuple[float, float, float]:
    """points: {(x, y): 중앙값} → (p1m, n, 모델 오차 dB). RSSI = p1m - 10 n log10(d)"""
    ds = [log_distance(beacon_id, x, y) for x, y in points]
    rs = list(points.values())
    mean_d, mean_r = statistics.mean(ds), statistics.mean(rs)
    spread = sum((d - mean_d) ** 2 for d in ds)
    slope = sum((d - mean_d) * (r - mean_r) for d, r in zip(ds, rs)) / spread if spread else 0.0

    raw_n = -slope / 10
    n = min(N_RANGE[1], max(N_RANGE[0], raw_n))
    if n != raw_n and verbose:
        print(f"  주의: {beacon_id} 계산된 n={raw_n:.1f}이 범위를 벗어나 {n}로 고정")
    p1m = mean_r + 10 * n * mean_d
    error = math.sqrt(statistics.mean((r - (p1m - 10 * n * d)) ** 2 for d, r in zip(ds, rs)))
    return p1m, n, error


def group_noise(rows) -> tuple[dict, dict]:
    """좌표별 중앙값과, 같은 좌표 안에서의 실측 흔들림 목록을 돌려줍니다."""
    medians = {(x, y, b): v for (x, y, b), (v, _) in beaconReport.median_table(rows).items()}
    noise: dict = {}
    for x, y, b, rssi in rows:
        noise.setdefault(b, []).append(rssi - medians[(x, y, b)])
    return medians, noise


def fit_models(rows) -> tuple[dict, dict]:
    """비콘별 거리 모델과 흔들림 목록을 돌려줍니다."""
    medians, noise = group_noise(rows)
    models = {}
    for beacon_id in sorted(noise):
        if beacon_id not in BEACONS:
            print(f"  건너뜀: {beacon_id}는 beacon.py에 위치가 없습니다")
            continue
        points = {(x, y): v for (x, y, b), v in medians.items() if b == beacon_id}
        if len(points) < 3:
            print(f"  건너뜀: {beacon_id}는 실측 좌표가 3곳 미만입니다")
            continue
        models[beacon_id] = fit_beacon(beacon_id, points)
    return models, noise


def interpolate(points: dict, x: float, y: float) -> float:
    """가까운 실측 좌표일수록 크게 반영하는 거리 가중 평균(IDW)."""
    total = weight_sum = 0.0
    for (px, py), value in points.items():
        d = math.hypot(x - px, y - py)
        if d == 0:
            return value
        weight = 1 / d ** 2
        total += weight * value
        weight_sum += weight
    return total / weight_sum


def evaluate(rows):
    """실측 좌표를 하나씩 빼고, 남은 좌표로 빠진 곳의 중앙값을 맞혀 봅니다."""
    medians = {(x, y, b): v for (x, y, b), (v, _) in beaconReport.median_table(rows).items()}
    methods = ("거리 모델", "보간", "평균만")
    errors: dict = {}
    for beacon_id in sorted({b for _, _, b in medians}):
        if beacon_id not in BEACONS:
            continue
        points = {(x, y): v for (x, y, b), v in medians.items() if b == beacon_id}
        if len(points) < 4:
            print(f"  건너뜀: {beacon_id}는 검사하려면 실측 좌표가 4곳 이상 필요합니다")
            continue
        found = errors[beacon_id] = {m: [] for m in methods}
        for (x, y), actual in points.items():
            rest = {k: v for k, v in points.items() if k != (x, y)}
            p1m, n, _ = fit_beacon(beacon_id, rest, verbose=False)
            found["거리 모델"].append(abs(p1m - 10 * n * log_distance(beacon_id, x, y) - actual))
            found["보간"].append(abs(interpolate(rest, x, y) - actual))
            found["평균만"].append(abs(statistics.mean(rest.values()) - actual))

    if not errors:
        print("검사할 데이터가 부족합니다.")
        return
    print("\n좌표 하나씩 빼고 맞힌 평균 오차 (dB, 작을수록 좋음)")
    print("  비콘    " + "".join(f"{m:>8}" for m in methods))
    for beacon_id, found in errors.items():
        print(f"  {beacon_id:<8}" + "".join(f"{statistics.mean(found[m]):>10.1f}" for m in methods))
    overall = {m: statistics.mean(e for found in errors.values() for e in found[m]) for m in methods}
    print("  전체    " + "".join(f"{overall[m]:>10.1f}" for m in methods))

    best = min(overall, key=overall.get)
    if best == "평균만":
        print("결론: 두 방식 모두 '평균만'보다 못합니다. 비콘 위치와 좌표를 확인하고 더 수집하세요.")
    else:
        gain = overall["평균만"] - overall[best]
        print(f"결론: '{best}'이 가장 정확합니다. ('평균만'보다 {gain:.1f}dB 좋음)")


def interp_models(rows) -> dict:
    """{beacon_id: (실측 중앙값들, 장소별 오차 dB)}. 오차는 좌표를 하나씩 빼고 잰 값입니다."""
    medians = {(x, y, b): v for (x, y, b), (v, _) in beaconReport.median_table(rows).items()}
    models = {}
    for beacon_id in sorted({b for _, _, b in medians}):
        points = {(x, y): v for (x, y, b), v in medians.items() if b == beacon_id}
        if len(points) < 4:
            print(f"  건너뜀: {beacon_id}는 실측 좌표가 4곳 미만입니다")
            continue
        squares = [
            (interpolate({k: v for k, v in points.items() if k != key}, *key) - actual) ** 2
            for key, actual in points.items()
        ]
        models[beacon_id] = (points, math.sqrt(statistics.mean(squares)))
    return models


def hull(points: set) -> list[tuple[float, float]]:
    """실측 좌표를 둘러싸는 볼록 다각형 (반시계 방향)."""
    def half(ordered):
        chain = []
        for p in ordered:
            while len(chain) >= 2 and cross(chain[-2], chain[-1], p) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    ordered = sorted(points)
    return half(ordered) + half(ordered[::-1])


def cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def inside(polygon: list, p: tuple) -> bool:
    return len(polygon) >= 3 and all(
        cross(a, b, p) >= -1e-9 for a, b in zip(polygon, polygon[1:] + polygon[:1])
    )


def grid_points(measured: set) -> list[tuple[float, float]]:
    """방 안의 격자 좌표 중 실측하지 않은 곳."""
    xs = [round(i * GRID_STEP, 2) for i in range(int(ROOM_W / GRID_STEP) + 1)]
    ys = [round(i * GRID_STEP, 2) for i in range(int(ROOM_H / GRID_STEP) + 1)]
    return [(x, y) for x in xs for y in ys if (x, y) not in measured]


def generate(models: dict, noise: dict, points: list, rng: random.Random) -> list[list]:
    start = datetime(2000, 1, 1)  # 실측과 헷갈리지 않는 가짜 시각
    rows = []
    for x, y in points:
        # 모델이 못 맞추는 장소별 차이는 좌표마다 한 번만 뽑음
        offsets = {b: rng.gauss(0, model[-1]) for b, model in models.items()}
        for sec in range(SECONDS_PER_POINT):
            ts = (start + timedelta(seconds=sec)).strftime("%Y-%m-%d %H:%M:%S")
            for beacon_id, model in models.items():
                if rng.random() >= RECEPTION_RATE:
                    continue  # 실측처럼 대부분의 초에는 안 잡힘
                if METHOD == "interp":
                    rssi = interpolate(model[0], x, y)
                else:
                    p1m, n, _ = model
                    rssi = p1m - 10 * n * log_distance(beacon_id, x, y)
                rssi += offsets[beacon_id] + rng.choice(noise[beacon_id])
                rows.append([ts, "synthetic", beacon_id, round(min(-20, max(-100, rssi))), x, y])
        start += timedelta(seconds=SECONDS_PER_POINT)
    return rows


def build_models(rows) -> tuple[dict, dict]:
    """METHOD에 맞는 비콘별 모델과 흔들림 목록."""
    if METHOD == "interp":
        return interp_models(rows), group_noise(rows)[1]
    return fit_models(rows)


def target_points(rows) -> list[tuple[float, float]]:
    """새로 만들 좌표. 보간은 실측 좌표로 둘러싸인 안쪽만 믿을 수 있음."""
    measured = {(x, y) for x, y, _, _ in rows}
    points = [p for p in grid_points(measured) if p not in HOLDOUT]
    if METHOD == "interp":
        polygon = hull(measured)
        points = [p for p in points if inside(polygon, p)]
    return points


def fill_missing(four, models6, noise6, rng: random.Random) -> list[list]:
    """4비콘 실측 좌표마다 빠진 비콘 값을 6비콘 데이터로 추정합니다. 실측 행은 그대로 둡니다."""
    rows, _ = beaconExcel.folder_rows([beaconExcel.OLD_DIR])
    out = [[r[0].strftime("%Y-%m-%d %H:%M:%S"), r[1], r[2], round(r[3], 1), r[4], r[5], "실측"]
           for r in rows if (r[4], r[5]) not in HOLDOUT]
    missing = sorted(set(models6) - {b for _, _, b, _ in four})
    for point in sorted({(r[4], r[5]) for r in out}):
        here = [r for r in out if (r[4], r[5]) == point and r[6] == "실측"]
        seconds = sorted({r[0] for r in here})
        per_beacon = round(len(here) / len({r[2] for r in here}))  # 그 좌표의 비콘당 평균 표본 수
        for beacon_id in missing:
            points, error = models6[beacon_id]
            base = interpolate(points, *point)
            if point not in points:  # 6비콘으로도 안 가 본 곳은 장소별 오차를 더함
                base += rng.gauss(0, error)
            for ts in sorted(rng.sample(seconds, min(per_beacon, len(seconds)))):
                rssi = round(min(-20, max(-100, base + rng.choice(noise6[beacon_id]))))
                out.append([ts, "estimated", beacon_id, rssi, *point, "6비콘추정"])
    return sorted(out, key=lambda r: (r[0], r[2]))


def save(path: str, rows: list[list]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "scanner_id", "beacon_id", "rssi", "x", "y", "basis"])
        w.writerows(rows)
    points = {(r[4], r[5]) for r in rows}
    print(f"저장: {os.path.basename(path)}  좌표 {len(points)}곳, {len(rows)}행")


def load(folders) -> list[tuple]:
    rows, _ = beaconExcel.folder_rows(folders)
    return [(r[4], r[5], r[2], r[3]) for r in rows if (r[4], r[5]) not in HOLDOUT]


def main():
    six = load(beaconReport.data_dirs("train_data"))
    four = load([beaconExcel.OLD_DIR])

    if "--eval" in sys.argv:  # 오차 검사만 하고 파일은 만들지 않음
        for name, rows in (("6비콘", six), ("4비콘", four)):
            print(f"\n[{name}]")
            evaluate(rows)
        return

    if not six:
        print("6비콘 실측 데이터가 없습니다. 먼저 BeaconCollect.py로 수집하세요.")
        return
    rng = random.Random(SEED)
    models6, noise6 = build_models(six)
    rows = generate(models6, noise6, target_points(six), rng)
    save(SIX_PATH, [r + ["6비콘보간"] for r in rows])

    if four and METHOD == "interp":
        models4, noise4 = build_models(four)
        extra = {b: m for b, m in models6.items() if b not in models4}
        rows = generate({**models4, **extra}, {**noise6, **noise4}, target_points(four), rng)
        save(FOUR_PATH, [r + ["6비콘추정" if r[2] in extra else "4비콘보간"] for r in rows])
        save(FILLED_PATH, fill_missing(four, models6, noise6, rng))

    print("성능 평가는 합성·추정값이 아닌 6비콘 실측 좌표로 하세요.")
    beaconExcel.make_excel()


if __name__ == "__main__":
    main()
