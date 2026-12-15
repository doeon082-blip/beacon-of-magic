# [1번 모델] 데이터 전처리. 원본 CSV는 읽기만 하고, 결과는 이 폴더의 output에 저장한다
import csv
import statistics
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src" / "beacon"))
from beacon import BEACONS as BEACON_CONFIG  # 비콘 좌표, n, p1m (src/beacon/beacon.py)
OUTPUT = HERE / "output"
DATA_DIRS = [ROOT / "train_data", ROOT / "src" / "beacon" / "train_data"]  # 6비콘 실측만

BEACONS = ["3C:34", "AA:A5", "AE:BB", "AE:C3", "B3:6D", "B3:7D"]
WINDOW_SEC = 10            # 이 시간만큼 묶어 표본 1개를 만듦
RSSI_RANGE = (-100, -20)   # 벗어난 값은 잘못된 측정으로 보고 버림
MISSING = -100.0           # 그 시간 동안 안 잡힌 비콘
MA_SIZE = 5                # 평탄화에 쓰는 표본 수 (10초 x 5)
# 반응 속도와 정확도 사이의 선택. 평탄화 구간이 짧을수록 움직임에 빨리 따라가지만 신호가 덜 모여 오차가 커짐 (output/latency_sweep.csv)
MODES = {
    "accurate": {"label": "정확", "window_sec": 10, "ma_size": 5},   # 50초 구간
    "balanced": {"label": "균형", "window_sec": 10, "ma_size": 3},   # 30초 구간
    "fast": {"label": "빠름", "window_sec": 5, "ma_size": 4},        # 20초 구간
}
DEFAULT_MODE = "accurate"
AGG = "max"                # 10초 안의 같은 비콘 값을 묶는 방법: "max"(최댓값) 또는 "median"(중앙값)
SMOOTH = "max"             # 평탄화 방법: "max"(최근 표본의 최댓값) 또는 "mean"(평균)
OLD_SETTINGS = {"agg": "median", "smooth": "mean"}  # 이 값이 저장되지 않은 옛 모델의 방식
VAL_RATIO = 0.2            # 훈련 : 검증 = 8 : 2
SEED = 42


def load_rows() -> tuple[list[tuple], dict]:
    """(시각, beacon_id, rssi, x, y, scanner_id) 목록과, 무엇을 버렸는지 센 결과."""
    rows, seen = [], set()
    dropped = {"형식 오류": 0, "범위 밖 RSSI": 0, "모르는 비콘": 0, "중복 행": 0}
    for folder in DATA_DIRS:
        for path in sorted(folder.glob("*.csv")):
            with path.open(newline="", encoding="utf-8-sig") as f:
                for record in csv.DictReader(f):
                    try:
                        time = datetime.strptime(record["timestamp"], "%Y-%m-%d %H:%M:%S")
                        beacon = record["beacon_id"]
                        rssi, x, y = (float(record[k]) for k in ("rssi", "x", "y"))
                    except (KeyError, TypeError, ValueError):
                        dropped["형식 오류"] += 1
                        continue
                    key = (time, record.get("scanner_id"), beacon, x, y)
                    if beacon not in BEACONS:
                        dropped["모르는 비콘"] += 1
                    elif not RSSI_RANGE[0] <= rssi <= RSSI_RANGE[1]:
                        dropped["범위 밖 RSSI"] += 1
                    elif key in seen:
                        dropped["중복 행"] += 1
                    else:
                        seen.add(key)
                        rows.append((time, beacon, rssi, x, y, record.get("scanner_id") or ""))
    return rows, dropped


def pick_value(values: list[float], agg: str | None = None) -> float:
    """10초 안에 잡힌 같은 비콘의 값들을 하나로 묶습니다. 최댓값은 순간적으로 가려져 약해진 값을 무시합니다."""
    return float(max(values)) if (agg or AGG) == "max" else float(statistics.median(values))


def window_table(rows: list[tuple], agg: str | None = None, offset: int = 0, window_sec: int | None = None) -> tuple[np.ndarray, list[tuple]]:
    """window_sec(기본 WINDOW_SEC)초씩 묶어 (특징, 묶음 열쇠)를 만듭니다. 열쇠 = (x, y, 수집자, 시각 번호). offset은 시작 위치(초)입니다.

    특징 = 비콘별 RSSI(AGG 방식) 6개 + 잡혔는지(1/0) 6개
    RSSI는 -100(안 잡힘) → 0, -30 → 0.7 로 바꿉니다.
    """
    groups: dict = {}
    size = window_sec or WINDOW_SEC
    for time, beacon, rssi, x, y, *scanner in rows:
        # 여러 사람이 같은 좌표를 같은 시간에 모아도 섞이지 않게 스캐너별로 묶음
        key = (x, y, scanner[0] if scanner else "", int((time.timestamp() + offset) // size))
        groups.setdefault(key, {}).setdefault(beacon, []).append(rssi)

    features, keys = [], sorted(groups)
    for key in keys:
        found = groups[key]
        values = [pick_value(found[b], agg) if b in found else MISSING for b in BEACONS]
        features.append([(v - MISSING) / 100.0 for v in values] + [float(b in found) for b in BEACONS])
    return np.array(features, dtype=np.float32).reshape(-1, 2 * len(BEACONS)), keys


def make_windows(rows: list[tuple], agg: str | None = None, offset: int = 0, window_sec: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """window_table의 (특징, 좌표). 좌표는 열쇠의 앞 2개입니다."""
    features, keys = window_table(rows, agg, offset, window_sec)
    return features, np.array([key[:2] for key in keys], dtype=np.float32).reshape(-1, 2)


def moving_average(features: np.ndarray, coords: np.ndarray, smooth: str | None = None, ma_size: int | None = None) -> np.ndarray:
    """같은 좌표 안에서 시간순으로 최근 ma_size(기본 MA_SIZE)개 표본을 합쳐 평탄화합니다.

    smooth="mean"이면 평균(안 잡힌 값은 제외), "max"면 최댓값입니다. (안 잡힌 칸은 0이라 최댓값에 영향 없음)
    최근 MA_SIZE개에 모두 없을 때만 0으로 둡니다. features는 좌표·시간순으로 정렬되어 있어야 합니다.
    """
    n = len(BEACONS)
    size = ma_size or MA_SIZE
    use_max = (smooth or SMOOTH) == "max"
    smoothed = features.copy()
    for point in np.unique(coords, axis=0):
        index = np.flatnonzero((coords == point).all(axis=1))
        for position, row in enumerate(index):
            recent = features[index[max(0, position - size + 1):position + 1]]
            seen = recent[:, n:]
            count = seen.sum(axis=0)
            if use_max:
                smoothed[row, :n] = recent[:, :n].max(axis=0)
            else:
                smoothed[row, :n] = (recent[:, :n] * seen).sum(axis=0) / np.maximum(count, 1)
            smoothed[row, n:] = (count > 0).astype(np.float32)
    return smoothed


def add_position(features: np.ndarray) -> np.ndarray:
    """비콘 좌표로 계산한 대략의 위치 2개를 특징 뒤에 붙입니다. 이동평균을 한 뒤에 부릅니다.

    비콘마다 경로손실 식으로 거리를 구하고, 가까울수록 크게(1/거리²) 가중해 비콘 좌표를 평균합니다.
    """
    n = len(BEACONS)
    xy = np.array([(BEACON_CONFIG[b]["x"], BEACON_CONFIG[b]["y"]) for b in BEACONS], dtype=np.float32)
    p1m = np.array([BEACON_CONFIG[b]["p1m"] for b in BEACONS], dtype=np.float32)
    loss = np.array([BEACON_CONFIG[b]["n"] for b in BEACONS], dtype=np.float32)

    rssi = features[:, :n] * 100 + MISSING
    distance = 10 ** ((p1m - rssi) / (10 * loss))
    weight = features[:, n:2 * n] / np.maximum(distance, 0.3) ** 2  # 안 잡힌 비콘은 0
    center = weight @ xy / np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)
    return np.hstack([features, center / 8.0]).astype(np.float32)


def distance_guess(features: np.ndarray) -> np.ndarray:
    """DNN 없이 거리 식만으로 추정: 비콘별 예상 신호와 가장 비슷한 격자점 20개의 평균.

    장치마다 감도가 달라서, 신호의 절대값이 아니라 비콘 사이의 차이를 비교합니다.
    """
    n = len(BEACONS)
    config = [BEACON_CONFIG[b] for b in BEACONS]
    xy = np.array([(c["x"], c["y"]) for c in config])
    grid = np.array([(x, y) for x in np.arange(0, xy[:, 0].max() + 0.01, 0.25) for y in np.arange(0, 8.01, 0.25)])
    distance = np.maximum(np.linalg.norm(grid[:, None] - xy[None], axis=2), 0.5)
    expected = np.array([c["p1m"] for c in config]) - 10 * np.array([c["n"] for c in config]) * np.log10(distance)

    out = []
    for row in features:
        seen = row[n:2 * n] > 0
        diff = row[:n][seen] * 100 + MISSING - expected[:, seen]
        if seen.sum() > 1:
            diff = diff - diff.mean(axis=1, keepdims=True)
        out.append(grid[np.argsort((diff ** 2).sum(axis=1))[:20]].mean(axis=0))
    return np.array(out)


def split_train_val(features: np.ndarray, coords: np.ndarray):
    """좌표를 기준으로 stratify해서 8:2로 나눈 뒤, 각 묶음 안에서만 이동평균을 적용합니다.

    나눈 다음에 평탄화해야 검증 표본의 값이 훈련 표본에 섞이지 않습니다.
    """
    labels, _ = fold_ids(coords)  # 좌표 하나 = 클래스 하나
    train_index, val_index = train_test_split(
        np.arange(len(features)), test_size=VAL_RATIO, stratify=labels, random_state=SEED)
    parts = []
    for index in (np.sort(train_index), np.sort(val_index)):  # 정렬 = 좌표·시간순 유지
        parts += [add_position(moving_average(features[index], coords[index])), coords[index]]
    return tuple(parts)  # x_train, y_train, x_val, y_val


def zone_ids(coords: np.ndarray) -> np.ndarray:
    """방을 x=4, y=4.5에서 4구역으로 나눈 번호."""
    return (coords[:, 0] > 4.0).astype(int) + 2 * (coords[:, 1] > 4.5).astype(int)


def balance(features: np.ndarray, coords: np.ndarray):
    """구역별 표본 수가 같아지도록 적은 구역의 표본을 반복해 늘립니다. 훈련 데이터에만 씁니다."""
    rng = np.random.default_rng(SEED)
    zones = zone_ids(coords)
    target = max(np.bincount(zones))
    index = []
    for z in np.unique(zones):
        own = np.flatnonzero(zones == z)
        index.extend(own)
        index.extend(rng.choice(own, target - len(own), replace=True))
    return features[index], coords[index]


def fold_ids(coords: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """좌표 하나가 폴드 하나. 같은 좌표의 표본은 학습과 평가에 동시에 들어가지 않습니다."""
    points = sorted({(float(x), float(y)) for x, y in coords})
    index = {p: i for i, p in enumerate(points)}
    return np.array([index[(float(x), float(y))] for x, y in coords]), points


def prepare() -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """전처리를 실행하고 output/dataset.csv, output/folds.csv를 저장합니다."""
    rows, dropped = load_rows()
    features, coords = make_windows(rows)
    folds, points = fold_ids(coords)

    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "dataset.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["fold", "x", "y", *BEACONS, *[f"seen_{b}" for b in BEACONS]])
        for fold, (x, y), feature in zip(folds, coords, features):
            raw = [round(float(v) * 100 + MISSING, 1) for v in feature[:len(BEACONS)]]
            w.writerow([fold + 1, x, y, *raw, *[int(v) for v in feature[len(BEACONS):]]])
    with (OUTPUT / "folds.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["fold", "test_x", "test_y", "test_samples", "train_samples"])
        for i, (x, y) in enumerate(points):
            n = int((folds == i).sum())
            w.writerow([i + 1, x, y, n, len(folds) - n])

    print(f"[전처리] 사용 {len(rows)}행 → 표본 {len(features)}개, 좌표(폴드) {len(points)}개")
    print(f"         버린 행: {dropped}")
    return features, coords, folds, points


if __name__ == "__main__":
    prepare()


def mode_settings(mode: str | None = None) -> dict:
    """모드 이름 → {"window_sec", "ma_size"}. 이름이 없으면 기본(정확) 모드."""
    mode = MODES[mode or DEFAULT_MODE]
    return {"window_sec": mode["window_sec"], "ma_size": mode["ma_size"]}
