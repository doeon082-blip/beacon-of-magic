# [1번 모델] 예측: 수집 CSV(timestamp, beacon_id, rssi) → 시간대별 위치 (x, y)
# 사용: python predict.py 파일.csv [-o 결과.csv] [--model output/model1_full.pt]
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import preprocess as pre
from beacon import ROOM_H, ROOM_W  # preprocess가 src/beacon을 경로에 추가함
from model import SimpleDNN

FULL_MODEL = pre.OUTPUT / "model1_full.pt"                # 내 데이터만으로 학습한 모델
COMBINED_MODEL = pre.OUTPUT / "model1_combined.pt"       # 받은 데이터까지 합쳐 학습한 모델 (combined.py train)


def load_model(path: Path = FULL_MODEL):
    """(저장 정보, [(모델, 좌표 평균, 좌표 표준편차), ...])"""
    saved = torch.load(path, weights_only=True)
    members = []
    for member in saved.get("members", [saved]):
        model = SimpleDNN()
        model.load_state_dict(member["state_dict"])
        model.eval()
        members.append((model, np.array(member["coord_mean"]), np.array(member["coord_std"])))
    return saved, members


def parse_records(records) -> list[tuple]:
    """CSV 행(dict)에서 쓸 수 있는 것만 (시각, beacon_id, rssi, scanner_id)로 바꿉니다."""
    rows = []
    for record in records:
        try:
            time = datetime.strptime(record["timestamp"], "%Y-%m-%d %H:%M:%S")
            beacon, rssi = record["beacon_id"], float(record["rssi"])
        except (KeyError, TypeError, ValueError):
            continue
        if beacon in pre.BEACONS and pre.RSSI_RANGE[0] <= rssi <= pre.RSSI_RANGE[1]:
            rows.append((time, beacon, rssi, record.get("scanner_id") or ""))
    return rows


def settings(saved: dict) -> dict:
    """모델이 학습할 때 쓴 묶기·평탄화 방식. 옛 모델은 저장돼 있지 않아 중앙값·평균으로 봅니다."""
    return {"agg": saved.get("agg", pre.OLD_SETTINGS["agg"]), "smooth": saved.get("smooth", pre.OLD_SETTINGS["smooth"]),
            "window_sec": saved.get("window_sec", pre.WINDOW_SEC), "ma_size": saved.get("ma_size", pre.MA_SIZE)}


def window_features(rows: list[tuple], agg: str | None = None, window_sec: int | None = None, ma_size: int | None = None):
    """window_sec초씩 묶은 (특징 12열, [(수집자, 시각)], 구간 번호). 스캐너가 바뀌거나 오래 끊기면 구간이 나뉩니다."""
    size, gap = window_sec or pre.WINDOW_SEC, ma_size or pre.MA_SIZE
    groups: dict = {}
    for time, beacon, rssi, scanner in rows:
        key = (scanner, int(time.timestamp() // size))
        groups.setdefault(key, {}).setdefault(beacon, []).append(rssi)

    features, times, segments, segment, previous = [], [], [], 0, None
    for scanner, window in sorted(groups):
        # 스캐너가 바뀌거나 오래 끊기면 이전 신호를 평균에 넣지 않음
        if previous and (previous[0] != scanner or window - previous[1] > gap):
            segment += 1
        previous = (scanner, window)
        found = groups[(scanner, window)]
        values = [pre.pick_value(found[b], agg) if b in found else pre.MISSING for b in pre.BEACONS]
        features.append([(v - pre.MISSING) / 100.0 for v in values] + [float(b in found) for b in pre.BEACONS])
        times.append((scanner, datetime.fromtimestamp(window * size)))
        segments.append((segment, 0))
    return np.array(features, dtype=np.float32).reshape(-1, 2 * len(pre.BEACONS)), times, np.array(segments, dtype=np.float32).reshape(-1, 2)


def make_inputs(rows: list[tuple], agg: str | None = None, smooth: str | None = None, window_sec: int | None = None,
                ma_size: int | None = None) -> tuple[np.ndarray, list[tuple[str, datetime]]]:
    """window_sec초씩 묶고, 바로 앞의 표본들만 써서 평탄화합니다. (실시간과 같은 방식)

    값을 안 주면 지금 전처리 설정을 씁니다. 저장된 모델을 쓸 때는 settings(saved)를 넘기세요.
    """
    features, times, segments = window_features(rows, agg, window_sec, ma_size)
    if not times:
        return np.zeros((0, 14), dtype=np.float32), []
    return pre.add_position(pre.moving_average(features, segments, smooth, ma_size)), times


def predict(features: np.ndarray, members, blend: bool = True) -> np.ndarray:
    """여러 DNN의 답을 평균하고, blend면 거리 모델의 답과 다시 반씩 섞은 뒤 방 안으로 자릅니다."""
    with torch.no_grad():
        guesses = [m(torch.from_numpy(features)).numpy() * std + mean for m, mean, std in members]
    guess = np.mean(guesses, axis=0)
    if blend:
        guess = (guess + pre.distance_guess(features)) / 2
    return np.clip(guess, 0, [ROOM_W, ROOM_H])


def main():
    parser = argparse.ArgumentParser(description="비콘 신호 CSV로 위치를 추정합니다.")
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--model", type=Path, default=FULL_MODEL)
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"모델이 없습니다: {args.model}\n먼저 train_full.py를 실행하세요.")
    saved, members = load_model(args.model)
    with args.csv_file.open(newline="", encoding="utf-8-sig") as f:
        features, times = make_inputs(parse_records(csv.DictReader(f)), **settings(saved))
    if not times:
        raise SystemExit("읽을 수 있는 행이 없습니다. timestamp, beacon_id, rssi 열을 확인하세요.")

    guess = predict(features, members)
    lines = [(s, t.strftime("%Y-%m-%d %H:%M:%S"), round(float(x), 2), round(float(y), 2)) for (s, t), (x, y) in zip(times, guess)]
    for scanner, time, x, y in lines:
        print(f"{scanner} {time}  ({x:.2f}, {y:.2f})")
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["scanner_id", "time", "x", "y"])
            w.writerows(lines)
        print(f"저장: {args.output}")


if __name__ == "__main__":
    main()
