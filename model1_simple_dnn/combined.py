# [1번 모델] 통합 데이터(다른 사람이 보낸 데이터 포함)로 학습하고, 내 데이터만 쓴 모델과 비교
# 사용: python combined.py build     정리 결과와 좌표별 데이터 양 (merged/combined_clean.csv)
#       python combined.py compare   좌표별 k-폴드로 여러 방식 비교 (평가는 내가 모은 데이터로)
#       python combined.py final     내 데이터 모델과 통합 모델만 비교 (배포 화면용 결과 저장)
#       python combined.py train     통합 모델 학습 → output/model1_combined.pt
#       python combined.py check     의심 데이터의 좌표가 맞는지 통합 모델로 확인
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

import kfold
import preprocess as pre
from beacon import ROOM_H, ROOM_W  # preprocess가 src/beacon을 경로에 추가함
from predict import COMBINED_MODEL

TOTAL = pre.ROOT / "all_data" / "ble_beacon_logs_total_unfiltered.csv"  # 받은 데이터를 모은 통합본 (읽기만 함)
CLEAN_CSV = pre.ROOT / "merged" / "combined_clean.csv"
# 수집자 이름은 개인 정보라 코드에 적지 않고, git에 올리지 않는 collectors_local.json에서 읽습니다. (형식은 collectors_local.example.json)
#   mine: 내 기기 이름   quarantine: 좌표를 확인하기 전까지 뺄 수집자와 이유   unnamed: 수집자 칸에 파일 이름이 들어간 기록들
#   similar: 내 기기와 신호가 거의 같은 수집자   recheck: 의심 수집자 중 다시 넣어 시험할 한 명   reference: 비교용으로 정상 취급하는 수집자
_LOCAL = pre.ROOT / "model1_simple_dnn" / "collectors_local.json"
_CFG = json.loads(_LOCAL.read_text(encoding="utf-8")) if _LOCAL.exists() else {}
MINE = _CFG.get("mine", "me")
QUARANTINE = _CFG.get("quarantine", {})
UNNAMED = tuple(_CFG.get("unnamed", ()))
RECHECK = _CFG.get("recheck")
REFERENCE = _CFG.get("reference")
CAP = 40        # 좌표 하나에서 학습에 쓰는 10초 묶음의 최대 개수
MIN_PAIRS = 12   # 기기 보정값을 구하려면 내 데이터와 겹치는 (좌표, 비콘) 쌍이 이만큼은 있어야 함


@lru_cache(maxsize=None)
def load_clean(quarantine: bool | tuple = False) -> tuple[pd.DataFrame, tuple]:
    """통합본에서 쓸 수 없는 행을 빼고 (표, 단계별 행 수)를 돌려줍니다.

    quarantine=False면 의심 수집자를 모두 빼고, True면 모두 남깁니다.
    수집자 이름 묶음(튜플)을 주면 그 사람들만 빼고 나머지 의심 수집자는 남깁니다. (예: 101만 풀어서 시험할 때)
    """
    df = pd.read_csv(TOTAL, encoding="utf-8-sig", dtype={"scanner_id": str})
    df["rssi"] = pd.to_numeric(df["rssi"], errors="coerce")
    steps = [("받은 통합본", len(df))]
    rules = [
        ("빈칸·-100 제거", lambda d: d.rssi.notna() & (d.rssi > pre.MISSING)),
        ("모르는 비콘 제거", lambda d: d.beacon_id.isin(pre.BEACONS)),
        ("범위 밖 신호(0·양수·-20보다 강함) 제거", lambda d: d.rssi.between(*pre.RSSI_RANGE)),
        ("방 밖 좌표 제거", lambda d: d.x.between(0, ROOM_W) & d.y.between(0, ROOM_H)),
    ]
    if quarantine is not True:
        dropped = tuple(QUARANTINE) if quarantine is False else quarantine
        rules.append(("의심 수집자 제외", lambda d: ~d.scanner_id.isin(dropped)))
    for label, rule in rules:
        df = df[rule(df)]
        steps.append((label, len(df)))
    df = df.drop_duplicates(["timestamp", "scanner_id", "beacon_id", "x", "y", "rssi"])
    steps.append(("완전 중복 제거", len(df)))
    return df.reset_index(drop=True), tuple(steps)


def device_fit(df: pd.DataFrame, exclude: tuple | None = None) -> dict[str, dict]:
    """수집자별로 내 기기와의 관계를 구합니다. 같은 좌표·비콘에서 두 사람의 평균 신호를 짝지어 비교합니다.

    offset = 평균적으로 몇 dB 약한지, slope·intercept = 그 사람의 값을 내 기기 값으로 바꾸는 직선(평균과 폭을 맞춤),
    corr = 두 기기의 신호가 같은 방향으로 움직이는 정도. exclude 좌표는 계산에서 뺍니다.
    """
    if exclude is not None:
        df = df[~((df.x == exclude[0]) & (df.y == exclude[1]))]
    mean = df.groupby(["scanner_id", "x", "y", "beacon_id"]).rssi.mean()
    mine = mean.xs(MINE, level="scanner_id")
    out = {}
    for scanner in mean.index.get_level_values("scanner_id").unique():
        if scanner == MINE:
            continue
        other = mean.xs(scanner, level="scanner_id")
        common = other.index.intersection(mine.index)
        if len(common) < MIN_PAIRS:
            continue
        o, m = other[common], mine[common]
        slope = float(m.std() / o.std())
        out[scanner] = {"pairs": len(common), "offset": float((o - m).median()), "slope": slope,
                        "intercept": float(m.mean() - slope * o.mean()), "corr": float(np.corrcoef(o, m)[0, 1])}
    return out


def device_offsets(df: pd.DataFrame, exclude: tuple | None = None) -> dict[str, float]:
    """수집자별 평균 신호 차이(dB)만."""
    return {s: f["offset"] for s, f in device_fit(df, exclude).items()}


def calibration(fit: dict[str, dict], mode: str | None) -> dict[str, tuple[float, float]]:
    """수집자별 (a, b): 보정한 신호 = a * 신호 + b. mode="offset"은 차이만 더하고, "linear"는 폭까지 맞춥니다."""
    if mode == "offset":
        return {s: (1.0, -f["offset"]) for s, f in fit.items()}
    if mode == "linear":
        return {s: (f["slope"], f["intercept"]) for s, f in fit.items()}
    return {}


def build_windows_full(df: pd.DataFrame, calib: dict[str, tuple[float, float]], mode: str | None = None):
    """(평탄화 특징 14열, 평탄화 전 특징 12열, 같은 수집자·좌표 줄 번호, 좌표, 수집자). 같은 좌표라도 수집자마다 따로 평탄화합니다.
    calib는 수집자별 (a, b). mode는 pre.MODES의 이름(없으면 기본 모드)."""
    m = pre.mode_settings(mode)
    a = df.scanner_id.map({s: v[0] for s, v in calib.items()}).fillna(1.0)
    b = df.scanner_id.map({s: v[1] for s, v in calib.items()}).fillna(0.0)
    rssi = (df.rssi * a + b).clip(*pre.RSSI_RANGE)
    times = [t.to_pydatetime() for t in pd.to_datetime(df.timestamp)]
    features, keys = pre.window_table(list(zip(times, df.beacon_id, rssi, df.x, df.y, df.scanner_id)), window_sec=m["window_sec"])
    series = {k: i for i, k in enumerate(sorted({key[:3] for key in keys}))}
    ids = np.array([series[key[:3]] for key in keys], dtype=np.float32)
    x = pre.add_position(pre.moving_average(features, np.column_stack([ids, ids]), None, m["ma_size"]))
    coords = np.array([key[:2] for key in keys], dtype=np.float32)
    return x, features, ids, coords, np.array([key[2] for key in keys])


def build_windows(df: pd.DataFrame, calib: dict[str, tuple[float, float]]):
    """(특징 14열, 좌표, 수집자). 기본 모드. calib는 수집자별 (a, b)."""
    x, _, _, coords, scanners = build_windows_full(df, calib)
    return x, coords, scanners


def zoo_training_set(mode: str | None = None, hold_out: tuple | None = None):
    """여러 기법 모델(zoo)을 통합 데이터로 학습할 때 쓰는 학습 세트. FINAL_VARIANT(통합 + 직선 보정, 의심 수집자 제외)와 같은 방식.

    (평탄화 특징 14열, 시간 순서 특징 [n, 평탄화 개수, 12], 좌표, 함께 쓴 다른 수집자 수). hold_out 좌표는 모든 수집자에서 뺍니다.
    좌표마다 쓰는 묶음 수(CAP)는 묶음 길이가 짧으면 그만큼 늘립니다. 수집자 이름은 어디에도 남기지 않습니다."""
    import zoo
    m = pre.mode_settings(mode)
    df, _ = load_clean(False)
    calib = calibration(device_fit(df, hold_out), VARIANTS[FINAL_VARIANT]["calib"])
    x, features, ids, coords, scanners = build_windows_full(df, calib, mode)
    seq = zoo.sequences(features, ids, m["ma_size"])
    keep = np.ones(len(x), dtype=bool)
    if hold_out is not None:
        keep &= ~((coords == np.array(hold_out, dtype=np.float32)).all(axis=1))
    index = np.flatnonzero(keep)
    index = index[cap_per_coordinate(coords[index], scanners[index], CAP * 10 // m["window_sec"])]
    return x[index], seq[index], coords[index], int(len(set(scanners[index]) - {MINE}))


def cap_per_coordinate(coords: np.ndarray, scanners: np.ndarray, cap: int, seed: int = 0) -> np.ndarray:
    """좌표마다 cap개까지만 고릅니다. 수집자들이 고르게 들어가도록 한 명씩 돌아가며 뽑습니다."""
    rng = np.random.default_rng(seed)
    keep = []
    for point in np.unique(coords, axis=0):
        index = np.flatnonzero((coords == point).all(axis=1))
        if len(index) <= cap:
            keep.extend(index)
            continue
        queues = [rng.permutation(index[scanners[index] == s]).tolist() for s in np.unique(scanners[index])]
        picked = []
        while len(picked) < cap:
            for queue in queues:
                if queue and len(picked) < cap:
                    picked.append(queue.pop())
        keep.extend(picked)
    return np.sort(np.array(keep, dtype=int))


MIN_CORR = 0.5   # 내 기기와 신호가 이만큼도 같이 움직이지 않으면 "비슷한 기기"로 보지 않음


def training_set(source, calib: str | None, cap: int | None, quarantine: bool | tuple, hold_out: tuple | None):
    """(특징, 좌표, 수집자). hold_out 좌표는 모든 수집자의 데이터를 학습에서 뺍니다.

    source: "mine"(내 것만), "all"(전부), "compatible"(내 기기와 신호가 비슷한 수집자만), 또는 수집자 이름 묶음
    """
    df, _ = load_clean(quarantine)
    fit = device_fit(df, hold_out)
    x, coords, scanners = build_windows(df, calibration(fit, calib))
    keep = np.ones(len(x), dtype=bool)
    if hold_out is not None:
        keep &= ~((coords == np.array(hold_out, dtype=np.float32)).all(axis=1))
    if source == "mine":
        keep &= scanners == MINE
    elif source == "compatible":
        keep &= np.isin(scanners, [MINE, *[s for s, f in fit.items() if f["corr"] >= MIN_CORR]])
    elif source != "all":
        keep &= np.isin(scanners, [MINE, *source])
    index = np.flatnonzero(keep)
    if cap:
        index = index[cap_per_coordinate(coords[index], scanners[index], cap)]
    return x[index], coords[index], scanners[index]


SIMILAR = tuple(_CFG.get("similar", ()))  # 내 기기와 신호 폭·세기가 거의 같은 수집자 (기울기 1.0, 차이 3dB 이내)
VARIANTS = {
    "내 데이터만": dict(source="mine", calib=None, cap=None, quarantine=False),
    "통합 (그대로)": dict(source="all", calib=None, cap=None, quarantine=False),
    "통합 + 평균 차이 보정": dict(source="all", calib="offset", cap=40, quarantine=False),
    "통합 + 직선 보정 (폭까지)": dict(source="all", calib="linear", cap=40, quarantine=False),
    "신호 비슷한 수집자만 (그대로)": dict(source="compatible", calib=None, cap=40, quarantine=False),
    "신호 비슷한 수집자만 + 직선 보정": dict(source="compatible", calib="linear", cap=40, quarantine=False),
    "내 기기와 거의 같은 2명만": dict(source=SIMILAR, calib=None, cap=40, quarantine=False),
    "통합 + 직선 보정 + 의심 포함": dict(source="all", calib="linear", cap=40, quarantine=True),
    # 의심 수집자 한 명(RECHECK)만 다시 넣어 시험하고, 나머지 의심 수집자는 계속 뺌
    "통합 + 직선 보정 + 의심 1명 포함": dict(source="all", calib="linear", cap=40, quarantine=tuple(s for s in QUARANTINE if s != RECHECK)),
    # 이름 없는 기록 중 어긋나지 않은 것까지 빼면 어떤지
    "통합 + 직선 보정 - 이름 없는 기록 전부 제외": dict(source="all", calib="linear", cap=40, quarantine=(*QUARANTINE, *UNNAMED)),
}


def run_fold(job):
    name, point = job
    torch.set_num_threads(1)
    c = VARIANTS[name]
    x_train, y_train, _ = training_set(c["source"], c["calib"], c["cap"], c["quarantine"], point)
    x_train, y_train = pre.balance(x_train, y_train)  # 구역별 표본 수를 맞춤
    # 평가는 항상 내가 모은 데이터의 그 좌표 (모든 방식이 같은 시험 문제)
    x_all, coords, scanners = build_windows(load_clean(False)[0], {})  # 내 데이터는 보정하지 않음
    test = (scanners == MINE) & (coords == np.array(point, dtype=np.float32)).all(axis=1)
    dnn, blend = kfold.ensemble_guess(x_train, y_train, x_all[test])
    return name, point, np.linalg.norm(blend - coords[test], axis=1), np.linalg.norm(dnn - coords[test], axis=1)


def my_points() -> list[tuple]:
    df, _ = load_clean(False)
    return sorted({(float(x), float(y)) for x, y in df[df.scanner_id == MINE][["x", "y"]].drop_duplicates().values})


FINAL_VARIANT = "통합 + 직선 보정 (폭까지)"  # 배포 화면에서 내 데이터 모델과 비교할 통합 방식 (의심 수집자·어긋난 기록은 뺌)
SHOWN_VARIANTS = ["내 데이터만", FINAL_VARIANT, "통합 + 직선 보정 + 의심 1명 포함", "통합 + 직선 보정 - 이름 없는 기록 전부 제외"]  # 화면에 같이 보여 줄 비교


def compare(names: list[str] | None = None, tag: str = ""):
    names = names or list(VARIANTS)
    points = my_points()
    jobs = [(name, p) for name in names for p in points]
    with ProcessPoolExecutor(10) as pool:
        results = {(n, p): (b, d) for n, p, b, d in pool.map(run_fold, jobs, chunksize=2)}
    base = np.array([results[(names[0], p)][0].mean() for p in points])
    print(f"평가: 내가 모은 데이터의 좌표 {len(points)}곳을 하나씩 빼고, 그 좌표를 얼마나 맞히는지 (새 좌표)\n")
    summary, by_point = [], []
    for name in names:
        c = VARIANTS[name]
        blend = np.concatenate([results[(name, p)][0] for p in points])
        dnn = np.concatenate([results[(name, p)][1] for p in points])
        per = np.array([results[(name, p)][0].mean() for p in points])
        x, y, _ = training_set(c["source"], c["calib"], c["cap"], c["quarantine"], None)
        used = len(np.unique(y, axis=0))
        print(f"{name:26s} 오차 {blend.mean():.3f}m (DNN만 {dnn.mean():.3f}m) | 1.5m 이내 {(blend <= 1.5).mean():.0%} 2m 이내 {(blend <= 2).mean():.0%} "
              f"3m 이내 {(blend <= 3).mean():.0%} | 좋아짐 {(per - base < -0.05).sum()} 나빠짐 {(per - base > 0.05).sum()} | 학습 표본 {len(x):,} 좌표 {used}")
        summary.append([name, round(float(blend.mean()), 3), round(float(dnn.mean()), 3), round(float((blend <= 1.5).mean()), 3),
                        round(float((blend <= 2).mean()), 3), round(float((blend <= 3).mean()), 3), len(x), used])
        by_point += [[name, p[0], p[1], round(float(results[(name, p)][0].mean()), 3), round(float(results[(name, p)][1].mean()), 3),
                      len(results[(name, p)][0])] for p in points]
    for file, header, rows in (
        (f"combined_compare{tag}.csv", ["variant", "error_m", "dnn_error_m", "within_1_5m", "within_2m", "within_3m", "train_windows", "train_points"], summary),
        (f"combined_by_coordinate{tag}.csv", ["variant", "x", "y", "error_m", "dnn_error_m", "test_windows"], by_point),
    ):
        with (pre.OUTPUT / file).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)


def build():
    df, steps = load_clean(False)
    for label, n in steps:
        print(f"  {label:36s} {n:>7,}")
    fit = device_fit(load_clean(True)[0])
    print("\n[기기 비교] 같은 좌표·비콘에서 내 데이터와 비교 (평균 차이 dB / 폭 비율 / 상관):")
    for scanner, f in sorted(fit.items()):
        print(f"  {scanner:13s} 쌍 {f['pairs']:3d} 차이 {f['offset']:+5.1f} 폭 {f['slope']:.2f} 상관 {f['corr']:.2f}"
              + ("  ← 내 기기와 비슷" if f["corr"] >= MIN_CORR and abs(f["offset"]) < 5 else ""))
    print("[의심 수집자]", QUARANTINE)
    x, coords, scanners = build_windows(df, {})
    count = pd.Series([tuple(c) for c in coords]).value_counts()
    capped = cap_per_coordinate(coords, scanners, CAP)
    after = pd.Series([tuple(c) for c in coords[capped]]).value_counts()
    print(f"\n10초 묶음 {len(x):,}개, 좌표 {len(count)}곳. 좌표별: 최소 {count.min()} / 중앙 {int(count.median())} / 최대 {count.max()} ({count.max() / count.min():.0f}배)")
    print(f"좌표당 {CAP}개로 제한하면 {len(capped):,}개, 좌표별 최소 {after.min()} / 최대 {after.max()} ({after.max() / after.min():.0f}배)")
    CLEAN_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")
    print(f"정리한 원본 저장: {CLEAN_CSV}")
    save_report_tables(x, coords, scanners, fit)


def save_report_tables(x, coords, scanners, fit):
    """배포 화면에서 쓰는 표. 다른 사람의 수집자 이름은 '다른 기기 1, 2, ...'로 바꿔 저장합니다."""
    names = {MINE: "내 기기", **{s: f"다른 기기 {i}" for i, s in enumerate(sorted(set(scanners) - {MINE}), 1)}}
    rows = []
    for scanner in sorted(set(scanners), key=lambda s: names[s]):
        mask = scanners == scanner
        f = fit.get(scanner)
        rows.append([names[scanner], int(mask.sum()), len(np.unique(coords[mask], axis=0)),
                     "" if f is None else round(f["offset"], 1), "" if f is None else round(f["slope"], 2),
                     "" if f is None else round(f["corr"], 2), "" if f is None else f["pairs"]])
    pre.OUTPUT.mkdir(exist_ok=True)
    with (pre.OUTPUT / "device_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["device", "windows", "points", "offset_db", "slope", "corr", "pairs"])
        w.writerows(rows)
    count = pd.Series([tuple(c) for c in coords]).value_counts()
    capped = pd.Series([tuple(c) for c in coords[cap_per_coordinate(coords, scanners, CAP)]]).value_counts()
    mine_points = {tuple(c) for c in coords[scanners == MINE]}
    with (pre.OUTPUT / "volume_by_coordinate.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "windows", "windows_after_cap", "devices", "mine_visited"])
        for point, n in sorted(count.items()):
            mask = (coords == np.array(point, dtype=np.float32)).all(axis=1)
            w.writerow([point[0], point[1], int(n), int(capped[point]), len(set(scanners[mask])), int(point in mine_points)])


def train_combined():
    """FINAL_VARIANT 방식으로 전체 데이터를 학습합니다. 3개 모델의 답을 평균합니다."""
    c = VARIANTS[FINAL_VARIANT]
    x, coords, scanners = training_set(c["source"], c["calib"], c["cap"], c["quarantine"], None)
    fit = device_fit(load_clean(False)[0])
    x, y = pre.balance(x, coords)
    members = []
    for seed in kfold.SEEDS:
        model, mean, std = kfold.train(x, y, seed)
        members.append({"state_dict": model.state_dict(), "coord_mean": mean.tolist(), "coord_std": std.tolist()})
    torch.save({"name": f"1번 모델 (통합 데이터: {FINAL_VARIANT}, 3개 평균)", "members": members,
                "points": len(np.unique(coords, axis=0)), "samples": int(len(scanners)), "beacons": pre.BEACONS,
                "window_sec": pre.WINDOW_SEC, "ma_size": pre.MA_SIZE, "agg": pre.AGG, "smooth": pre.SMOOTH,
                "beacon_config": pre.BEACON_CONFIG, "variant": FINAL_VARIANT, "cap": c["cap"],
                # 다른 사람의 수집자 이름은 모델 파일에 남기지 않는다 (배포 폴더로 복사되므로)
                "device_count": len({s for s in scanners if s != MINE}),
                "excluded_reasons": sorted(set(QUARANTINE.values()))}, COMBINED_MODEL)
    print(f"통합 모델 저장: {COMBINED_MODEL} ({FINAL_VARIANT}: 묶음 {len(scanners):,}개, 좌표 {len(np.unique(coords, axis=0))}곳, "
          f"균형 후 학습 표본 {len(x):,}개, 기기 비교값 {len(fit)}개)")


def check():
    """통합 모델(의심 수집자 제외)로 의심 수집자의 신호를 예측해, 적힌 좌표와 뒤집힌 좌표 중 어느 쪽에 가까운지 봅니다."""
    from predict import load_model, predict
    _, members = load_model(COMBINED_MODEL)
    everything, _ = load_clean(True)
    fit = device_fit(everything)
    x_all, coords, scanners = build_windows(everything, calibration(fit, VARIANTS[FINAL_VARIANT]["calib"]))
    flips = {"적힌 그대로": lambda c: c, "x·y 바꿈": lambda c: c[:, ::-1], "x 뒤집기(7-x)": lambda c: np.column_stack([ROOM_W - c[:, 0], c[:, 1]]),
             "y 뒤집기(8-y)": lambda c: np.column_stack([c[:, 0], ROOM_H - c[:, 1]])}
    for scanner in list(QUARANTINE) + ([REFERENCE] if REFERENCE else []):
        mask = scanners == scanner
        guess = predict(x_all[mask], members)
        label = "(비교용: 정상으로 쓴 수집자)" if scanner == REFERENCE else ""
        print(f"{scanner} {label} 묶음 {mask.sum()}개, 좌표 {len(np.unique(coords[mask], axis=0))}곳")
        for name, flip in flips.items():
            error = np.linalg.norm(guess - flip(coords[mask]), axis=1)
            print(f"   {name:14s} 모델 예측과의 거리 평균 {error.mean():.2f}m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "compare", "final", "train", "check"])
    command = parser.parse_args().command
    if command == "final":
        compare(SHOWN_VARIANTS, "_final")
    else:
        {"build": build, "compare": compare, "train": train_combined, "check": check}[command]()
