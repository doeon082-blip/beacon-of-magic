# 신호 식을 거꾸로 푸는(역산) 방법 시험: 비콘마다 "위치 -> 신호" 식을 학습하고, 방 전체 후보 위치 중 들린 신호와 가장 잘 맞는 곳을 찾는다.
#   신호_i = a_i + b_i * log10(거리_i)  (비콘 위치는 비콘 파일 값 고정, a_i, b_i는 학습 좌표에서 구함, 오차 크기 sigma_i도 구함)
#   안 들린 비콘은 "그 위치에서 안 들릴 확률"로 계산한다.
# 좌표 하나씩 빼고 시험하며, 모서리 4곳과 안쪽 21곳을 따로 본다. blend_experiment.py의 예측 파일(output/oof_accurate_mine.pkl)이 필요하다.
# 실행: python inverse_experiment.py   결과: output/inverse_experiment.csv
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_zoo  # noqa: E402
import preprocess as pre  # noqa: E402

MODE = "accurate"
ROOM = np.array([7.0, 8.0])
N = len(pre.BEACONS)
BEACON_XY = np.array([(pre.BEACON_CONFIG[b]["x"], pre.BEACON_CONFIG[b]["y"]) for b in pre.BEACONS])
FILE_A = np.array([pre.BEACON_CONFIG[b]["p1m"] for b in pre.BEACONS])
FILE_B = np.array([-10 * pre.BEACON_CONFIG[b]["n"] for b in pre.BEACONS])
GX, GY = np.meshgrid(np.arange(0, 7.01, 0.1), np.arange(0, 8.01, 0.1))
GRID = np.column_stack([GX.ravel(), GY.ravel()])
LOGD = np.log10(np.maximum(np.linalg.norm(GRID[:, None, :] - BEACON_XY[None], axis=2), 0.3))   # [후보, 비콘]


def fit(x, coords, learned=True, floor=-100.0):
    """비콘별 (a, b, sigma, 안 들림 기준 신호). x는 smooth 특징: 앞 6칸 = (신호+100)/100, 다음 6칸 = 들렸는지."""
    rssi = x[:, :N] * 100 + floor
    seen = x[:, N:2 * N] > 0
    logd = np.log10(np.maximum(np.linalg.norm(coords[:, None, :] - BEACON_XY[None], axis=2), 0.3))
    a, b, s, edge = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    for i in range(N):
        m = seen[:, i]
        if learned:
            b[i], a[i] = np.polyfit(logd[m, i], rssi[m, i], 1)
            b[i] = min(b[i], -5.0)          # 거리가 멀수록 약해지는 방향만 허용 (표본이 적을 때 뒤집히는 것 방지)
        else:
            a[i], b[i] = FILE_A[i], FILE_B[i]
        s[i] = max(np.std(rssi[m, i] - (a[i] + b[i] * logd[m, i])), 2.0)
        edge[i] = rssi[m, i].min()
    return a, b, s, edge


def locate(x, params, soft=True):
    a, b, s, edge = params
    rssi = x[:, :N] * 100 - 100
    seen = x[:, N:2 * N] > 0
    mu = a[None, :] + b[None, :] * LOGD                                  # [후보, 비콘]
    out = []
    for r, sn in zip(rssi, seen):
        ll = np.zeros(len(GRID))
        for i in range(N):
            if sn[i]:
                ll += norm.logpdf(r[i], mu[:, i], s[i])
            else:
                ll += norm.logcdf((edge[i] - mu[:, i]) / s[i])           # 안 들렸다 = 기준 신호보다 약했다
        w = np.exp((ll - ll.max()) / 4.0) if soft else (ll == ll.max()).astype(float)   # 온도 4: 비슷한 후보를 함께 평균
        out.append(w @ GRID / w.sum())
    return np.array(out)


def main():
    folds = pickle.loads((HERE / "output" / "oof_accurate_mine.pkl").read_bytes())
    smooth, _, coords = model_zoo.load(MODE)
    fid, points = pre.fold_ids(coords)
    truth, dnn, dist, inv_learn, inv_file = [], [], [], [], []
    ids = []
    for f in folds:
        i = f["i"]
        test = fid == i
        train = ~test
        xl = smooth[test]
        inv_learn.append(locate(xl, fit(smooth[train], coords[train], True)))
        inv_file.append(locate(xl, fit(smooth[train], coords[train], False)))
        truth.append(f["truth"]); dnn.append(f["guess"]["dnn_64_32"]); dist.append(f["distance"]); ids += [i] * len(f["truth"])
        print("fold", i, flush=True)
    T, D, B, L, F = (np.vstack(v) for v in (truth, dnn, dist, inv_learn, inv_file))
    ids = np.array(ids)
    P = np.array(points)
    inside = np.array([Delaunay(np.delete(P, k, 0)).find_simplex(P[k]) >= 0 for k in range(len(P))])[ids]

    def err(p):
        return np.linalg.norm(np.clip(p, 0, ROOM) - T, axis=1)
    base = (D + B) / 2
    cases = {
        "서비스 방식 (모델과 거리 모델 반씩)": base,
        "역산만 (비콘 파일의 신호 상수)": F,
        "역산만 (신호 식을 학습 좌표에서 학습)": L,
        "모델과 역산(학습) 반씩": (D + L) / 2,
        "모델, 거리 모델, 역산(학습) 3등분": (D + B + L) / 3,
        "모델과 역산(파일) 반씩": (D + F) / 2,
    }
    rows = []
    for name, p in cases.items():
        e = err(p)
        rows.append({"방법": name, "평균 오차 (m)": e.mean(), "안쪽 21곳 (m)": e[inside].mean(), "모서리 4곳 (m)": e[~inside].mean()})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(HERE / "output" / "inverse_experiment.csv", index=False, encoding="utf-8-sig")
    print(out.to_string())


if __name__ == "__main__":
    main()
