# [1번 모델] 여러 방식으로 학습한 모델을 '따로' 저장하고 불러 쓰는 모듈 (화면과 예측에서 씀)
# 모델마다 폴더가 따로 있고, 서로의 파일을 읽거나 섞지 않습니다. 비교는 결과 표에서만 합니다.
#   output/zoo/<모드>/<id>/meta.json     이름, 종류, 학습에 쓴 데이터, 설정, 좌표 교차 검증 결과
#   output/zoo/<모드>/<id>/model.pt      신경망 가중치 (3개 모델)   또는
#   output/zoo/<모드>/<id>/fit.npz       scikit-learn 모델의 학습 데이터 (불러올 때 같은 설정으로 다시 학습함.
#                                 피클 파일을 읽지 않으므로 라이브러리 버전이 바뀌거나 파일이 바뀌어도 안전함)
# 모드(정확·균형·빠름)마다 묶는 시간과 평탄화 개수가 달라서 모델도 따로 학습합니다 (preprocess.MODES)
# 학습은 train_zoo.py, 시험(교차 검증)은 model_zoo.py
import json
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch import nn

import preprocess as pre
from beacon import ROOM_H, ROOM_W  # preprocess가 src/beacon을 경로에 추가함
from model import DROPOUT, SimpleDNN

ZOO = pre.OUTPUT / "zoo"
STEPS = 5                                          # 시간 모델(1D-CNN, GRU, LSTM)이 보는 묶음 개수의 기본값. 실제로는 모드의 평탄화 개수를 씀
GRID = (int(ROOM_H) + 1, int(ROOM_W) + 1)          # 격자 CNN이 보는 방 지도 (행 = y, 열 = x), 1m에 한 칸
ROOM = [ROOM_W, ROOM_H]


@dataclass(frozen=True)
class Spec:
    name: str       # 화면과 비교표에 나오는 이름
    family: str     # 신경망 / CNN / RNN / 트리 / 거리 기반 / 커널 / 분류
    kind: str       # dnn | seq | grid | sklearn | classifier
    how: str        # 어떻게 위치를 계산하는지 (한두 문장)
    note: str       # 이 데이터에서 어땠는지에 대한 설명은 결과 표가 대신하므로, 성격만 적음


SPECS: dict[str, Spec] = {
    "dnn_64_32": Spec("DNN 64-32 (지금 쓰는 모델)", "신경망", "dnn",
                      "비콘 6개의 신호와 잡힘 여부, 거리식 위치 추정까지 14개를 받아 층 두 개(64, 32)를 거쳐 x, y를 계산합니다.",
                      "작고 빠르며, 학습 중 신호에 잡음을 섞어 과적합을 막습니다."),
    "dnn_128_64_32": Spec("DNN 큰 망 128-64-32", "신경망", "dnn",
                          "같은 입력을 층 세 개(128, 64, 32)로 읽는 더 큰 신경망입니다.",
                          "표본이 800여 개뿐이라 커져도 얻는 게 적습니다."),
    "cnn_1d": Spec("1D-CNN (시간 5칸)", "CNN", "seq",
                   "최근 10초 묶음 5개(50초)를 시간 방향으로 훑는 합성곱으로 읽어 위치를 계산합니다.",
                   "신호의 시간 흐름에서 패턴을 찾습니다."),
    "cnn_grid": Spec("격자 CNN (비콘 지도)", "CNN", "grid",
                     "방을 1m 격자 그림으로 만들고, 비콘이 있는 칸에 신호를 올려놓은 뒤 2D 합성곱으로 읽습니다.",
                     "비콘이 놓인 위치 관계를 구조로 알려 줍니다."),
    "gru": Spec("GRU (시간 5칸)", "RNN", "seq",
                "최근 5개 묶음을 시간 순서대로 읽으며 기억을 갱신하고, 마지막 기억으로 위치를 계산합니다.",
                "순환 신경망 중 가벼운 쪽입니다."),
    "lstm": Spec("LSTM (시간 5칸)", "RNN", "seq",
                 "GRU와 같은 방식이지만 기억 장치가 더 복잡한 순환 신경망입니다.",
                 "표본이 적으면 GRU와 비슷하거나 약간 나쁩니다."),
    "extra_trees": Spec("ExtraTrees", "트리", "sklearn",
                        "무작위로 자른 결정 트리 300개의 평균으로 위치를 계산합니다.",
                        "신호 범위가 학습 때와 다르면 가까운 학습 표본으로 몰립니다."),
    "random_forest": Spec("RandomForest", "트리", "sklearn",
                          "표본을 다시 뽑아 만든 결정 트리 300개의 평균입니다.",
                          "ExtraTrees보다 학습 표본에 더 붙습니다."),
    "gradient_boosting": Spec("GradientBoosting", "트리", "sklearn",
                              "작은 트리를 하나씩 더해 앞의 오차를 고쳐 가는 방식입니다. x와 y를 따로 학습합니다.",
                              "트리 계열 중 가장 좋은 편입니다."),
    "knn": Spec("kNN", "거리 기반", "sklearn",
                "신호 모양이 가장 비슷한 학습 표본 10개의 위치를, 가까울수록 크게 반영해 평균합니다.",
                "지문 방식(fingerprint)과 같은 생각입니다."),
    "svr": Spec("SVR", "커널", "sklearn",
                "신호를 커널로 높은 차원에 올려 부드러운 곡면으로 위치를 맞춥니다. x와 y를 따로 학습합니다.",
                "표본이 적을 때 안정적이지만 날카로운 변화는 놓칩니다."),
    "gaussian_process": Spec("가우시안 프로세스", "커널", "sklearn",
                             "학습 표본과의 닮음(커널)으로 위치와 불확실성을 함께 계산합니다.",
                             "학습 때 못 본 신호에서는 평균 위치로 되돌아가는 성질이 있습니다."),
    "logistic_class": Spec("로지스틱 분류 (좌표 칸, 확률 평균)", "분류", "classifier",
                           "학습한 좌표 하나하나를 '칸'으로 보고 어느 칸일 확률을 구한 뒤, 확률로 가중한 위치를 답합니다.",
                           "학습 때 가본 칸 사이에서만 답할 수 있어 새 좌표에는 불리합니다."),
    "knn_class": Spec("kNN 분류 (좌표 칸, 확률 평균)", "분류", "classifier",
                      "신호가 비슷한 학습 표본 10개가 어느 칸인지 투표한 비율로 가중한 위치를 답합니다.",
                      "칸이 정해져 있어 구역 맞히기에는 맞지만 칸 사이는 놓칩니다."),
}
BY_NAME = {spec.name: key for key, spec in SPECS.items()}


class TemporalCNN(nn.Module):
    """시간 방향으로 훑는 1D 합성곱: [배치, 시간 5, 특징 12] → 가장 강한 반응만 모아 위치 2개."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(12, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 32, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(32 + 2, 32), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(32, 2))

    def forward(self, seq, pos):
        return self.head(torch.cat([self.conv(seq.transpose(1, 2)).max(dim=2).values, pos], dim=1))


class Recurrent(nn.Module):
    """시간 순서대로 읽는 순환 신경망(GRU 또는 LSTM): 마지막 시점의 기억으로 위치 2개."""

    def __init__(self, kind: str):
        super().__init__()
        self.rnn = (nn.GRU if kind == "GRU" else nn.LSTM)(12, 48, batch_first=True)
        self.head = nn.Sequential(nn.Linear(48 + 2, 32), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(32, 2))

    def forward(self, seq, pos):
        return self.head(torch.cat([self.rnn(seq)[0][:, -1], pos], dim=1))


class GridCNN(nn.Module):
    """방 지도 위에 신호를 올려놓고 2D 합성곱으로 읽는 모델: [배치, 채널 2, 9, 8]."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                                  nn.AdaptiveMaxPool2d((3, 3)), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32 * 9 + 2, 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, 2))

    def forward(self, image, pos):
        return self.head(torch.cat([self.conv(image), pos], dim=1))


def build_estimator(model_id: str):
    """scikit-learn 모델의 학습 전 상태. 시험(model_zoo.py)과 저장(train_zoo.py)이 같은 설정을 씁니다."""
    return {
        "extra_trees": lambda: ExtraTreesRegressor(300, min_samples_leaf=2, random_state=0),
        "random_forest": lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0),
        "gradient_boosting": lambda: MultiOutputRegressor(GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(10, weights="distance")),
        "svr": lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(C=10, epsilon=0.1))),
        "gaussian_process": lambda: make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel(1.0) * RBF(3.0) + WhiteKernel(0.5), normalize_y=True, random_state=0)),
        "logistic_class": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=3.0, max_iter=3000)),
        "knn_class": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(10, weights="distance")),
    }[model_id]()


def fit_estimator(model_id: str, features: np.ndarray, coords: np.ndarray):
    """(학습한 모델, 칸 좌표). 분류 모델은 학습한 좌표 하나하나를 칸으로 보고, 회귀 모델은 칸 좌표가 없음(None)."""
    estimator = build_estimator(model_id)
    if SPECS[model_id].kind == "classifier":
        cells, labels = np.unique(coords, axis=0, return_inverse=True)
        return estimator.fit(features, labels.ravel()), cells.astype(np.float32)
    return estimator.fit(features, coords), None


def make_net(model_id: str) -> nn.Module:
    """모델 id에 맞는 빈 신경망."""
    return {"dnn_64_32": lambda: SimpleDNN(14), "dnn_128_64_32": lambda: SimpleDNN(14, (128, 64, 32)),
            "cnn_1d": TemporalCNN, "cnn_grid": GridCNN,
            "gru": lambda: Recurrent("GRU"), "lstm": lambda: Recurrent("LSTM")}[model_id]()


@dataclass
class Inputs:
    """한 번의 예측에 필요한 입력 모음. 모든 모델이 같은 묶음(윈도)에서 출발합니다."""
    smooth: np.ndarray     # [n, 14] 평탄화한 특징 + 거리식 위치
    seq: np.ndarray        # [n, 5, 12] 최근 5개 묶음의 원래 특징 (앞이 모자라면 0 = 안 잡힘)
    images: np.ndarray     # [n, 2, 9, 8] 비콘 지도
    times: list            # [(수집자, 시각)]

    def __len__(self):
        return len(self.smooth)

    def take(self, index) -> "Inputs":
        """고른 묶음만 남긴 새 입력."""
        index = np.atleast_1d(np.asarray(index))
        return Inputs(self.smooth[index], self.seq[index], self.images[index], [self.times[i] for i in index])


def sequences(features: np.ndarray, series: np.ndarray, steps: int = STEPS) -> np.ndarray:
    """묶음 순서대로 [n, steps, 12]: 같은 구간(series 값이 같은) 안의 앞쪽 steps개 묶음. 모자란 앞부분은 0."""
    seq = np.zeros((len(features), steps, features.shape[1]), dtype=np.float32)
    for j in range(len(features)):
        for s in range(steps):
            i = j - steps + 1 + s
            if i >= 0 and series[i] == series[j]:
                seq[j, s] = features[i]
    return seq


def grid_images(smooth: np.ndarray) -> np.ndarray:
    """비콘 6개의 신호를 방 지도(격자) 위 비콘 자리에 놓은 2채널 그림: [신호 세기, 잡혔는지]."""
    n = len(pre.BEACONS)
    images = np.zeros((len(smooth), 2, *GRID), dtype=np.float32)
    for b, name in enumerate(pre.BEACONS):
        row = min(max(int(round(pre.BEACON_CONFIG[name]["y"])), 0), GRID[0] - 1)
        col = min(max(int(round(pre.BEACON_CONFIG[name]["x"])), 0), GRID[1] - 1)
        images[:, 0, row, col] = smooth[:, b]
        images[:, 1, row, col] = smooth[:, n + b]
    return images


def make_inputs(rows: list[tuple], agg: str | None = None, smooth: str | None = None, mode: str | None = None) -> Inputs:
    """수집 기록 (시각, 비콘, 신호, 수집자) → 모든 모델이 쓰는 입력. 실시간과 같이 앞쪽 표본만 씁니다. mode는 pre.MODES의 이름."""
    from predict import window_features
    m = pre.mode_settings(mode)
    features, times, segments = window_features(rows, agg, m["window_sec"], m["ma_size"])
    if not times:
        return Inputs(np.zeros((0, 14), np.float32), np.zeros((0, m["ma_size"], 12), np.float32), np.zeros((0, 2, *GRID), np.float32), [])
    smoothed = pre.add_position(pre.moving_average(features, segments, smooth, m["ma_size"]))
    return Inputs(smoothed, sequences(features, segments[:, 0], m["ma_size"]), grid_images(smoothed), times)


def complete_windows(rows: list[tuple], window_sec: int, now: datetime | None = None) -> list[tuple]:
    """실시간용: 아직 다 안 찬 마지막 묶음의 기록을 뺍니다.

    묶음은 시계 기준 window_sec초 단위로 나뉘는데, 진행 중인 묶음은 표본이 몇 개뿐이라 비콘별 최댓값이 낮게 나오고 안 잡힌 비콘도 생깁니다.
    그 묶음으로 위치를 구하면 4초마다 움직이는 거리가 0.34 m로 끝난 묶음만 쓸 때(0.18 m)의 두 배였습니다. (시계 기준으로는 최대 window_sec초 늦어짐)"""
    cutoff = ((now or datetime.now()).timestamp() // window_sec) * window_sec
    return [row for row in rows if row[0].timestamp() < cutoff]


def values_inputs(values: dict[str, float], mode: str | None = None) -> Inputs:
    """비콘별 신호 값 하나씩 {"AE:C3": -61, ...} → 묶음 1개짜리 입력. 값이 없는 비콘은 안 잡힌 것으로 봅니다.
    시간 모델은 같은 묶음을 평탄화 개수만큼 되풀이해 읽습니다 (가만히 서 있는 경우)."""
    row = [((values[b] if b in values and values[b] is not None else pre.MISSING) - pre.MISSING) / 100.0 for b in pre.BEACONS]
    row += [float(b in values and values[b] is not None) for b in pre.BEACONS]
    features = np.array([row], dtype=np.float32)
    smoothed = pre.add_position(features)
    steps = pre.mode_settings(mode)["ma_size"]
    return Inputs(smoothed, np.repeat(features[:, None, :], steps, axis=1), grid_images(smoothed), [("입력", datetime.now())])


def labelled_inputs(mode: str | None = None) -> tuple[Inputs, np.ndarray]:
    """학습 데이터의 모든 묶음과 정답 좌표 [n, 2]. 시험·샘플 뽑기에 씁니다. times에는 (수집자, 묶음 번호)가 들어갑니다."""
    m = pre.mode_settings(mode)
    features, keys = pre.window_table(pre.load_rows()[0], window_sec=m["window_sec"])
    coords = np.array([key[:2] for key in keys], dtype=np.float32)
    series = {k: i for i, k in enumerate(sorted({key[:3] for key in keys}))}
    sid = np.array([series[key[:3]] for key in keys], dtype=np.float32)
    smoothed = pre.add_position(pre.moving_average(features, np.column_stack([sid, sid]), None, m["ma_size"]))
    return Inputs(smoothed, sequences(features, sid, m["ma_size"]), grid_images(smoothed), [(key[2], key[3]) for key in keys]), coords


def walk_inputs(a: tuple, b: tuple, mode: str | None = None, before: int = 6, after: int = 12) -> tuple[Inputs, np.ndarray]:
    """A 자리에서 B 자리로 옮겨 가는 흉내: A 자리의 마지막 묶음 before개 뒤에 B 자리의 처음 묶음 after개를 이어 붙입니다.
    (입력, 묶음마다의 진짜 위치 [n, 2]). 평탄화는 실시간처럼 앞쪽 묶음만 써서 한 줄로 이어서 합니다.
    걸어서 움직인 기록이 아니라 자리를 바꿔 이은 것이라 실제보다 단순합니다."""
    m = pre.mode_settings(mode)
    features, keys = pre.window_table(pre.load_rows()[0], window_sec=m["window_sec"])
    coords = np.array([key[:2] for key in keys], dtype=np.float32)

    def first_series(point):  # 그 좌표의 첫 수집자 한 줄만 (좌표·수집자·시각 순으로 이미 정렬되어 있음)
        index = np.flatnonzero((coords == np.array(point, dtype=np.float32)).all(axis=1))
        scanner = keys[index[0]][2]
        return np.array([i for i in index if keys[i][2] == scanner])

    start, end = first_series(a)[-before:], first_series(b)[:after]
    stream = features[np.concatenate([start, end])]
    truth = np.vstack([coords[start], coords[end]])
    series = np.zeros((len(stream), 2), dtype=np.float32)
    smoothed = pre.add_position(pre.moving_average(stream, series, None, m["ma_size"]))
    times = [("걷기", i) for i in range(len(stream))]
    return Inputs(smoothed, sequences(stream, series[:, 0], m["ma_size"]), grid_images(smoothed), times), truth


# ---------- 저장과 불러오기: 모델마다 폴더 하나 (데이터 종류 / 모드 / 모델 id) ----------

DATA = {"mine": "내 데이터", "combined": "통합 데이터"}   # 학습에 쓴 데이터. 서로 다른 폴더에 따로 저장하고 섞지 않습니다.
DEFAULT_DATA = "mine"


def model_dir(model_id: str, mode: str | None = None, data: str = DEFAULT_DATA):
    return ZOO / data / (mode or pre.DEFAULT_MODE) / model_id


def read_meta(model_id: str, mode: str | None = None, data: str = DEFAULT_DATA) -> dict | None:
    path = model_dir(model_id, mode, data) / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def available(mode: str | None = None, data: str = DEFAULT_DATA) -> list[str]:
    """학습이 끝나 저장된 모델 id (SPECS 순서). 파일이 모자란 모델은 뺍니다."""
    def complete(model_id: str) -> bool:
        meta = read_meta(model_id, mode, data)
        if meta is None:
            return False
        needed = "model.pt" if SPECS[model_id].kind in ("dnn", "seq", "grid") else "fit.npz"
        return (model_dir(model_id, mode, data) / needed).exists()
    return [m for m in SPECS if complete(m)]


def save_net(model_id: str, members: list[tuple], meta: dict, mode: str | None = None, data: str = DEFAULT_DATA):
    """members = [(학습한 신경망, 좌표 평균, 좌표 표준편차), ...]"""
    folder = model_dir(model_id, mode, data)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"members": [{"state_dict": net.state_dict(), "coord_mean": np.asarray(mean).tolist(), "coord_std": np.asarray(std).tolist()}
                            for net, mean, std in members]}, folder / "model.pt")
    write_meta(model_id, meta, mode, data)


def save_sklearn(model_id: str, features: np.ndarray, coords: np.ndarray, meta: dict, mode: str | None = None, data: str = DEFAULT_DATA):
    """학습 데이터를 모델 폴더에 저장합니다. 불러올 때 같은 설정(random_state 고정)으로 다시 학습하므로 결과가 같습니다."""
    folder = model_dir(model_id, mode, data)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "fit.npz", features=features.astype(np.float32), coords=coords.astype(np.float32))
    write_meta(model_id, meta, mode, data)


def write_meta(model_id: str, meta: dict, mode: str | None = None, data: str = DEFAULT_DATA):
    spec, mode = SPECS[model_id], mode or pre.DEFAULT_MODE
    meta = {"id": model_id, "mode": mode, "data_kind": data, "name": spec.name, "family": spec.family, "kind": spec.kind, "how": spec.how,
            **pre.mode_settings(mode), **meta, "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    (model_dir(model_id, mode, data) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


class Loaded:
    """불러 놓은 모델 하나. predict(입력) → [n, 2] 방 안으로 자른 위치 (모델 단독 답)."""

    def __init__(self, model_id: str, mode: str | None = None, data: str = DEFAULT_DATA):
        self.id, self.mode, self.data, self.spec = model_id, mode or pre.DEFAULT_MODE, data, SPECS[model_id]
        self.meta = read_meta(model_id, mode, data)
        if self.meta is None:
            raise FileNotFoundError(f"{model_id} 모델이 아직 학습되지 않았습니다 (python train_zoo.py)")
        folder = model_dir(model_id, mode, data)
        self.members, self.estimator, self.class_coords = [], None, None
        if self.spec.kind in ("dnn", "seq", "grid"):
            for member in torch.load(folder / "model.pt", weights_only=True)["members"]:
                net = make_net(model_id)
                net.load_state_dict(member["state_dict"])
                net.eval()
                self.members.append((net, np.array(member["coord_mean"]), np.array(member["coord_std"])))
        else:
            with np.load(folder / "fit.npz") as data_file:  # allow_pickle 안 씀: 숫자 배열만 읽음
                self.estimator, self.class_coords = fit_estimator(model_id, data_file["features"], data_file["coords"])

    def raw(self, inp: Inputs) -> np.ndarray:
        kind = self.spec.kind
        if kind == "sklearn":
            return np.asarray(self.estimator.predict(inp.smooth))
        if kind == "classifier":
            return self.estimator.predict_proba(inp.smooth) @ self.class_coords
        pos = torch.from_numpy(inp.smooth[:, 12:14])
        guesses = []
        with torch.no_grad():
            for net, mean, std in self.members:
                if kind == "dnn":
                    out = net(torch.from_numpy(inp.smooth))
                else:
                    out = net(torch.from_numpy(inp.seq if kind == "seq" else inp.images), pos)
                guesses.append(out.numpy() * std + mean)
        return np.mean(guesses, axis=0)

    def predict(self, inp: Inputs) -> np.ndarray:
        return np.clip(self.raw(inp), 0, ROOM) if len(inp) else np.zeros((0, 2))


def served(model_answer: np.ndarray, inp: Inputs) -> np.ndarray:
    """서비스와 같은 방식: 모델 답과 거리 모델 답을 반씩 섞어 방 안으로 자름. (모델끼리 섞는 게 아니라 거리 모델과만 섞음)"""
    if not len(inp):
        return model_answer
    return np.clip((model_answer + pre.distance_guess(inp.smooth)) / 2, 0, ROOM)
