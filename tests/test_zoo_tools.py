"""모델 모음(zoo), 추적 필터, 학습 데모, 비콘 고정 위치 시험. torch가 있는 환경(student_study/.venv)에서 실행."""
import ast
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "model1_simple_dnn"), str(ROOT / "src" / "beacon")]

import preprocess as pre  # noqa: E402
import tracker  # noqa: E402
import train_demo  # noqa: E402
import zoo  # noqa: E402
from model import SimpleDNN  # noqa: E402


# ---------- 비콘 위치는 비콘 파일의 값 그대로 ----------
def test_beacon_positions_are_the_file_values():
    """앱과 학습이 쓰는 비콘 위치가 src/beacon/beacon.py의 값과 같아야 합니다. (데이터로 다시 맞춘 값을 쓰지 않음)"""
    tree = ast.parse((ROOT / "src" / "beacon" / "beacon.py").read_text(encoding="utf-8"))
    table = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "BEACONS")
    assert set(table) == set(pre.BEACONS)
    for name, spec in table.items():
        for key in ("x", "y", "n", "p1m"):
            assert pre.BEACON_CONFIG[name][key] == spec[key]


# ---------- 추적 필터 ----------
def test_tracker_first_value_passes_through():
    track = tracker.Tracker()
    position, jumped = track.update((3, 4))
    assert position.tolist() == [3, 4] and not jumped


def test_tracker_ignores_a_single_outlier():
    track = tracker.Tracker()
    for _ in range(5):
        track.update((3, 4))
    position, jumped = track.update((3, 4 + 6))
    assert jumped and np.linalg.norm(position - [3, 4]) < 1.0  # 튄 값을 거의 따라가지 않음
    position, jumped = track.update((3, 4))
    assert not jumped and np.linalg.norm(position - [3, 4]) < 1.0


def test_tracker_follows_a_real_move():
    """계속 같은 자리에서 값이 나오면 새 자리로 인정합니다. (max_suspect + 1번 안에 따라가기 시작)"""
    track = tracker.Tracker()
    for _ in range(3):
        track.update((1, 1))
    moved = [track.update((6, 7))[0] for _ in range(tracker.MAX_SUSPECT + 3)]
    assert np.linalg.norm(moved[-1] - [6, 7]) < 1.0
    assert np.linalg.norm(moved[tracker.MAX_SUSPECT] - [6, 7]) < np.linalg.norm(moved[0] - [6, 7])


def test_smooth_track_shapes_and_flags():
    points = np.array([[2, 2]] * 6 + [[2, 9]] + [[2, 2]] * 3, dtype=float)
    smooth, flagged = tracker.smooth_track(points)
    assert smooth.shape == (10, 2) and flagged.shape == (10,)
    assert flagged[6] and flagged.sum() == 1
    assert tracker.smooth_track(np.zeros((0, 2)))[0].shape == (0, 2)


# ---------- 끝난 묶음만 쓰기 ----------
def test_complete_windows_drops_the_running_window():
    base = datetime(2026, 1, 1, 9, 0, 0)
    rows = [(base + timedelta(seconds=s), "AE:C3", -60, "live") for s in range(0, 27)]
    kept = zoo.complete_windows(rows, 10, now=base + timedelta(seconds=26))
    assert kept and max(r[0] for r in kept) < base + timedelta(seconds=20)  # 20~26초는 아직 진행 중인 묶음
    assert len(zoo.complete_windows(rows, 10, now=base + timedelta(seconds=5))) == 0


# ---------- 학습 데모 ----------
def small_problem(seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(rng.uniform(0, 7, (10, 2)).astype(np.float32), 6, axis=0)
    x = np.zeros((len(y), 14), dtype=np.float32)
    x[:, :6] = 0.4 + 0.05 * rng.standard_normal((len(y), 6))
    x[:, 6:12] = 1.0
    x[:, 12:14] = y / 8.0
    return x, y


def test_demo_training_reports_every_epoch():
    x, y = small_problem()
    events = list(train_demo.train_with_history(x, y, x[:6], y[:6], epochs=3))
    assert [e["epoch"] for e in events[:-1]] == [1, 2, 3]
    assert events[-1]["done"] and {"model", "mean", "std", "best_epoch"} <= set(events[-1])
    assert all(np.isfinite(e["train_m"]) and np.isfinite(e["val_m"]) for e in events[:-1])


def test_demo_early_stop_waits_for_the_minimum_epochs():
    x, y = small_problem()
    events = list(train_demo.train_with_history(x, y, x[:6], y[:6], epochs=60, patience=1))
    assert train_demo.MIN_EPOCHS <= len(events) - 1 <= 60
    assert events[-1]["best_epoch"] <= len(events) - 1


def test_split_pool_keeps_validation_coordinates_apart():
    x, y = small_problem()
    train_x, train_y, val_x, val_y = train_demo.split_pool(x, y, n_val=3)
    assert len(val_y) == 18  # 좌표 3곳 x 묶음 6개
    train_points, val_points = {tuple(p) for p in train_y}, {tuple(p) for p in val_y}
    assert not train_points & val_points


@pytest.mark.parametrize("train, val, expected", [(2.05, 2.48, "과소적합"), (1.25, 1.96, "적정"), (0.9, 2.0, "과적합")])
def test_diagnose_judges_the_known_curve_points(train, val, expected):
    history = [{"epoch": i, "train_m": train, "val_m": val} for i in range(1, 41)]
    assert train_demo.diagnose(history)[0] == expected


def test_diagnose_flags_a_rising_validation_curve():
    history = [{"epoch": i, "train_m": 1.2 - i * 0.004, "val_m": 1.9 + max(0, i - 30) * 0.01} for i in range(1, 61)]
    assert train_demo.diagnose(history)[0] == "과적합"


# ---------- 모델 저장: 내 데이터와 통합 데이터는 따로 ----------
def test_models_trained_on_different_data_stay_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo, "ZOO", tmp_path / "zoo")
    net = SimpleDNN(14)
    zoo.save_net("dnn_64_32", [(net, np.zeros(2), np.ones(2))], {"cv": 1.7}, "balanced", "mine")
    assert zoo.available("balanced", "mine") == ["dnn_64_32"]
    assert zoo.available("balanced", "combined") == []  # 다른 종류에는 보이지 않음
    zoo.save_net("dnn_64_32", [(net, np.zeros(2), np.ones(2))], {"cv": 1.8}, "balanced", "combined")
    assert zoo.read_meta("dnn_64_32", "balanced", "mine")["cv"] == 1.7
    assert zoo.read_meta("dnn_64_32", "balanced", "combined")["cv"] == 1.8
    assert zoo.read_meta("dnn_64_32", "balanced", "combined")["data_kind"] == "combined"
    answer = zoo.Loaded("dnn_64_32", "balanced", "mine").predict(zoo.values_inputs({"AE:C3": -60, "B3:7D": -55}, "balanced"))
    assert answer.shape == (1, 2) and (answer >= 0).all() and (answer <= zoo.ROOM).all()


def test_a_half_saved_model_is_not_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo, "ZOO", tmp_path / "zoo")
    folder = zoo.model_dir("dnn_64_32", "balanced", "mine")
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text("{}", encoding="utf-8")  # 모델 파일 없이 설명만 있는 경우
    assert zoo.available("balanced", "mine") == []


def test_saved_models_carry_no_collector_names():
    """저장된 모델 설명에 수집자 이름이 들어가지 않았는지. (수집자는 숫자로만)"""
    metas = list((zoo.ZOO).glob("*/*/*/meta.json"))
    if not metas:
        pytest.skip("저장된 모델이 없음")
    for path in metas:
        meta = path.read_text(encoding="utf-8")
        assert "scanner" not in meta.lower()
