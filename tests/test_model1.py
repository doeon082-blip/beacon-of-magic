"""1번 모델 테스트. torch가 있는 환경(student_study/.venv)에서 실행."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model1_simple_dnn"))

import kfold  # noqa: E402
import preprocess as pre  # noqa: E402
from model import SimpleDNN  # noqa: E402

START = datetime(2026, 1, 1, 9, 0, 0)


def fake_rows(points, seconds=100):
    return [(START + timedelta(seconds=s), b, -50.0 - i, x, y)
            for x, y in points for s in range(seconds) for i, b in enumerate(pre.BEACONS)]


def real_data():
    rows, _ = pre.load_rows()
    if not rows:
        pytest.skip("수집 데이터가 없음")
    return pre.make_windows(rows)


def test_windows_shape_and_missing_flag():
    rows = [r for r in fake_rows([(1.0, 1.0)], 10) if r[1] != "3C:34"]
    features, coords = pre.make_windows(rows)
    assert features.shape == (1, 12)
    assert features[0, 0] == 0 and features[0, 6] == 0  # 안 잡힌 비콘
    assert features[0, 1] == pytest.approx(0.49) and features[0, 7] == 1
    assert coords.tolist() == [[1.0, 1.0]]


@pytest.mark.parametrize("smooth", ["mean", "max"])
def test_moving_average_skips_missing(smooth):
    features = np.zeros((2, 12), dtype=np.float32)
    features[0, 0], features[0, 6] = 0.5, 1
    out = pre.moving_average(features, np.ones((2, 2), dtype=np.float32), smooth)
    assert out[1, 0] == pytest.approx(0.5) and out[1, 6] == 1


def test_smoothing_max_vs_mean():
    features = np.zeros((2, 12), dtype=np.float32)
    features[:, 0], features[:, 6] = [0.5, 0.1], 1
    same_point = np.ones((2, 2), dtype=np.float32)
    assert pre.moving_average(features, same_point, "max")[1, 0] == pytest.approx(0.5)
    assert pre.moving_average(features, same_point, "mean")[1, 0] == pytest.approx(0.3)


def test_window_value_max_vs_median():
    rows = [(START + timedelta(seconds=s), "3C:34", rssi, 1.0, 1.0) for s, rssi in enumerate([-40, -80, -80])]
    assert pre.make_windows(rows, "max")[0][0, 0] == pytest.approx(0.6)       # -40
    assert pre.make_windows(rows, "median")[0][0, 0] == pytest.approx(0.2)    # -80


def test_moving_average_does_not_cross_coordinates():
    features = np.zeros((2, 12), dtype=np.float32)
    features[:, 0], features[:, 6] = [0.2, 0.8], 1
    out = pre.moving_average(features, np.array([[1, 1], [2, 2]], dtype=np.float32))
    assert out[:, 0].tolist() == pytest.approx([0.2, 0.8])


def test_add_position_stays_inside_room():
    features, _ = real_data()
    out = pre.add_position(features)
    assert out.shape == (len(features), 14)
    assert out[:, 12].min() >= 0 and out[:, 12].max() * 8 <= 7.0 + 1e-4
    assert out[:, 13].min() >= 0 and out[:, 13].max() * 8 <= 8.0 + 1e-4


def test_split_is_disjoint_and_stratified():
    features, coords = real_data()
    x_train, y_train, x_val, y_val = pre.split_train_val(features, coords)
    assert len(x_train) + len(x_val) == len(features)
    assert abs(len(x_val) / len(features) - 0.2) < 0.01
    assert {tuple(p) for p in y_train} == {tuple(p) for p in y_val}
    assert np.isfinite(x_train).all() and np.isfinite(x_val).all()


def test_validation_values_do_not_leak_into_training():
    features, coords = real_data()
    before = pre.split_train_val(features, coords)[0]
    labels, _ = pre.fold_ids(coords)
    from sklearn.model_selection import train_test_split
    _, val_index = train_test_split(np.arange(len(features)), test_size=pre.VAL_RATIO,
                                    stratify=labels, random_state=pre.SEED)
    changed = features.copy()
    changed[val_index, :6] = 0.9
    assert np.array_equal(before, pre.split_train_val(changed, coords)[0])


def test_balance_equalizes_zones():
    features, coords = real_data()
    _, balanced = pre.balance(features, coords)
    assert len(set(np.bincount(pre.zone_ids(balanced), minlength=4).tolist())) == 1


def test_training_is_reproducible():
    x = np.random.default_rng(0).random((64, 14), dtype=np.float32)
    y = np.random.default_rng(1).random((64, 2), dtype=np.float32) * 5
    a, b = (kfold.train(x, y, 3)[0].state_dict() for _ in range(2))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_model_can_learn_a_small_set():
    """작은 데이터를 외우지 못하면 학습 코드에 문제가 있는 것."""
    rng = np.random.default_rng(0)
    x = rng.random((32, 14), dtype=np.float32)
    y = x[:, :2] * 7
    model, mean, std = kfold.train(np.tile(x, (16, 1)), np.tile(y, (16, 1)), 0)
    assert kfold.position_errors(model, mean, std, x, y).mean() < 0.6


def test_saved_model_beats_center_guess():
    path = pre.OUTPUT / "model1_simple_dnn.pt"
    if not path.exists():
        pytest.skip("저장된 모델이 없음")
    saved = torch.load(path, weights_only=True)
    model = SimpleDNN()
    model.load_state_dict(saved["state_dict"])
    model.eval()
    features, coords = real_data()
    _, y_train, x_val, y_val = pre.split_train_val(features, coords)
    error = kfold.position_errors(model, np.array(saved["coord_mean"]), np.array(saved["coord_std"]), x_val, y_val)
    center = np.sqrt(((y_train.mean(axis=0) - y_val) ** 2).sum(axis=1))
    assert error.mean() < center.mean() * 0.75


def test_saved_model_matches_current_settings():
    path = pre.OUTPUT / "model1_simple_dnn.pt"
    if not path.exists():
        pytest.skip("저장된 모델이 없음")
    saved = torch.load(path, weights_only=True)
    assert saved["ma_size"] == pre.MA_SIZE
    assert saved.get("agg", pre.OLD_SETTINGS["agg"]) == pre.AGG, "묶는 방식이 바뀜: main.py로 다시 학습"
    assert saved.get("smooth", pre.OLD_SETTINGS["smooth"]) == pre.SMOOTH, "평탄화 방식이 바뀜: main.py로 다시 학습"
    assert saved["window_sec"] == pre.WINDOW_SEC
    assert saved["beacon_config"] == pre.BEACON_CONFIG, "beacon.py가 바뀜: main.py로 다시 학습"


@pytest.mark.xfail(strict=True, reason="알려진 문제: 표본이 1개뿐인 좌표가 있으면 stratify가 멈춤")
def test_split_with_single_sample_point():
    features, coords = pre.make_windows(fake_rows([(1.0, 1.0)], 100) + fake_rows([(2.0, 2.0)], 10))
    pre.split_train_val(features, coords)
