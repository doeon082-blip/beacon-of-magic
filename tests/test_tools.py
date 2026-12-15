"""데이터 검사·통합, 예측, 배포 묶음 테스트. torch가 있는 환경(student_study/.venv)에서 실행."""
import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "model1_simple_dnn")]

import datatools  # noqa: E402
import make_deploy  # noqa: E402
import predict  # noqa: E402
import preprocess as pre  # noqa: E402


def sample(scanner="team2", seconds=30, rssi=-55, x=1.0, y=1.0):
    start = datetime(2026, 1, 2, 9)
    return [[(start + timedelta(seconds=s)).strftime("%Y-%m-%d %H:%M:%S"), scanner, b, rssi, x, y]
            for s in range(seconds) for b in datatools.BEACON_IDS]


def write(path, rows, columns=datatools.COLUMNS):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def records(rows):
    return [dict(zip(datatools.COLUMNS, row)) for row in rows]


def test_missing_column_is_rejected(tmp_path):
    write(tmp_path / "a.csv", [["t", "s", "b"]], ["timestamp", "scanner_id", "beacon_id"])
    errors, _, _ = datatools.inspect(tmp_path / "a.csv", tmp_path / "train")
    assert errors


def test_coordinates_outside_room_are_rejected(tmp_path):
    write(tmp_path / "a.csv", sample(x=9.0))
    errors, _, _ = datatools.inspect(tmp_path / "a.csv", tmp_path / "train")
    assert any("방 밖" in e for e in errors)


def test_a_few_bad_rows_are_only_dropped(tmp_path):
    rows = sample()
    rows[0][3] = -120
    write(tmp_path / "a.csv", rows)
    errors, _, read = datatools.inspect(tmp_path / "a.csv", tmp_path / "train")
    assert not errors and len(read) == len(rows) - 1


def test_import_copies_each_file_once(tmp_path):
    inbox, train = tmp_path / "inbox", tmp_path / "train"
    write(inbox / "a.csv", sample())
    assert datatools.run_import(False, inbox, train) == 0 and not list(train.glob("*.csv"))
    assert datatools.run_import(True, inbox, train) == 1
    assert datatools.run_import(True, inbox, train) == 0


def test_different_signal_level_is_warned(tmp_path):
    write(tmp_path / "train" / "old.csv", sample(rssi=-50))
    write(tmp_path / "new.csv", sample(scanner="team3", rssi=-65))
    errors, warnings, _ = datatools.inspect(tmp_path / "new.csv", tmp_path / "train")
    assert not errors and any("dB" in w for w in warnings)


def test_merge_puts_one_second_on_one_line(tmp_path):
    write(tmp_path / "train" / "a.csv", sample(seconds=5))
    assert datatools.merge(tmp_path / "train", tmp_path / "merged") == (5, 1)


def test_prediction_ignores_coordinates_and_future():
    early, _ = predict.make_inputs(predict.parse_records(records(sample(seconds=30))))
    other, _ = predict.make_inputs(predict.parse_records(records(sample(seconds=60, x=5.0, y=5.0))))
    assert (early == other[: len(early)]).all()


def test_old_models_keep_their_original_preprocessing():
    assert predict.settings({}) == {"agg": "median", "smooth": "mean", "window_sec": 10, "ma_size": 5}  # 방식이 저장되지 않은 옛 모델
    saved = {"agg": "max", "smooth": "max", "window_sec": 5, "ma_size": 4}  # 빠름 모드로 학습한 모델
    assert predict.settings(saved) == saved


def test_speed_modes_change_window_length_and_smoothing():
    rows = predict.parse_records(records(sample(seconds=60)))
    accurate, _ = predict.make_inputs(rows, **pre.mode_settings("accurate"))
    fast, _ = predict.make_inputs(rows, **pre.mode_settings("fast"))
    assert len(fast) > len(accurate)                                     # 5초 묶음이라 윈도가 약 2배
    assert pre.mode_settings(None) == pre.mode_settings(pre.DEFAULT_MODE)
    assert {m["window_sec"] * m["ma_size"] for m in pre.MODES.values()} == {50, 30, 20}  # 평탄화 구간 50·30·20초


def test_inputs_accept_both_preprocessing_settings():
    rows = predict.parse_records(records(sample(seconds=60)))
    new, _ = predict.make_inputs(rows, agg="max", smooth="max")
    old, _ = predict.make_inputs(rows, agg="median", smooth="mean")
    assert new.shape == old.shape


def test_predictions_stay_inside_room():
    if not predict.FULL_MODEL.exists():
        pytest.skip("train_full.py를 먼저 실행")
    features, times = predict.make_inputs(predict.parse_records(records(sample(seconds=60))))
    guess = predict.predict(features, predict.load_model()[1])
    assert guess.shape == (len(times), 2)
    assert (guess >= 0).all() and (guess <= [datatools.ROOM_W, datatools.ROOM_H]).all()


def test_deploy_bundle_hides_names(tmp_path):
    if not predict.FULL_MODEL.exists():
        pytest.skip("train_full.py를 먼저 실행")
    make_deploy.build(tmp_path / "deploy")
    names = {r["scanner_id"] for r in datatools.load_folder(datatools.TRAIN_DIR)}
    files = list((tmp_path / "deploy" / "train_data").glob("*.csv"))
    assert files and all(f.name.startswith("data_") for f in files)
    assert not any(name in f.read_text(encoding="utf-8-sig") for f in files for name in names)
