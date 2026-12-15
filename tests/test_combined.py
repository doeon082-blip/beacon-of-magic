"""통합 데이터 학습(combined.py) 테스트: 균형 맞추기, 기기 보정, 수집자별 평탄화, 모델 파일에 이름이 남지 않는지."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model1_simple_dnn"))

import combined  # noqa: E402
import preprocess as pre  # noqa: E402

START = datetime(2026, 1, 3, 9, 0, 0)


def frame(scanner, point, seconds, rssi):
    rows = [((START + timedelta(seconds=s)).strftime("%Y-%m-%d %H:%M:%S"), scanner, b, rssi, *point)
            for s in range(seconds) for b in pre.BEACONS]
    return pd.DataFrame(rows, columns=["timestamp", "scanner_id", "beacon_id", "rssi", "x", "y"])


def test_cap_keeps_every_collector_and_small_points():
    coords = np.array([[1, 1]] * 100 + [[2, 2]] * 10, dtype=np.float32)
    scanners = np.array(["a"] * 70 + ["b"] * 30 + ["a"] * 10)
    kept = combined.cap_per_coordinate(coords, scanners, 40)
    first = kept[kept < 100]
    assert len(first) == 40 and (kept >= 100).sum() == 10  # 많은 좌표는 40개로, 적은 좌표는 그대로
    assert (scanners[first] == "b").sum() == 20            # 수집자 둘이 반반씩
    assert list(kept) == sorted(kept)


def test_device_offset_is_recovered():
    mine = pd.concat([frame(combined.MINE, p, 5, -50.0) for p in [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]])
    weaker = pd.concat([frame("phone-b", p, 5, -60.0) for p in [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]])
    few = frame("phone-c", (1.0, 1.0), 5, -70.0)  # 겹치는 쌍이 MIN_PAIRS보다 적음
    offsets = combined.device_offsets(pd.concat([mine, weaker, few]))
    assert offsets["phone-b"] == pytest.approx(-10.0)
    assert "phone-c" not in offsets


def test_device_offset_can_skip_one_point():
    points = [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
    both = pd.concat([frame(who, p, 5, rssi) for who, rssi in ((combined.MINE, -50.0), ("phone-b", -60.0)) for p in points])
    assert combined.device_fit(both)["phone-b"]["pairs"] == 18                          # 좌표 3곳 x 비콘 6개
    assert combined.device_fit(both, exclude=(3.0, 3.0))["phone-b"]["pairs"] == 12      # 빼 둔 좌표의 쌍은 계산에 안 쓰임


def test_smoothing_does_not_mix_collectors_at_one_point():
    both = pd.concat([frame("a", (1.0, 1.0), 60, -40.0), frame("b", (1.0, 1.0), 60, -80.0)])
    x, coords, scanners = combined.build_windows(both, {})
    assert np.allclose(x[scanners == "a", 0], 0.6) and np.allclose(x[scanners == "b", 0], 0.2)


def test_offsets_are_added_back_before_windowing():
    weak = frame("phone-b", (1.0, 1.0), 20, -60.0)
    x, _, _ = combined.build_windows(weak, {"phone-b": (1.0, 10.0)})
    assert np.allclose(x[:, 0], 0.5)  # -60 + 10 = -50


@pytest.mark.skipif(not combined.TOTAL.exists(), reason="all_data 통합본이 없음")
def test_clean_total_has_only_usable_rows():
    df, steps = combined.load_clean(False)
    assert df.rssi.between(*pre.RSSI_RANGE).all()
    assert df.x.between(0, 7).all() and df.y.between(0, 8).all()
    assert not df.scanner_id.isin(combined.QUARANTINE).any()
    assert not df.duplicated(["timestamp", "scanner_id", "beacon_id", "x", "y", "rssi"]).any()
    assert [n for _, n in steps] == sorted((n for _, n in steps), reverse=True)  # 단계마다 행이 줄기만 함


@pytest.mark.skipif(not combined.TOTAL.exists() or not combined.RECHECK, reason="all_data 통합본이나 수집자 설정(collectors_local.json)이 없음")
def test_quarantine_can_be_released_one_collector_at_a_time():
    everyone = set(combined.load_clean(True)[0].scanner_id)
    default = set(combined.load_clean(False)[0].scanner_id)
    others = tuple(name for name in combined.QUARANTINE if name != combined.RECHECK)
    partly = set(combined.load_clean(others)[0].scanner_id)
    assert not default & set(combined.QUARANTINE)                  # 기본: 의심 수집자는 모두 빠짐
    assert partly == default | ({combined.RECHECK} & everyone)  # 한 명만 풀면 그 한 명만 다시 들어옴
    assert not partly & set(others)


@pytest.mark.skipif(not combined.COMBINED_MODEL.exists() or not combined.TOTAL.exists(), reason="통합 모델이 없음")
def test_combined_model_file_has_no_collector_names():
    import torch
    saved = torch.load(combined.COMBINED_MODEL, weights_only=True)
    text = str({k: v for k, v in saved.items() if k != "members"})
    names = set(combined.load_clean(True)[0].scanner_id) - {combined.MINE}
    assert not [name for name in names if name in text]
    assert len(saved["members"]) == len(combined.kfold.SEEDS)
