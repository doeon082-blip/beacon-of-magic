"""수집 코드 테스트. bleak가 있는 환경(Beacon/.venv)에서 실행. 블루투스 장치는 쓰지 않음."""
import csv
import io
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from xml.dom import minidom

import pytest

pytest.importorskip("bleak")
SRC = Path(__file__).resolve().parents[1] / "src" / "beacon"
sys.path.insert(0, str(SRC))

import BeaconCollect as collect  # noqa: E402
import beacon  # noqa: E402
import beaconExcel  # noqa: E402
import beaconReport  # noqa: E402


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    """실제 폴더에 쓰지 않고, 소리와 음성을 끔."""
    monkeypatch.setattr(beaconReport, "REPORT_DIR", str(tmp_path / "report"))
    monkeypatch.setattr(beaconExcel, "EXCEL_PATH", str(tmp_path / "excel" / "data.xlsx"))
    monkeypatch.setattr(collect, "VOICE_ON", False)
    monkeypatch.setattr(collect, "SOUND_ON", False)
    collect.logging_active.clear()
    while not collect.log_queue.empty():
        collect.log_queue.get_nowait()


def advert(major, address="AA:BB:CC:DD:AE:C3", rssi=-60):
    payload = bytes([2, 21]) + bytes(16) + major.to_bytes(2, "big") + bytes(3)
    return SimpleNamespace(address=address), SimpleNamespace(manufacturer_data={0x004C: payload}, rssi=rssi)


def test_callback_keeps_only_our_beacons():
    collect.logging_active.set()
    collect.callback(*advert(1))
    collect.callback(*advert(40011, "AA:BB:CC:DD:00:00"))
    assert collect.log_queue.empty()
    collect.callback(*advert(40011))
    assert collect.log_queue.get_nowait()[1:3] == ("AE:C3", -60)


def test_beacon_lists_agree():
    assert sorted(collect.BEACON_LABELS) == sorted(beacon.BEACONS)


def test_beacons_are_inside_room():
    for name, b in beacon.BEACONS.items():
        assert 0 <= b["x"] <= beacon.ROOM_W and 0 <= b["y"] <= beacon.ROOM_H, name


def test_flush_writes_only_finished_seconds():
    out = io.StringIO()
    buckets = {("t1", "A", 1.0, 2.0): [-50, -51], ("t2", "A", 1.0, 2.0): [-60]}
    assert collect.flush_buckets(csv.writer(out), "s", buckets, "t2") == 1
    assert out.getvalue().strip() == "t1,s,A,-50.5,1.0,2.0"
    assert list(buckets) == [("t2", "A", 1.0, 2.0)]


def test_bluetooth_silent(monkeypatch):
    monkeypatch.setattr(collect, "last_advertisement", time.time())
    assert not collect.bluetooth_silent(time.time())
    assert collect.bluetooth_silent(time.time() + collect.BT_SILENT_SEC + 1)


def test_grade_is_c_when_a_beacon_is_missing():
    samples = {b: [(str(s), -50) for s in range(60)] for b in collect.BEACON_LABELS[1:]}
    assert collect.grade_round(samples) == "C"
    samples[collect.BEACON_LABELS[0]] = [(str(s), -50) for s in range(60)]
    assert collect.grade_round(samples) == "S"


def write_csv(folder, rows):
    folder.mkdir(exist_ok=True)
    with (folder / "a.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(beaconExcel.COLUMNS)
        w.writerows(rows)


def test_broken_rows_are_skipped(tmp_path):
    good = ["2026-01-01 00:00:00", "s", "AE:C3", -50, 1, 1]
    write_csv(tmp_path / "d", [good, ["깨진", "행"], ["2026-01-01 00:00:01", "s", "AE:C3", "", 1, 1]])
    assert len(beaconExcel.read_csv(str(tmp_path / "d" / "a.csv"))) == 1


def test_excel_is_valid_xml(tmp_path, monkeypatch):
    write_csv(tmp_path / "d", [["2026-01-01 00:00:00", "<&s>", "AE:C3", -50, 1, 1]])
    monkeypatch.setattr(beaconReport, "data_dirs", lambda _: [str(tmp_path / "d")])
    path = beaconExcel.make_excel(str(tmp_path / "d"))
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            minidom.parseString(z.read(name))


@pytest.mark.parametrize("path", sorted(SRC.glob("*.py")), ids=lambda p: p.name)
def test_every_file_compiles(path):
    compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")


@pytest.mark.parametrize("module", [
    "BeaconCollect", "beaconExcel", "beaconReport", "beaconSynthetic", "beaconKFold",
    "beaconScanCompare", "beaconScanner", "beaconVisualizer", "beaconPlot", "beaconPositioning",
])
def test_module_imports_when_run_from_its_folder(module):
    result = subprocess.run([sys.executable, "-B", "-c", f"import {module}"], cwd=SRC,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    assert result.returncode == 0, result.stderr.strip().splitlines()[-1]
