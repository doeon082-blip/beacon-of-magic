"""Streamlit 앱 시험: 모든 화면이 오류 없이 열리는지, 위치 탐색기가 실시간 신호로 위치를 내는지.
torch와 streamlit이 있는 환경(student_study/.venv)에서 실행합니다. 블루투스 수신기는 띄우지 않습니다."""
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("streamlit")
ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path[:0] = [str(APP), str(ROOT / "model1_simple_dnn"), str(ROOT)]
os.environ["BEACON_NO_BLUETOOTH"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

import zoo  # noqa: E402

PAGES = sorted(p.stem for p in (APP / "app_pages").glob("*.py"))


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=240).run()


def test_every_page_file_is_in_the_menu():
    menu = (APP / "streamlit_app.py").read_text(encoding="utf-8")
    assert [p for p in PAGES if f"app_pages/{p}.py" not in menu] == []


@pytest.mark.parametrize("page", PAGES)
def test_page_opens_without_error(app, page):
    app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.title) == 1  # 쪽마다 제목이 하나


def test_icon_names_are_real():
    icons = pytest.importorskip("streamlit.material_icon_names").ALL_MATERIAL_ICONS
    used = set()
    for path in [*APP.glob("*.py"), *(APP / "app_pages").glob("*.py")]:
        used |= set(re.findall(r":material/([a-z0-9_]+):", path.read_text(encoding="utf-8")))
    assert used and sorted(used - set(icons)) == []


def test_no_removed_wording_is_left():
    """이름을 바꾼 기능의 옛 말이 화면에 남지 않았는지."""
    text = "".join(p.read_text(encoding="utf-8") for p in [*APP.glob("*.py"), *(APP / "app_pages").glob("*.py")])
    assert "모자에서" not in text and "Beacon Orb" not in text


def fake_feed(path: Path, seconds: int = 80) -> None:
    """지금까지 seconds초 동안 6개 비콘이 초당 한 번쯤 들린 것처럼 만든 수신 파일."""
    now = time.time()
    beacons = ["AE:C3", "B3:7D", "AE:BB", "B3:6D", "AA:A5", "3C:34"]
    rows = [(now - seconds + s + 0.1 * i, beacon, -52 - 3 * i - (s % 3)) for s in range(seconds) for i, beacon in enumerate(beacons)]
    pd.DataFrame(rows, columns=["epoch", "beacon_id", "rssi"]).to_csv(path, index=False)


def test_locator_shows_a_position_from_a_live_feed(tmp_path, monkeypatch):
    if not zoo.available("balanced"):
        pytest.skip("학습한 모델이 없음 (train_zoo.py)")
    import live_feed

    feed = tmp_path / "feed.csv"
    fake_feed(feed)
    monkeypatch.setattr(live_feed, "FEED", feed)
    monkeypatch.setattr(live_feed, "scanner_python", lambda: sys.executable)
    monkeypatch.setattr(live_feed, "scanning", lambda: True)
    monkeypatch.setattr(live_feed, "start_scanning", lambda python: None)
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=240).run()
    at.switch_page("app_pages/locator.py").run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label: m.value for m in at.metric}
    assert labels.get("잡힌 비콘") == "6 / 6"
    answers = [d.value for d in at.dataframe if "모델" in d.value.columns and "x" in d.value.columns]
    assert answers, "위치 표가 나오지 않음"
    table = answers[0]
    assert len(table) >= 1
    assert table.x.between(0, 7).all() and table.y.between(0, 8).all()


def test_locator_waits_without_a_feed(tmp_path, monkeypatch):
    if not zoo.available("balanced"):
        pytest.skip("학습한 모델이 없음 (train_zoo.py)")
    import live_feed

    monkeypatch.setattr(live_feed, "FEED", tmp_path / "none.csv")
    monkeypatch.setattr(live_feed, "scanner_python", lambda: sys.executable)
    monkeypatch.setattr(live_feed, "scanning", lambda: True)
    monkeypatch.setattr(live_feed, "start_scanning", lambda python: None)
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=240).run()
    at.switch_page("app_pages/locator.py").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("기다리는 중" in i.value for i in at.info)


def test_scanner_script_exists_and_has_the_feed_format():
    """실시간 수신기 파일 경로가 맞는지. (수신기를 흉내 내는 시험은 경로를 못 잡아서 따로 확인)"""
    import live_feed

    assert live_feed.SCANNER.exists() and live_feed.SCANNER.name == "live_scan.py"
    assert "epoch,beacon_id,rssi" in live_feed.SCANNER.read_text(encoding="utf-8")


def test_a_crashing_page_shows_a_plain_message_not_a_traceback():
    script = f"""
import sys
sys.path.insert(0, {str(APP)!r})
import common as c


class Page:
    def run(self):
        raise FileNotFoundError("model.pt")


c.run_page(Page())
"""
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception
    assert any("필요한 파일을 찾지 못했어요" in e.value for e in at.error)
    assert not any("Traceback" in str(e.value) for e in at.error)


def test_friendly_message_picks_by_error_kind():
    import common as c

    assert "파일" in c.friendly_message(FileNotFoundError())
    assert "달라서" in c.friendly_message(ValueError("x"))
    assert "삐끗" in c.friendly_message(RuntimeError("x"))
    assert not c.is_flow_control(ValueError("x"))
