# 위치 탐색기가 쓰는 블루투스 수신 도구: 수신기 프로세스 관리와 수신 파일 읽기
# 수신은 live_scan.py가 따로 돌며(bleak 필요) CSV 한 줄씩 덧붙이고, 화면이 그 파일을 읽습니다.
import atexit
import importlib.util
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import common as c

FEED = Path(tempfile.gettempdir()) / "beacon_live_feed.csv"
LOG = Path(tempfile.gettempdir()) / "beacon_live_scan.log"
SCANNER = Path(__file__).resolve().parents[1] / "live_scan.py"
SCAN_SECONDS = 1800   # 켜 두고 잊어버려도 30분 뒤에는 수신기가 저절로 꺼짐


def scanner_python() -> str | None:
    """bleak이 있는 파이썬. 이 앱 환경에 없으면 Beacon/.venv를 찾는다. 없으면 None (블루투스 수신 불가)."""
    if os.environ.get("BEACON_NO_BLUETOOTH"):  # 시험이나 서버에서 수신기를 띄우지 않게
        return None
    if importlib.util.find_spec("bleak"):
        return sys.executable
    for path in (c.ROOT / ".venv" / "Scripts" / "python.exe", c.ROOT / ".venv" / "bin" / "python"):
        if path.exists():
            return str(path)
    return None


@st.cache_resource
def scanner_state() -> dict:
    """수신기는 이 컴퓨터의 블루투스를 쓰므로 서버 전체에서 하나만 돌립니다. (화면을 새로 열어도 새 수신기가 또 뜨지 않게)"""
    state = {"proc": None}
    atexit.register(lambda: state["proc"] is not None and state["proc"].poll() is None and state["proc"].terminate())
    return state


def scanning() -> bool:
    proc = scanner_state()["proc"]
    return proc is not None and proc.poll() is None


def stop_scanning():
    proc = scanner_state()["proc"]
    if proc is not None and proc.poll() is None:
        proc.terminate()
    scanner_state()["proc"] = None


def start_scanning(python: str):
    if scanning():
        return
    FEED.unlink(missing_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    scanner_state()["proc"] = subprocess.Popen([python, str(SCANNER), "--out", str(FEED), "--seconds", str(SCAN_SECONDS)],
                                               stdout=subprocess.DEVNULL, stderr=LOG.open("w"), creationflags=flags)
    st.session_state.live_trail = []
    st.session_state.live_trackers = {}
    st.session_state.live_window = None


def read_feed(seconds: int = 150) -> pd.DataFrame:
    """수신 파일에서 최근 seconds초의 기록 (epoch, beacon_id, rssi)."""
    if not FEED.exists():
        return pd.DataFrame(columns=["epoch", "beacon_id", "rssi"])
    try:
        frame = pd.read_csv(FEED)
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=["epoch", "beacon_id", "rssi"])
    frame = frame.dropna()
    return frame[frame.epoch > frame.epoch.max() - seconds] if len(frame) else frame


def as_rows(frame: pd.DataFrame) -> list[tuple]:
    return [(datetime.fromtimestamp(r.epoch), r.beacon_id, int(r.rssi), "live") for r in frame.itertuples()]
