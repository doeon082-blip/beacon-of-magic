# Beacon of Magic 공용 부분: 경로, 캐시된 불러오기, 방 지도 차트, 마술사 말투
# 모델은 서로 섞지 않습니다. 내 데이터 모델, 통합 데이터 모델, 기법별 모델이 각자 파일에서 따로 불러와집니다.
# 비콘 위치는 src/beacon/beacon.py의 값을 고정값으로 씁니다. 이 앱에서 고치지 않습니다.
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "model1_simple_dnn")]

import datatools  # noqa: E402
import predict  # noqa: E402
import preprocess as pre  # noqa: E402
import zoo  # noqa: E402

OUTPUT = pre.OUTPUT
STATIC = Path(__file__).resolve().parent / "static"
ROOM_W, ROOM_H = datatools.ROOM_W, datatools.ROOM_H
BEACONS = pre.BEACONS
TARGET_M = 1.5
MAIN_MODELS = {"내 데이터 모델": predict.FULL_MODEL, "통합 데이터 모델": predict.COMBINED_MODEL}
MODE_LABELS = {key: f"{m['label']} ({m['window_sec'] * m['ma_size']}초 구간)" for key, m in pre.MODES.items()}


# ---------- 파일 불러오기 (파일이 바뀌면 다시 읽음) ----------

@st.cache_data
def _read_csv(path: str, stamp: float) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def table(name: str) -> pd.DataFrame | None:
    """output 폴더의 CSV. 없으면 None."""
    path = OUTPUT / name
    return _read_csv(str(path), path.stat().st_mtime) if path.exists() else None


@st.cache_data
def _collected(stamp: tuple) -> pd.DataFrame:
    return pd.DataFrame(datatools.load_folder(datatools.TRAIN_DIR))


def collected() -> pd.DataFrame:
    """수집한 원본 데이터 (timestamp, scanner_id, beacon_id, rssi, x, y, source_file)."""
    files = tuple(sorted((p.name, p.stat().st_mtime) for p in datatools.TRAIN_DIR.glob("*.csv")))
    return _collected(files)


@st.cache_resource
def _main_model(path: str, stamp: float):
    return predict.load_model(Path(path))


def main_models() -> dict:
    """{이름: (저장 정보, [(모델, 평균, 표준편차)...])}. 파일이 있는 것만."""
    return {name: _main_model(str(path), path.stat().st_mtime) for name, path in MAIN_MODELS.items() if path.exists()}


@st.cache_resource
def _zoo_model(model_id: str, mode: str, data: str, stamp: str):
    return zoo.Loaded(model_id, mode, data)


def zoo_models(mode: str, data: str = zoo.DEFAULT_DATA) -> dict:
    """{모델 id: 불러 놓은 모델}. 이 데이터와 이 모드로 학습이 끝난 것만."""
    out = {}
    for model_id in zoo.available(mode, data):
        meta = zoo.model_dir(model_id, mode, data) / "meta.json"
        out[model_id] = _zoo_model(model_id, mode, data, f"{meta.stat().st_mtime}")
    return out


def compare_name(mode: str, data: str = zoo.DEFAULT_DATA) -> str:
    """모델 비교 결과 파일 이름. 내 데이터 + 기본 모드는 model_compare.csv, 통합은 _combined, 기본 모드가 아니면 _모드가 붙습니다."""
    return "model_compare" + ("" if data == zoo.DEFAULT_DATA else f"_{data}") + ("" if mode == pre.DEFAULT_MODE else f"_{mode}") + ".csv"


def data_choices() -> dict[str, str]:
    """{데이터 종류: 이름}. 학습이 끝난 모델이 하나라도 있는 것만."""
    return {key: label for key, label in zoo.DATA.items() if any(zoo.available(mode, key) for mode in pre.MODES)}


@st.cache_resource
def labelled(mode: str):
    """(입력, 정답 좌표). 학습 데이터의 모든 묶음."""
    return zoo.labelled_inputs(mode)


def points(mode: str = pre.DEFAULT_MODE) -> list[tuple[float, float]]:
    return sorted({(float(x), float(y)) for x, y in labelled(mode)[1]})


def draw_sample(mode: str, point: tuple | None, seed: int):
    """저장된 데이터에서 묶음 하나 꺼내기: (입력 1개, 정답 (x, y)). point가 없으면 아무 좌표에서나. 비콘이 3개 이상 잡힌 묶음만."""
    inputs, coords = labelled(mode)
    seen = inputs.smooth[:, len(BEACONS):2 * len(BEACONS)].sum(axis=1) >= 3
    fits = seen if point is None else seen & (coords == np.array(point, dtype=np.float32)).all(axis=1)
    index = np.flatnonzero(fits) if fits.any() else np.arange(len(coords))
    pick = int(index[random.Random(seed).randrange(len(index))])
    return inputs.take([pick]), (float(coords[pick][0]), float(coords[pick][1]))


def main_guess(name: str, inp: zoo.Inputs, blend: bool = True) -> np.ndarray:
    """내 데이터 모델 / 통합 데이터 모델의 답 [n, 2]. 두 모델은 정확 모드 입력만 받습니다."""
    return predict.predict(inp.smooth, main_models()[name][1], blend=blend)


def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


# ---------- 방 지도 ----------
# 지도 읽는 법: 원점 (0, 0)은 오른쪽 맨 위입니다. x는 왼쪽으로, y는 아래로 커집니다. (교수님 비콘 파일과 같은 기준)
# 색은 항상 같습니다: 비콘 = 노란 삼각형, 진짜 위치 = 흰색, 모델 추정 = 모델마다 정해진 색.
BEACON_COLOR, TRUTH_COLOR, GUESS_COLORS = "#FFD60A", "#FFFFFF", ["#FF4D6A", "#22E4FF", "#B58CFF", "#3DFFA2", "#FF9F1C", "#FF6FD8"]
BEACON_FILE = ROOT / "src" / "beacon" / "beacon.py"
MAP_HELP = "지도 읽는 법: 원점 (0, 0)은 오른쪽 맨 위입니다. x는 왼쪽으로, y는 아래로 커집니다. 노란 삼각형이 비콘, 흰 점이 진짜 위치, 색 점이 모델의 추정입니다. 굵은 선은 1 m, 옅은 선은 0.5 m 간격입니다."


CHART_FONT = 16   # 차트 글자 크기 (기본 12는 너무 작음)


def _bigger(axis):
    """축 하나(또는 축 목록)에 글자 크기를 정하지 않은 곳만 키웁니다."""
    for one in (axis if isinstance(axis, list) else [axis]):
        label = one.setdefault("axisLabel", {})
        label.setdefault("fontSize", CHART_FONT)
        name = one.setdefault("nameTextStyle", {})
        name.setdefault("fontSize", CHART_FONT)
        name.setdefault("color", "#FFFFFF")


def echart(option: dict, **kwargs):
    """st.echarts_chart에 글자를 크게 키운 기본값을 넣어 그립니다. 이미 글자 크기를 정한 곳은 그대로 둡니다."""
    option = dict(option)
    option["textStyle"] = {"fontSize": CHART_FONT, "color": "#FFFFFF", **option.get("textStyle", {})}
    for key in ("xAxis", "yAxis"):
        if key in option:
            option[key] = dict(option[key]) if isinstance(option[key], dict) else [dict(a) for a in option[key]]
            _bigger(option[key])
    grid = dict(option.get("grid", {}))
    if isinstance(option.get("legend"), dict):
        if not {"top", "bottom"} & set(option["legend"]):
            option["legend"] = {**option["legend"], "top": 0}   # 범례는 위쪽에: 아래쪽 축 숫자와 겹치지 않게
        if grid:
            grid["top"] = max(grid.get("top", 0), 56)
    if grid:
        grid["bottom"] = max(grid.get("bottom", 0), 52)        # 키운 축 글자가 잘리지 않을 만큼
        option["grid"] = grid
    if isinstance(option.get("legend"), dict):
        option["legend"] = {**option["legend"], "textStyle": {"fontSize": CHART_FONT, "color": "#FFFFFF", **option["legend"].get("textStyle", {})}}
    option["tooltip"] = {**option.get("tooltip", {}), "textStyle": {"fontSize": CHART_FONT}}
    return st.echarts_chart(option, **kwargs)


def room_chart(series: list[dict], alt: str, visual_map: dict | None = None, height: int = 560, key: str | None = None):
    """방 지도. 방 테두리, 원점, 비콘(좌표 표시)을 항상 같이 그립니다."""
    painted, k = [], 0
    for item in series:
        item = dict(item)
        if not visual_map and item.get("type") in ("scatter", "effectScatter") and "itemStyle" not in item:
            if item.get("name") == "진짜 위치":
                color = TRUTH_COLOR
            else:
                color, k = GUESS_COLORS[k % len(GUESS_COLORS)], k + 1
            item["itemStyle"] = {"color": color, "borderColor": "#0B1020", "borderWidth": 2}
        painted.append(item)
    beacons = {"type": "scatter", "name": "비콘 (고정 위치)", "symbol": "triangle", "symbolSize": 22, "z": 5,
               "itemStyle": {"color": BEACON_COLOR, "borderColor": "#0B1020", "borderWidth": 2},
               "label": {"show": True, "position": "top", "formatter": "{b}", "fontSize": 16, "fontWeight": "bold", "color": BEACON_COLOR},
               "data": [{"name": f"{b} ({v['x']:g}, {v['y']:g})", "value": [v["x"], v["y"]]} for b, v in datatools.BEACONS.items()],
               "markArea": {"silent": True, "itemStyle": {"color": "rgba(255,255,255,0.07)", "borderColor": BEACON_COLOR, "borderWidth": 2, "borderType": "dashed"},
                            "data": [[{"coord": [0, 0]}, {"coord": [ROOM_W, ROOM_H]}]]}}
    origin = {"type": "scatter", "name": "원점", "symbol": "rect", "symbolSize": 12, "silent": True, "z": 4,
              "itemStyle": {"color": "#FFFFFF"}, "label": {"show": True, "position": "left", "formatter": "원점 (0, 0)", "fontSize": 15, "color": "#FFFFFF"},
              "data": [[0, 0]]}
    option = {
        "textStyle": {"fontSize": 16},
        "legend": {"top": 0, "textStyle": {"fontSize": 16}, "data": [s["name"] for s in painted if s.get("name")] + [beacons["name"]]},
        "tooltip": {},
        "grid": {"left": 70, "right": 30, "top": 60, "bottom": 90 if visual_map else 64},
        "xAxis": {"type": "value", "name": "x (m)   오른쪽 끝이 0, 왼쪽으로 갈수록 커짐", "nameLocation": "middle", "nameGap": 34, "min": -1, "max": ROOM_W + 1,
                  "inverse": True, "interval": 1, "axisLabel": {"fontSize": 16}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.14)"}},
                  "minorTick": {"show": True, "splitNumber": 2}, "minorSplitLine": {"show": True, "lineStyle": {"color": "rgba(255,255,255,0.07)"}}},
        "yAxis": {"type": "value", "name": "y (m)   위쪽 끝이 0, 아래로 갈수록 커짐", "nameLocation": "middle", "nameGap": 44, "min": -1, "max": ROOM_H + 1,
                  "inverse": True, "interval": 1, "axisLabel": {"fontSize": 16}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.14)"}},
                  "minorTick": {"show": True, "splitNumber": 2}, "minorSplitLine": {"show": True, "lineStyle": {"color": "rgba(255,255,255,0.07)"}}},
        "series": [*painted, beacons, origin],
    }
    if visual_map:
        option["visualMap"] = {**visual_map, "seriesIndex": 0, "orient": "horizontal", "left": "center", "bottom": 0}
    echart(option, height=height, alt=alt, **({"key": key} if key else {}))


def marker(name: str, xy, size: int = 24, ripple: bool = False, symbol: str = "circle", label: bool = False) -> dict:
    """지도에 찍는 점 하나. ripple이면 물결이 퍼지는 효과(마술 느낌)."""
    series = {"type": "effectScatter" if ripple else "scatter", "name": name, "symbol": symbol, "symbolSize": size, "z": 6,
              "data": [[round(float(xy[0]), 2), round(float(xy[1]), 2)]]}
    if ripple:
        series["rippleEffect"] = {"scale": 4, "brushType": "stroke"}
    if label:
        series["label"] = {"show": True, "formatter": name, "position": "right"}
    return series


def value_points(name: str, frame: pd.DataFrame, column: str, size: int = 34) -> dict:
    return {"type": "scatter", "name": name, "symbolSize": size, "label": {"show": True, "formatter": "{@[2]}", "fontWeight": "bold"},
            "data": [[float(r.x), float(r.y), float(getattr(r, column))] for r in frame.itertuples()]}


HEAT = {"min": 1, "max": 4, "dimension": 2, "inRange": {"color": ["#22E4FF", "#FFD60A", "#FF4D6A"]}}


# ---------- 마술사 말투 ----------

def patter(text: str, delay: float = 0.03):
    """st.write_stream에 넣는, 마술사가 한 단어씩 말하는 효과."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(delay)


def say(text: str, delay: float = 0.03):
    st.write_stream(patter(text, delay))


def lights():
    """모든 쪽 위에 깜박이는 전구 줄."""
    st.image(str(STATIC / "lights.svg"), width="stretch", alt="깜박이는 서커스 전구 줄")


def hero():
    """첫 화면 위의 큰 그림."""
    st.image(str(STATIC / "hero.svg"), width="stretch", alt="붉은 풍선 여섯 개와 하수구 틈에서 웃고 있는 광대 핑고. 풍선은 비콘을 뜻합니다.")


def metrics(items: list[tuple]):
    """(이름, 값[, 변화]) 목록을 가로로 나란히."""
    with st.container(horizontal=True):
        for item in items:
            label, value, *delta = item
            st.metric(label, value, *(delta or [None]), delta_arrow="off", border=True)


# ---------- 에러가 나도 코드가 아니라 안내 문구로 ----------
import functools  # noqa: E402
import logging  # noqa: E402

_LOG = logging.getLogger("beacon.app")
_HINTS = [  # (예외 종류, 사람이 읽는 안내)
    (FileNotFoundError, "필요한 파일을 찾지 못했어요. 모델을 아직 학습하지 않았거나 파일이 옮겨졌을 수 있어요. 학습이 끝난 뒤 다시 열어 보세요."),
    (MemoryError, "컴퓨터 메모리가 모자랐어요. 다른 프로그램을 닫고 다시 시도해 주세요."),
    (TimeoutError, "응답이 너무 늦어서 멈췄어요. 잠시 뒤에 다시 시도해 주세요."),
    (PermissionError, "파일을 열 권한이 없어요. 다른 프로그램이 파일을 쓰고 있는지 확인해 주세요."),
    ((ValueError, KeyError, IndexError), "입력한 값이나 불러온 자료가 예상과 달라서 계산하지 못했어요. 값을 바꿔서 다시 해 보세요."),
]


def is_flow_control(error: BaseException) -> bool:
    """st.stop, st.rerun, st.switch_page가 내부적으로 던지는 것은 에러가 아니라 화면 흐름 제어입니다. 그대로 통과시킵니다."""
    return type(error).__module__.startswith("streamlit.runtime")


def friendly_message(error: BaseException) -> str:
    for kinds, text in _HINTS:
        if isinstance(error, kinds):
            return text
    return "앗, 마술이 잠깐 삐끗했어요. 다시 해 보시거나 새로고침(F5) 해 주세요."


def show_error(error: BaseException):
    """코드와 줄 번호 대신 안내 문구를 보여 주고, 자세한 내용은 접어 둡니다. (서버 기록에는 전부 남김)"""
    _LOG.exception("화면 오류", exc_info=error)
    st.error(friendly_message(error), icon=":material/error:")
    with st.expander("자세히 (문제가 계속되면 이 내용을 알려 주세요)"):
        st.write(f"{type(error).__name__}: {error}")


def guarded(function):
    """st.fragment 안의 함수를 감싸서, 자동으로 다시 그려지는 부분에서 에러가 나도 안내 문구로 바꿉니다."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 (무슨 에러든 화면에 안내로 보여 주려고)
            if is_flow_control(error):
                raise
            show_error(error)
    return wrapper


def run_page(page):
    """고른 화면을 실행합니다. 화면 안에서 에러가 나도 빨간 에러 코드 대신 안내 문구가 나옵니다."""
    try:
        page.run()
    except Exception as error:  # noqa: BLE001
        if is_flow_control(error):
            raise
        show_error(error)
