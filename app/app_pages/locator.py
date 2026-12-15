# 위치 탐색기: 노트북 블루투스로 비콘 신호를 실시간으로 받아 지금 내 위치를 지도에 보여 줍니다.
# 수신은 live_scan.py가 따로 돌며(bleak 필요) CSV 한 줄씩 덧붙이고, 이 화면이 그 파일을 읽습니다.
# 비콘이 없는 곳(배포 서버)에서는 "자동 재생" 탭이 저장된 신호로 A 자리에서 B 자리로 움직이는 모습을 보여 줍니다.
# 위치 계산은 끝난 묶음만 쓰고(덜 찬 묶음은 값이 낮게 나와 위치가 튑니다), 화면의 점은 tracker 필터로 다듬습니다.
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

import common as c
import tracker
import zoo
from live_feed import LOG, SCAN_SECONDS, as_rows, read_feed, scanner_python, scanning, start_scanning, stop_scanning

SIGNAL_SECONDS = 90   # 신호 그래프에 보여 줄 최근 시간
SYMBOLS = ["circle", "diamond", "rect", "triangle", "roundRect", "pin"]


def signal_panel(frame: pd.DataFrame):
    """비콘 6개의 최근 신호: 숫자 6칸과 최근 90초 그래프."""
    now = datetime.now().timestamp()
    recent = frame[frame.epoch > now - 10]
    for row in range(2):  # 3칸씩 두 줄: 한 칸이 넓어야 숫자와 설명이 잘리지 않음
        for col, beacon in zip(st.columns(3), c.BEACONS[row * 3:row * 3 + 3]):
            values = recent[recent.beacon_id == beacon].rssi
            col.metric(f"{beacon} (dBm)", f"{values.median():.0f}" if len(values) else "없음", f"10초간 {len(values)}번" if len(values) else "안 들림", delta_color="off", delta_arrow="off", border=True)
    if not len(frame):
        return
    shown = frame[frame.epoch > now - SIGNAL_SECONDS].copy()
    shown["초 전"] = (now - shown.epoch).round().astype(int)
    wide = shown.pivot_table(index="초 전", columns="beacon_id", values="rssi", aggfunc="max").reindex(range(SIGNAL_SECONDS, -1, -1)).reindex(columns=c.BEACONS)
    wide.index.name = "초 전"
    wide = wide.reset_index()
    wide = wide.astype(object).where(wide.notna(), None)
    c.echart({"legend": {"top": 0, "textStyle": {"fontSize": 16}}, "tooltip": {"trigger": "axis"}, "textStyle": {"fontSize": 16},
                      "grid": {"left": 60, "right": 20, "top": 50, "bottom": 50}, "dataset": {"source": wide},
                      "xAxis": {"type": "category", "name": "초 전", "inverse": False}, "yAxis": {"type": "value", "name": "신호 (dBm)", "min": -85, "max": -40},
                      "series": [{"type": "line", "name": b, "encode": {"x": "초 전", "y": b}, "connectNulls": True, "symbolSize": 10} for b in c.BEACONS]},
                     height=380, alt="비콘 여섯 개의 최근 90초 신호 세기. 선이 끊기면 그때 그 비콘이 안 들렸다는 뜻")


# ---------- 위의 공통 선택 ----------
choices = c.data_choices()
if not choices:
    st.info("저장된 모델이 없습니다. model1_simple_dnn/train_zoo.py를 먼저 실행하세요.")
    st.stop()
left, right = st.columns(2)
with left:
    mode = st.segmented_control("반응 속도 모드", list(c.MODE_LABELS), format_func=c.MODE_LABELS.get, default="balanced", required=True, key="loc_mode",
                                help="구간이 짧을수록 움직임에 빨리 따라가지만 오차가 커집니다. 처음 위치가 나오기까지 걸리는 시간도 구간 길이만큼입니다.")
with right:
    data = st.segmented_control("학습에 쓴 데이터", list(choices), format_func=choices.get, default=next(iter(choices)), required=True, key="loc_data",
                                help="내 데이터 모델과 통합 데이터 모델은 서로 섞이지 않고 각자 답합니다.")
ready = c.zoo_models(mode, data)
if not ready:
    st.info(f"{choices[data]}로 {c.MODE_LABELS[mode]} 모드를 학습한 모델이 없습니다. model1_simple_dnn/train_zoo.py를 먼저 실행하세요.")
    st.stop()
names = {m: zoo.SPECS[m].name for m in ready}
default_models = [m for m in ("dnn_64_32", "cnn_grid", "gru") if m in ready]
chosen = st.pills("위치를 찾을 모델 (맨 앞에 고른 모델이 '내 위치' 점이 됩니다)", list(names), selection_mode="multi", default=default_models, format_func=names.get, key="loc_models")
use_filter = st.toggle("튄 값 거르기 (끄면 모델이 낸 값을 그대로 보여 줍니다)", value=True, key="loc_filter",
                       help="최근 위치와 4 m 넘게 어긋난 값은 두 번까지 거의 믿지 않고, 계속되면 새 자리로 인정합니다.")
span = c.pre.MODES[mode]["window_sec"] * c.pre.MODES[mode]["ma_size"]
size = c.pre.MODES[mode]["window_sec"]
live_tab, demo_tab = st.tabs(["실시간 (내 위치)", "자동 재생 (움직이는 모습)"])

# ---------- 실시간 ----------
with live_tab:
    python = scanner_python()
    if python is None:
        st.warning("이 환경에는 블루투스 수신 도구(bleak)가 없습니다. 배포 서버는 내 컴퓨터의 블루투스를 볼 수 없어서, 실시간 기능은 내 노트북에서 직접 실행할 때만 됩니다. "
                   "옆의 자동 재생 탭에서 움직이는 모습을 확인해 보세요.", icon=":material/bluetooth_disabled:")
    else:
        auto = st.toggle("이 화면을 열면 자동으로 수신 시작", value=True, key="live_auto")
        if auto and not scanning() and not st.session_state.get("live_user_stopped"):
            start_scanning(python)
        start_col, stop_col = st.columns(2)
        if start_col.button("수신 시작", icon=":material/bluetooth_searching:", type="primary", disabled=scanning(), width="stretch", key="live_start"):
            st.session_state.live_user_stopped = False
            start_scanning(python)
            st.rerun()
        if stop_col.button("수신 멈춤", icon=":material/stop_circle:", disabled=not scanning(), width="stretch", key="live_stop"):
            st.session_state.live_user_stopped = True
            stop_scanning()
            st.rerun()
        st.write(f"비콘 6개가 있는 방에서 노트북 블루투스를 켜 두세요. 시작하면 약 {size}초 뒤 첫 위치가 나오고, {span}초쯤 지나면 이 모드의 정상 정확도가 됩니다. "
                 f"수신기는 {SCAN_SECONDS // 60}분 뒤 저절로 꺼집니다.")
        known = st.toggle("내 실제 위치를 알려 주기 (오차 확인)", value=False, key="live_known")
        truth = None
        if known:
            x_col, y_col = st.columns(2)
            truth = (x_col.slider("내 실제 x (m)", 0.0, float(c.ROOM_W), 3.5, 0.5, key="live_x", help="원점은 오른쪽 맨 위. 왼쪽으로 갈수록 커집니다."),
                     y_col.slider("내 실제 y (m)", 0.0, float(c.ROOM_H), 4.0, 0.5, key="live_y", help="원점은 오른쪽 맨 위. 아래로 갈수록 커집니다."))

        @st.fragment(run_every=2)
        @c.guarded
        def live_view():
            if not scanning():
                tail = LOG.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:] if LOG.exists() else []
                if tail:
                    st.error("수신기가 멈췄습니다. 블루투스가 켜져 있는지 확인하세요.\n\n" + "\n".join(tail))
                else:
                    st.info("수신 시작을 누르면 여기에 신호와 지금 위치가 나옵니다.")
                return
            frame = read_feed()
            signal_panel(frame)
            if not len(frame):
                st.info("신호를 기다리는 중입니다. 비콘이 있는 방인지, 블루투스가 켜져 있는지 확인하세요.")
                return
            inp = zoo.make_inputs(zoo.complete_windows(as_rows(frame), size), mode=mode)
            if not len(inp):
                st.info(f"첫 묶음을 모으는 중입니다. 최대 {size}초쯤 걸립니다.")
                return
            now = inp.take([len(inp) - 1])
            heard = int(now.smooth[0, len(c.BEACONS):2 * len(c.BEACONS)].sum())
            window = inp.times[-1][1]
            trackers = st.session_state.setdefault("live_trackers", {})
            fresh = st.session_state.get("live_window") != window  # 새 묶음이 끝났을 때만 위치를 새로 계산
            st.session_state.live_window = window
            series, answers, flagged = [], [], 0
            for i, model_id in enumerate(chosen):
                if model_id not in ready:
                    continue
                track = trackers.setdefault(model_id, tracker.Tracker())
                if fresh or track.position is None:
                    raw = zoo.served(ready[model_id].predict(now), now)[0]
                    if use_filter:
                        jumped = track.update(raw)[1]
                    else:
                        track.position, jumped = np.array(raw, dtype=float), False
                    flagged += int(jumped)
                guess = track.position
                short = names[model_id].split(" (")[0]   # 범례가 길어 겹치지 않게 괄호 설명은 뗌
                label = f"내 위치 ({short})" if i == 0 else short
                answers.append({"모델": names[model_id], "x": round(float(guess[0]), 2), "y": round(float(guess[1]), 2),
                                **({"오차 (m)": round(c.distance(guess, truth), 2)} if truth else {})})
                series.append(c.marker(label, guess, size=26 if i == 0 else 18, symbol=SYMBOLS[i % len(SYMBOLS)], ripple=i == 0))
                if i == 0:
                    trail = st.session_state.setdefault("live_trail", [])
                    if fresh:
                        trail.append([round(float(guess[0]), 2), round(float(guess[1]), 2)])
                        del trail[:-30]
                    series.insert(0, {"type": "line", "name": "최근 경로", "showSymbol": False, "lineStyle": {"type": "dashed", "color": "#C5CBEA"}, "data": trail})
            if truth:
                series.append(c.marker("진짜 위치", truth, size=24, ripple=True))
            age = datetime.now().timestamp() - frame.epoch.max()
            c.metrics([("잡힌 비콘", f"{heard} / 6"), ("마지막 신호", f"{age:.0f}초 전"), ("쓰는 구간", f"{span}초"), ("받은 기록", f"{len(frame)}줄")])
            if heard < 3:
                st.warning("잡힌 비콘이 3개 미만이라 위치가 불안정합니다. 방 안쪽으로 가 보세요.")
            if age > 15:
                st.warning("15초 넘게 새 신호가 없습니다. 비콘 근처로 가거나 수신을 다시 시작해 보세요.")
            c.room_chart(series, alt="지금 내 위치의 모델별 추정과 최근 경로", height=560, key="live_map")
            st.write(c.MAP_HELP)
            st.dataframe(pd.DataFrame(answers), hide_index=True, alt="모델별 지금 추정 좌표와 실제 위치와의 오차")

        live_view()

# ---------- 자동 재생 ----------
with demo_tab:
    st.write(f"저장된 신호로 A 자리에 서 있다가 B 자리로 옮겨 간 것처럼 이어 붙인 뒤, **모델의 점이 자동으로 따라오는 모습**을 보여 줍니다. ({c.MODE_LABELS[mode]})")
    points = c.points(mode)
    a_col, b_col, speed_col = st.columns([2, 2, 1])
    a = a_col.selectbox("출발 A", points, index=0, format_func=lambda p: f"({p[0]:g}, {p[1]:g})", key="demo_a")
    b = b_col.selectbox("도착 B", points, index=min(len(points) - 1, 12), format_func=lambda p: f"({p[0]:g}, {p[1]:g})", key="demo_b")
    seconds = speed_col.selectbox("한 칸 간격", [0.5, 1.0, 2.0], index=1, format_func=lambda v: f"{v:g}초", key="demo_speed")
    if a == b:
        st.warning("출발과 도착을 다르게 골라 주세요.")
    elif not chosen:
        st.warning("모델을 하나 이상 골라 주세요.")
    else:
        before = 6
        walk, truth_path = zoo.walk_inputs(a, b, mode, before=before)
        raw = {m: zoo.served(ready[m].predict(walk), walk) for m in chosen if m in ready}
        shown = {m: (tracker.smooth_track(g)[0] if use_filter else g) for m, g in raw.items()}
        total = len(truth_path)
        key = (a, b, mode, data)
        if st.session_state.get("demo_key") != key:
            st.session_state.demo_key, st.session_state.demo_step, st.session_state.demo_playing = key, 1, False
        play_col, pause_col, reset_col = st.columns(3)
        if play_col.button("재생", icon=":material/play_arrow:", type="primary", width="stretch", key="demo_play"):
            if st.session_state.demo_step >= total:
                st.session_state.demo_step = 1
            st.session_state.demo_playing = True
        if pause_col.button("멈춤", icon=":material/pause:", width="stretch", key="demo_pause"):
            st.session_state.demo_playing = False
        if reset_col.button("처음부터", icon=":material/replay:", width="stretch", key="demo_reset"):
            st.session_state.demo_step, st.session_state.demo_playing = 1, False

        @st.fragment(run_every=seconds if st.session_state.get("demo_playing") else None)
        @c.guarded
        def demo_view():
            if st.session_state.demo_playing:
                if st.session_state.demo_step < total:
                    st.session_state.demo_step += 1
                if st.session_state.demo_step >= total:
                    st.session_state.demo_playing = False
                    st.rerun()  # 끝났으니 타이머를 없애려고 화면 전체를 다시 그림
            step = st.slider("시점 (묶음 번호)", 1, total, key="demo_step", help=f"묶음 하나는 {size}초입니다. {before}번째 묶음까지는 A 자리, 그 뒤로는 B 자리입니다.")
            t = step - 1
            elapsed = (step - before) * size
            st.write(f"지금 시점: **{'A 자리에 서 있는 중' if step <= before else f'B로 옮긴 지 {elapsed}초'}**")
            series = [{"type": "line", "name": "진짜 경로", "showSymbol": False, "lineStyle": {"type": "dotted", "color": "#FFFFFF"}, "data": [list(map(float, a)), list(map(float, b))]},
                      c.marker("진짜 위치", truth_path[t], size=28, ripple=True)]
            series += [c.marker(names[m], g[t], size=18, symbol=SYMBOLS[i % len(SYMBOLS)]) for i, (m, g) in enumerate(shown.items())]
            c.room_chart(series, alt="A에서 B로 옮겨 가는 동안 진짜 위치와 모델별 추정 위치", height=520, key="demo_map")
            st.write(c.MAP_HELP)
            errors = pd.DataFrame({"묶음": [str(i + 1) for i in range(total)], **{names[m]: np.linalg.norm(g - truth_path, axis=1).round(2) for m, g in shown.items()}})
            c.echart({"legend": {"top": 0}, "tooltip": {"trigger": "axis"}, "textStyle": {"fontSize": 16}, "grid": {"left": 50, "right": 20, "top": 40, "bottom": 40},
                              "dataset": {"source": errors}, "xAxis": {"type": "category", "name": "묶음 번호"}, "yAxis": {"type": "value", "name": "오차 (m)"},
                              "series": [{"type": "line", "symbolSize": 10, **({"markLine": {"symbol": "none", "data": [{"xAxis": str(before + 1)}], "label": {"formatter": "B로 이동"}}} if i == 0 else {})}
                                         for i, _ in enumerate(shown)]},
                             height=300, alt="B로 옮긴 뒤 묶음이 지날수록 모델별 오차가 줄어드는 모습")

        demo_view()
        settle = {names[m]: next((f"{(i - before + 1) * size}초" for i in range(before, total) if np.linalg.norm(g[i] - truth_path[i]) <= 2.0), "못 들어옴") for m, g in shown.items()}
        st.dataframe(pd.DataFrame({"모델": list(settle), "B로 옮긴 뒤 2 m 안에 들어오기까지": list(settle.values())}), hide_index=True, alt="모델별 반응 시간")
