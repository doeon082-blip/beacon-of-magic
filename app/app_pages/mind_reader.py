# 위치 맞히기: 비콘 신호로 위치를 맞힙니다. 내 데이터 모델과 통합 데이터 모델은 서로 섞지 않고 각각 답합니다.
import csv
import io

import pandas as pd
import streamlit as st

import common as c
import predict
import zoo

models = c.main_models()
if not models:
    st.error("저장된 모델이 없습니다. model1_simple_dnn/train_full.py와 combined.py train을 먼저 실행하세요.")
    st.stop()

st.info("이 화면은 신호를 **한 번 주면 한 번 맞히는** 화면이라 점이 움직이지 않는 것이 정상입니다. 걸어 다니는 내 위치를 계속 따라가는 것은 위치 탐색기에서 합니다.", icon=":material/info:")
SOURCES = ["저장된 신호 한 장", "신호 직접 입력", "CSV 올리기"]
source = st.segmented_control("신호를 어디서 가져올까요?", SOURCES, default=SOURCES[0], required=True, key="mr_source",
                              help="저장된 신호 한 장: 내가 모은 데이터에서 한 묶음을 꺼내 맞히게 합니다. 직접 입력: 비콘별 신호 세기를 손으로 넣습니다. CSV 올리기: 수집한 파일을 올립니다.")
chosen = st.pills("어느 데이터로 학습한 모델이 맞힐까요? (둘 다 고르면 각자 따로 답합니다)", list(models), selection_mode="multi", default=list(models), key="mr_models")
for name, (saved, _) in models.items():
    st.write(f"**{name}**: 좌표 {saved['points']}곳, 학습 묶음 {saved['samples']}개로 학습")
if not chosen:
    st.warning("모델을 하나 이상 골라 주세요.")
    st.stop()


def answers(inp: zoo.Inputs, truth=None) -> pd.DataFrame:
    """모델마다 한 줄. 묶음 1개(저장된 신호·직접 입력)용."""
    rows = []
    for name in chosen:
        guess = c.main_guess(name, inp)[0]
        row = {"모델": name, "x": round(float(guess[0]), 2), "y": round(float(guess[1]), 2)}
        if truth:
            row["오차 (m)"] = round(c.distance(guess, truth), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def show_one(inp: zoo.Inputs, truth, alt: str):
    result = answers(inp, truth)
    records = result.to_dict("records")
    for col, row in zip(st.columns(len(records)), records):
        col.metric(row["모델"], f"({row['x']:.1f}, {row['y']:.1f})", f"오차 {row['오차 (m)']:.2f} m" if truth else None, delta_color="off", border=True)
    series = ([c.marker("진짜 위치", truth, size=26, ripple=True)] if truth else [])
    series += [c.marker(r["모델"], (r["x"], r["y"]), size=20, symbol=s) for r, s in zip(records, ["circle", "diamond"])]
    c.room_chart(series, alt=alt, height=460)
    st.dataframe(result, hide_index=True, alt="모델별 추정 좌표와 오차")


if source == SOURCES[0]:
    points = c.points()
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    point = left.selectbox("내가 모은 데이터 중 어느 좌표의 신호 한 장을 꺼낼까요?", [None, *points], format_func=lambda p: "아무 데서나" if p is None else f"({p[0]:g}, {p[1]:g})", key="mr_point")
    seed = st.session_state.setdefault("mr_seed", 1)
    if right.button("다른 신호 꺼내기", icon=":material/casino:", key="mr_draw"):
        st.session_state.mr_seed = seed = seed + 1
    inp, truth = c.draw_sample("accurate", point, seed if point is None else seed * 7919 + int(point[0] * 10) * 31 + int(point[1] * 10))
    st.write(f"꺼낸 신호의 실제 좌표는 ({truth[0]:g}, {truth[1]:g})입니다. 모델은 이 좌표를 모르고 신호만 보고 맞힙니다.")
    show_one(inp, truth, "저장된 신호 한 장의 진짜 위치와 모델별 추정 위치")

elif source == SOURCES[1]:
    st.write("비콘 6개의 신호 세기(dBm)를 입력하세요. 비워 두면 그 비콘은 안 잡힌 것으로 봅니다. 보통 -40(가까움)에서 -90(멈) 사이입니다.")
    start = pd.DataFrame({"비콘": c.BEACONS, "신호 (dBm)": [-60.0, -52.0, -66.0, -70.0, -58.0, -74.0]})
    edited = st.data_editor(
        start, hide_index=True, disabled=["비콘"], key="mr_editor", alt="비콘별 신호 세기 입력표",
        column_config={"신호 (dBm)": st.column_config.NumberColumn("신호 (dBm)", min_value=-100, max_value=-20, step=1, help="비우면 안 잡힌 비콘")})
    values = {r["비콘"]: (None if pd.isna(r["신호 (dBm)"]) else float(r["신호 (dBm)"])) for _, r in edited.iterrows()}
    if sum(v is not None for v in values.values()) < 2:
        st.warning("비콘 신호를 두 개 이상 넣어 주세요.")
    else:
        show_one(zoo.values_inputs(values), None, "입력한 신호로 모델별 추정 위치")

else:
    uploaded = st.file_uploader("수집 CSV (timestamp, beacon_id, rssi 열. scanner_id가 있으면 수집자별로 구분)", type="csv", key="mr_file")
    if uploaded:
        text = uploaded.getvalue().decode("utf-8-sig", errors="replace")
        rows = predict.parse_records(csv.DictReader(io.StringIO(text)))
        if not rows:
            st.error("읽을 수 있는 행이 없습니다. 열 이름과 비콘 ID를 확인하세요.")
            st.stop()
        tables = {}
        for name in chosen:
            saved, members = models[name]
            features, times = predict.make_inputs(rows, **predict.settings(saved))
            guess = predict.predict(features, members)
            tables[name] = pd.DataFrame({"수집자": [s for s, _ in times], "시각": [t for _, t in times],
                                         "x": guess[:, 0].round(2), "y": guess[:, 1].round(2)})
        base = next(iter(tables.values()))
        step = st.slider("시점", 1, len(base), len(base), key="mr_step") if len(base) > 1 else 1
        series, shown = [], []
        for (name, frame), symbol in zip(tables.items(), ["circle", "diamond"]):
            now = frame.iloc[step - 1]
            shown.append((name, now))
            series += [{"type": "line", "name": f"{name} 경로", "symbolSize": 11, "data": frame.iloc[:step][["x", "y"]].values.tolist()},
                       c.marker(f"{name} 현재", (now.x, now.y), size=24, symbol=symbol)]
        cols = st.columns(len(shown))
        for col, (name, now) in zip(cols, shown):
            col.metric(f"{name} · {now.시각:%H:%M:%S}", f"({now.x:.1f}, {now.y:.1f})", border=True)
        c.room_chart(series, alt="방 지도 위의 추정 위치와 이동 경로, 모델별", height=480)
        merged = pd.concat({name: frame for name, frame in tables.items()}, names=["모델"]).reset_index(level=0)
        st.dataframe(merged, hide_index=True, alt="모델별 시간대별 추정 좌표")
        st.download_button("결과 CSV 받기", merged.to_csv(index=False).encode("utf-8-sig"), "prediction.csv", "text/csv", icon=":material/download:")
