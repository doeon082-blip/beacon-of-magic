# 모델 연구소: 여러 기법으로 학습한 모델을 비교하고 직접 시험합니다. 모델은 모델마다 따로 저장돼 있고 서로 섞지 않습니다.
import csv
import io
import time

import numpy as np
import pandas as pd
import streamlit as st

import common as c
import predict
import zoo

mode = st.segmented_control("반응 속도 모드", list(c.MODE_LABELS), format_func=c.MODE_LABELS.get, default="accurate", required=True, key="lab_mode",
                            help="평탄화 구간이 짧을수록 움직임에 빨리 따라가지만 신호가 덜 모여 오차가 커집니다. 모드마다 모델을 따로 학습했습니다.")
choices = c.data_choices() or {zoo.DEFAULT_DATA: zoo.DATA[zoo.DEFAULT_DATA]}
data = st.segmented_control("학습에 쓴 데이터", list(choices), format_func=choices.get, default=next(iter(choices)), required=True, key="lab_data",
                            help="내 데이터는 내 기기로 모은 25개 좌표, 통합 데이터는 거기에 다른 사람의 데이터를 기기 차이 보정 후 합친 것입니다. 두 모델은 서로 섞이지 않고 따로 저장돼 있습니다.")
compare = c.table(c.compare_name(mode, data))
if compare is None:
    st.info(f"{choices[data]}, {c.MODE_LABELS[mode]} 모드의 시험 결과가 아직 없습니다. model1_simple_dnn/model_zoo.py를 먼저 실행하세요.")
    st.stop()

real = compare[compare.family != "섞기"].sort_values("error_m").reset_index(drop=True)  # 섞기는 실험일 뿐 모델로 제공하지 않음
ranking_tab, data_tab, speed_tab, test_tab, about_tab = st.tabs(["순위표", "데이터별 비교", "속도와 정확도", "직접 테스트", "모델 소개"])

with ranking_tab:
    families = list(dict.fromkeys(real.family))
    picked = st.pills("계열", families, selection_mode="multi", default=families, key="lab_family")
    view = real[real.family.isin(picked)]
    if view.empty:
        st.warning("계열을 하나 이상 골라 주세요.")
    else:
        best = real.iloc[0]
        dnn = real[real.model.str.startswith("DNN 64-32")].iloc[0]
        c.metrics([("1위", best.model.split(" (")[0], f"{best.error_m:.3f} m"), ("지금 쓰는 DNN", f"{dnn.error_m:.3f} m"),
                   ("목표 1.5 m까지", f"{best.error_m - c.TARGET_M:+.2f} m"), ("시험한 기법", f"{len(real)}가지")])
        wide = pd.DataFrame({"model": view.model, **{fam: view.error_m.where(view.family == fam).round(3) for fam in picked}})
        series = [{"type": "bar", "name": fam, "stack": "all", "encode": {"x": fam, "y": "model"},
                   **({"markLine": {"symbol": "none", "data": [{"xAxis": c.TARGET_M}], "lineStyle": {"color": "#FFD60A", "width": 2}, "label": {"formatter": "목표 1.5 m", "position": "end", "color": "#FFD60A", "fontSize": 16, "fontWeight": "bold"}}} if i == 0 else {})}
                  for i, fam in enumerate(picked)]
        c.echart({"legend": {}, "tooltip": {}, "grid": {"left": 230, "right": 30, "top": 40, "bottom": 30},
                          "dataset": {"source": wide}, "xAxis": {"type": "value", "name": "오차 (m)", "min": 1.0},
                          "yAxis": {"type": "category", "inverse": True}, "series": series},
                         height=60 + 40 * len(view), alt=f"{choices[data]}로 학습한 {c.MODE_LABELS[mode]} 모드에서 기법별 평균 오차. 1위는 {best.model.split(' (')[0]}이고 목표 1.5m에는 모두 못 미침")
        st.dataframe(view.rename(columns={"model": "모델", "family": "계열", "error_m": "오차 (m)", "alone_error_m": "모델만 (m)", "within_1_5m": "1.5m 이내",
                                          "within_2m": "2m 이내", "within_3m": "3m 이내", "zone_accuracy": "구역 맞히기", "better_points": "DNN보다 좋은 좌표"}),
                     hide_index=True, alt="기법별 오차와 정확도 표",
                     column_config={"오차 (m)": st.column_config.NumberColumn(format="%.3f"), "모델만 (m)": st.column_config.NumberColumn(format="%.3f"),
                                    **{k: st.column_config.ProgressColumn(k, min_value=0, max_value=1, format="percent") for k in ("1.5m 이내", "2m 이내", "3m 이내", "구역 맞히기")}})
        st.write("시험: 내가 모은 좌표를 하나씩 빼고 그 좌표를 맞히게 합니다. 오차는 '서비스 방식'(모델 답과 거리 모델 답을 반씩 섞음)이고, '모델만'은 섞지 않은 값입니다. "
                   "분류 모델은 학습한 좌표 칸 사이에서만 답할 수 있어 새 좌표에서 불리합니다.")
        mixes = compare[compare.family == "섞기"]
        if not mixes.empty:
            with st.expander("참고: 모델끼리 섞어 보면?"):
                st.write("모델 둘 이상의 답을 평균내 본 실험입니다. 모델은 섞이지 않게 따로 보관하므로 화면에서 제공하지 않습니다.")
                st.dataframe(mixes[["model", "error_m", "alone_error_m"]].rename(columns={"model": "섞은 조합", "error_m": "오차 (m)", "alone_error_m": "모델만 (m)"}),
                             hide_index=True, alt="모델을 섞었을 때의 오차")

with data_tab:
    others = {key: c.table(c.compare_name(mode, key)) for key in zoo.DATA}
    others = {key: f for key, f in others.items() if f is not None}
    if len(others) < 2:
        st.info("두 데이터의 시험 결과가 모두 있어야 비교할 수 있습니다. 통합 데이터 결과는 model_zoo.py combined로 만듭니다.")
    else:
        names_both = [m for m in real.model]
        table = pd.DataFrame({"model": names_both, **{zoo.DATA[k]: [f.set_index("model").error_m.get(m, np.nan) for m in names_both] for k, f in others.items()}}).round(3)
        table["차이 (통합 - 내 데이터)"] = (table[zoo.DATA["combined"]] - table[zoo.DATA["mine"]]).round(3)
        better = int((table["차이 (통합 - 내 데이터)"] < 0).sum())
        c.metrics([("통합이 더 나은 모델", f"{better} / {len(table)}개"), ("평균 차이", f"{table['차이 (통합 - 내 데이터)'].mean():+.3f} m"),
                   ("내 데이터 1위", table.loc[table[zoo.DATA["mine"]].idxmin(), "model"].split(" (")[0]), ("통합 데이터 1위", table.loc[table[zoo.DATA["combined"]].idxmin(), "model"].split(" (")[0])])
        c.echart({"legend": {"top": 0}, "tooltip": {"trigger": "axis"}, "textStyle": {"fontSize": 16}, "grid": {"left": 50, "right": 20, "top": 50, "bottom": 120},
                          "dataset": {"source": table[["model", zoo.DATA["mine"], zoo.DATA["combined"]]]}, "xAxis": {"type": "category", "axisLabel": {"rotate": 50, "interval": 0}},
                          "yAxis": {"type": "value", "name": "오차 (m)", "min": 1.2}, "series": [{"type": "bar"}, {"type": "bar"}]},
                         height=540, alt=f"{c.MODE_LABELS[mode]} 모드에서 기법마다 내 데이터로 학습한 모델과 통합 데이터로 학습한 모델의 오차 비교")
        st.dataframe(table.rename(columns={"model": "모델"}), hide_index=True, alt="기법별 내 데이터와 통합 데이터 오차와 차이",
                     column_config={k: st.column_config.NumberColumn(format="%.3f") for k in table.columns if k != "model"})
        st.write("두 모델은 같은 시험(내가 모은 좌표를 하나씩 빼고 맞히기)으로 쟀습니다. 통합 데이터는 그 좌표를 모든 수집자 데이터에서 뺀 채 학습합니다.")

with speed_tab:
    st.subheader("모드별 오차", anchor=False)
    frames = {key: c.table(c.compare_name(key, data)) for key in c.MODE_LABELS}
    done = {key: f for key, f in frames.items() if f is not None}
    if len(done) < 2:
        st.info("다른 모드의 시험 결과가 아직 없습니다. model_zoo.py balanced fast를 먼저 실행하세요.")
    else:
        names = [m for m in real.model]
        wide = pd.DataFrame({"model": names, **{c.MODE_LABELS[k]: [f.set_index("model").error_m.get(m, np.nan) for m in names] for k, f in done.items()}})
        c.echart({"legend": {}, "tooltip": {"trigger": "axis"}, "grid": {"left": 50, "right": 20, "top": 40, "bottom": 110},
                          "dataset": {"source": wide.round(3)}, "xAxis": {"type": "category", "axisLabel": {"rotate": 50, "interval": 0}},
                          "yAxis": {"type": "value", "name": "오차 (m)", "min": 1.2}, "series": [{"type": "bar"} for _ in done]},
                         height=520, alt="기법마다 정확·균형·빠름 모드의 오차. 구간이 짧을수록 오차가 커짐")
    sweep = c.table("latency_sweep.csv")
    st.subheader("움직인 뒤 얼마나 빨리 따라올까", anchor=False)
    if sweep is None:
        st.info("반응 속도 시험 결과가 아직 없습니다.")
    else:
        st.write("A 자리에 있다가 B 자리로 옮겼을 때(B 좌표는 학습에서 뺌), 옮긴 지 몇 초 뒤에 얼마나 틀리는지. 걸어서 움직인 기록이 아니라 자리를 바꿔 이어 붙인 시험이라 실제보다 단순합니다.")
        methods = st.pills("평탄화 방식", list(sweep.method), selection_mode="multi", default=list(sweep.method[:3]), key="lab_methods")
        if methods:
            cols = ["after_10s_m", "after_20s_m", "after_30s_m", "after_40s_m", "after_50s_m"]
            chosen = sweep.set_index("method").loc[methods]
            line = pd.DataFrame({"옮긴 뒤": ["10초", "20초", "30초", "40초", "50초"], **{m: chosen.loc[m, cols].astype(float).round(2).values for m in methods}})
            c.echart({"legend": {}, "tooltip": {"trigger": "axis"}, "grid": {"left": 50, "right": 20, "top": 50, "bottom": 40},
                              "dataset": {"source": line}, "xAxis": {"type": "category"}, "yAxis": {"type": "value", "name": "오차 (m)"},
                              "series": [{"type": "line", "symbolSize": 10, "markLine": {"symbol": "none", "data": [{"yAxis": 2, "name": "2 m"}]}} if i == 0 else {"type": "line", "symbolSize": 8}
                                         for i, _ in enumerate(methods)]},
                             height=380, alt="옮긴 뒤 시간이 지날수록 오차가 줄어드는 정도, 평탄화 방식별")
            st.dataframe(sweep.rename(columns={"method": "방식", "window_sec": "묶음 (초)", "windows": "묶음 개수", "decay_db": "감쇠 (dB)", "span_sec": "구간 (초)",
                                               "error_m": "정상 상태 오차 (m)", "after_10s_m": "10초 뒤", "after_20s_m": "20초 뒤", "after_30s_m": "30초 뒤",
                                               "after_40s_m": "40초 뒤", "after_50s_m": "50초 뒤", "settle": "2m 안으로 안정"}),
                         hide_index=True, alt="평탄화 방식별 정상 상태 오차와 옮긴 뒤 오차")
    st.subheader("모델 한 번 계산하는 시간", anchor=False)
    metas = [zoo.read_meta(m, mode, data) for m in zoo.available(mode, data)]
    metas = [m for m in metas if m and m.get("cv") and "latency_ms" in m]
    if metas:
        scatter = pd.DataFrame({"model": [m["name"] for m in metas], "ms": [m["latency_ms"] for m in metas], "error": [round(m["cv"]["error_m"], 3) for m in metas]})
        c.echart({"tooltip": {"trigger": "item"}, "grid": {"left": 60, "right": 30, "top": 30, "bottom": 50},
                          "xAxis": {"type": "log", "name": "한 번 계산 (ms, 로그 눈금)"}, "yAxis": {"type": "value", "name": "오차 (m)", "min": 1.5},
                          "dataset": {"source": scatter},
                          "series": [{"type": "scatter", "symbolSize": 14, "encode": {"x": "ms", "y": "error", "tooltip": ["model", "ms", "error"]},
                                      "label": {"show": True, "formatter": "{@model}", "position": "right", "fontSize": 16}}]},
                         height=420, alt="모델별 한 번 계산하는 시간과 오차. 대부분 1~10ms로 충분히 빠름")
        st.write("묶음 하나(10초치 신호)를 읽어 위치를 내는 데 걸리는 시간, 이 컴퓨터의 CPU 기준입니다. 모든 모델이 10ms 안쪽이라 지연은 계산이 아니라 신호를 모으는 시간(평탄화 구간)에서 생깁니다.")

with test_tab:
    ready = c.zoo_models(mode, data)
    if not ready:
        st.info(f"{choices[data]}, {c.MODE_LABELS[mode]} 모드로 학습한 모델이 없습니다. model1_simple_dnn/train_zoo.py를 먼저 실행하세요.")
        st.stop()
    names = {m: zoo.SPECS[m].name for m in ready}
    st.write(f"신호를 주면 {choices[data]}로 학습한 모델이 모델마다 **따로** 위치를 맞힙니다. 모델끼리 평균내지 않습니다.")
    sources = ["저장된 신호 한 장", "신호 직접 입력", "CSV 올리기"]
    source = st.segmented_control("신호를 어디서 가져올까요?", sources, default=sources[0], required=True, key="lab_source")
    inp, truth = None, None
    if source == sources[0]:
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        point = left.selectbox("내가 모은 데이터 중 어느 좌표의 신호 한 장을 꺼낼까요?", [None, *c.points(mode)], format_func=lambda p: "아무 데서나" if p is None else f"({p[0]:g}, {p[1]:g})", key="lab_point")
        seed = st.session_state.setdefault("lab_seed", 1)
        if right.button("다시 뽑기", icon=":material/casino:", key="lab_draw"):
            st.session_state.lab_seed = seed = seed + 1
        inp, truth = c.draw_sample(mode, point, seed if point is None else seed * 7919 + int(point[0] * 10) * 31 + int(point[1] * 10))
        st.write(f"꺼낸 신호의 실제 좌표: ({truth[0]:g}, {truth[1]:g}). 모델은 이 좌표를 모르고 신호만 보고 맞힙니다. 한 장이라 점이 움직이지 않습니다.")
    elif source == sources[1]:
        start = pd.DataFrame({"비콘": c.BEACONS, "신호 (dBm)": [-60.0, -52.0, -66.0, -70.0, -58.0, -74.0]})
        edited = st.data_editor(start, hide_index=True, disabled=["비콘"], key="lab_editor", alt="비콘별 신호 세기 입력표",
                                column_config={"신호 (dBm)": st.column_config.NumberColumn("신호 (dBm)", min_value=-100, max_value=-20, step=1, help="비우면 안 잡힌 비콘")})
        values = {r["비콘"]: (None if pd.isna(r["신호 (dBm)"]) else float(r["신호 (dBm)"])) for _, r in edited.iterrows()}
        if sum(v is not None for v in values.values()) >= 2:
            inp = zoo.values_inputs(values, mode)
            st.write("시간 모델(CNN·RNN)은 같은 신호를 되풀이해서 읽습니다 (가만히 서 있는 경우).")
        else:
            st.warning("비콘 신호를 두 개 이상 넣어 주세요.")
    else:
        uploaded = st.file_uploader("수집 CSV (timestamp, beacon_id, rssi 열)", type="csv", key="lab_file")
        if uploaded:
            rows = predict.parse_records(csv.DictReader(io.StringIO(uploaded.getvalue().decode("utf-8-sig", errors="replace"))))
            everything = zoo.make_inputs(rows, mode=mode) if rows else None
            if everything is None or not len(everything):
                st.error("읽을 수 있는 행이 없습니다. 열 이름과 비콘 ID를 확인하세요.")
            else:
                step = st.slider("시점", 1, len(everything), len(everything), key="lab_step") if len(everything) > 1 else 1
                inp = everything.take([step - 1])
                span = c.pre.MODES[mode]["window_sec"] * c.pre.MODES[mode]["ma_size"]
                st.write(f"{inp.times[0][1]:%H:%M:%S} 시점 (직전 {span}초 구간의 신호)")
    if inp is not None:
        pick = st.pills("시험할 모델", list(names), selection_mode="multi", default=list(names), format_func=names.get, key="lab_pick")
        readout = st.segmented_control("답 보기", ["모델 단독", "서비스 방식"], default="모델 단독", required=True, key="lab_readout",
                                       help="서비스 방식은 모델 답과 거리 모델 답을 반씩 섞은 값입니다. 모델끼리 섞는 것이 아니라 모델과 거리 식을 섞습니다.")
        rows = []
        for model_id in pick:
            start = time.perf_counter()
            alone = ready[model_id].predict(inp)[0]
            ms = (time.perf_counter() - start) * 1000
            served = zoo.served(alone[None, :], inp)[0]
            row = {"모델": names[model_id], "계열": zoo.SPECS[model_id].family, "단독 x": round(float(alone[0]), 2), "단독 y": round(float(alone[1]), 2),
                   "서비스 x": round(float(served[0]), 2), "서비스 y": round(float(served[1]), 2), "계산 (ms)": round(ms, 1)}
            if truth:
                row["단독 오차 (m)"], row["서비스 오차 (m)"] = round(c.distance(alone, truth), 2), round(c.distance(served, truth), 2)
            rows.append(row)
        if rows:
            result = pd.DataFrame(rows)
            xs, ys = ("단독 x", "단독 y") if readout == "모델 단독" else ("서비스 x", "서비스 y")
            series = ([c.marker("진짜 위치", truth, size=28, ripple=True)] if truth else [])
            series += [c.marker(r["모델"], (r[xs], r[ys]), size=18, symbol=["circle", "diamond", "rect", "triangle", "roundRect", "pin"][i % 6]) for i, r in enumerate(rows)]
            c.room_chart(series, alt=f"모델별 추정 위치({readout})" + (", 진짜 위치와 비교" if truth else ""), height=520)
            if truth:
                error_column = "단독 오차 (m)" if readout == "모델 단독" else "서비스 오차 (m)"
                best = result.loc[result[error_column].idxmin()]
                st.success(f"이 신호에서 가장 가까이 맞힌 모델: **{best['모델']}** ({best[error_column]:.2f} m). 한 장만으로는 운이 섞여서, 순위는 순위표(25개 좌표 시험)를 보세요.")
            st.dataframe(result, hide_index=True, alt="모델별 추정 좌표와 오차, 계산 시간")

with about_tab:
    for model_id in zoo.available(mode, data):
        meta = zoo.read_meta(model_id, mode, data)
        score = (meta.get("cv") or {}).get("error_m")
        with st.expander(f"{meta['name']}" + (f"  ·  오차 {score:.3f} m" if score else ""), icon=":material/model_training:"):
            st.badge(meta["family"], color="violet")
            st.write(meta["how"])
            st.write(zoo.SPECS[model_id].note)
            c.metrics([("학습 좌표", f"{meta['points']}곳"), ("학습 묶음", f"{meta['windows']:,}개"), ("균형 맞춘 표본", f"{meta['train_samples']:,}개"),
                       ("한 번 계산", f"{meta.get('latency_ms', 0):.1f} ms")])
            st.json(meta.get("settings", {}), expanded=False)
            others_used = f" (다른 수집자 {meta['collectors']}명, 이름은 비공개)" if meta.get("collectors") else ""
            st.write(f"학습 데이터: **{meta['data']}**{others_used} · 묶음 {meta['window_sec']}초 x {meta['ma_size']}개 · 저장: output/zoo/{data}/{mode}/{model_id}/ · {meta['trained_at']}")
