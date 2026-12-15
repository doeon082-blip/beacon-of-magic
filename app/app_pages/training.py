# 학습 방식과 데모: 어떤 학습인지, 모델마다 어떤 데이터로 학습했는지, 직접 학습시켜 보는 데모
import time

import numpy as np
import pandas as pd
import streamlit as st
import torch

import common as c
import kfold
import train_demo
import zoo

about_tab, data_tab, demo_tab = st.tabs(["어떤 학습인가", "학습에 쓴 데이터", "학습 데모"])

# ---------- 어떤 학습인가 ----------
with about_tab:
    st.write("이 앱의 모델은 모두 **지도학습(회귀)** 입니다. 신호를 모은 자리의 좌표를 정답으로 알려 주고, 신호만 보고 그 좌표(x, y)를 내도록 가르칩니다. "
             "정답을 아는 신호로 배우고, 정답을 모르는 처음 가는 자리에서 쓰는 것이 목적입니다.")
    st.mermaid_chart("""
flowchart LR
    A["비콘 6개 신호"] --> B["10초 묶음: 비콘마다 가장 센 값"]
    B --> C["최근 묶음 몇 개를 합쳐 흔들림 줄이기"]
    C --> D["입력 14개: 신호 6, 잡힘 6, 거리식 위치 2"]
    D --> E["모델이 x, y 계산"]
    E --> F["거리 모델과 반씩 섞기"]
    F --> G["방 안으로 자르기"]
    G --> H["필터로 튄 값 거르기 (화면에만)"]
""", alt="신호에서 위치까지의 흐름. 비콘 신호를 10초 묶음으로 모으고 평탄화해 입력 14개를 만들고 모델이 좌표를 계산한 뒤 거리 모델과 섞고 필터를 거친다")
    families = pd.DataFrame([{"모델": s.name, "계열": s.family, "배우는 방식": {"dnn": "신경망: 오차를 줄이는 방향으로 가중치를 조금씩 고침", "seq": "신경망: 시간 순서의 신호를 읽으며 가중치를 고침",
                                                                    "grid": "신경망: 방 지도 그림을 읽으며 가중치를 고침", "sklearn": "학습 표본을 저장하고 규칙 또는 곡면을 만듦",
                                                                    "classifier": "좌표를 칸으로 나눠 칸마다 확률을 배움"}[s.kind], "설명": s.how} for s in zoo.SPECS.values()])
    st.dataframe(families, hide_index=True, alt="모델별 계열과 배우는 방식과 설명", column_config={"설명": st.column_config.TextColumn(width="large")})
    st.subheader("신경망 학습 설정", anchor=False)
    settings = pd.DataFrame([
        ("에폭 (전체 데이터를 도는 횟수)", kfold.EPOCHS, "20 이하는 덜 배움, 200 이상은 외움. 40~160이 적당했습니다."),
        ("배치 크기", kfold.BATCH, "한 번에 보는 표본 수"),
        ("학습률", kfold.LR, "가중치를 한 번에 고치는 크기 (Adam)"),
        ("가중치 감쇠", kfold.WEIGHT_DECAY, "가중치가 커지는 것을 막아 외우기를 줄임"),
        ("학습 중 잡음", f"{kfold.NOISE * 100:.0f} dB", "신호가 흔들려도 같은 답을 내도록 매번 더함"),
        ("손실 함수", "SmoothL1", "튀는 표본의 영향이 제곱 오차보다 작음"),
        ("시드 (초기값) 개수", len(kfold.SEEDS), "여러 번 학습해 평균"),
    ], columns=["설정", "값", "뜻"]).astype({"값": str})
    st.dataframe(settings, hide_index=True, alt="신경망 학습 설정과 뜻", column_config={"뜻": st.column_config.TextColumn(width="large")})
    st.write("**시험 방식**: 내가 모은 좌표 25곳을 하나씩 빼고 학습한 뒤, 빼 놓은 좌표를 맞히게 합니다. 같은 좌표의 신호가 학습과 시험에 같이 들어가지 않아서 처음 가는 자리의 성능을 잽니다. "
             "통합 데이터도 같은 좌표를 모든 수집자에서 뺍니다.")

# ---------- 학습에 쓴 데이터 ----------
with data_tab:
    rows = []
    for data_key, data_label in zoo.DATA.items():
        for mode in c.pre.MODES:
            for model_id in zoo.available(mode, data_key):
                meta = zoo.read_meta(model_id, mode, data_key)
                rows.append({"데이터": data_label, "모드": c.pre.MODES[mode]["label"], "모델": meta["name"], "학습 좌표": meta["points"], "학습 묶음": meta["windows"],
                             "균형 맞춘 표본": meta["train_samples"], "함께 쓴 다른 수집자": meta.get("collectors", 0),
                             "시험 오차 (m)": (meta.get("cv") or {}).get("error_m"), "학습 시각": meta["trained_at"]})
    if not rows:
        st.info("학습된 모델이 없습니다. model1_simple_dnn/train_zoo.py를 먼저 실행하세요.")
    else:
        table = pd.DataFrame(rows)
        summary = table.groupby(["데이터", "모드"]).agg(모델=("모델", "count"), 좌표=("학습 좌표", "max"), 묶음=("학습 묶음", "max"), 다른_수집자=("함께 쓴 다른 수집자", "max")).reset_index()
        st.write("모델은 데이터 종류, 속도 모드, 기법마다 **따로** 학습해 따로 저장했습니다. 내 데이터로 학습한 것과 통합 데이터로 학습한 것은 가중치도 파일도 공유하지 않습니다.")
        st.dataframe(summary.rename(columns={"다른_수집자": "함께 쓴 다른 수집자", "모델": "저장된 모델"}), hide_index=True, alt="데이터와 모드별 저장된 모델 수와 학습 데이터 규모")
        which = st.segmented_control("자세히 볼 데이터", list(table["데이터"].unique()), default=table["데이터"].iloc[0], required=True, key="train_data_view")
        st.dataframe(table[table["데이터"] == which].drop(columns="데이터"), hide_index=True, alt=f"{which}로 학습한 모델별 학습 데이터와 시험 오차",
                     column_config={"시험 오차 (m)": st.column_config.NumberColumn(format="%.3f")})
        volume = c.table("volume_by_coordinate.csv")
        if volume is not None:
            st.subheader("좌표별 학습 묶음 수", anchor=False)
            st.write("내 데이터는 25곳이고, 통합 데이터는 다른 수집자가 간 자리까지 더해져 좌표가 더 많습니다. 좌표마다 쓰는 묶음은 40개까지로 제한해 한 자리에 쏠리지 않게 했습니다.")
            c.room_chart([c.value_points("좌표별 묶음 수 (제한 후)", volume.rename(columns={"windows_after_cap": "n"}), "n", 34)],
                         alt="통합 데이터의 좌표별 학습 묶음 수. 방 전체에 걸쳐 있음", visual_map={"min": 1, "max": 40, "dimension": 2, "inRange": {"color": c.HEAT["inRange"]["color"]}}, height=540)
        st.info("다른 수집자의 이름과 원본 데이터는 앱과 모델 파일 어디에도 넣지 않았습니다. 수집자 수만 표시합니다.", icon=":material/lock:")

# ---------- 학습 데모 ----------
with demo_tab:
    st.write("작은 신경망을 지금 여기서 학습시켜 봅니다. 에폭마다 오차가 줄어드는 모습을 보고, 마지막에 학습에 쓰지 않은 좌표를 맞혀 봅니다. 서비스 모델과 같은 설정이고 시드는 하나입니다.")
    try:
        import combined
        has_combined = combined.TOTAL.exists()
    except ImportError:
        combined, has_combined = None, False
    options = {k: v for k, v in zoo.DATA.items() if k == "mine" or has_combined}
    left, middle, right = st.columns(3)
    data = left.segmented_control("학습에 쓸 데이터", list(options), format_func=options.get, default="mine", required=True, key="demo_train_data",
                                  help="통합 데이터는 다른 수집자의 원본 데이터가 있는 컴퓨터에서만 고를 수 있습니다.")
    epochs = middle.slider("에폭", 5, 240, 80, 5, key="demo_epochs", help="20 이하는 덜 배우고(과소적합), 200 이상은 외웁니다(과적합).")
    hidden = right.segmented_control("신경망 크기", ["작은 망 64-32", "큰 망 128-64-32"], default="작은 망 64-32", required=True, key="demo_hidden")
    stop_col, point_col = st.columns([1, 2])
    patience = stop_col.number_input("자동 멈춤 참을성 (0이면 끔)", 0, 100, 0, 10, key="demo_patience", help="검증 오차가 이 에폭 동안 안 좋아지면 멈추고 가장 좋았던 때로 되돌립니다.")
    all_points = c.points()
    test_point = point_col.selectbox("시험할 좌표 (이 좌표는 학습에서 뺍니다)", all_points, index=min(12, len(all_points) - 1), format_func=lambda p: f"({p[0]:g}, {p[1]:g})", key="demo_test_point")

    if st.button("학습 시작", icon=":material/play_arrow:", type="primary", key="demo_train_go"):
        inputs, coords = c.labelled("accurate")
        test_mask = (coords == np.array(test_point, dtype=np.float32)).all(axis=1)
        if data == "combined":
            pool_x, _, pool_y, collectors = combined.zoo_training_set("accurate", hold_out=tuple(float(v) for v in test_point))
        else:
            pool_x, pool_y, collectors = inputs.smooth[~test_mask], coords[~test_mask], 0
        x, y, x_val, y_val = train_demo.split_pool(pool_x, pool_y, seed=0)
        x_test, y_test = inputs.smooth[test_mask], coords[test_mask]
        st.write(f"**{options[data]}**: 학습 {len(x):,}개 (구역 균형), 검증 {len(x_val):,}개 (학습에서 뺀 좌표 4곳), 시험 {len(x_test)}개"
                 + (f", 다른 수집자 {collectors}명 함께" if collectors else ""))
        chart_slot, status_slot = st.empty(), st.empty()
        history, result = [], None
        started = time.perf_counter()
        for row in train_demo.train_with_history(x, y, x_val, y_val, epochs, int(patience) or None, 0, None if hidden.startswith("작은") else (128, 64, 32)):
            if row.get("done"):
                result = row
                break
            history.append(row)
            if row["epoch"] % 5 == 0 or row["stopped"] or row["epoch"] == epochs:
                with chart_slot.container():
                    frame = pd.DataFrame(history).rename(columns={"epoch": "에폭", "train_m": "학습 오차", "val_m": "검증 오차"})[["에폭", "학습 오차", "검증 오차"]].round(3)
                    st.echarts_chart({"legend": {"top": 0}, "tooltip": {"trigger": "axis"}, "textStyle": {"fontSize": 14}, "grid": {"left": 55, "right": 20, "top": 50, "bottom": 45},
                                      "dataset": {"source": frame}, "xAxis": {"type": "category", "name": "에폭"}, "yAxis": {"type": "value", "name": "오차 (m)", "min": 0.8, "max": 4},
                                      "series": [{"type": "line", "showSymbol": False, "encode": {"x": "에폭", "y": "학습 오차"}}, {"type": "line", "showSymbol": False, "encode": {"x": "에폭", "y": "검증 오차"}}]},
                                     height=300, alt="학습이 진행되는 동안 학습 오차와 검증 오차가 줄어드는 모습")
                status_slot.write(f"{row['epoch']}에폭 · 학습 오차 {row['train_m']:.2f} m · 검증 오차 {row['val_m']:.2f} m")
                time.sleep(0.02)
        model, mean, std = result["model"], result["mean"], result["std"]
        with torch.no_grad():
            guess = model(torch.from_numpy(x_test)).numpy() * std + mean
        served = np.clip((guess + c.pre.distance_guess(x_test)) / 2, 0, zoo.ROOM)
        st.session_state.demo_train_result = {
            "history": history, "verdict": train_demo.diagnose(history), "stopped": history[-1]["stopped"], "best_epoch": result["best_epoch"], "epochs_run": len(history),
            "error_alone": float(np.linalg.norm(guess - y_test, axis=1).mean()), "error_served": float(np.linalg.norm(served - y_test, axis=1).mean()),
            "guess": served, "truth": tuple(float(v) for v in test_point), "label": options[data], "seconds": time.perf_counter() - started}

    saved = st.session_state.get("demo_train_result")
    if saved:
        verdict, reason = saved["verdict"]
        if saved["stopped"]:
            st.success(f"자동 멈춤이 {saved['epochs_run']}에폭에서 학습을 멈추고, 가장 좋았던 {saved['best_epoch']}에폭의 가중치로 되돌렸습니다. 과적합을 막은 경우입니다.")
        else:
            (st.success if verdict == "적정" else st.warning)(f"판정: **{verdict}**. {reason}")
        c.metrics([("학습 데이터", saved["label"]), ("학습 오차", f"{saved['history'][-1]['train_m']:.2f} m"), ("검증 오차", f"{saved['history'][-1]['val_m']:.2f} m"),
                   ("새 좌표 오차 (서비스 방식)", f"{saved['error_served']:.2f} m"), ("걸린 시간", f"{saved['seconds']:.1f}초")])
        series = [c.marker("진짜 위치", saved["truth"], size=28, ripple=True),
                  {"type": "scatter", "name": "묶음마다의 추정", "symbolSize": 9, "data": saved["guess"].round(2).tolist()},
                  c.marker("평균 추정", saved["guess"].mean(axis=0), size=22, symbol="diamond")]
        c.room_chart(series, alt="학습에서 뺀 좌표의 진짜 위치와 데모 모델이 묶음마다 낸 추정 위치", height=520)
        st.caption(c.MAP_HELP)
        st.write(f"모델 단독 오차는 {saved['error_alone']:.2f} m이고, 서비스 방식(거리 모델과 반씩 섞기)은 {saved['error_served']:.2f} m입니다. 시험 좌표 하나의 결과라 운이 섞입니다. "
                 "25개 좌표 전체 결과는 모델 연구소의 순위표를 보세요.")
