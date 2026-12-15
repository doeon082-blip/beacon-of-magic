# 결과 해설: 무슨 기법을 썼고, 왜 이런 결과가 나왔는지
import inspect

import numpy as np
import pandas as pd
import streamlit as st

import common as c
import preprocess as pre

st.write("이 앱의 결과가 **신호를 어떻게 모으고(전처리), 무엇을 믿고(거리 식), 어떻게 배웠는지(학습)** 설명합니다. 안 통한 기법도 숨기지 않고 보여 줍니다.")

st.subheader("1. 신호가 위치가 되기까지", anchor=False)
st.mermaid_chart("""
flowchart LR
    A["비콘 6개의 신호 (RSSI)"] --> B["10초 묶음: 비콘마다 가장 강한 값"]
    B --> C["최근 5개 묶음 중 가장 강한 값 (50초 구간)"]
    C --> D["거리 식으로 대략의 위치 2개 만들기"]
    C --> E["신호 12개 + 위치 2개 = 입력 14개"]
    D --> E
    E --> F["DNN 64-32 (3개 모델 평균)"]
    C --> G["거리 모델: 신호가 비슷한 격자점 20개 평균"]
    F --> H["반씩 섞기"]
    G --> H
    H --> I["방 안으로 자르기 = 추정 위치 x, y"]
""", alt="신호를 10초 묶음과 50초 평탄화로 정리하고, 신경망과 거리 모델의 답을 반씩 섞어 위치를 내는 흐름도")

left, right = st.columns(2)
with left:
    st.markdown("**거리 식 (경로손실)**")
    st.latex(r"d = 10^{\frac{P_{1m} - \mathrm{RSSI}}{10\,n}}")
    st.latex(r"w_i = \frac{1}{\max(d_i,\,0.3)^2},\qquad \hat{p} = \frac{\sum_i w_i\,p_i}{\sum_i w_i}")
    st.caption("`P1m`은 비콘에서 1m 떨어졌을 때 신호, `n`은 경로손실 지수입니다. 가까운 비콘일수록 크게 믿고 비콘 좌표를 평균해 대략의 위치를 만듭니다.")
with right:
    st.markdown("**10초 묶음 값을 고르는 코드 (`pick_value`)**")
    st.code(inspect.getsource(pre.pick_value), language="python")
    st.caption("신호는 가끔만 잡히고, 사람 몸이나 벽에 가리면 약해집니다. 그래서 평균·중앙값 대신 가장 강한 값을 씁니다. (1.964 m → 1.718 m)")

st.subheader("2. 왜 1.5 m가 안 될까: 신호가 흔들립니다", anchor=False)
data = c.collected()
if not data.empty:
    spread = data.groupby(["x", "y", "beacon_id"]).rssi.std().dropna()
    median_std = float(spread.median())
    factor = 10 ** (median_std / (10 * 2.5))
    c.metrics([("같은 자리·같은 비콘 신호의 흔들림 (표준편차 중앙값)", f"{median_std:.1f} dB"), ("거리로 바꾸면 (n = 2.5일 때)", f"약 {factor:.2f}배")])
    st.latex(r"\frac{d_{+\sigma}}{d} = 10^{\sigma / (10\,n)}")
    st.caption(f"가만히 서 있어도 신호가 {median_std:.1f} dB씩 흔들리고, 그것이 거리로는 약 {factor:.2f}배의 차이입니다. 이 흔들림은 모델을 키우거나 더 학습한다고 사라지지 않습니다. "
               "신호를 오래 모을수록(구간을 길게) 줄지만, 그러면 움직임에 늦게 따라옵니다.")

st.subheader("3. 과소적합과 과적합: 학습량은 적당한가", anchor=False)
curve = c.table("learning_curve.csv")
if curve is not None:
    pick = curve[curve.epoch.isin([5, 10, 20, 30, 40, 60, 80, 100, 120, 160, 200, 240])]
    long = pd.DataFrame({"에폭": pick.epoch.astype(str), "학습한 좌표 오차": pick.train_m, "검증 좌표 오차 (학습에서 뺀 4곳)": pick.val_m, "새 좌표 오차 (시험)": pick.test_m})
    st.echarts_chart({"legend": {"top": 0}, "tooltip": {"trigger": "axis"}, "textStyle": {"fontSize": 14}, "grid": {"left": 55, "right": 20, "top": 50, "bottom": 45},
                      "dataset": {"source": long}, "xAxis": {"type": "category", "name": "에폭(학습 횟수)"}, "yAxis": {"type": "value", "name": "오차 (m)", "min": 0.8},
                      "series": [{"type": "line", "symbolSize": 9, "encode": {"x": "에폭", "y": "학습한 좌표 오차"}},
                                 {"type": "line", "symbolSize": 9, "encode": {"x": "에폭", "y": "검증 좌표 오차 (학습에서 뺀 4곳)"}},
                                 {"type": "line", "symbolSize": 9, "encode": {"x": "에폭", "y": "새 좌표 오차 (시험)"},
                                  "markLine": {"symbol": "none", "data": [{"xAxis": "80"}], "label": {"formatter": "지금 설정 80", "fontSize": 14}}}]},
                     height=360, alt="학습 횟수에 따른 학습, 검증, 새 좌표 오차. 20에폭 이전은 모두 높아 과소적합이고 40에서 160 사이가 평평하며 240에서 새 좌표 오차가 다시 오르는 과적합")
    early = curve.set_index("epoch")
    st.write(f"**지금 설정(80에폭)은 적당한 구간 안에 있습니다.** 20에폭 이하는 학습한 좌표에서도 틀리는 과소적합입니다(10에폭 {early.loc[10, 'train_m']:.2f} m, 새 좌표 {early.loc[10, 'test_m']:.2f} m). "
             f"40에폭에서 160에폭까지는 새 좌표 오차가 {early.loc[40:160, 'test_m'].min():.2f}~{early.loc[40:160, 'test_m'].max():.2f} m로 거의 같고, "
             f"240에폭이 되면 학습한 좌표 오차는 {early.loc[240, 'train_m']:.2f} m까지 내려가는데 새 좌표 오차는 {early.loc[240, 'test_m']:.2f} m로 올라갑니다. 표본을 외우는 과적합입니다.")
guards = pd.DataFrame([
    ("가중치 감쇠 1e-4", "가중치가 커져 표본을 외우는 것을 막습니다.", "반영 (1e-3보다 새 좌표 오차가 작았음)"),
    ("학습 중 잡음 5 dB", "신호가 흔들려도 같은 답을 내도록 매번 잡음을 더해 학습합니다.", "반영"),
    ("드롭아웃 0.1", "일부 연결을 무작위로 끄며 학습합니다.", "반영"),
    ("시드 3개 평균", "초기값에 따른 들쭉날쭉함을 줄입니다.", "반영"),
    ("구역 균형", "표본이 많은 구역에 치우치지 않게 합니다.", "반영"),
    ("좌표 단위 검증", "같은 좌표를 학습과 시험에 같이 쓰지 않아 외운 점수에 속지 않습니다.", "반영"),
    ("자동 멈춤 (참을성 40)", "검증 오차가 오래 안 줄면 멈추고 가장 좋았던 때로 되돌립니다. 시험 오차는 1.913 m로 80에폭 고정(1.906 m)과 같았습니다.", "안전장치로만 제공 (학습 데모에서 켤 수 있음)"),
], columns=["장치", "하는 일", "서비스 모델에서"])
st.dataframe(guards, hide_index=True, alt="과적합과 과소적합을 막는 장치와 반영 여부", column_config={"하는 일": st.column_config.TextColumn(width="large")})

st.subheader("4. 써 본 기법과 결과", anchor=False)
tech = c.table("technique_results.csv")
if tech is not None:
    tech = tech.assign(change=(tech.after_m - tech.before_m).round(3))
    view = pd.DataFrame({"단계": tech.step, "기법": tech.technique, "전": tech.before_m, "후": tech.after_m, "변화 (m)": tech.change,
                         "서비스에 반영": tech.adopted, "이유": tech.why})
    st.echarts_chart({"tooltip": {}, "legend": {}, "grid": {"left": 40, "right": 40, "top": 40, "bottom": 30},
                      "dataset": {"source": pd.DataFrame({"단계": [f"{s}" for s in tech.step], "반영함 (오차가 줄어듦)": tech.change.where(tech.adopted == "예"),
                                                          "반영 안 함": tech.change.where(tech.adopted != "예")})},
                      "xAxis": {"type": "category", "name": "단계"}, "yAxis": {"type": "value", "name": "오차 변화 (m)  - 작을수록 좋음"},
                      "series": [{"type": "bar", "name": "반영함 (오차가 줄어듦)", "encode": {"x": "단계", "y": "반영함 (오차가 줄어듦)"}},
                                 {"type": "bar", "name": "반영 안 함", "encode": {"x": "단계", "y": "반영 안 함"}}]},
                     height=320, alt="기법 단계별 오차 변화. 1·2단계만 오차를 줄여 반영했고 나머지는 변화가 없거나 나빠져 반영하지 않음")
    st.dataframe(view, hide_index=True, alt="써 본 기법, 전후 오차, 반영 여부와 이유",
                 column_config={"전": st.column_config.NumberColumn(format="%.3f"), "후": st.column_config.NumberColumn(format="%.3f"),
                                "변화 (m)": st.column_config.NumberColumn(format="%+.3f"), "이유": st.column_config.TextColumn(width="large")})
    st.caption("같은 시험(좌표 25곳을 하나씩 빼고 맞히기, 모델 3개 평균, 거리 모델과 반씩 섞기)에서 나온 평균 오차입니다. 단계 3~9의 실험은 개별 스크립트로 돌린 결과를 정리한 것이고, "
               "지금 설정(kfold.py)과 통합(combined.py)·모델 비교(model_zoo.py)·반응 속도의 코드는 프로젝트에 있습니다.")

st.subheader("5. 튄 값 잡기", anchor=False)
filters = c.table("filter_compare.csv")
if filters is not None:
    view = filters.rename(columns={"filter": "방식", "error_m": "평균 오차 (m)", "p90_error_m": "90% 오차 (m)", "step_m": "한 칸 사이 움직임 (m)", "jump_over_2m": "2 m 넘게 튄 비율",
                                   "spiky_error_m": "튄 값 섞었을 때 오차 (m)", "spiky_p90_m": "튄 값 섞었을 때 90% (m)"})
    st.write("모델이 내는 위치는 묶음마다 조금씩 흔들리고 가끔 크게 튑니다. 화면에 보이는 점만 필터로 다듬었습니다. 좌표를 하나씩 빼고 시험한 예측을 시간 순서대로 필터에 넣어 쟀습니다.")
    st.dataframe(view, hide_index=True, alt="튄 값을 거르는 방식별 오차와 움직임",
                 column_config={"2 m 넘게 튄 비율": st.column_config.NumberColumn(format="percent"), "평균 오차 (m)": st.column_config.NumberColumn(format="%.3f"),
                                "튄 값 섞었을 때 오차 (m)": st.column_config.NumberColumn(format="%.3f")})
    st.write("**이 앱의 추적 필터**는 지수평균에 \"4 m 넘게 튄 값은 두 번까지 거의 믿지 않기\"를 더한 것입니다. 평소에는 오차가 1.688에서 1.675 m로 조금 줄고 2 m 넘게 튀는 일이 없어지며, "
             "일부러 튄 값을 8% 섞으면 1.979에서 1.728 m로 막아 냅니다. 한 번 튄 값에는 끌려가지 않고, 같은 자리가 계속되면 곧 새 자리로 따라갑니다.")
st.write("**실시간에서 위치가 튀던 원인 하나를 고쳤습니다.** 묶음은 시계 기준 10초 단위로 나뉘는데, 진행 중인 마지막 묶음은 표본이 몇 개뿐이라 값이 낮게 나오고 안 잡힌 비콘도 생깁니다. "
         "그 묶음까지 쓰면 위치가 4초마다 0.34 m씩 움직였고, 끝난 묶음만 쓰면 0.18 m였습니다. 지금은 끝난 묶음만 씁니다. 대신 위치가 최대 한 묶음 길이만큼 늦게 나옵니다.")

st.subheader("6. 정직한 한계", anchor=False)
with st.expander("이 숫자를 어디까지 믿어도 될까요?", icon=":material/rule:"):
    st.markdown(
        "- **검증과 시험을 따로 떼지 않았습니다.** 25개 좌표를 하나씩 빼는 교차 검증이 두 역할을 겸합니다. 설정도 같은 교차 검증으로 골랐으므로 숫자가 조금 낙관적입니다. "
        "(설정 선택까지 안쪽에서 다시 돌려 본 결과는 1.688 대 1.698로 차이가 작았습니다.)\n"
        "- **8:2 검증(1.80 m)은 좌표로 나눈 게 아닙니다.** 같은 좌표의 묶음이 양쪽에 들어가서 새 좌표 성능보다 낙관적일 수 있습니다.\n"
        "- **움직임 시험은 단순합니다.** 모은 데이터가 전부 가만히 서서 모은 것이라, 걸어서 움직일 때의 반응은 자리를 바꿔 이어 붙여 흉내 냈습니다.\n"
        "- **한 사람의 한 기기 기준입니다.** 다른 폰으로 쓰면 신호 세기가 달라 오차가 커질 수 있습니다.\n"
        "- **목표 1.5 m는 아직 못 넘었습니다.** 가장 좋은 모델도 1.69 m입니다.")
