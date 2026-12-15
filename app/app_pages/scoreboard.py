# 내 데이터 vs 통합 데이터: 내 데이터 모델 vs 통합 데이터 모델. 같은 시험 문제(내 기기로 모은 좌표를 하나씩 빼고 맞히기)로 겨룹니다.
import pandas as pd
import streamlit as st

import common as c

summary, by_point = c.table("combined_compare_final.csv"), c.table("combined_by_coordinate_final.csv")
if summary is None or by_point is None:
    st.info("combined.py final을 실행하면 두 모델의 대결 결과가 표시됩니다.")
    st.stop()

mine, other = summary.iloc[0], summary.iloc[1]
st.write("**내 데이터 모델**은 내가 직접 모은 데이터(좌표 25곳)로만 학습했고, **통합 데이터 모델**은 다른 사람이 보내 준 데이터까지 합쳐 학습했습니다. "
         "의심스러운 수집자(좌표가 맞는지 확인이 안 된 것)와 신호가 크게 어긋난 기록은 뺐고, 폰마다 다른 신호 세기는 직선으로 맞춰 넣었습니다.")
c.metrics([("내 데이터 모델", f"{mine.error_m:.3f} m"), ("통합 데이터 모델", f"{other.error_m:.3f} m", f"{other.error_m - mine.error_m:+.3f} m"),
           ("통합 2 m 이내", f"{other.within_2m:.0%}", f"{other.within_2m - mine.within_2m:+.1%}"),
           ("통합 3 m 이내", f"{other.within_3m:.0%}", f"{other.within_3m - mine.within_3m:+.1%}")])
if other.error_m > mine.error_m:
    st.warning(f"지금은 **내 데이터 모델이 {other.error_m - mine.error_m:.3f} m 더 정확**합니다. 통합 데이터는 내 기기로 시험했을 때 도움이 되지 않았습니다. "
               "그래서 기본 답은 내 데이터 모델이 내고, 통합 모델은 따로 보관해 비교합니다.", icon=":material/balance:")
else:
    st.success("통합 데이터 모델이 더 정확합니다.", icon=":material/check_circle:")

st.subheader("방식별 오차", anchor=False)
c.echart({"tooltip": {"trigger": "axis"}, "grid": {"left": 250, "right": 40, "top": 30, "bottom": 30},
                  "dataset": {"source": summary[["variant", "error_m"]]}, "xAxis": {"type": "value", "name": "오차 (m)", "min": 1.2},
                  "yAxis": {"type": "category", "inverse": True},
                  "series": [{"type": "bar", "encode": {"x": "error_m", "y": "variant"}, "label": {"show": True, "position": "right", "formatter": "{@error_m} m"},
                              "markLine": {"symbol": "none", "data": [{"xAxis": c.TARGET_M}], "lineStyle": {"color": "#FFD60A", "width": 2}, "label": {"formatter": "목표 1.5 m", "position": "end", "color": "#FFD60A", "fontSize": 16, "fontWeight": "bold"}}}]},
                 height=60 + 60 * len(summary), alt="내 데이터만 학습한 방식이 가장 오차가 작고, 통합 방식들은 조금씩 더 큼. 목표 1.5m에는 모두 못 미침")
st.dataframe(summary.rename(columns={"variant": "방식", "error_m": "오차 (m)", "dnn_error_m": "DNN만 (m)", "within_1_5m": "1.5m 이내", "within_2m": "2m 이내",
                                     "within_3m": "3m 이내", "train_windows": "학습 묶음", "train_points": "학습 좌표"}),
             hide_index=True, alt="내 데이터 모델과 통합 방식들의 성능 비교표",
             column_config={"오차 (m)": st.column_config.NumberColumn(format="%.3f"), "DNN만 (m)": st.column_config.NumberColumn(format="%.3f"),
                            **{k: st.column_config.ProgressColumn(k, min_value=0, max_value=1, format="percent") for k in ("1.5m 이내", "2m 이내", "3m 이내")}})
st.write("시험: 내가 모은 좌표를 하나씩 빼고, 그 좌표에서 모은 모든 사람의 데이터도 학습에서 뺀 뒤 내 기기로 모은 그 좌표의 신호를 맞히게 합니다. "
           "검증과 시험을 따로 떼지 않은 교차 검증이라 숫자가 조금 낙관적일 수 있습니다.")

st.subheader("좌표별로 보면", anchor=False)
variants = list(summary.variant)
shown = st.pills("겨룰 방식", variants, selection_mode="multi", default=variants[:2], key="show_variants")
if shown:
    wide = by_point[by_point.variant.isin(shown)].pivot_table(index=["x", "y"], columns="variant", values="error_m").reset_index()
    wide = wide.sort_values(shown[0], ascending=False)
    wide["좌표"] = [f"({x:g}, {y:g})" for x, y in wide[["x", "y"]].values]
    c.echart({"tooltip": {"trigger": "axis"}, "legend": {}, "grid": {"left": 50, "right": 20, "top": 40, "bottom": 80},
                      "dataset": {"source": wide[["좌표", *shown]].round(2)}, "xAxis": {"type": "category", "axisLabel": {"rotate": 60, "interval": 0}},
                      "yAxis": {"type": "value", "name": "오차 (m)"},
                      "series": [{"type": "bar", **({"markLine": {"symbol": "none", "data": [{"yAxis": c.TARGET_M}], "lineStyle": {"color": "#FFD60A", "width": 2}, "label": {"formatter": "목표 1.5 m", "position": "insideEndTop", "color": "#FFD60A", "fontSize": 16, "fontWeight": "bold"}}} if i == 0 else {})}
                                 for i, _ in enumerate(shown)]},
                     height=420, alt="좌표별 오차, 선택한 방식끼리 비교. 구석과 가장자리 좌표의 오차가 큼")
    better = wide[shown[1]] < wide[shown[0]] - 0.05 if len(shown) > 1 else pd.Series(dtype=bool)
    if len(shown) > 1:
        st.write(f"{shown[1]}가 {shown[0]}보다 0.05 m 넘게 좋아진 좌표 {int(better.sum())}곳, 나빠진 좌표 {int((wide[shown[1]] > wide[shown[0]] + 0.05).sum())}곳.")

st.subheader("누가 어디를 채워 주나", anchor=False)
volume = c.table("volume_by_coordinate.csv")
if volume is not None:
    visited, new = volume[volume.mine_visited == 1], volume[volume.mine_visited == 0]
    c.room_chart([c.value_points("내가 가 본 좌표 (숫자 = 묶음 수)", visited, "windows", 30), c.value_points("다른 사람 데이터만 있는 좌표", new, "windows", 30)],
                 alt=f"좌표별 학습 묶음 수. 내가 가 본 좌표 {len(visited)}곳, 다른 사람 데이터만 있는 좌표 {len(new)}곳", height=500)
    st.write(f"통합 데이터에는 내가 못 가 본 좌표 {len(new)}곳이 더 들어 있습니다. 하지만 지금 시험은 내 기기로 내가 가 본 좌표만 맞히므로, "
               "이 좌표들이 채워 주는 효과는 숫자에 나타나지 않습니다. 다른 기기·다른 좌표로 시험할 데이터가 생기면 달라질 수 있습니다.")
