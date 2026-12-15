# 비콘 위치: 비콘 파일(src/beacon/beacon.py)의 고정값. 모델은 이 값으로만 위치를 추정하고, 이 화면에서는 바꾸지 않습니다.
import pandas as pd
import streamlit as st

import common as c
import datatools

fit = c.table("beacon_fit.csv")
st.write("비콘 위치와 신호 상수(1 m에서의 신호 `p1m`, 경로손실 지수 `n`)는 **비콘 파일의 값을 고정값으로** 씁니다. "
         "모든 모델은 이 위치를 기준으로 위치를 추정하고, 이 앱에서 값을 고치는 기능은 일부러 넣지 않았습니다. 지도에 나오는 비콘도 전부 이 값입니다.")
st.caption(f"출처 파일: {c.BEACON_FILE.relative_to(c.ROOT).as_posix()}")

table = pd.DataFrame([{"비콘": b, "x (m)": v["x"], "y (m)": v["y"], "1 m 신호 p1m (dBm)": v["p1m"], "경로손실 지수 n": v["n"]} for b, v in c.pre.BEACON_CONFIG.items()])
c.metrics([("비콘", f"{len(table)}개"), ("방 크기", f"{c.ROOM_W:g} m x {c.ROOM_H:g} m"), ("원점 (0, 0)", "오른쪽 맨 위")])
st.dataframe(table, hide_index=True, alt="비콘별 고정 위치 x, y와 신호 상수 p1m, n")
c.room_chart([], alt="방 지도. 점선 안이 방이고, 비콘 여섯 개가 이름과 좌표와 함께 노란 삼각형으로 표시됨. 원점은 오른쪽 맨 위", height=560)
st.caption(c.MAP_HELP)

if fit is not None:
    with st.expander("참고: 데이터로 다시 구해 본 값 (모델에는 쓰지 않음)"):
        st.write("내가 모은 신호에 식을 다시 맞추면 위치와 상수가 이렇게 나옵니다. 신호 식에는 더 잘 맞지만 **위치를 맞히는 데는 도움이 되지 않았습니다.** "
                 "다시 구한 값을 넣고 좌표를 하나씩 빼고 맞히는 시험을 하면 오차가 1.688 m에서 1.738~1.749 m로 오히려 커졌습니다. "
                 "25개 좌표에 맞춰진 값이라 처음 가는 자리에서는 따라오지 못하기 때문입니다. 그래서 비콘 파일 값을 그대로 씁니다.")
        compare = pd.DataFrame({
            "비콘": fit.beacon, "비콘 파일 위치 (사용 중)": [f"({x:g}, {y:g})" for x, y in zip(fit.given_x, fit.given_y)],
            "다시 구한 위치 (참고)": [f"({x:.2f}, {y:.2f})" for x, y in zip(fit.fit_x, fit.fit_y)], "차이 (m)": fit.shift_m,
            "신호 식 오차, 비콘 파일 값 (dB)": fit.rmse_given_db, "신호 식 오차, 다시 구한 값 (dB)": fit.rmse_fit_db})
        st.dataframe(compare, hide_index=True, alt="비콘 파일 위치와 데이터로 다시 구한 참고 위치의 차이와 신호 식 오차",
                     column_config={"차이 (m)": st.column_config.ProgressColumn("차이 (m)", min_value=0, max_value=4, format="%.2f")})
        st.write("다시 구한 위치 중에는 방 밖으로 나가는 값이 있어서(예: y가 -1이나 9) 실제 비콘 위치로 보기 어렵습니다. 실제 위치가 의심되면 줄자로 다시 재는 것이 가장 믿을 만합니다.")

st.subheader("기기마다 신호 세기가 달라요", anchor=False)
devices = c.table("device_table.csv")
if devices is None:
    st.info("combined.py build를 실행하면 기기별 신호 차이표가 표시됩니다.")
else:
    others = devices[devices.offset_db.notna()].copy()
    c.metrics([("내 기기 묶음", f"{int(devices.iloc[0].windows):,}개"), ("비교 가능한 다른 기기", f"{len(others)}대"),
               ("가장 약한 기기", f"{others.offset_db.min():+.1f} dB" if len(others) else "-"), ("가장 비슷한 기기 상관", f"{others['corr'].max():.2f}" if len(others) else "-")])
    st.dataframe(devices.rename(columns={"device": "기기", "windows": "묶음", "points": "좌표", "offset_db": "내 기기 대비 신호 차이 (dB)", "slope": "폭 비율", "corr": "상관", "pairs": "비교 쌍"}),
                 hide_index=True, alt="기기별 내 기기와의 신호 세기 차이와 상관",
                 column_config={"상관": st.column_config.ProgressColumn("상관", min_value=0, max_value=1, format="%.2f")})
    if len(others):
        st.echarts_chart({"tooltip": {}, "grid": {"left": 60, "right": 20, "top": 30, "bottom": 50},
                          "xAxis": {"type": "value", "name": "내 기기 대비 평균 신호 차이 (dB)"}, "yAxis": {"type": "value", "name": "상관 (같이 움직이는 정도)", "min": 0, "max": 1},
                          "series": [{"type": "scatter", "symbolSize": 18, "label": {"show": True, "formatter": "{@[2]}", "position": "top"},
                                      "data": [[round(r.offset_db, 1), round(r.corr, 2), r.device] for r in others.itertuples()]}]},
                         height=360, alt="다른 기기들의 신호 차이와 상관. 기기마다 달라서 한 모델로 합치기 어려움")
    st.caption("같은 자리·같은 비콘에서 두 사람이 잰 평균 신호를 짝지어 비교했습니다. 신호가 -14 dB 이상 약하거나 상관이 낮은 기기는 내 기기처럼 쓸 수 없습니다. "
               "이것이 통합 데이터로 오차를 줄이기 어려운 가장 큰 이유입니다. (다른 사람의 이름은 '다른 기기 N'으로 가렸습니다.)")
