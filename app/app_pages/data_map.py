# 데이터 지도: 수집한 데이터를 방 지도로 봅니다
import numpy as np
import pandas as pd
import streamlit as st

import common as c
import datatools

data = c.collected()
if data.empty:
    st.info("수집한 데이터가 없습니다.")
    st.stop()

counts = data.groupby(["x", "y"]).size().reset_index(name="rows")
c.metrics([("좌표", f"{len(counts)}곳"), ("수신 행", f"{len(data):,}"), ("수집 파일", f"{data.source_file.nunique()}개"), ("수집자", f"{data.scanner_id.nunique()}명")])
coverage_tab, signal_tab, distance_tab, spread_tab = st.tabs(["수집 현황", "비콘별 신호 세기", "거리와 신호", "신호 분포"])

with coverage_tab:
    c.room_chart([c.value_points("수집한 좌표 (숫자 = 수신 행 수)", counts, "rows", 36)], alt="수집한 좌표와 좌표별 수신 행 수. 방 가운데 아래쪽이 비어 있음", height=520)
    table = data.pivot_table(index=["x", "y"], columns="beacon_id", values="rssi", aggfunc="count", fill_value=0).reset_index()
    st.dataframe(table, hide_index=True, alt="좌표와 비콘별 수신 행 수")
    st.download_button("수집 데이터 CSV 받기", data.to_csv(index=False).encode("utf-8-sig"), "beacon_all.csv", "text/csv", icon=":material/download:")

with signal_tab:
    beacon = st.segmented_control("비콘", datatools.BEACON_IDS, default=datatools.BEACON_IDS[0], required=True, key="map_beacon")
    median = data[data.beacon_id == beacon].groupby(["x", "y"]).rssi.median().reset_index()
    spot = datatools.BEACONS[beacon]
    series = [c.value_points("신호 세기 중앙값 (dBm)", median, "rssi", 36), c.marker(f"{beacon} 위치", (spot["x"], spot["y"]), size=14, symbol="triangle", ripple=True)]
    c.room_chart(series, alt=f"{beacon} 비콘의 좌표별 신호 세기. 비콘 가까이에서 강하고 멀수록 약함",
                 visual_map={"min": -80, "max": -40, "dimension": 2, "inRange": {"color": c.HEAT["inRange"]["color"]}}, height=540)
    st.caption("하늘색 = 약함, 노랑 = 중간, 빨강 = 강함 (숫자도 같이 적혀 있습니다). 삼각형이 이 비콘의 위치입니다.")

with distance_tab:
    beacon = st.segmented_control("비콘", datatools.BEACON_IDS, default=datatools.BEACON_IDS[0], required=True, key="map_beacon_d")
    spot = datatools.BEACONS[beacon]
    median = data[data.beacon_id == beacon].groupby(["x", "y"]).rssi.median().reset_index()
    median["distance"] = np.hypot(median.x - spot["x"], median.y - spot["y"]).round(2)
    median = median.sort_values("distance")
    grid = np.linspace(max(median.distance.min(), 0.3), median.distance.max() + 0.5, 40)
    curve = pd.DataFrame({"distance": grid.round(2), "formula": (spot["p1m"] - 10 * spot["n"] * np.log10(grid)).round(1)})
    st.echarts_chart({"legend": {}, "tooltip": {}, "grid": {"left": 60, "right": 20, "top": 40, "bottom": 50},
                      "xAxis": {"type": "value", "name": "비콘까지 거리 (m)"}, "yAxis": {"type": "value", "name": "신호 세기 (dBm)", "min": -90, "max": -30},
                      "series": [{"type": "scatter", "name": "수집한 좌표의 중앙값", "symbolSize": 12, "data": median[["distance", "rssi"]].values.tolist()},
                                 {"type": "line", "name": "교수님 값으로 계산한 신호", "showSymbol": False, "data": curve[["distance", "formula"]].values.tolist()}]},
                     height=420, alt=f"{beacon} 비콘까지의 거리와 신호 세기. 점들이 식의 곡선 주위에서 크게 흩어짐")
    st.caption(f"곡선은 `신호 = p1m - 10 n log10(거리)` (p1m {spot['p1m']}, n {spot['n']})입니다. 점이 곡선에서 멀리 흩어질수록 거리 식만으로는 위치를 정확히 못 맞힙니다. 그래서 신경망이 필요합니다.")

with spread_tab:
    edges = np.arange(-100, -19, 5)
    rows = []
    for b in datatools.BEACON_IDS:
        counts_b, _ = np.histogram(data[data.beacon_id == b].rssi, bins=edges)
        rows.append(pd.Series(counts_b, index=[f"{lo}~{lo + 5}" for lo in edges[:-1]], name=b))
    hist = pd.DataFrame(rows).T.reset_index(names="구간 (dBm)")
    st.echarts_chart({"legend": {}, "tooltip": {"trigger": "axis"}, "grid": {"left": 60, "right": 20, "top": 40, "bottom": 60},
                      "dataset": {"source": hist}, "xAxis": {"type": "category", "axisLabel": {"rotate": 40}}, "yAxis": {"type": "value", "name": "수신 행 수"},
                      "series": [{"type": "line", "smooth": True, "showSymbol": False} for _ in datatools.BEACON_IDS]},
                     height=380, alt="비콘별 신호 세기 분포. 대부분 -45에서 -80 dBm 사이")
