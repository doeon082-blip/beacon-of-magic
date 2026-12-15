# 데이터 검사: 다른 사람이 수집한 CSV를 학습에 넣기 전에 검사합니다. 파일을 저장하지 않습니다.
import tempfile
from pathlib import Path

import streamlit as st

import common as c
import datatools

st.write("받은 CSV를 학습에 넣기 전에 확인합니다. 빈칸, -100, 범위 밖 신호(0·양수), 모르는 비콘, 방 밖 좌표, 같은 좌표에서 기존 데이터와 크게 다른 신호를 찾아 줍니다. "
         "이 화면은 파일을 저장하지 않습니다.")
files = st.file_uploader("검사할 CSV (timestamp, scanner_id, beacon_id, rssi, x, y)", type="csv", accept_multiple_files=True, key="check_files")
for uploaded in files or []:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(uploaded.name).name  # 같은 이름의 파일이 있는지도 검사
        path.write_bytes(uploaded.getvalue())
        errors, warnings, rows = datatools.inspect(path)
    with st.container(border=True):
        st.subheader(uploaded.name, anchor=False)
        c.metrics([("행", f"{len(rows):,}"), ("좌표", f"{len({(r['x'], r['y']) for r in rows})}곳"), ("오류", len(errors)), ("경고", len(warnings))])
        for message in errors:
            st.error(message)
        for message in warnings:
            st.warning(message)
        if not errors and not warnings:
            st.success("문제없습니다. data_inbox에 넣고 python datatools.py import를 실행하세요.")
if not files:
    st.info("CSV를 올리면 검사 결과가 나옵니다.")
