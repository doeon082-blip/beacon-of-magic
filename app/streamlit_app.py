# Beacon of Magic: 비콘 신호로 내 위치를 맞히는 서커스 (실내 위치추정 앱)
# 실행(src/Beacon 폴더에서): ../../.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import clown  # noqa: E402
import common as c  # noqa: E402

# page_title는 일부러 정하지 않음: 쪽마다 제목이 브라우저 탭에 나오도록
st.set_page_config(page_icon=":material/theater_comedy:", layout="wide")
st.logo(str(c.STATIC / "balloon.svg"), icon_image=str(c.STATIC / "balloon.svg"))

HOME = st.Page("app_pages/curtain.py", title="Beacon of Magic", icon=":material/theater_comedy:", default=True,
               help="첫 화면. 지금 성능과 목표, 메뉴 안내가 있고 광대 핑고를 불러낼 수 있습니다.")
page = st.navigation(
    {
        "시작": [
            HOME,
            st.Page("app_pages/manual.py", title="사용설명서", icon=":material/menu_book:",
                    help="처음 쓰는 사람을 위한 설명. 3분 시작, 화면별 안내, 지도 읽는 법, 용어, 문제 해결."),
        ],
        "내 위치 찾기": [
            st.Page("app_pages/locator.py", title="위치 탐색기", icon=":material/my_location:",
                    help="이 컴퓨터의 블루투스로 비콘 신호를 실시간으로 받아 지금 내 위치를 지도에 보여 줍니다. 자동 재생으로 움직이는 모습도 볼 수 있습니다."),
            st.Page("app_pages/mind_reader.py", title="위치 맞히기", icon=":material/psychology:",
                    help="저장된 신호 한 장, 직접 입력한 신호, 올린 CSV로 모델이 위치를 맞힙니다."),
        ],
        "연구소": [
            st.Page("app_pages/model_lab.py", title="모델 연구소", icon=":material/model_training:",
                    help="DNN, CNN, RNN, 트리, 분류 등 여러 기법으로 학습한 모델을 내 데이터와 통합 데이터로 나눠 비교하고 직접 시험합니다."),
            st.Page("app_pages/training.py", title="학습 방식과 데모", icon=":material/school:",
                    help="어떤 방식으로 학습했는지, 모델마다 어떤 데이터를 썼는지, 직접 학습시켜 보는 데모."),
            st.Page("app_pages/scoreboard.py", title="내 데이터 vs 통합 데이터", icon=":material/compare:",
                    help="내 데이터로만 학습한 모델과 통합 데이터로 학습한 모델을 같은 시험 문제로 비교합니다."),
            st.Page("app_pages/secrets.py", title="결과 해설", icon=":material/lightbulb:",
                    help="왜 이런 결과가 나왔는지, 어떤 기법을 썼고 무엇이 안 통했는지, 과적합과 과소적합은 어떻게 막았는지."),
            st.Page("app_pages/data_map.py", title="데이터 지도", icon=":material/map:",
                    help="수집한 데이터를 방 지도로 봅니다. 좌표별 표본 수, 비콘별 신호 세기, 거리와 신호의 관계."),
            st.Page("app_pages/beacons.py", title="비콘 위치", icon=":material/cell_tower:",
                    help="비콘 파일의 고정 위치와 신호 상수, 기기마다 신호 세기가 다른 정도."),
        ],
        "도움": [
            st.Page("app_pages/chat.py", title="마술사에게 질문", icon=":material/chat:",
                    help="성능, 기법, 데이터에 대한 질문에 결과 파일의 숫자로 답합니다."),
            st.Page("app_pages/backstage.py", title="데이터 검사", icon=":material/fact_check:",
                    help="다른 사람이 수집한 CSV를 학습에 넣기 전에 검사합니다. 파일을 저장하지 않습니다."),
        ],
    }
)
c.lights()
if page.title == HOME.title:
    c.hero()
st.title(page.title, icon=page.icon)

with st.sidebar:
    st.divider()
    if st.button("광대 핑고 불러내기", icon=":material/magic_button:", type="primary", width="stretch", key="sidebar_clown"):
        clown.show()

c.run_page(page)
