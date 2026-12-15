# 첫 화면: 지금 성능, 목표, 메뉴 안내, 광대 핑고 부르기
import streamlit as st

import clown
import common as c
import zoo

compare = c.table("model_compare.csv")
combined = c.table("combined_compare_final.csv")

INTRO = ("히히히, 어서 와요, 어서! 방 안에 풍선처럼 떠 있는 :yellow[비콘 여섯 개]가 속닥거리는 소리가 다 들려요. "
         "그 소리만으로 당신이 :red[어디에 서 있는지] 맞혀 볼까요? 틀리면 비밀로 해 줘요, 히히.")
if not st.session_state.get("welcomed"):
    c.say(INTRO)
    st.session_state.welcomed = True
else:
    st.write(INTRO)

st.write("방은 가로 7 m, 세로 8 m이고 비콘은 6개입니다. 한 번도 가 보지 않은 자리를 맞힐 수 있는지가 이 앱의 진짜 시험입니다.")
first, second, third = st.columns(3)
with first:
    if st.button("처음이에요: 사용설명서", icon=":material/menu_book:", width="stretch", key="home_manual"):
        st.switch_page("app_pages/manual.py")
with second:
    if st.button("내 위치 보기: 위치 탐색기", icon=":material/my_location:", type="primary", width="stretch", key="home_locator"):
        st.switch_page("app_pages/locator.py")
with third:
    if st.button("광대 핑고 불러내기", icon=":material/magic_button:", width="stretch", key="home_clown"):
        clown.show()

if compare is not None:
    now = compare.iloc[0]  # 지금 쓰는 모델(DNN 64-32)
    st.subheader("오늘의 성적", anchor=False)
    c.metrics([
        ("새 좌표 평균 오차", f"{now.error_m:.2f} m", f"목표까지 {now.error_m - c.TARGET_M:+.2f} m"),
        ("1.5 m 이내", f"{now.within_1_5m:.0%}"),
        ("2 m 이내", f"{now.within_2m:.0%}"),
        ("3 m 이내", f"{now.within_3m:.0%}"),
        ("구역 맞히기 (4칸)", f"{now.zone_accuracy:.0%}"),
    ])
    st.progress(min(c.TARGET_M / now.error_m, 1.0), text=f"목표 {c.TARGET_M} m 대비 달성률 {min(c.TARGET_M / now.error_m, 1.0):.0%} (오차 {now.error_m:.2f} m)")
    st.info("**아직 목표 1.5 m에는 못 미칩니다.** 같은 자리에서도 신호가 10초마다 5~10 dB 흔들려서, 학습을 더 시키거나 모델을 키워도 "
            "1.7 m 근처에서 멈춥니다. 왜 그런지는 결과 해설 메뉴에서 실험 결과로 설명합니다.", icon=":material/flag:")
    st.write("오차는 내가 모은 좌표 25곳을 하나씩 빼고, 빼 놓은 좌표를 맞히게 한 값입니다. 처음 가는 자리에서의 성능입니다.")

st.subheader("메뉴 안내", anchor=False)
guide = [
    ("app_pages/locator.py", "위치 탐색기", ":material/my_location:", "노트북 블루투스로 비콘 신호를 실시간으로 받아 지금 내 위치를 지도에 보여 줍니다."),
    ("app_pages/mind_reader.py", "위치 맞히기", ":material/psychology:", "저장된 신호 한 장, 직접 입력한 신호, 올린 CSV로 위치를 맞힙니다."),
    ("app_pages/model_lab.py", "모델 연구소", ":material/model_training:", f"{len(zoo.SPECS)}가지 기법을 내 데이터와 통합 데이터로 나눠 비교하고 시험합니다."),
    ("app_pages/training.py", "학습 방식과 데모", ":material/school:", "어떻게 학습했는지, 모델마다 쓴 데이터, 직접 학습해 보는 데모."),
    ("app_pages/scoreboard.py", "내 데이터 vs 통합 데이터", ":material/compare:", "두 데이터로 학습한 모델을 같은 문제로 비교합니다."),
    ("app_pages/beacons.py", "비콘 위치", ":material/cell_tower:", "비콘 파일의 고정 위치와 신호 상수."),
]
for row in (guide[:3], guide[3:]):
    for col, (path, title, icon, text) in zip(st.columns(3), row):
        with col.container(border=True, height=220):
            st.page_link(path, label=title, icon=icon)
            st.write(text)

if combined is not None:
    mine, other = combined.iloc[0], combined.iloc[1]
    st.subheader("두 가지 데이터, 두 가지 모델", anchor=False)
    st.write(f"**내 데이터 모델** {mine.error_m:.2f} m, **통합 데이터 모델** {other.error_m:.2f} m. 두 모델은 서로 섞지 않고 각자 파일로 보관하며, "
             "화면에서 데이터를 골라 나란히 비교합니다. 기법별 모델도 모델마다 폴더가 따로 있습니다.")
