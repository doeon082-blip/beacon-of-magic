# 광대 핑고의 마술쇼 (누르면 열리는 창). 마술은 진짜 모델로 계산합니다. 핑고는 이 앱을 위해 새로 만든 캐릭터입니다.
import time

import streamlit as st

import common as c
import predict
import preprocess as pre

MODEL = "내 데이터 모델"
TRICKS = ["사라지는 비콘", "손님 위치 맞히기"]


def _reveal(steps: list[tuple[str, float]], title: str, done: str):
    """마술 준비 장면: 한 줄씩 나오는 진행 상자."""
    with st.status(title, expanded=True) as status:
        for text, wait in steps:
            st.write(text)
            time.sleep(wait)
        status.update(label=done, state="complete", expanded=False)


def _map(truth, guesses: dict[str, tuple], alt: str):
    series = [c.marker("진짜 위치", truth, size=26, ripple=True)]
    series += [c.marker(name, xy, size=20, symbol=symbol) for name, (xy, symbol) in guesses.items()]
    c.room_chart(series, alt=alt, height=420)


def _applause(shift_ok: bool, text: str):
    (st.balloons if shift_ok else st.snow)()
    st.toast(text, icon=":material/celebration:")


def _vanishing_beacon():
    seed = st.session_state.setdefault("clown_seed", 1)
    inp, truth = c.draw_sample("accurate", None, seed)
    seen = [b for k, b in enumerate(c.BEACONS) if inp.smooth[0, len(c.BEACONS) + k] > 0]
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    beacon = left.segmented_control("사라지게 할 비콘 (손님 신호에 잡힌 것만)", seen, default=seen[0], required=True, key=f"clown_beacon_{seed}")
    if right.button("다른 손님 부르기", icon=":material/refresh:", key="clown_next"):
        st.session_state.clown_seed = seed + 1
        st.rerun(scope="fragment")
    if not st.button("짜잔, 사라져라!", type="primary", icon=":material/auto_awesome:", key=f"clown_go_{seed}"):
        st.write("손님이 서 있는 곳의 비콘 신호를 받아 위치를 맞힌 다음, 비콘 하나를 지우고 다시 맞혀 봅니다.")
        return
    _reveal([("히히, 모자를 고쳐 씁니다...", 0.5), (f"{beacon} 풍선의 끈을 가만히 쥡니다...", 0.7), ("하나, 둘, 셋!", 0.6)],
            "마술 준비 중", "마술 끝")
    index = c.BEACONS.index(beacon)
    guess_before = c.main_guess(MODEL, inp)[0]
    hidden = inp.smooth[:, :12].copy()
    hidden[:, index] = 0
    hidden[:, len(c.BEACONS) + index] = 0
    guess_after = predict.predict(pre.add_position(hidden), c.main_models()[MODEL][1])[0]
    before, after, shift = c.distance(guess_before, truth), c.distance(guess_after, truth), c.distance(guess_before, guess_after)
    c.say(f"히히히, {beacon} 비콘이 사라졌어요! 그런데도 {MODEL}은 손님을 {after:.1f}m 안쪽 오차로 찾아냈습니다. "
          f"비콘이 있을 때는 {before:.1f}m였고, 추정 위치가 {shift:.1f}m 움직였어요." if after < 2.5 else
          f"앗, 히히, {beacon} 비콘이 사라지자 위치가 {shift:.1f}m나 흔들렸어요. 오차는 {before:.1f}m에서 {after:.1f}m로 커졌습니다. 이 비콘이 꼭 필요한 자리였나 봐요!")
    c.metrics([("비콘이 있을 때 오차", f"{before:.2f} m"), ("비콘이 사라진 뒤 오차", f"{after:.2f} m", f"{after - before:+.2f} m"), ("추정이 움직인 거리", f"{shift:.2f} m")])
    _map(truth, {"비콘 있을 때 추정": (guess_before, "circle"), f"{beacon} 사라진 뒤 추정": (guess_after, "diamond")},
         f"손님의 진짜 위치와 {beacon} 비콘이 사라지기 전후의 추정 위치")
    _applause(after < 2.5 and shift < 1.5, "마술 성공!" if after < 2.5 and shift < 1.5 else "이번엔 비콘이 꼭 필요했네요")


def _guess_a_guest():
    point = st.select_slider("손님이 서 있는 좌표 (x, y)", options=c.points(), value=c.points()[0], format_func=lambda p: f"({p[0]:g}, {p[1]:g})", key="clown_point")
    if not st.button("맞혀 봐요, 핑고!", type="primary", icon=":material/psychology:", key="clown_guess"):
        st.write("그 좌표에서 모은 신호 한 장을 꺼내 위치를 맞혀 봅니다. 정답은 신호를 모은 실제 좌표입니다.")
        return
    seed = st.session_state.setdefault("clown_guess_seed", 0) + 1
    st.session_state.clown_guess_seed = seed
    inp, truth = c.draw_sample("accurate", point, seed)
    _reveal([("풍선 여섯 개를 가만히 올려다봅니다...", 0.6), ("속닥속닥, 비콘 여섯 개의 속삭임이 들려요...", 0.7), ("보인다, 보여!", 0.5)], "마음을 읽는 중", "읽었어요")
    guess = c.main_guess(MODEL, inp)[0]
    error = c.distance(guess, truth)
    c.say(f"손님은 ({guess[0]:.1f}, {guess[1]:.1f}) 근처에 계시군요! 실제 위치와 {error:.1f}m 차이입니다." if error < 2.0 else
          f"음... ({guess[0]:.1f}, {guess[1]:.1f})라고 읽었는데 {error:.1f}m 빗나갔네요. 구석 자리는 신호가 흔들려서 마술사도 어려워해요.")
    _map(truth, {"핑고의 추정": (guess, "circle")}, "손님의 진짜 위치와 핑고가 읽은 위치")
    _applause(error < 2.0, "정확히 맞혔어요!" if error < 2.0 else "다음엔 꼭 맞힐게요")


@st.dialog("광대 핑고의 마술쇼", width="large")
def show():
    if not c.main_models():
        st.error("저장된 모델이 없어서 마술을 못 보여 줘요. model1_simple_dnn/train_full.py를 먼저 실행하세요.")
        return
    art, speech = st.columns([1, 2], vertical_alignment="center")
    art.image(str(c.STATIC / "clown.svg"), width=260, alt="검은 모자를 쓰고 크게 웃는 광대 마술사 핑고가 붉은 풍선을 들고 있다")
    with speech:
        if not st.session_state.get("clown_greeted"):
            c.say("히히히, 어서 와요! 나는 핑고. 진짜 비콘 신호로 마술을 보여 줄게요. 속임수는 없어요, 계산은 전부 모델이 해요, 히히!")
            st.session_state.clown_greeted = True
        else:
            st.write("히히히, 어서 와요! 나는 핑고. 진짜 비콘 신호로 마술을 보여 줄게요. 속임수는 없어요, 계산은 전부 모델이 해요, 히히!")
    trick = st.pills("어떤 마술을 볼래요?", TRICKS, default=TRICKS[0], required=True, key="clown_trick")
    (_vanishing_beacon if trick == TRICKS[0] else _guess_a_guest)()
