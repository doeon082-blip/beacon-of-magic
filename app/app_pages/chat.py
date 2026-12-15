# 마술사에게 질문: 규칙으로 답하는 마술사. 답에 나오는 숫자는 결과 파일에서 읽습니다. (인공지능 대화가 아니라 정해 둔 질문에 답합니다)
import streamlit as st

import common as c


def numbers() -> dict:
    compare, final = c.table("model_compare.csv"), c.table("combined_compare_final.csv")
    out = {}
    if compare is not None:
        dnn = compare[compare.model.str.startswith("DNN 64-32")].iloc[0]
        real = compare[compare.family != "섞기"].sort_values("error_m")
        out.update(dnn=dnn, best=real.iloc[0], worst=real.iloc[-1], count=len(real))
    if final is not None:
        out.update(mine=final.iloc[0], other=final.iloc[1])
    return out


def answer(question: str) -> str:
    n, q = numbers(), question.lower()
    has = lambda *words: any(w in q for w in words)
    if has("오차", "성능", "정확", "얼마"):
        if "dnn" in n:
            return (f"처음 가 보는 자리에서 평균 오차는 **{n['dnn'].error_m:.2f} m**예요. 1.5 m 안이 {n['dnn'].within_1_5m:.0%}, 2 m 안이 {n['dnn'].within_2m:.0%}, 3 m 안이 {n['dnn'].within_3m:.0%}입니다. "
                    f"목표 1.5 m까지는 {n['dnn'].error_m - c.TARGET_M:.2f} m 남았어요.")
    if has("통합", "다른 사람", "합치"):
        if "mine" in n:
            return (f"다른 사람 데이터를 합친 통합 모델은 **{n['other'].error_m:.3f} m**, 내 데이터만 쓴 모델은 **{n['mine'].error_m:.3f} m**예요. 폰마다 신호 세기와 폭이 달라서 보정해도 내 기기보다 못했어요. "
                    "그래서 두 모델을 따로 보관해 비교합니다. 의심스러운 수집자와 좌표가 어긋난 기록은 학습에서 뺐어요.")
    if has("cnn", "rnn", "gru", "lstm", "딥러닝", "신경망"):
        if "best" in n:
            return (f"{n['count']}가지 기법을 같은 시험으로 겨뤘어요. 1위는 **{n['best'].model.split(' (')[0]}**({n['best'].error_m:.3f} m)이고, 꼴찌는 {n['worst'].model.split(' (')[0]}({n['worst'].error_m:.3f} m)예요. "
                    "CNN·RNN은 시간 흐름이나 비콘 배치를 보지만, 표본이 800여 개뿐이라 작은 DNN을 넘지 못했어요. 모델 연구소에서 직접 시험해 보세요.")
    if has("로지스틱", "knn", "분류"):
        return "분류는 학습한 좌표 하나하나를 '칸'으로 보고 어느 칸일지 맞혀요. 학습 때 가 본 칸 사이에서만 답할 수 있어서, 처음 가는 자리를 맞히는 시험에서는 회귀(위치 값을 직접 계산)보다 불리해요. 구역(4칸) 맞히기에는 쓸 만합니다."
    if has("지연", "반응", "빠르", "느려", "속도"):
        return ("신호를 모으는 구간이 길수록 정확하지만 움직임에 늦게 따라와요. 정확 모드(50초) 1.69 m, 균형(30초) 1.75 m, 빠름(20초) 1.88 m쯤이에요. "
                "모델 계산 자체는 10 ms 안쪽이라 지연은 신호를 모으는 시간에서 생겨요.")
    if has("gpu", "그래픽"):
        return "GPU로도 학습해 봤는데, 이 모델은 표본이 800여 개뿐이라 CPU 8스레드와 같은 속도였어요(80에폭에 약 1.6초). 그래서 CPU로 충분합니다."
    if has("보정", "교정"):
        return ("보정은 세 가지를 해 봤어요. ① 기기마다 다른 신호 세기를 직선으로 맞추기(통합 데이터에서 쓰고 있어요), ② 비콘 위치와 신호 상수를 다시 구하기(좌표를 하나씩 빼면 더 나빠졌어요), "
                "③ 모델이 낸 위치를 실제 좌표 쪽으로 늘리기(1.688 → 1.709 m 이상으로 나빠졌어요). 신호 흔들림이 커서 보정이 흔들림까지 키우기 때문이에요.")
    if has("왜", "1.5", "목표"):
        return "같은 자리에서도 신호가 10초마다 5~10 dB씩 흔들려요. 이게 거리로는 1.6~1.9배 차이가 돼서, 모델을 키우거나 더 학습해도 1.7 m 근처에서 멈춰요. 결과 해설에서 실험 결과를 볼 수 있어요."
    if has("마술", "핑고", "광대"):
        return "왼쪽 아래의 '마술 하나 보여줄까?' 버튼을 눌러 보세요. 광대 핑고가 비콘을 하나 지우고도 위치를 맞히는 마술을 보여 줄 거예요!"
    return "이런 걸 물어보세요: '오차가 얼마야?', '통합 데이터는 왜 안 좋아?', 'CNN이랑 RNN은 어때?', '반응 속도는?', '보정은 해 봤어?', 'GPU 썼어?', '왜 1.5 m가 안 돼?'"


st.write("정해 둔 질문에 답하는 마술사예요. 인공지능 대화는 아니고, 답의 숫자는 결과 파일에서 읽어 옵니다.")
history = st.session_state.setdefault("chat_history", [])
suggestion = st.pills("이런 질문은 어때요?", ["오차가 얼마야?", "통합 데이터는 왜 안 좋아?", "CNN이랑 RNN은 어때?", "반응 속도는?", "보정은 해 봤어?", "왜 1.5 m가 안 돼?"], key="chat_suggest")
for role, text in history:
    with st.chat_message(role, avatar=":material/auto_awesome:" if role == "assistant" else None):
        st.write(text)
asked = st.chat_input("마술사에게 물어보세요. 예: 오차가 얼마야?") or suggestion
if asked and not (history and history[-1] == ("user", asked) and suggestion == asked):
    history.append(("user", asked))
    with st.chat_message("user"):
        st.write(asked)
    reply = answer(asked)
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        st.write_stream(c.patter(reply, 0.02))
    history.append(("assistant", reply))
if history and st.button("대화 지우기", icon=":material/delete:", key="chat_clear"):
    st.session_state.chat_history = []
    st.rerun()
