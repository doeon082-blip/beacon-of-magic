# 배포 안내

이 문서는 서버에 올리는 방법만 다룹니다. 이 프로젝트는 서버에 올리지 않은 상태이고, 올릴 파일만 `deploy` 폴더에 모아 둡니다.

## 배포 폴더 만들기

`src/Beacon` 폴더에서 실행합니다.

```
../../.venv/Scripts/python.exe make_deploy.py
```

`deploy` 폴더에 앱, 모델, 결과 파일, 내 데이터 사본만 모입니다. 수집자 이름은 `collector-1`처럼, 파일 이름은 `data_001.csv`처럼 바뀝니다.

들어가지 않는 것은 다음과 같습니다.

- 다른 사람이 보낸 원본 데이터(`all_data`, `shared_data`, `data_inbox`, `merged`)
- 통합 데이터 모델 중 트리와 가우시안 같은 모델의 학습 묶음(`fit.npz`). 다른 사람의 데이터에서 만든 것이라 올리지 않습니다. 이 모델들은 서버 화면에서 목록에 나오지 않습니다.
- 수집자 이름 설정 파일(`collectors_local.json`)

신경망 모델은 통합 데이터로 학습한 것도 그대로 들어갑니다.

## 내 컴퓨터에서 확인

```
cd deploy
../../../.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

## Streamlit Community Cloud에 올리기

1. GitHub에 저장소를 만들고 `deploy` 폴더 안의 내용만 올립니다. 프로젝트 전체를 올리지 않습니다.
2. share.streamlit.io에서 그 저장소를 고릅니다.
3. Main file path는 `app/streamlit_app.py`, Python 버전은 3.13으로 정합니다.

공개로 설정하면 주소를 아는 누구나 수집 데이터(좌표, 신호 세기, 시각)와 비콘 위치를 볼 수 있습니다. 올리기 전에 공개 범위를 정하세요.

서버에서는 블루투스를 쓸 수 없어서 위치 탐색기의 실시간 탭은 안내 문구만 나옵니다. 자동 재생 탭은 저장된 신호로 그대로 동작합니다.

## 모델이나 데이터가 바뀌었을 때

```
python datatools.py check            받은 파일(data_inbox) 검사
python datatools.py import           통과한 파일을 train_data로 복사
python model1_simple_dnn/train_zoo.py            내 데이터 모델 학습
python model1_simple_dnn/model_zoo.py            새 좌표 오차 측정
python make_deploy.py
```

통합 데이터 모델은 `all_data`가 있는 컴퓨터에서만 학습할 수 있습니다. 명령은 `train_zoo.py combined`와 `model_zoo.py combined`입니다.
