# [1번 모델] 훈련: 전처리 → 8:2 분할 → DNN 학습 → 저장
import numpy as np
import torch

import preprocess as pre
from kfold import BATCH, EPOCHS, train
from model import HIDDEN

MODEL_PATH = pre.OUTPUT / "model1_simple_dnn.pt"


def run_training(x_train, y_train):
    before = np.bincount(pre.zone_ids(y_train), minlength=4)
    x_train, y_train = pre.balance(x_train, y_train)
    print(f"\n[균형] 구역별 훈련 표본 {before.tolist()} → {np.bincount(pre.zone_ids(y_train), minlength=4).tolist()}")
    print(f"\n[훈련] 1번 모델 (Simple DNN) {x_train.shape[1]} → {' → '.join(map(str, HIDDEN))} → 2 | "
          f"에폭 {EPOCHS}, 배치 {BATCH}, 표본 {len(x_train)}개")
    model, mean, std = train(x_train, y_train, pre.SEED)
    pre.OUTPUT.mkdir(exist_ok=True)
    torch.save({"name": "1번 모델 (Simple DNN)", "state_dict": model.state_dict(),
                "beacons": pre.BEACONS, "window_sec": pre.WINDOW_SEC, "ma_size": pre.MA_SIZE,
                "agg": pre.AGG, "smooth": pre.SMOOTH, "missing": pre.MISSING, "beacon_config": pre.BEACON_CONFIG, "coord_mean": mean.tolist(), "coord_std": std.tolist()}, MODEL_PATH)
    print(f"       모델 저장: {MODEL_PATH}")


if __name__ == "__main__":
    features, coords, _, _ = pre.prepare()
    x_train, y_train, _, _ = pre.split_train_val(features, coords)
    run_training(x_train, y_train)
