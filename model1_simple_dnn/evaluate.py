# [1번 모델] 검증: 저장한 모델을 불러와 검증 데이터(20%)로 오차를 잰다
import csv

import numpy as np

import preprocess as pre
from predict import load_model, predict
from train import MODEL_PATH


def run_validation(x_val, y_val):
    _, members = load_model(MODEL_PATH)
    dnn = predict(x_val, members, blend=False)
    guess = predict(x_val, members)  # 서비스와 같은 방식: DNN + 거리 모델
    error = np.linalg.norm(guess - y_val, axis=1)
    dnn_error = np.linalg.norm(dnn - y_val, axis=1)

    print(f"\n[검증] 표본 {len(x_val)}개")
    print(f"  서비스 방식(DNN+거리 모델) 평균 오차 {error.mean():.2f}m, 중앙값 {np.median(error):.2f}m (DNN만 {dnn_error.mean():.2f}m)")
    for limit in (1, 2, 3):
        print(f"  {limit}m 이내: {np.mean(error <= limit):.0%} (DNN만 {np.mean(dnn_error <= limit):.0%})")
    with (pre.OUTPUT / "validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["true_x", "true_y", "pred_x", "pred_y", "error_m"])
        for (tx, ty), (px, py), e in zip(y_val, guess, error):
            w.writerow([tx, ty, round(float(px), 2), round(float(py), 2), round(float(e), 2)])


if __name__ == "__main__":
    features, coords, _, _ = pre.prepare()
    _, _, x_val, y_val = pre.split_train_val(features, coords)
    run_validation(x_val, y_val)
