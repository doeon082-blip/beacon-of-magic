# [1번 모델] 전체 실행: 전처리 → 훈련 → 검증
from evaluate import run_validation
from preprocess import prepare, split_train_val
from train import run_training


def main():
    features, coords, _, _ = prepare()
    x_train, y_train, x_val, y_val = split_train_val(features, coords)
    run_training(x_train, y_train)
    run_validation(x_val, y_val)


if __name__ == "__main__":
    main()
