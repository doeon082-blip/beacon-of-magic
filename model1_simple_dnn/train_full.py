# [1번 모델] 전체 데이터로 최종 모델 학습 (예측용). 초기값이 다른 3개를 만들어 답을 평균
# 성능은 여기서 잴 수 없으므로 main.py(8:2)와 kfold.py(새 좌표) 값을 사용
import torch

import preprocess as pre
from kfold import train
from predict import FULL_MODEL

SEEDS = (0, 1, 2)


def main():
    features, coords, _, points = pre.prepare()
    x = pre.add_position(pre.moving_average(features, coords))
    x, y = pre.balance(x, coords)
    members = []
    for seed in SEEDS:
        model, mean, std = train(x, y, seed)
        members.append({"state_dict": model.state_dict(), "coord_mean": mean.tolist(), "coord_std": std.tolist()})
    torch.save({"name": "1번 모델 (전체 데이터, 3개 평균)", "members": members, "points": len(points),
                "samples": len(features), "beacons": pre.BEACONS, "window_sec": pre.WINDOW_SEC,
                "ma_size": pre.MA_SIZE, "agg": pre.AGG, "smooth": pre.SMOOTH, "beacon_config": pre.BEACON_CONFIG}, FULL_MODEL)
    print(f"전체 학습 완료: 표본 {len(features)}개, 좌표 {len(points)}곳 → {FULL_MODEL}")


if __name__ == "__main__":
    main()
