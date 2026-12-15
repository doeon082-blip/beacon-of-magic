# [1번 모델] 화면에 보여 줄 위치를 다듬는 필터: 지수평균 + 튄 값 거르기
# 모델이 내는 위치는 묶음마다 조금씩 흔들리고, 가끔 한 번씩 크게 튑니다.
# 이 필터는 모델 자체를 바꾸지 않고, 화면에 나오는 점만 부드럽게 만듭니다.
#
# 규칙
#   1. 새 위치가 지금 보여 주는 점에서 gate(m) 안이면 alpha 비율만큼 따라갑니다.
#   2. gate보다 멀리 튄 값은 처음 max_suspect번까지는 hold 비율만 따라갑니다. (한 번 튄 값에 끌려가지 않음)
#   3. 그래도 계속 그 자리면 진짜 이동으로 보고 바로 따라갑니다. (오래 걸리지 않고 새 자리를 찾음)
# 좌표를 하나씩 빼고 시험한 예측에 적용했을 때(output/filter_compare.csv):
#   평소: 평균 오차 1.688 -> 1.675 m, 한 칸 사이에 2 m 넘게 튄 비율 2.4% -> 0.0%
#   튄 값을 8% 인위로 섞었을 때: 평균 오차 1.979 -> 1.728 m (지수평균만 1.808, 중앙값 3개 1.742)
from dataclasses import dataclass, field

import numpy as np

ALPHA = 0.5          # 정상 값을 따라가는 비율
GATE = 4.0           # 이보다 멀리 튄 값은 의심 (m). 사람이 한 묶음(10초) 사이에 걷는 거리보다 큼
HOLD = 0.15          # 의심 값을 따라가는 비율
MAX_SUSPECT = 2      # 연속으로 의심해 주는 횟수. 그 뒤에는 새 자리로 인정


@dataclass
class Tracker:
    alpha: float = ALPHA
    gate: float = GATE
    hold: float = HOLD
    max_suspect: int = MAX_SUSPECT
    position: np.ndarray | None = field(default=None, init=False)
    suspect: int = field(default=0, init=False)

    def reset(self):
        self.position, self.suspect = None, 0

    def update(self, guess) -> tuple[np.ndarray, bool]:
        """(화면에 보여 줄 위치, 이번 값을 튄 값으로 의심했는지)"""
        guess = np.asarray(guess, dtype=float)
        if self.position is None:
            self.position = guess.copy()
            return self.position.copy(), False
        jumped = float(np.linalg.norm(guess - self.position)) > self.gate
        if jumped and self.suspect < self.max_suspect:
            self.suspect += 1
            self.position += self.hold * (guess - self.position)
            return self.position.copy(), True
        self.suspect = 0
        self.position += self.alpha * (guess - self.position)
        return self.position.copy(), False


def smooth_track(points: np.ndarray, **settings) -> tuple[np.ndarray, np.ndarray]:
    """위치 목록 [n, 2]를 시간 순서대로 필터에 통과시킵니다. (다듬은 위치 [n, 2], 의심한 곳 [n] 불리언)"""
    tracker = Tracker(**settings)
    out, flagged = [], []
    for point in np.asarray(points, dtype=float):
        position, jumped = tracker.update(point)
        out.append(position)
        flagged.append(jumped)
    return np.array(out).reshape(-1, 2), np.array(flagged, dtype=bool)
