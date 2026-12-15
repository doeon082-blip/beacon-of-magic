# [1번 모델] Simple DNN (PyTorch): 비콘 신호 → 위치 (x, y) 회귀
import torch
from torch import nn

HIDDEN = (64, 32)
DROPOUT = 0.1


class SimpleDNN(nn.Module):
    """입력 14개(RSSI 6 + 수신 여부 6 + 비콘 좌표로 계산한 위치 2) → 64 → 32 → 출력 2개(x, y)"""

    def __init__(self, n_inputs: int = 14, hidden: tuple[int, ...] | None = None):
        super().__init__()
        layers: list[nn.Module] = []
        size = n_inputs
        for width in hidden or HIDDEN:
            layers += [nn.Linear(size, width), nn.ReLU(), nn.Dropout(DROPOUT)]
            size = width
        layers.append(nn.Linear(size, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
