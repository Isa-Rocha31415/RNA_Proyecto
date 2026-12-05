from typing import Any

import torch
from torch import nn
from torch.nn.modules import dropout


class MLP(nn.Module):
    def __init__(self, in_dim: int = 60, hidden: tuple[int, ...] = (128, 64), n_classes: int = 4, p_drop: float = 0.3):
        super().__init__()
        layers = []
        previous = in_dim

        # Capas
        for neurons in hidden:
            layers += [
                nn.Linear(previous, neurons),
                nn.BatchNorm1d(neurons),
                nn.ReLU(),
                nn.Dropout(p_drop),
            ]
            previous = neurons

        layers.append(nn.Linear(previous, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
