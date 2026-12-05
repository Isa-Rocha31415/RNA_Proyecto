from typing import Any

import torch
from torch import nn
from torch.nn.modules import dropout
import pandas as pd

class MLP(nn.Module):
    def __init__(self, in_dim=60,hidden=(128, 64), n_classes=4, p_drop=0.3):
        super().__init__()
        layers = []
        previous = in_dim

        # Capas
        for neurons in hidden:
            layers += [
                nn.Linear(previous, neurons),
            #    nn.BatchNorm1d(neurons),
                nn.ReLU(),
            #    nn.Dropout(p_drop)
            ]
            previous = neurons

        # Capa de salida
        layers.append(nn.Linear(previous, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        return self.net(x)

def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device