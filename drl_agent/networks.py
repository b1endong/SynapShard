# networks.py - actor and critic neural networks

import torch
import torch.nn as nn
from torch.distributions import Categorical

class ActorNetwork(nn.Module):
    # categorical policy over G*N + 1 actions
    def __init__(self, dim_state: int, num_actions: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_state, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
        )
        self.logits_head = nn.Linear(512, num_actions)

    def forward(
        self,
        state: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Categorical:
        features = self.net(state)
        logits = self.logits_head(features)
        # mask invalid actions before softmax
        invalid_mask = ~action_mask.bool()
        logits = logits.masked_fill(invalid_mask, -1e9)
        return Categorical(logits=logits)


class CriticNetwork(nn.Module):
    # scalar state-value V(s)
    def __init__(self, dim_state: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_state, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(512, 1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.net(state)
        return self.value_head(features).squeeze(-1)
