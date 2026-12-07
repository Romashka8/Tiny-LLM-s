# --------------------------------------------------------------------------------------

import torch
import torch.nn as nn
import numpy as np

# --------------------------------------------------------------------------------------


class FeedForward(nn.Module):
    def __init__(self, emb_size: int, dropout: float = 0.1):
        super().__init__()

        self.emb_size = emb_size
        self.dropout = dropout

        self.in_linear = nn.Linear(self.emb_size, 4 * self.emb_size)
        self.relu = nn.ReLU()
        self.out_linear = nn.Linear(4 * self.emb_size, self.emb_size)
        self.dropout = nn.Dropout(self.dropout)

    def forward(self, x):
        out = self.in_linear(x)
        out = self.relu(out)
        out = self.out_linear(out)
        out = self.dropout(out)

        return out


# --------------------------------------------------------------------------------------
