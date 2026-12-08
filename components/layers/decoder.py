# --------------------------------------------------------------------------------------

import torch
import torch.nn as nn
import numpy as np

from .attention import MultiHeadAttention
from .feed_forward_net import FeedForward

# --------------------------------------------------------------------------------------


class Decoder(nn.Module):
    def __init__(
        self,
        num_heads: int,
        emb_size: int,
        head_size: int,
        max_seq_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_heads = num_heads
        self.emb_size = emb_size
        self.head_size = head_size
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        self.attention = MultiHeadAttention(
            self.num_heads,
            self.emb_size,
            self.head_size,
            self.max_seq_len,
            self.dropout,
        )
        self.ff = FeedForward(self.emb_size, self.dropout)
        self.first_norm = nn.LayerNorm(self.emb_size)
        self.second_norm = nn.LayerNorm(self.emb_size)

    def forward(self, x):
        out = self.attention(x)
        out = out + x
        out = self.first_norm(out)

        ff_out = self.ff(out)
        out = out + ff_out
        out = self.second_norm(out)

        return out


# --------------------------------------------------------------------------------------
