# --------------------------------------------------------------------------------------

import torch
import numpy as np
import torch.nn as nn

# --------------------------------------------------------------------------------------


class HeadAttention(torch.nn.Module):
    def __init__(self, emb_size: int, head_size: int, max_seq_len: int):
        super().__init__()
        self.emb_size = emb_size
        self.head_size = head_size
        self.max_seq_len = max_seq_len

        self.w_k = nn.Linear(emb_size, head_size, bias=True)
        self.w_q = nn.Linear(emb_size, head_size, bias=True)
        self.w_v = nn.Linear(emb_size, head_size, bias=True)

        self.mask_l = torch.tril(torch.ones(self.max_seq_len, self.max_seq_len))
        self.mask_u = torch.triu(
            torch.ones(self.max_seq_len, self.max_seq_len) * float("-inf")
        )

    def forward(self, x):
        query = self.w_q(x)
        key = self.w_k(x)
        value = self.w_v(x)

        attention = query @ key.transpose(-2, -1)
        attention /= np.sqrt(self.head_size)

        seq_len = x.shape[1]
        mask_l_ = self.mask_l[:seq_len, :seq_len]
        mask_u_ = self.mask_u[:seq_len, :seq_len]

        attention = attention.masked_fill(mask_l_ == 0, float("-inf"))
        attention = attention.softmax(-1)

        out = attention @ value

        return out


# --------------------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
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

        self.heads = nn.ModuleList(
            [
                HeadAttention(self.emb_size, self.head_size, self.max_seq_len)
                for _ in range(num_heads)
            ]
        )
        self.head_weighter = nn.Linear(
            self.head_size * self.num_heads, self.emb_size, bias=True
        )
        self.dropout_layer = nn.Dropout(self.dropout)

    def forward(self, x):
        out = []
        for head_idx in range(self.num_heads):
            out.append(self.heads[head_idx](x))
        out = torch.cat(out, dim=-1)
        out = self.head_weighter(out)
        out = self.dropout_layer(out)

        return out


# --------------------------------------------------------------------------------------
