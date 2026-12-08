# --------------------------------------------------------------------------------------

import torch
import torch.nn as nn

# --------------------------------------------------------------------------------------


class PositionalEmbeddings(nn.Module):
    def __init__(self, max_seq_len: int, emb_size: int):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.emb_size = emb_size

        self.embedding = nn.Embedding(self.max_seq_len, self.emb_size)

    def forward(self, seq_len: int):
        idx = torch.arange(seq_len, device=self.embedding.weight.device)
        return self.embedding(idx)


# --------------------------------------------------------------------------------------
