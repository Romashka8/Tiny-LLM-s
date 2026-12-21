# --------------------------------------------------------------------------------------

import torch
from torch.utils.data import Dataset

# --------------------------------------------------------------------------------------


class GetData(Dataset):
    def __init__(self, data, seq_len, device, stride=None):
        super().__init__()

        self.data = data
        self.seq_len = seq_len
        self.device = device
        self.stride = stride if stride is not None else seq_len

    def __len__(self):
        return max(0, (len(self.data) - self.seq_len - 1) // self.stride + 1)

    def __getitem__(self, idx):
        start = idx * self.stride

        x_data = self.data[start : start + self.seq_len]
        y_data = self.data[start + 1 : start + 1 + self.seq_len]

        return torch.tensor(x_data, dtype=torch.int64), torch.tensor(y_data, dtype=torch.int64)


# --------------------------------------------------------------------------------------
