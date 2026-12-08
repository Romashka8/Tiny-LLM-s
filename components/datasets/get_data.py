# --------------------------------------------------------------------------------------

import torch
from torch.utils.data import Dataset

# --------------------------------------------------------------------------------------


class GetData(Dataset):
    def __init__(self, data, seq_len, device):
        super().__init__()

        self.data = data
        self.seq_len = seq_len
        self.device = device

    def __len__(self):
        return len(self.data) - self.seq_len - 1

    def __getitem__(self, idx):
        x_data = self.data[idx : idx + self.seq_len]
        y_data = self.data[idx + 1 : idx + 1 + self.seq_len]

        return (
            torch.tensor(x_data, dtype=torch.int64),
            torch.tensor(y_data, dtype=torch.int64)
        )


# --------------------------------------------------------------------------------------
