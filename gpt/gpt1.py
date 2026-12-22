# --------------------------------------------------------------------------------------

from components.embeddings.simple_embedding import TokenEmbeddings
from components.embeddings.simple_pos_embedding import PositionalEmbeddings

from components.tokenizers.BPE_optimized import BPE

from components.layers.decoder import Decoder

from tqdm.auto import tqdm

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam

# --------------------------------------------------------------------------------------


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        emb_size: int,
        num_heads: int,
        head_size: int,
        num_layers: int,
        dropout: float = 0.1,
        device: str = "cpu",
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.device = device

        self.token_emb = TokenEmbeddings(self.vocab_size, self.emb_size).to(self.device)
        self.position_emb = PositionalEmbeddings(self.max_seq_len, self.emb_size).to(
            self.device
        )

        self.dropout_layer = nn.Dropout(self.dropout).to(self.device)

        self.decoder = nn.Sequential(
            *(
                Decoder(
                    self.num_heads,
                    self.emb_size,
                    self.head_size,
                    self.max_seq_len,
                    self.dropout,
                )
                for _ in range(self.num_layers)
            )
        ).to(self.device)

        self.linear = nn.Linear(self.emb_size, self.vocab_size, bias=True).to(
            self.device
        )

    def forward(self, x):
        emb_tokens = self.token_emb(x)
        emb_positions = self.position_emb(x.shape[1])
        emb = emb_tokens + emb_positions

        dropout = self.dropout_layer(emb)

        decoder = self.decoder(dropout)

        out = self.linear(decoder)

        return out

    def generate(
        self, x, max_new_tokens, do_sample, temperature, top_k=None, top_p=None
    ):
        for _ in range(max_new_tokens):
            x_cond = x[:, -self.max_seq_len :]
            logits = self.forward(x_cond)
            logits = logits[:, -1, :] / temperature

            if do_sample and top_k:
                values, indices = torch.topk(logits, top_k, dim=-1)
                threshold = values[:, -1].unsqueeze(-1)
                logits = logits.masked_fill(logits < threshold, -float("inf"))

            probs = torch.softmax(logits, dim=-1)

            if do_sample and top_p:
                sorted_probs, sorted_indices = torch.sort(
                    probs, dim=-1, descending=True
                )
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_mask = cumulative_probs > top_p
                # Оставим самый вероятный токен
                sorted_mask[:, 0] = 0
                mask = torch.zeros_like(sorted_mask)
                mask.scatter_(dim=-1, index=sorted_indices, src=sorted_mask)
                logits = logits.masked_fill(mask, -float("inf"))
                probs = torch.softmax(logits, dim=-1)

            if do_sample:
                next_token = torch.multinomial(probs, 1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)

            x = torch.cat([x, next_token], dim=1)

        return x

    def fit(
        self,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        num_epoch: int,
        learning_rate: float,
        CKPT_DIR: Path
    ):
        self.to(self.device)

        optimizer = Adam(self.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        self.train_losses = []
        self.valid_losses = []

        best_val_loss = float("inf")

        epochs = tqdm(range(num_epoch), desc="Epochs")

        for epoch in epochs:
            # TRAIN
            self.train()
            train_losses = []

            train_progress = tqdm(
                train_loader, desc=f"Train {epoch + 1}/{num_epoch}", leave=False
            )

            for inputs, targets in train_progress:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                logits = self(inputs)
                logits = logits.reshape(-1, self.vocab_size)
                targets = targets.reshape(-1)

                batch_loss = criterion(logits, targets)

                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()

                train_losses.append(batch_loss.item())

                train_progress.set_postfix(
                    loss=f"{sum(train_losses) / len(train_losses):.4f}"
                )

            # VALIDATION
            self.eval()
            valid_losses = []

            valid_progress = tqdm(
                valid_loader, desc=f"Valid {epoch + 1}/{num_epoch}", leave=False
            )

            with torch.no_grad():
                for inputs, targets in valid_progress:
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)

                    logits = self(inputs)
                    logits = logits.reshape(-1, self.vocab_size)
                    targets = targets.reshape(-1)

                    batch_loss = criterion(logits, targets)
                    valid_losses.append(batch_loss.item())

                    valid_progress.set_postfix(
                        loss=f"{sum(valid_losses) / len(valid_losses):.4f}"
                    )

            train_mean = sum(train_losses) / len(train_losses)
            valid_mean = sum(valid_losses) / len(valid_losses)

            self.train_losses.append(train_mean)
            self.valid_losses.append(valid_mean)

            epochs.set_postfix(
                train_loss=f"{train_mean:.4f}", valid_loss=f"{valid_mean:.4f}"
            )

            if valid_mean < best_val_loss:
                best_val_loss = valid_mean
                self.save(str(CKPT_DIR / "best_gpt.pt"))

        return self

    def save(self, path):
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "vocab_size": self.vocab_size,
                "max_seq_len": self.max_seq_len,
                "emb_size": self.emb_size,
                "num_heads": self.num_heads,
                "head_size": self.head_size,
                "num_layers": self.num_layers,
            },
            path,
        )

    @classmethod
    def load(cls, path, device):
        checkpoint = torch.load(path, map_location=device)
        model = cls(
            vocab_size=checkpoint["vocab_size"],
            max_seq_len=checkpoint["max_seq_len"],
            emb_size=checkpoint["emb_size"],
            num_heads=checkpoint["num_heads"],
            head_size=checkpoint["head_size"],
            num_layers=checkpoint["num_layers"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        return model


# --------------------------------------------------------------------------------------
