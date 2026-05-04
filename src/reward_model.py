"""
Reward model trainer (Bradley-Terry pairwise loss, CPU-friendly).

We don't fine-tune an LLM here. Instead we:
  1. Embed each dialog using a small frozen sentence encoder (~80MB).
  2. Train a tiny MLP "reward head" on top.
  3. Loss = -log(sigmoid(r_chosen - r_rejected))   (Bradley-Terry / RLHF reward)

This is the same loss used in RLHF reward modeling, just with a cheaper
backbone. After training, the reward head can score *any* new dialog,
which is exactly what you'd plug into a PPO loop downstream.

Why this design choice:
- All RL/RLHF projects need a reward model. Most resumes show "trained on
  preference data" but skip the BT loss. This file is the BT loss.
- Frozen encoder + tiny head trains in a few minutes on CPU.
- The encoder can be swapped for a larger model later without changing
  the training loop.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# -----------------------------------------------------------------------------
# Encoder
# -----------------------------------------------------------------------------

def load_encoder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Lazy-import sentence-transformers so the module loads even if it's
    missing (e.g. for the data-generation step)."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model_name)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def embed_texts(encoder, texts: list[str], batch_size: int = 16) -> torch.Tensor:
    """Returns a (N, D) tensor of normalized embeddings on CPU."""
    with torch.no_grad():
        embs = encoder.encode(
            texts,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    return embs.cpu().float()


# -----------------------------------------------------------------------------
# Reward head
# -----------------------------------------------------------------------------

class RewardHead(nn.Module):
    """Maps a dialog embedding to a scalar reward."""

    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, D) -> (B,)
        return self.net(x).squeeze(-1)


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

@dataclass
class PreferenceRecord:
    chosen_emb: torch.Tensor
    rejected_emb: torch.Tensor


class PreferenceDataset(Dataset):
    def __init__(self, records: list[PreferenceRecord]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        return r.chosen_emb, r.rejected_emb


def build_dataset(
    pref_path: Path,
    encoder,
) -> tuple[PreferenceDataset, int]:
    """Load preference JSONL, embed both sides, return dataset + emb_dim."""
    pairs = [json.loads(line) for line in pref_path.read_text().splitlines() if line.strip()]
    if not pairs:
        raise ValueError(f"No preference pairs in {pref_path}")

    chosen_texts = [p["chosen_dialog"] for p in pairs]
    rejected_texts = [p["rejected_dialog"] for p in pairs]

    print(f"Embedding {len(pairs) * 2} dialogs...")
    chosen_embs = embed_texts(encoder, chosen_texts)
    rejected_embs = embed_texts(encoder, rejected_texts)

    records = [
        PreferenceRecord(chosen_emb=c, rejected_emb=r)
        for c, r in zip(chosen_embs, rejected_embs)
    ]
    return PreferenceDataset(records), chosen_embs.shape[1]


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------

def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """-log sigmoid(r_chosen - r_rejected). The standard RLHF reward loss."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def train_reward_model(
    pref_path: Path,
    out_dir: Path,
    *,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 3e-4,
    val_frac: float = 0.15,
    seed: int = 42,
):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    encoder = load_encoder()
    full_ds, emb_dim = build_dataset(pref_path, encoder)

    n_val = max(1, int(len(full_ds) * val_frac))
    indices = list(range(len(full_ds)))
    random.shuffle(indices)
    val_idx, train_idx = indices[:n_val], indices[n_val:]
    train_ds = torch.utils.data.Subset(full_ds, train_idx)
    val_ds = torch.utils.data.Subset(full_ds, val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = RewardHead(in_dim=emb_dim)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_acc = -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "reward_head.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = train_acc = n_train = 0.0
        for c, r in train_loader:
            r_c = model(c)
            r_r = model(r)
            loss = bradley_terry_loss(r_c, r_r)
            optim.zero_grad()
            loss.backward()
            optim.step()

            train_loss += loss.item() * c.size(0)
            train_acc += (r_c > r_r).float().sum().item()
            n_train += c.size(0)

        # Validation
        model.eval()
        val_loss = val_acc = n_val_seen = 0.0
        with torch.no_grad():
            for c, r in val_loader:
                r_c = model(c)
                r_r = model(r)
                loss = bradley_terry_loss(r_c, r_r)
                val_loss += loss.item() * c.size(0)
                val_acc += (r_c > r_r).float().sum().item()
                n_val_seen += c.size(0)

        msg = (
            f"epoch {epoch:02d} | "
            f"train loss {train_loss / n_train:.4f} acc {train_acc / n_train:.3f} | "
            f"val loss {val_loss / n_val_seen:.4f} acc {val_acc / n_val_seen:.3f}"
        )
        print(msg)

        if val_acc / n_val_seen > best_val_acc:
            best_val_acc = val_acc / n_val_seen
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "emb_dim": emb_dim,
                    "encoder_name": "sentence-transformers/all-MiniLM-L6-v2",
                    "val_acc": best_val_acc,
                },
                ckpt_path,
            )

    print(f"\nBest val accuracy: {best_val_acc:.3f}")
    print(f"Saved best reward head to: {ckpt_path}")
    return ckpt_path, best_val_acc


# -----------------------------------------------------------------------------
# Inference helper (what a downstream PPO loop would call)
# -----------------------------------------------------------------------------

def load_reward_model(ckpt_path: Path):
    """Load the trained reward head + its encoder. Returns a callable
    score_fn(dialog_text: str) -> float."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder = load_encoder(ckpt["encoder_name"])
    head = RewardHead(in_dim=ckpt["emb_dim"])
    head.load_state_dict(ckpt["state_dict"])
    head.eval()

    def score_fn(dialog_text: str) -> float:
        emb = embed_texts(encoder, [dialog_text])
        with torch.no_grad():
            return head(emb).item()

    return score_fn
