"""
Step 3: Train the Bradley-Terry reward model on the preference pairs.

This is the RLHF reward modeling step, simplified to run on CPU:
  - Frozen MiniLM-L6 encoder (~80MB) for dialog embeddings
  - Tiny MLP head trained with the standard pairwise BT loss

Output: a checkpoint (data/reward_head.pt) that maps any dialog string
to a scalar reward — exactly what a downstream PPO loop would call.

Usage:
  python scripts/03_train_reward_model.py --epochs 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reward_model import train_reward_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preferences", type=str, default="data/preferences.jsonl")
    ap.add_argument("--out-dir", type=str, default="data")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    train_reward_model(
        pref_path=Path(args.preferences),
        out_dir=Path(args.out_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
