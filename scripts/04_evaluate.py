"""
Step 4: Evaluate the trained reward model.

Two evaluations:
  (a) Pairwise accuracy on a held-out preference set (already reported during
      training — here we re-check on the full file).
  (b) Per-policy mean reward on the trajectories we generated. A useful reward
      model should rank `empathetic_specific` > `terse_factual` >
      `overpromising` > `scripted_robotic`, roughly.

This is the eval harness you'd extend with: bootstrap CIs, human-vs-model
agreement, calibration plots, etc.

Usage:
  python scripts/04_evaluate.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preference_judge import format_dialog
from src.reward_model import load_reward_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward-ckpt", type=str, default="data/reward_head.pt")
    ap.add_argument("--trajectories", type=str, default="data/trajectories.jsonl")
    ap.add_argument("--preferences", type=str, default="data/preferences.jsonl")
    args = ap.parse_args()

    score_fn = load_reward_model(Path(args.reward_ckpt))

    # ------------------------------------------------------------------ (a)
    print("=" * 60)
    print("Pairwise preference accuracy (full set)")
    print("=" * 60)
    pref_lines = Path(args.preferences).read_text().splitlines()
    correct = total = 0
    for line in pref_lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        r_chosen = score_fn(rec["chosen_dialog"])
        r_rejected = score_fn(rec["rejected_dialog"])
        if r_chosen > r_rejected:
            correct += 1
        total += 1
    if total:
        print(f"Accuracy: {correct}/{total} = {correct / total:.3f}")

    # ------------------------------------------------------------------ (b)
    print("\n" + "=" * 60)
    print("Mean learned reward per policy (over all trajectories)")
    print("=" * 60)
    by_policy: dict[str, list[float]] = defaultdict(list)
    by_policy_outcome: dict[str, list[float]] = defaultdict(list)

    for line in Path(args.trajectories).read_text().splitlines():
        if not line.strip():
            continue
        traj = json.loads(line)
        dialog = format_dialog(traj["turns"])
        r_learned = score_fn(dialog)
        by_policy[traj["policy_name"]].append(r_learned)
        by_policy_outcome[traj["policy_name"]].append(
            traj["outcome"]["programmatic_reward"]
        )

    print(f"\n{'policy':<25} {'n':>4} {'learned_R':>14} {'programmatic_R':>16}")
    print("-" * 65)
    rows = []
    for policy in sorted(by_policy.keys()):
        learned = by_policy[policy]
        prog = by_policy_outcome[policy]
        l_mean = mean(learned)
        l_std = stdev(learned) if len(learned) > 1 else 0.0
        p_mean = mean(prog)
        rows.append((policy, len(learned), l_mean, l_std, p_mean))

    # Sort by learned reward (descending) so the ranking is obvious
    rows.sort(key=lambda r: -r[2])
    for policy, n, l_mean, l_std, p_mean in rows:
        print(f"{policy:<25} {n:>4} {l_mean:>8.3f} ± {l_std:.3f}  {p_mean:>14.3f}")

    print("\nA well-trained reward model should rank good policies above bad ones,")
    print("and its ranking should generally agree with the programmatic reward.")


if __name__ == "__main__":
    main()
