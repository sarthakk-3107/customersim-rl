"""
Step 2: Build preference pairs.

Pair up trajectories from the SAME persona but DIFFERENT policies, then ask
GPT-4o-mini which one was better. Write the resulting (chosen, rejected)
pairs to a JSONL file in standard RLHF format.

Usage:
  export OPENAI_API_KEY=sk-...
  python scripts/02_build_preferences.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from src.preference_judge import judge_pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", type=str, default="data/trajectories.jsonl")
    ap.add_argument("--out", type=str, default="data/preferences.jsonl")
    ap.add_argument("--model", type=str, default="gpt-4o-mini")
    ap.add_argument("--max-pairs-per-persona", type=int, default=20,
                    help="Cap pairs per persona to control API spend.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        sys.exit("Error: OPENAI_API_KEY env var is not set.")

    random.seed(args.seed)
    client = OpenAI()

    traj_path = Path(args.trajectories)
    if not traj_path.exists():
        sys.exit(f"Trajectory file not found: {traj_path}. "
                 f"Run scripts/01_generate_trajectories.py first.")

    trajectories = [json.loads(line) for line in traj_path.read_text().splitlines() if line.strip()]
    print(f"Loaded {len(trajectories)} trajectories.")

    # Group by persona, then build all cross-policy pairs within each group
    by_persona: dict[str, list[dict]] = defaultdict(list)
    for t in trajectories:
        by_persona[t["persona_id"]].append(t)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_pairs_written = n_ties = n_errors = 0
    with out_path.open("w") as f:
        for persona_id, trajs in by_persona.items():
            # All unordered pairs from DIFFERENT policies
            candidate_pairs = [
                (a, b) for a, b in itertools.combinations(trajs, 2)
                if a["policy_name"] != b["policy_name"]
            ]
            random.shuffle(candidate_pairs)
            candidate_pairs = candidate_pairs[: args.max_pairs_per_persona]
            print(f"\n[{persona_id}] judging {len(candidate_pairs)} pairs")

            for a, b in candidate_pairs:
                try:
                    pref = judge_pair(client=client, traj_a=a, traj_b=b, model=args.model)
                except Exception as e:
                    print(f"  [error] {e}")
                    n_errors += 1
                    continue
                if pref is None:
                    n_ties += 1
                    continue
                f.write(json.dumps(pref.to_dict()) + "\n")
                n_pairs_written += 1

    print(f"\nDone. Wrote {n_pairs_written} preference pairs to {out_path}")
    print(f"  ties dropped: {n_ties}")
    print(f"  errors:       {n_errors}")


if __name__ == "__main__":
    main()
