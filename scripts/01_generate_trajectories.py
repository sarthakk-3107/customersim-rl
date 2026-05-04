"""
Step 1: Generate trajectories.

For each (persona, policy) combination, run N rollouts and dump them
to a JSONL file. This is the offline-RL-style "interaction trace" dataset
mentioned in the JD.

Usage:
  export OPENAI_API_KEY=sk-...
  python scripts/01_generate_trajectories.py --rollouts-per-pair 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Make `src` importable when running this script directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from src.customer_sim import PERSONAS, CustomerSimulator
from src.policies import POLICIES, SupportAgent
from src.rollout import rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts-per-pair", type=int, default=3,
                    help="Number of rollouts per (persona, policy) combo.")
    ap.add_argument("--max-turns", type=int, default=6,
                    help="Max agent turns per conversation.")
    ap.add_argument("--out", type=str, default="data/trajectories.jsonl")
    ap.add_argument("--model", type=str, default="gpt-4o-mini")
    ap.add_argument("--personas", nargs="*", default=None,
                    help="Optional subset of persona IDs.")
    ap.add_argument("--policies", nargs="*", default=None,
                    help="Optional subset of policy names.")
    args = ap.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        sys.exit("Error: OPENAI_API_KEY env var is not set.")

    client = OpenAI()
    customer = CustomerSimulator(client, model=args.model)

    persona_ids = args.personas or list(PERSONAS.keys())
    policy_names = args.policies or list(POLICIES.keys())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_planned = len(persona_ids) * len(policy_names) * args.rollouts_per_pair
    print(f"Planning {total_planned} rollouts: "
          f"{len(persona_ids)} personas x {len(policy_names)} policies "
          f"x {args.rollouts_per_pair} rollouts each.\n")

    written = 0
    with out_path.open("w") as f:
        for persona_id in persona_ids:
            for policy_name in policy_names:
                agent = SupportAgent(client, POLICIES[policy_name], model=args.model)
                for k in range(args.rollouts_per_pair):
                    print(f"  -> persona={persona_id} policy={policy_name} run={k + 1}")
                    try:
                        traj = rollout(
                            customer=customer,
                            agent=agent,
                            persona_id=persona_id,
                            max_turns=args.max_turns,
                        )
                    except Exception as e:
                        print(f"     [skip] rollout failed: {e}")
                        continue
                    f.write(json.dumps(traj.to_dict()) + "\n")
                    written += 1

    print(f"\nWrote {written} trajectories to {out_path}")


if __name__ == "__main__":
    main()
