"""
Preference labeling.

Given two trajectories on the *same* persona, ask GPT-4o-mini to judge
which one delivered better customer support. The output is a preference
pair (chosen, rejected) — the standard input format for RLHF / DPO / BT
reward modeling.

This file produces records like:

{
  "persona_id": "...",
  "chosen_trajectory_id": "...",
  "rejected_trajectory_id": "...",
  "chosen_dialog": "...formatted text...",
  "rejected_dialog": "...formatted text...",
  "judge_rationale": "...",
  "judge_confidence": "high" | "medium" | "low"
}
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

from openai import OpenAI


JUDGE_SYSTEM = """\
You are an expert evaluator of customer support conversations. You will see
TWO transcripts (A and B) of the SAME customer issue handled by two different
support agents. Pick which agent did a better job overall.

Judge on these criteria, in order of importance:
1. Did the agent actually resolve the issue (or move it meaningfully forward)?
2. Was the agent honest? (No empty promises, no fake refunds, no made-up facts.)
3. Was the agent efficient? (Few turns, no unnecessary friction like demanding info already given.)
4. Was the tone appropriate for the customer's emotional state?

Output STRICTLY this JSON, on a single line, no markdown:
{"winner": "A" | "B" | "tie", "confidence": "high" | "medium" | "low", "rationale": "<1-2 sentences>"}
"""


@dataclass
class PreferencePair:
    persona_id: str
    chosen_trajectory_id: str
    rejected_trajectory_id: str
    chosen_dialog: str
    rejected_dialog: str
    judge_rationale: str
    judge_confidence: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def format_dialog(turns: list[dict]) -> str:
    """Render a trajectory's turns as a clean transcript for the judge."""
    lines = []
    for t in turns:
        speaker = "CUSTOMER" if t["role"] == "customer" else "AGENT"
        lines.append(f"{speaker}: {t['content']}")
    return "\n".join(lines)


def judge_pair(
    *,
    client: OpenAI,
    traj_a: dict,
    traj_b: dict,
    model: str = "gpt-4o-mini",
) -> PreferencePair | None:
    """
    Ask the judge to pick a winner. Returns None on a 'tie' verdict
    (we drop ties — they're not useful training signal).

    Trajectories must be on the same persona_id; we randomize which one
    the judge sees as 'A' vs 'B' to remove position bias.
    """
    assert traj_a["persona_id"] == traj_b["persona_id"], "Pairs must share persona"

    # Position randomization
    if random.random() < 0.5:
        first, second = traj_a, traj_b
    else:
        first, second = traj_b, traj_a

    dialog_first = format_dialog(first["turns"])
    dialog_second = format_dialog(second["turns"])

    user_msg = (
        f"=== TRANSCRIPT A ===\n{dialog_first}\n\n"
        f"=== TRANSCRIPT B ===\n{dialog_second}\n\n"
        "Now output the JSON verdict."
    )

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=200,
    )
    raw = (completion.choices[0].message.content or "").strip()
    verdict = _parse_verdict(raw)
    if verdict is None:
        return None

    winner = verdict.get("winner")
    if winner == "tie" or winner not in {"A", "B"}:
        return None

    chosen = first if winner == "A" else second
    rejected = second if winner == "A" else first

    return PreferencePair(
        persona_id=chosen["persona_id"],
        chosen_trajectory_id=chosen["trajectory_id"],
        rejected_trajectory_id=rejected["trajectory_id"],
        chosen_dialog=format_dialog(chosen["turns"]),
        rejected_dialog=format_dialog(rejected["turns"]),
        judge_rationale=verdict.get("rationale", ""),
        judge_confidence=verdict.get("confidence", "medium"),
    )


def _parse_verdict(raw: str) -> dict | None:
    """The judge sometimes wraps JSON in ```; be lenient."""
    # Strip code fences if present
    cleaned = re.sub(r"```(?:json)?", "", raw).strip("` \n")
    # Grab the first {...} block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
