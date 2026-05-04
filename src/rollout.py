"""
Trajectory rollout.

Runs a full conversation between a `SupportAgent` and a `CustomerSimulator`
and produces a structured trajectory record suitable for offline RL / RLHF.

Output format (one trajectory = one JSONL line):

{
  "trajectory_id": "uuid",
  "persona_id": "frustrated_billing",
  "policy_name": "empathetic_specific",
  "turns": [
    {"role": "customer", "content": "..."},
    {"role": "agent",    "content": "...", "policy": "empathetic_specific"},
    ...
  ],
  "outcome": {
    "resolved": bool,
    "escalated": bool,
    "num_turns": int,
    "final_sentiment": float,
    "sentiment_trace": [float, ...],
    "programmatic_reward": float,   # cheap rule-based reward
  }
}
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from .customer_sim import CustomerSimulator
from .policies import SupportAgent


# -----------------------------------------------------------------------------
# Programmatic reward
# -----------------------------------------------------------------------------
# This is the "cheap signal" reward — what you'd compute from logs in production
# without needing an LLM judge or human label. It's not the final reward used
# for training; it's a baseline we'll compare the learned reward model against.

def programmatic_reward(*, resolved: bool, escalated: bool, num_turns: int,
                        final_sentiment: float, max_turns: int = 10) -> float:
    """Hand-coded reward shaping. Tunable; this is a sane default."""
    r = 0.0
    if resolved:
        r += 1.0
    if escalated:
        r -= 0.5
    # Prefer fewer turns when resolved; penalize dragging out unresolved chats
    r += (max_turns - num_turns) / max_turns * 0.3
    # Sentiment delta proxy: end on a good note
    r += 0.2 * final_sentiment
    return round(r, 4)


# -----------------------------------------------------------------------------
# Trajectory generation
# -----------------------------------------------------------------------------

@dataclass
class Trajectory:
    trajectory_id: str
    persona_id: str
    policy_name: str
    turns: list[dict] = field(default_factory=list)
    outcome: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "trajectory_id": self.trajectory_id,
            "persona_id": self.persona_id,
            "policy_name": self.policy_name,
            "turns": self.turns,
            "outcome": self.outcome,
        }


def rollout(
    *,
    customer: CustomerSimulator,
    agent: SupportAgent,
    persona_id: str,
    max_turns: int = 8,
) -> Trajectory:
    """Run one full agent <-> customer conversation and return its trajectory."""
    state = customer.start_conversation(persona_id)
    traj = Trajectory(
        trajectory_id=str(uuid.uuid4()),
        persona_id=persona_id,
        policy_name=agent.policy.name,
    )

    # Customer opens with their issue.
    opening = customer.opening_message(state)
    traj.turns.append({"role": "customer", "content": opening})
    # We seed the simulator's history with the opener so it stays consistent.
    state.history.append({"role": "customer", "content": opening})

    sentiment_trace: list[float] = []
    resolved = escalated = False

    for _ in range(max_turns):
        # Build the agent's view of the conversation
        agent_view = [
            {"role": t["role"], "content": t["content"]}
            for t in traj.turns
        ]
        agent_msg = agent.reply(agent_view)
        traj.turns.append({
            "role": "agent",
            "content": agent_msg,
            "policy": agent.policy.name,
        })

        # Customer reacts
        cust_turn = customer.respond(state, agent_msg)
        traj.turns.append({"role": "customer", "content": cust_turn.text})
        sentiment_trace.append(cust_turn.sentiment)

        if cust_turn.resolved:
            resolved = True
            break
        if cust_turn.wants_escalation:
            escalated = True
            break

    final_sentiment = sentiment_trace[-1] if sentiment_trace else 0.0
    # num_turns counted in agent turns (a clean RL definition)
    num_agent_turns = sum(1 for t in traj.turns if t["role"] == "agent")

    traj.outcome = {
        "resolved": resolved,
        "escalated": escalated,
        "num_turns": num_agent_turns,
        "final_sentiment": final_sentiment,
        "sentiment_trace": sentiment_trace,
        "programmatic_reward": programmatic_reward(
            resolved=resolved,
            escalated=escalated,
            num_turns=num_agent_turns,
            final_sentiment=final_sentiment,
            max_turns=max_turns,
        ),
    }
    return traj
