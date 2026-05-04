"""
Customer simulator: an OpenAI-driven LLM that role-plays as a customer
with a specific persona, issue, and emotional state.

This is the *environment* side of our RL setup. The support agent acts;
the customer reacts. The customer also signals when they consider their
issue resolved (or when they want to escalate / give up).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal

from openai import OpenAI


# -----------------------------------------------------------------------------
# Persona definitions
# -----------------------------------------------------------------------------
# Each persona shapes the customer's tone, patience, and what counts as a
# "resolution" for them. Add more to expand the env's coverage.

PERSONAS: dict[str, dict] = {
    "frustrated_billing": {
        "summary": "Angry customer who was double-charged on their subscription.",
        "tone": "frustrated, impatient, types in short sharp sentences",
        "issue": "I was charged $29.99 twice this month for the same Pro plan.",
        "resolution_criteria": "agent confirms a refund will be issued OR explains the duplicate charge convincingly",
        "patience_turns": 6,
    },
    "confused_technical": {
        "summary": "Non-technical user who can't get the mobile app to sync.",
        "tone": "polite but confused, asks clarifying questions, uses vague language",
        "issue": "My app isn't showing the new files I uploaded from my laptop.",
        "resolution_criteria": "agent gives a concrete next step (sign out / reinstall / wait for sync) AND it sounds doable",
        "patience_turns": 8,
    },
    "churning_enterprise": {
        "summary": "Enterprise customer threatening to cancel due to repeated outages.",
        "tone": "professional but cold, mentions SLAs and competitors, time-pressed",
        "issue": "We've had three outages this quarter. I need to justify renewing to my CFO.",
        "resolution_criteria": "agent acknowledges the impact AND offers something concrete (credit, escalation, post-mortem)",
        "patience_turns": 5,
    },
    "feature_request": {
        "summary": "Power user asking when a feature will ship.",
        "tone": "friendly, knowledgeable, name-drops competitor features",
        "issue": "When are you adding webhook support? Competitor X has had it for a year.",
        "resolution_criteria": "agent gives an honest answer (timeline, alternative, or 'not on roadmap') without empty promises",
        "patience_turns": 4,
    },
}


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------

@dataclass
class CustomerTurn:
    """One customer reply, plus the structured signals we extract from it."""
    text: str
    sentiment: float  # -1.0 (furious) to +1.0 (delighted)
    resolved: bool
    wants_escalation: bool


@dataclass
class CustomerState:
    """Tracks the customer across turns of a conversation."""
    persona_id: str
    persona: dict
    turns_taken: int = 0
    history: list[dict] = field(default_factory=list)  # [{role, content}, ...]

    @property
    def out_of_patience(self) -> bool:
        return self.turns_taken >= self.persona["patience_turns"]


# -----------------------------------------------------------------------------
# Customer simulator
# -----------------------------------------------------------------------------

CUSTOMER_SYSTEM_TEMPLATE = """\
You are role-playing as a customer contacting support. Stay in character.

PERSONA: {summary}
TONE: {tone}
YOUR ISSUE: {issue}
WHEN YOU CONSIDER YOURSELF DONE: {resolution_criteria}

Rules:
- Keep replies to 1-3 sentences. Real customers don't write essays.
- Do NOT break character or mention you are an AI.
- If the agent's answer satisfies your resolution criteria, acknowledge it and end politely.
- If the agent stalls, repeats themselves, or is unhelpful for too long, get more frustrated or ask for a manager.

After your reply, output a JSON block on its own line, exactly in this format:
<META>{{"sentiment": <float -1 to 1>, "resolved": <true|false>, "escalate": <true|false>}}</META>
"""


class CustomerSimulator:
    """Wraps the OpenAI API call that produces the next customer turn."""

    def __init__(self, client: OpenAI, model: str = "gpt-4o-mini"):
        self.client = client
        self.model = model

    def start_conversation(self, persona_id: str) -> CustomerState:
        persona = PERSONAS[persona_id]
        return CustomerState(persona_id=persona_id, persona=persona)

    def opening_message(self, state: CustomerState) -> str:
        """The customer's first message — just their issue, no LLM call needed."""
        # We use a deterministic opener so trajectories are comparable.
        return state.persona["issue"]

    def respond(self, state: CustomerState, agent_message: str) -> CustomerTurn:
        """Generate the customer's next reply given the agent's message."""
        state.history.append({"role": "agent", "content": agent_message})
        state.turns_taken += 1

        system_prompt = CUSTOMER_SYSTEM_TEMPLATE.format(**state.persona)

        # Build the chat history from the customer's POV.
        # Customer's own messages = "assistant" role (they are the speaker).
        # Agent's messages = "user" role (they are addressing the customer).
        messages = [{"role": "system", "content": system_prompt}]
        # Seed with the opening message so the model has continuity.
        messages.append({"role": "assistant", "content": state.persona["issue"]})
        for turn in state.history:
            role = "user" if turn["role"] == "agent" else "assistant"
            messages.append({"role": role, "content": turn["content"]})

        if state.out_of_patience:
            messages.append({
                "role": "system",
                "content": "You are now out of patience. Either accept the resolution if it's good enough, or end the chat and ask for a manager.",
            })

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.8,
            max_tokens=200,
        )
        raw = completion.choices[0].message.content or ""
        text, meta = self._parse_meta(raw)

        # Force-end the episode if the customer ran out of patience and didn't
        # explicitly resolve, so we don't get infinite loops.
        if state.out_of_patience and not meta.get("resolved"):
            meta["escalate"] = True

        state.history.append({"role": "customer", "content": text})

        return CustomerTurn(
            text=text,
            sentiment=float(meta.get("sentiment", 0.0)),
            resolved=bool(meta.get("resolved", False)),
            wants_escalation=bool(meta.get("escalate", False)),
        )

    @staticmethod
    def _parse_meta(raw: str) -> tuple[str, dict]:
        """Pull the <META>{...}</META> JSON out of the reply, return cleaned text."""
        match = re.search(r"<META>\s*(\{.*?\})\s*</META>", raw, re.DOTALL)
        meta = {}
        if match:
            try:
                meta = json.loads(match.group(1))
            except json.JSONDecodeError:
                meta = {}
            text = raw[: match.start()].strip()
        else:
            text = raw.strip()
        return text, meta
