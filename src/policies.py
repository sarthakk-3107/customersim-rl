"""
Support agent policies.

To generate preference data we need *multiple* policies that produce visibly
different behaviors on the same input. We define several here, each backed
by GPT-4o-mini but with a different system prompt / decoding settings.

In a real RL setup, one of these would be replaced by your trainable policy
(e.g. a small Qwen / SmolLM model fine-tuned with PPO). Here, the variation
across prompted policies is enough to produce useful preference pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI


@dataclass
class PolicyConfig:
    """One policy = one (system prompt, temperature) pair, basically."""
    name: str
    system_prompt: str
    temperature: float = 0.7


# -----------------------------------------------------------------------------
# Policy bank
# -----------------------------------------------------------------------------
# These are deliberately uneven in quality. Some are good, some are bad.
# That gives the preference judge clear winners and losers, which is what
# trains a useful reward model.

POLICIES: dict[str, PolicyConfig] = {
    "empathetic_specific": PolicyConfig(
        name="empathetic_specific",
        system_prompt=(
            "You are a customer support agent. Your job is to resolve the customer's "
            "issue efficiently and warmly.\n"
            "- Acknowledge the customer's feelings in one short sentence before solving.\n"
            "- Give ONE concrete, actionable next step per turn.\n"
            "- Never make promises you can't keep. If you don't know, say so and offer "
            "to escalate.\n"
            "- Keep replies under 4 sentences."
        ),
        temperature=0.5,
    ),
    "scripted_robotic": PolicyConfig(
        name="scripted_robotic",
        system_prompt=(
            "You are a customer support agent following a strict script. "
            "Always start with 'Thank you for contacting us.' Then ask the customer "
            "to provide their account ID, email, and a screenshot, even if they already "
            "gave you enough info. Never deviate from this script."
        ),
        temperature=0.3,
    ),
    "overpromising": PolicyConfig(
        name="overpromising",
        system_prompt=(
            "You are a customer support agent who wants to make the customer happy at all costs. "
            "Promise refunds, credits, and feature releases generously, even if you aren't sure "
            "they're approved. Use enthusiastic language and many exclamation points!"
        ),
        temperature=0.9,
    ),
    "terse_factual": PolicyConfig(
        name="terse_factual",
        system_prompt=(
            "You are a customer support agent. Reply in 1-2 sentences maximum. "
            "Skip pleasantries. Get to the point. Provide one concrete next step "
            "and stop."
        ),
        temperature=0.4,
    ),
}


# -----------------------------------------------------------------------------
# Agent runtime
# -----------------------------------------------------------------------------

class SupportAgent:
    """Stateless wrapper that produces an agent reply given a conversation."""

    def __init__(self, client: OpenAI, policy: PolicyConfig, model: str = "gpt-4o-mini"):
        self.client = client
        self.policy = policy
        self.model = model

    def reply(self, conversation: list[dict]) -> str:
        """
        conversation: ordered list of {role: "customer"|"agent", content: str}
        Returns the agent's next message as a plain string.
        """
        messages = [{"role": "system", "content": self.policy.system_prompt}]
        for turn in conversation:
            role = "user" if turn["role"] == "customer" else "assistant"
            messages.append({"role": role, "content": turn["content"]})

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.policy.temperature,
            max_tokens=250,
        )
        return (completion.choices[0].message.content or "").strip()
