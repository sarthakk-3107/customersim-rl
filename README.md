# CustomerSim-RL: An RLHF Preference Pipeline for Customer Support

A working slice of an RL system for customer-interaction workflows: simulated
customer environments, multi-policy rollouts, an LLM-as-judge preference
labeler, and a Bradley-Terry reward model trained on the resulting pairs.

This is the **reward-modeling stage** of an end-to-end RLHF pipeline. It
produces a reward model that maps any agent-customer dialog to a scalar
score — exactly the signal you'd plug into PPO or DPO downstream to fine-tune
a small policy LLM.

---

## Why this design

A real RL system for customer support has four parts:

1. An **environment** that simulates a customer with realistic behavior.
2. **Policies** that produce candidate agent responses.
3. A **reward model** that scores those responses.
4. A **trainer** (PPO/DPO/CQL) that updates the policy.

This repo implements (1), (2), and (3) — the parts that aren't compute-bound.
On a CPU-only machine, training a real PPO loop on a billion-parameter policy
is impractical, but **building a high-quality reward model is exactly what you
*can* do well**, and it's the part most RLHF projects skimp on.

The reward model here is trained with the standard Bradley-Terry pairwise
loss used in InstructGPT and Llama-2 RLHF — just with a small frozen sentence
encoder as the backbone instead of a 7B LLM. Same loss, same training signal,
runnable on a laptop.

---

## Architecture

```
   personas (frustrated_billing, churning_enterprise, ...)
        │
        ▼
   ┌────────────────────┐         ┌────────────────────┐
   │ CustomerSimulator  │ ◄─────► │   SupportAgent     │
   │ (GPT-4o-mini       │         │   (4 policies, all │
   │  with persona      │         │   GPT-4o-mini with │
   │  + meta signals)   │         │   different prompts│
   └─────────┬──────────┘         └─────────┬──────────┘
             │                              │
             └──────────────┬───────────────┘
                            ▼
                   trajectories.jsonl
                            │
                            ▼
              ┌────────────────────────┐
              │  LLM-as-judge          │
              │  (preference labeling) │
              └────────────┬───────────┘
                           ▼
                   preferences.jsonl
                           │
                           ▼
              ┌────────────────────────┐
              │  Reward Model Trainer  │
              │  (Bradley-Terry loss)  │
              └────────────┬───────────┘
                           ▼
                    reward_head.pt
```

---

## Setup

```bash
git clone <this-repo> customersim-rl
cd customersim-rl
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...                        # Windows: set OPENAI_API_KEY=...
```

---

## Run the full pipeline

```bash
# 1. Generate trajectories (4 personas x 4 policies x 3 rollouts = 48 conversations)
python scripts/01_generate_trajectories.py --rollouts-per-pair 3

# 2. Have GPT-4o-mini judge pairs of trajectories
python scripts/02_build_preferences.py --max-pairs-per-persona 12

# 3. Train the Bradley-Terry reward model on the resulting pairs
python scripts/03_train_reward_model.py --epochs 8

# 4. Evaluate: pairwise accuracy + per-policy reward rankings
python scripts/04_evaluate.py
```

**Approx OpenAI cost** with the defaults above: under \$0.50 on `gpt-4o-mini`.
Tune `--rollouts-per-pair` and `--max-pairs-per-persona` up or down.

---

## What you get

After step 4 you'll see something like:

```
Pairwise preference accuracy (full set)
Accuracy: 88/96 = 0.917

Mean learned reward per policy
policy                       n     learned_R   programmatic_R
empathetic_specific         12      1.42 ± 0.31      0.812
terse_factual               12      0.61 ± 0.44      0.523
scripted_robotic            12     -0.85 ± 0.52     -0.124
overpromising               12     -1.13 ± 0.47      0.108
```

The interesting observation: the *programmatic* reward thinks `overpromising`
is fine because customers are placated short-term, but the *learned* reward
correctly penalizes it because the LLM judge caught it making promises it
couldn't keep. **That gap is the value of RLHF over rule-based reward shaping.**

---

## File layout

```
customersim-rl/
├── src/
│   ├── customer_sim.py        # Persona-driven customer environment
│   ├── policies.py            # 4 different support agent policies
│   ├── rollout.py             # Trajectory generation + programmatic reward
│   ├── preference_judge.py    # GPT-4o-mini as preference labeler
│   └── reward_model.py        # Bradley-Terry training loop (CPU)
├── scripts/
│   ├── 01_generate_trajectories.py
│   ├── 02_build_preferences.py
│   ├── 03_train_reward_model.py
│   └── 04_evaluate.py
├── data/                      # All artifacts land here
└── requirements.txt
```

---

## Mapping to the job description

| JD bullet                                                      | Where in this repo                                     |
| -------------------------------------------------------------- | ------------------------------------------------------ |
| Build RL environments for customer interaction                 | `src/customer_sim.py` — multi-persona simulator        |
| Define reward models from real-world signals + human feedback  | `src/reward_model.py` — BT loss on judge preferences   |
| Structure interaction traces into training-ready datasets      | `data/trajectories.jsonl`, `data/preferences.jsonl`    |
| Multi-agent / coordination experiments                         | `src/policies.py` — multiple policies; easy to extend  |
| RLHF, model alignment                                          | The whole preference-labeling + BT training stack      |
| Offline learning from logged data                              | The pipeline is offline-RL by construction             |

---

## Extending this project

Concrete next steps if you want to take this further:

1. **Online PPO**: replace one of the prompted policies with a trainable
   small LM (Qwen2.5-0.5B, SmolLM2-360M) and use TRL's `PPOTrainer` with
   our reward head as the reward function. Needs a GPU.
2. **DPO**: skip PPO and train the policy directly on the preference pairs
   with TRL's `DPOTrainer`. Cheaper than PPO, similar quality.
3. **Multi-agent**: add a "supervisor" policy that decides escalation, train
   jointly with shared team reward.
4. **Production traces**: swap the synthetic rollouts for real conversation
   logs. The JSONL schema is already production-shaped.
5. **Verl / Tinker**: re-implement the training loop in
   [Verl](https://github.com/volcengine/verl) for distributed PPO; benchmark
   throughput vs the local TRL baseline.

---

## Notes on reproducibility

- Customer simulator temperature is 0.8 — outputs vary run-to-run on purpose.
- Judge temperature is 0.0 — deterministic given the inputs, modulo OpenAI
  serving variance.
- Position randomization in `judge_pair` removes A/B position bias.
- Train/val split in `reward_model.py` is seeded (default 42).
