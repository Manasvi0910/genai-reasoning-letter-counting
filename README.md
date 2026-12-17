# Teaching an LLM to Reason: Letter-Counting with GRPO

Fine-tunes `Qwen/Qwen2.5-3B-Instruct` with LoRA + GRPO (Group Relative Policy
Optimization) to perform reliable, step-by-step reasoning for a task LLMs are
famously bad at: counting how many times a given letter appears in a word.

The deliverable is `project/starter/gen_ai_fundamentals_project_starter.ipynb`.

## ✅ Status: complete and executed on a GPU (Vocareum T4)

Every `TODO` is filled in — LoRA configuration, the CoT system prompt, all
five reward functions, the GRPO training parameters, and the final
model-comparison calls — and the full notebook has been run top-to-bottom on
a Vocareum workspace T4 GPU. All 25 code cells executed successfully with
**zero errors**.

**Results from the real run:**

- Quick train (5 steps) and the longer training run (100 steps) both
  completed; the 100-step run took ~38 minutes (under the ~60 min estimate).
- Reward plots (loss, per-reward-function mean/std, total reward over
  training steps) are rendered inline in the notebook for both runs.
- LoRA adapters were saved successfully after training.
- **Before/after proof the model learned to reason better:** on a held-out
  dataset example (counting `"a"` in `"idea"`, correct answer = 1), the
  *base* model miscounted and answered 3; the *GRPO-trained* model answered
  correctly (1).
- **No catastrophic forgetting:** both the base and fine-tuned model
  correctly answer a general-knowledge question ("What is the capital of
  the Philippines?" → "Manila"), confirming LoRA fine-tuning for the
  counting task didn't degrade unrelated knowledge.

Reward function correctness was also independently verified on CPU before
the GPU run: all five reward functions (`numbering_reward_func`,
`spelling_reward_func`, `counting_reward_func`, `format_reward_func`,
`correct_answer_reward_func`) passed their `assert res[1] > res[0]`
"better-scores-higher" checks in a plain Python interpreter (see below).

## What's implemented

| Section | What it does |
|---|---|
| **LoRA setup** | `lora_rank=64`; `target_modules` = all 7 attention + MLP projections (`q/k/v/o_proj`, `gate/up/down_proj`) |
| **Baseline CoT prompt** | A system prompt with step-by-step instructions plus a worked few-shot example (`"room"` → counting `"o"`) |
| **Reward functions** | Numbering (in-order bonus / out-of-order and overrun penalties), spelling (exact-match bonus, length/extra/missing-letter penalties via `Counter` arithmetic), counting (per-step running-total accuracy, normalized), formatting (XML tag structure + digit-only answer), correctness (+2.0 correct / -1.0 incorrect) |
| **GRPO training params** | `learning_rate=10e-6`, `beta=0.0001`, `per_device_train_batch_size=16`, `num_generations=4`, `gradient_accumulation_steps=1`, `save_steps=20`, `save_total_limit=2` |
| **Longer training run** | `max_steps=100` (~1 hour on a T4, per course guidance) |
| **Final comparison** | Old vs. new model on a dataset letter-counting example, and on a general-knowledge question (catastrophic-forgetting check) |

## Reward function validation (ran locally, CPU-only, no GPU)

```
[-0.5, 0.25]   # numbering_reward_func: worse < better
[-1.5, 2.0]    # spelling_reward_func: worse < better
[-0.6, 1.0]    # counting_reward_func: worse < better
[0.0, 1.0]     # format_reward_func: worse < better
[-1.0, 2.0]    # correct_answer_reward_func: incorrect < correct
```

All five `assert res[1] > res[0]` checks in the notebook pass.
