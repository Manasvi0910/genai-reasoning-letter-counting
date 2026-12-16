# Teaching an LLM to Reason: Letter-Counting with GRPO

Fine-tunes `Qwen/Qwen2.5-3B-Instruct` with LoRA + GRPO (Group Relative Policy
Optimization) to perform reliable, step-by-step reasoning for a task LLMs are
famously bad at: counting how many times a given letter appears in a word.

The deliverable is `project/starter/gen_ai_fundamentals_project_starter.ipynb`.

## ⚠️ Status: code complete, **not yet executed on a GPU**

**Every `TODO` in the notebook is filled in** — LoRA configuration, the CoT
system prompt, all five reward functions, the GRPO training parameters, and
the final model-comparison calls. Hyperparameter choices are explained inline
in code comments (`lora_rank`, `target_modules`, `learning_rate`, `beta`,
batch/generation sizes, `max_steps`).

**The training and evaluation cells have not been run**, because this notebook
requires an NVIDIA GPU with 16GB+ VRAM (`unsloth`'s fast training/inference
path and `vllm` only support NVIDIA CUDA) — hardware this machine doesn't
have. What I *could* verify without a GPU, I did:

- All five reward functions (`numbering_reward_func`, `spelling_reward_func`,
  `counting_reward_func`, `format_reward_func`, `correct_answer_reward_func`)
  are pure CPU regex/`Counter` logic with no model dependency. I extracted
  them and ran every `assert res[1] > res[0]` check in the notebook in a
  plain Python interpreter — **all five passed**, confirming each reward
  function scores the "better" sample strictly higher than the "worse" one.
- The notebook itself was validated as well-formed with `nbformat.validate`.

**To get the actual training logs, reward plots, and before/after model
comparisons, run the notebook top-to-bottom in an environment with a GPU** —
see the project's own setup instructions in `project/README.md` and
`project/starter/README.md` for the three supported options (Vocareum
workspace — recommended, Google Colab, or a local/cloud NVIDIA GPU with
16GB+ VRAM). This repo does not fabricate or simulate any training output;
cells that require a GPU are left with empty outputs until you run them.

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
