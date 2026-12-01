---
title: Homework 4 -- Ukrainian Grade-5 Math with a Small LLM
author: Danylo Kuryliak
course: Artificial Intelligence · UCU
date: 2026-12-01
---

## Summary

- **Final model:** Gemma-3-4B-it with a LoRA trained on verified Program-of-Thought (PoT) solutions from a Qwen3-4B teacher.
- **How it answers:** the model writes a short plan and a Python program, we run the program, and its `answer` is the prediction.
- **Validation accuracy:** 98.4%, against 93.1% for the best prompt without training.
- **Kaggle:** public score 0.9775 with `results/submission_final.csv`.
- **Links:**
  - model: [Hugging Face](https://huggingface.co/danylokuryliakk/gemma-3-4b-uk-school-math-pot)
  - code: [GitHub](https://github.com/DanyloKuryliak/ucu-ai-hw4-ukrainian-math-slm)

## Setup

- **Data.** `train.csv` has 1,526 problems in 29 skills; `test.csv` has 3,561.
- **Validation split.** 20% of every skill (306 problems, seed 42). The same split is used for all comparisons and is never used for training.
- **Answer format.**
  - Answers must match exactly: an integer, a dot decimal, or a reduced fraction `a/b`.
  - One function turns any number into this form. If the problem has decimals, the answer stays a decimal; otherwise a non-integer becomes a fraction.
  - On the 1,526 train answers it reproduces the gold string every time (unit test).
- **Hardware.** One free Colab T4. Gemma 3 cannot run in float16 or bfloat16 on a T4, so we ran it through Unsloth in float32.

## Prompting (no training)

We compared four strategies on both models:

1. **direct:** answer only.
2. **CoT:** solve step by step, end with "Відповідь: <число>".
3. **few-shot CoT:** CoT plus 3 train examples of the same skill.
4. **PoT:** plan, then a Python program with exact `Fraction` arithmetic. We execute it in a separate process with a 5 s timeout.

| Model | direct | few-shot CoT | CoT | PoT |
|---|---|---|---|---|
| MamayLM-4B | 69.6 | 75.3 | **88.9** | 86.3 |
| Gemma-3-4B | 66.0 | | 86.6 | **93.1** |

What we saw:

- **Direct answers fail on multi-step problems.** They fail on ordering, divisibility tests and two-step word problems, with 0–17% on N-ORDER, N-DIVTEST and WORD-2.
- **CoT removes most logic errors,** but the model still makes arithmetic slips. These are long additions and multiplications, rounding, GCD and LCM: N-ROUND is 42%, N-MUL-MULTI 58%.
- **PoT moves the arithmetic to Python.** For Gemma this gives the best prompting result. MamayLM writes worse code than Gemma, so CoT stays its best strategy.
- **Few-shot is worse than zero-shot CoT** (75.3 vs 88.9). The `steps` column has only intermediate numbers and no full solutions. So the examples are short, and the model copies that short style and skips reasoning.

## Fine-tuning

**Data (distillation with rejection sampling).**

- **Problems:**
  - the 1,220 train problems outside validation;
  - 2,900 synthetic problems from our own Python templates, 100 per skill. Their wording follows each skill and their answers are computed exactly.
- **Teacher solutions:** Qwen3-4B (non-thinking) wrote 4 PoT solutions per problem.
- **Filtering:** we ran every program and kept a solution only if it gave the reference answer, at most 2 distinct solutions per problem.
- **Result:** 98% of the problems got at least one correct solution, for **7,892 training examples** in total (2,361 from train, 5,531 synthetic).

**Training.**

- **Method:** QLoRA with Unsloth: 4-bit base, r = 16, alpha 16, all attention and MLP layers.
- **Schedule:** 1 epoch (494 steps), effective batch 16, learning rate 2e-4 with cosine decay.
- **Loss:** on the answer only.
- **Cost:** 54 minutes on a T4. Train loss fell from 0.60 to 0.08 (loss plot in the appendix).

| Model | Validation accuracy |
|---|---|
| Best prompting (Gemma PoT) | 93.1 |
| **Gemma + LoRA, PoT** | **98.4** |
| Gemma + LoRA, PoT, 5 samples + majority vote | 98.7 |

![Validation accuracy of all methods](images/accuracy.png)

- **Errors drop from 21 to 5.** The largest gain is in rounding (N-ROUND 33 → 100%), mixed fractions and equations.
- **The 5 remaining errors are logic slips inside the program,** one each in D-MUL10, F-REDUCE, N-DIVREM, P-PCT and WORD-2. For example, the model wrote 887,5 × 100 as `8875 * 100`, or used `Fraction(126, 1/0.2)`. All five are in `results/error_examples.md`.
- **Majority vote over 5 samples fixes only 1 more problem.** It costs 5× the compute, so the final submission uses a single greedy answer.

## What did not work

- **Kaggle GPUs.** The notebooks got no GPU or internet (account not verified), so we moved to Colab.
- **vLLM for Gemma 3 on a T4.**
  - float16 gives garbage text, and bfloat16 is not supported on this GPU.
  - float32 with CPU offload ran out of memory.
  - We switched to Unsloth (float32, about 2–4 s per problem).
- **Our first PoT parser** also executed the "output" block that the model printed after its code. This gave 73.5%; fixing it gave 85.3%.
- **Float noise.** Floats inside `Fraction(...)` caused small errors. Converting floats through their decimal text gave 86.3% for MamayLM.
- **Colab limits.** Free sessions stopped after about 5 hours and lost two runs. After that we downloaded results while the jobs were running.

## Final submission and how to run

- **Submission:** `results/submission_final.csv` (Gemma + LoRA, greedy PoT): val 98.4%, Kaggle public 0.9775. This is the submission selected on Kaggle.
- **To run:** see the README. The order is `colab/run_teacher.sh` → `colab/run_sft.sh`. The second script trains, evaluates and writes the test submission.

## Appendix

**A. Per-skill validation accuracy (%)**, for skills where at least one model is below 100%. All 29 skills are in `results/per_skill.csv`.

| Skill | n | MamayLM CoT | Gemma PoT | Gemma + LoRA |
|---|---|---|---|---|
| D-ADD | 11 | 91 | 100 | 100 |
| D-MUL10 | 12 | 100 | 83 | 92 |
| EQ-ADD-SUB | 12 | 100 | 75 | 100 |
| EQ-MUL | 11 | 82 | 90 | 100 |
| F-MIXED | 7 | 100 | 71 | 100 |
| F-REDUCE | 11 | 82 | 91 | 91 |
| G-AREA | 3 | 100 | 50 | 100 |
| N-ADD-MULTI | 12 | 67 | 100 | 100 |
| N-DIV-MULTI | 12 | 92 | 100 | 100 |
| N-DIVREM | 12 | 92 | 92 | 92 |
| N-GCD | 10 | 60 | 100 | 100 |
| N-LCM | 9 | 67 | 100 | 100 |
| N-MUL-MULTI | 12 | 58 | 100 | 100 |
| N-ROUND | 12 | 42 | 33 | 100 |
| N-SUB-MULTI | 12 | 83 | 100 | 100 |
| P-PCT | 12 | 92 | 83 | 92 |
| U-MASS | 11 | 91 | 100 | 100 |
| WORD-2 | 12 | 100 | 100 | 92 |

**B. Error types** (`results/error_types.csv`).

- **"Typical misconception"** means the wrong answer equals one of the wrong answers listed in `typical_errors` for that problem.
- **Format errors and unparsed answers** are 0 for every method.

| Method | Errors | Typical misconception | Other wrong value |
|---|---|---|---|
| MamayLM CoT | 34 | 6 | 28 |
| Gemma CoT | 41 | 8 | 33 |
| Gemma PoT | 21 | 3 | 18 |
| Gemma + LoRA PoT | 5 | 1 | 4 |

**C. Notes on the numbers.**

- Two runs were cut by the Colab limit, so part of their output was lost:
  - Gemma PoT: 296 of 306 rows were saved. The full run logged 93.1%; the saved rows give 92.9% in the accuracy chart.
  - MamayLM few-shot: 287 rows were saved.
- Few-shot was run only for MamayLM, because it was clearly worse than CoT.

![Training loss](images/loss.png)
