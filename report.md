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

## Prompting (no training)

We compared four strategies on MamayLM and three on Gemma (few-shot was skipped for Gemma, see below):

1. **direct:** answer only.
2. **CoT:** solve step by step, end with "Відповідь: <число>".
3. **few-shot CoT:** CoT plus 3 train examples of the same skill.
4. **PoT:** plan, then a Python program with exact `Fraction` arithmetic. We run the program and take its result.

| Model | direct | few-shot CoT | CoT | PoT |
|---|---|---|---|---|
| MamayLM-4B | 69.6 | 75.3 | **88.9** | 86.3 |
| Gemma-3-4B | 66.0 | not run | 86.6 | **93.1** |

What we saw:

- **Direct:** struggles with multi-step problems and logical reasoning.
- **CoT:** improves reasoning but still makes arithmetic errors.
- **PoT:** delegates calculations to Python, achieving the best result for Gemma (93.1%).
- **Few-shot CoT:** performs worse than zero-shot CoT (75.3% vs. 88.9%), likely because the examples contain intermediate numbers rather than full reasoning. We therefore skipped few-shot for Gemma.

## Fine-tuning

![Training pipeline](images/pipeline.png)

**Data.** A bigger model (Qwen3-4B) acts as the teacher:

- It got 4,120 problems: 1,220 from train (validation excluded) and 2,900 we generated ourselves (100 per skill, answers computed exactly).
- For each problem it wrote 4 Python solutions.
- We ran every solution and kept only those that gave the correct answer.
- Result: **7,892 correct solutions** covering 98% of the problems.

**Training.** We trained a small LoRA adapter (rank 16) on top of Gemma-3-4B for one pass over the data. The model learns only from the solution part, not the problem text. Training loss fell from 0.60 to 0.08 (see the appendix).

| Model | Validation accuracy |
|---|---|
| Best prompting (Gemma PoT) | 93.1 |
| **Gemma + LoRA, PoT** | **98.4** |
| Gemma + LoRA, PoT, 5 samples + majority vote | 98.7 |

![Validation accuracy of all methods](images/accuracy.png)

- **Errors: 21 → 5.** The biggest gain is rounding (N-ROUND 33% → 100%), then mixed fractions and equations.
- **The 5 errors left are small logic mistakes in the code.** For example, 887,5 × 100 was written as `8875 * 100`. All five are in `results/error_examples.md`.
- **Voting over 5 answers fixes just 1 more problem** but costs 5 times more, so the final model gives one answer per problem.
- **Final submission:** Gemma + LoRA, one answer per problem. Kaggle public score **0.9775**.

## Appendix

**A. Per-skill validation accuracy (%).** Pale cells are weak skills. Numbers are in `results/per_skill.csv`.

![Per-skill accuracy](images/per_skill.png)

**B. Error types** (`results/error_types.csv`).

- **"Typical misconception"** means the wrong answer equals one of the wrong answers listed in `typical_errors` for that problem.
- **Format errors and unparsed answers** are 0 for every method.

| Method | Errors | Typical misconception | Other wrong value |
|---|---|---|---|
| MamayLM CoT | 34 | 6 | 28 |
| Gemma CoT | 41 | 8 | 33 |
| Gemma PoT | 21 | 3 | 18 |
| Gemma + LoRA PoT | 5 | 1 | 4 |

**C. Training loss.**

![Training loss](images/loss.png)

---

*AI use: Claude Code was used to write code and to help me understand the task. The report and everything else are my own work.*
