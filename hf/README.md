---
base_model: google/gemma-3-4b-it
library_name: peft
license: gemma
language:
- uk
pipeline_tag: text-generation
tags:
- lora
- unsloth
- math
- program-of-thought
- ukrainian
---

# Gemma-3-4B-it, LoRA for Ukrainian grade-5 math (Program-of-Thought)

LoRA adapter for [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it). The model reads a grade-5 math
problem in Ukrainian, writes a short plan and a Python program that computes the answer with exact `Fraction`
arithmetic. The program is executed outside the model and its `answer` variable is the prediction.

Made for UCU AI 2026, Homework 4 ([Kaggle competition](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026)).
Code: https://github.com/DanyloKuryliak/ucu-ai-hw4-ukrainian-math-slm

## Results

| Model | Validation accuracy (306 problems) |
|---|---|
| Gemma-3-4B-it, PoT prompt (no training) | 93.1% |
| MamayLM-4B, CoT prompt (best prompting result for MamayLM) | 88.9% |
| **This adapter, PoT, greedy** | **98.4%** |
| This adapter, PoT, 5 samples + majority vote | 98.7% |

Kaggle public leaderboard (greedy PoT): **0.9775**.

Validation split: 20% of each skill of `train.csv`, seed 42 (`val_split` in the repo). These problems were never used
for training.

## Training data

Distillation from a teacher with rejection sampling:

1. **Problems.**
   - 1,220 training problems: `train.csv` minus the validation split.
   - 2,900 synthetic problems: 100 per skill, from our own Python templates that mimic the wording of each of the 29 skills. These are not the source dataset's generators. Their answers are computed exactly with `Fraction`.
2. **Teacher.** [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), non-thinking mode, generated 4 Program-of-Thought solutions per problem with the prompt below (temperature 0.7, top-p 0.9).
3. **Verification.** Every program was executed. A solution was kept only if its result matched the reference answer, with at most 2 distinct correct solutions per problem.

| Source | Problems with a verified solution | Training examples |
|---|---|---|
| train | 1,198 / 1,220 | 2,361 |
| synthetic | 2,842 / 2,900 | 5,531 |
| **total** | | **7,892** |

No proprietary LLM was used anywhere.

## Training setup

- QLoRA with Unsloth: 4-bit base, LoRA r = 16, alpha = 16, dropout 0, on all attention and MLP projections of the language model. The vision tower is frozen.
- 1 epoch (494 steps):
  - effective batch 16 (4 × 4 gradient accumulation);
  - learning rate 2e-4, cosine schedule, 20 warmup steps;
  - AdamW 8-bit, weight decay 0.01;
  - max length 2048.
- Loss on the model response only (`train_on_responses_only`).
- Train loss went from 0.60 to 0.08.
- One Colab T4 (16 GB), 54 minutes.

## Usage

Prompt (the instruction is put into the user turn, Gemma has no system role):

```
Ти вчитель математики 5 класу й програміст. Прочитай задачу, коротко поясни план розв'язання, а потім напиши програму на Python, яка обчислює відповідь. Правила програми:
- код у блоці ```python ... ```;
- використовуй точну арифметику: Fraction('5.4') замість 5.4 для десяткових дробів і Fraction(a, b) для звичайних;
- збережи остаточне число у змінній answer;
- відповідь має бути одним числом без одиниць вимірювання.
Після блоку коду нічого не пиши: програму виконаємо ми.

Задача: <problem text>
```

```python
from unsloth import FastModel
model, tok = FastModel.from_pretrained("danylokuryliakk/gemma-3-4b-uk-school-math-pot", load_in_4bit=True)
```

Then generate greedily (up to 1024 new tokens), take the last ```python block, run it, and read `answer`. The repo's
`src/common.py` (`extract_code`, `run_code`, `format_answer`) does this in a sandboxed subprocess and formats
the answer canonically: integer, dot decimal, or reduced fraction `a/b`.

## Limitations

- Remaining validation errors are logic slips inside the program. Examples: multiplying the integer 8875 by 100 instead of 887.5, and passing a float into `Fraction(126, 1/0.2)`.
- The model only fits this dataset's grade-5 problem types.
- Executing model-written code needs a sandbox.
