# Ukrainian grade-5 math with a small LLM (UCU AI 2026, HW4)

Gemma-3-4B-it solves grade-5 math problems in Ukrainian. The model writes a Python program (Program-of-Thought),
we execute it, and its `answer` is the prediction. A LoRA trained on verified solutions of a Qwen3-4B teacher
raises validation accuracy from 93.1% to 98.4%.

- **Report:** [`report.md`](report.md), published with GitHub Pages
- **Model:** [danylokuryliakk/gemma-3-4b-uk-school-math-pot](https://huggingface.co/danylokuryliakk/gemma-3-4b-uk-school-math-pot)
- **Competition:** [Kaggle](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026). Public score 0.9775 with `results/submission_final.csv`.

## Results (validation, 306 problems)

| | direct | few-shot CoT | CoT | PoT | PoT, SC@5 |
|---|---|---|---|---|---|
| MamayLM-4B | 69.6 | 75.3 | 88.9 | 86.3 | |
| Gemma-3-4B | 66.0 | | 86.6 | 93.1 | |
| **Gemma-3-4B + LoRA (ours)** | | | | **98.4** | 98.7 |

Per-skill accuracy, error types and all errors of the final model are in [`results/`](results).

## Layout

| Path | What it does |
|---|---|
| `src/common.py` | Prompts, answer parsing and canonical formatting, sandboxed execution of model code |
| `src/infer.py` | Batched generation (Unsloth or vLLM) for all strategies; val scoring, test submission |
| `src/synth.py` | Our synthetic problem generator: 29 skills, exact answers |
| `src/teacher.py` | Qwen3-4B writes PoT solutions (vLLM); only programs that give the right answer are kept |
| `src/train_sft.py` | QLoRA SFT with Unsloth/TRL; pushes the adapter to Hugging Face |
| `src/analyze.py` | Offline tables, error analysis and figures from saved generations |
| `src/rescore.py` | Re-scores saved generations with the current parser |
| `src/test_common.py` | Unit tests for parsing, formatting and code execution |
| `colab/*.sh` | The exact scripts that were run on a Colab T4 |

## Reproduce

Put `train.csv`, `test.csv` and `sample_submission.csv` from Kaggle into `../data/`, next to the repo (they are not
committed). Every GPU step ran on one Colab T4 (16 GB). Copy `src/`, `../data/` and the scripts to `/content/hw4/`
and put a Hugging Face token with Gemma access in `/content/hw4/.hf_token`.

```bash
bash colab/setup.sh          # Unsloth (system Python) + vLLM venv for the teacher
bash colab/run_baseline.sh   # prompting baselines on val: MamayLM and Gemma
bash colab/run_teacher.sh    # Qwen3-4B teacher data -> outputs/teacher/sft_0.jsonl  (~1 h)
bash colab/run_sft.sh        # LoRA SFT (~1 h), val eval, test inference -> submission csv (~45 min)
bash colab/run_extra.sh      # optional: SC@5 for the SFT model, CoT for base Gemma
```

Offline, without a GPU:

```bash
cd src
uv run --with pytest python -m pytest -q test_common.py
uv run --with matplotlib python analyze.py --runs ../../runs --data ../../data --out ..
```

Inference with the published adapter on the test set (our reported numbers used the merged 16-bit model,
`outputs/sft_gemma/merged`, which `train_sft.py` also saves):

```bash
python src/infer.py --model danylokuryliakk/gemma-3-4b-uk-school-math-pot --load_in_4bit \
  --tag final --strategies pot --split test --batch_size 16
```

Software: unsloth 2026.11, torch 2.14 (CUDA 13), transformers 5.17, TRL, vLLM 0.34 (teacher only).
On a T4, Gemma 3 runs in float32 through Unsloth. vLLM float16 gives garbage for Gemma 3, and bfloat16 is not
supported on a T4.

## AI use

Claude Code was used to write code and to help understand the task. The report and everything else are the author's own work.
