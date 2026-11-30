#!/bin/bash
# Teacher data: Qwen3-4B (non-thinking) writes PoT solutions, keep only verified ones.
cd /content/hw4/src
export HF_TOKEN=$(cat /content/hw4/.hf_token) PYTHONUNBUFFERED=1
mkdir -p /content/hw4/outputs/teacher
/content/venv-vllm/bin/python teacher.py --model Qwen/Qwen3-4B --n 4 --keep 2 --synth_per_skill 100 \
  --out /content/hw4/outputs/teacher/sft_0.jsonl
echo ALL_DONE
