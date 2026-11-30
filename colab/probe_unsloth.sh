#!/bin/bash
cd /content/hw4/src
export HF_TOKEN=$(cat /content/hw4/.hf_token) PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="--model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --split val --strategies cot --limit 40 --out /content/hw4/outputs/probe"
echo "== 16bit weights, bs12"; python3 infer.py $C --tag u16 --batch_size 12
echo "== 4bit weights, bs24"; python3 infer.py $C --tag u4 --batch_size 24 --load_in_4bit
echo ALL_DONE
