#!/bin/bash
cd /content/hw4/src
export HF_TOKEN=$(cat /content/hw4/.hf_token) PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 infer.py --model /content/hw4/outputs/sft_gemma/merged --tag sft_gemma_sc --strategies pot_sc --split val --out /content/hw4/outputs --batch_size 20
python3 infer.py --model google/gemma-3-4b-it --tag gemma_cot --strategies cot --split val --out /content/hw4/outputs --batch_size 16
echo EXTRA_DONE
