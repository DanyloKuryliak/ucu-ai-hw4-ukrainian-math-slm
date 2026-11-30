#!/bin/bash
# Prompting baselines on the fixed validation split (Colab T4, Unsloth backend).
cd /content/hw4/src
export HF_TOKEN=$(cat /content/hw4/.hf_token) PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -c "import unsloth" 2>/dev/null || pip install -q unsloth
O="--split val --out /content/hw4/outputs --batch_size 16"
python3 infer.py --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --tag mamay --strategies direct,pot,cot,fewshot,pot_sc $O
python3 infer.py --model google/gemma-3-4b-it --tag gemma --strategies direct,pot,cot $O
echo ALL_DONE
