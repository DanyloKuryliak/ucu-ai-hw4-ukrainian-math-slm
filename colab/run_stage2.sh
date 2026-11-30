#!/bin/bash
# Stage 2: teacher data (Qwen3, vLLM) then the Gemma prompting baseline (Unsloth).
bash /content/hw4/setup.sh || exit 1
bash /content/hw4/run_teacher.sh
cd /content/hw4/src
export HF_TOKEN=$(cat /content/hw4/.hf_token) PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 infer.py --model google/gemma-3-4b-it --tag gemma --strategies direct,pot,cot --split val \
  --out /content/hw4/outputs --batch_size 16
echo STAGE2_DONE
