#!/bin/bash
# Stage 3: QLoRA SFT of MamayLM on verified teacher solutions, then validation eval.
cd /content/hw4/src
export HF_TOKEN=$(cat /content/hw4/.hf_token) PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TAG=${TAG:-sft_mamay}
SOURCES=${SOURCES:-train,synth}
OUT=/content/hw4/outputs/$TAG
python3 train_sft.py --data /content/hw4/outputs/teacher --sources $SOURCES --out $OUT \
  --hub_repo danylokuryliakk/MamayLM-4B-uk-school-math-pot || exit 1
python3 infer.py --model $OUT/merged --tag $TAG --strategies pot,cot --split val --out /content/hw4/outputs --batch_size 16
echo SFT_DONE
