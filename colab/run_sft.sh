#!/bin/bash
# Stage 3: QLoRA SFT on verified teacher PoT solutions, val eval, then test inference
# with whichever of {SFT model, base model} scored higher on val PoT.
cd /content/hw4/src
export HF_TOKEN=$(cat /content/hw4/.hf_token) PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -c "import unsloth" 2>/dev/null || pip install -q unsloth
BASE=${BASE:-google/gemma-3-4b-it}
TAG=${TAG:-sft_gemma}
HUB=${HUB:-danylokuryliakk/gemma-3-4b-uk-school-math-pot}
BASE_VAL=${BASE_VAL:-0.9314}   # base model val PoT accuracy
OUT=/content/hw4/outputs/$TAG
python3 train_sft.py --base $BASE --data /content/hw4/outputs/teacher --sources train,synth --out $OUT \
  --hub_repo $HUB || exit 1
python3 infer.py --model $OUT/merged --tag $TAG --strategies pot --split val --out /content/hw4/outputs \
  --batch_size 16 | tee /content/hw4/val_$TAG.log
ACC=$(grep -oP "\[$TAG\] pot: .*acc=\K[0-9.]+" /content/hw4/val_$TAG.log | tail -1)
if python3 -c "import sys; sys.exit(0 if float('${ACC:-0}') > $BASE_VAL else 1)"; then
  MODEL=$OUT/merged; TTAG=$TAG
else
  MODEL=$BASE; TTAG=base_gemma
fi
echo "VAL sft=$ACC base=$BASE_VAL -> test with $TTAG"
python3 infer.py --model $MODEL --tag $TTAG --strategies pot --split test --out /content/hw4/outputs --batch_size 16
echo SFT_DONE
