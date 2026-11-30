#!/bin/bash
# Baseline prompting experiments on the validation split (Colab T4).
set -x
cd /content/hw4/src
export HF_TOKEN=$(cat /content/hw4/.hf_token) PYTHONUNBUFFERED=1
if [ ! -x /content/venv-vllm/bin/python ]; then
  pip install -q uv && uv venv -q /content/venv-vllm --python 3.12 && \
  VIRTUAL_ENV=/content/venv-vllm uv pip install -q vllm || exit 1
fi
PY=/content/venv-vllm/bin/python
$PY -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
S=${STRATS:-direct,cot,fewshot,pot,pot_sc}
$PY infer.py --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --tag mamay --split val --strategies $S --out /content/hw4/outputs
$PY infer.py --model google/gemma-3-4b-it --tag gemma --split val --strategies $S --out /content/hw4/outputs
echo ALL_DONE
