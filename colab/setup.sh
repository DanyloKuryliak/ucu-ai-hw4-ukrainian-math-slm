#!/bin/bash
# One-time Colab VM setup: vLLM in its own venv (teacher), Unsloth in system Python (student).
set -e
[ -x /content/venv-vllm/bin/python ] || { pip install -q uv; uv venv -q /content/venv-vllm --python 3.12;
  uv pip install -q --python /content/venv-vllm/bin/python vllm; }
python3 -c "import unsloth" 2>/dev/null || pip install -q unsloth
/content/venv-vllm/bin/python -c "import vllm; print('vllm', vllm.__version__)"
python3 -c "import unsloth; print('unsloth', unsloth.__version__)" 2>&1 | tail -1
