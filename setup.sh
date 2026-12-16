#!/usr/bin/env bash
# One-time setup on the login node (it has internet; compute nodes may not).
# Creates .venv with uv, downloads GSM8K and WikiText-2 to data/ and Qwen2.5-0.5B to .hf/,
# and generates the addition dataset. Safe to run again after updating the code.
set -euo pipefail
cd "$(dirname "$0")"

export HF_HOME="$PWD/.hf"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --frozen
mkdir -p logs results data

uv run python -m lora_layers.prefetch
uv run python -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '| peft', peft.__version__)"
uv run pytest -q
echo "setup done"
