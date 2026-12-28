#!/usr/bin/env bash
# Run in a fresh CUDA container. No API credentials required.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=90
mkdir -p results
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m pip install --no-cache-dir -q -r requirements.txt
python --version
node -v
python train.py
python encoder.py
python qwen.py
python qwen.py --reverse --out results/reverse.jsonl
python evaluate.py
python qwen.py --few --batch 6 --out results/few.jsonl
python ablate.py
node tests/tracker.js
python -m unittest discover -s tests -v
