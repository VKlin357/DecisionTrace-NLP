#!/usr/bin/env bash
# Run in a fresh CUDA container. No API credentials required.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=90
# Keep the delivered predictions intact and avoid accidentally reusing them.
if [ -d results ] && [ -n "$(ls -A results)" ]; then
  saved=$(mktemp -d ./cache-run.XXXXXXXX)
  mkdir "$saved/results"
  for item in results/*.json results/*.jsonl; do
    if [ -f "$item" ]; then mv "$item" "$saved/results/"; fi
  done
  if [ -f web/model.json ]; then cp web/model.json "$saved/model.json"; fi
  echo "Previous results saved under $saved"
fi
mkdir -p results
python -m unittest discover -s tests -p test_data.py -v
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m pip install --no-cache-dir -q -r requirements.txt
python --version
node -v
python train.py
python encoder.py --revision e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae
python qwen.py --revision b968826d9c46dd6066d109eabc6255188de91218
python qwen.py --revision b968826d9c46dd6066d109eabc6255188de91218 --reverse --out results/reverse.jsonl
python evaluate.py
python qwen.py --revision b968826d9c46dd6066d109eabc6255188de91218 --few --batch 6 --out results/few.jsonl
python ablate.py
node tests/tracker.js
python -m unittest discover -s tests -v
