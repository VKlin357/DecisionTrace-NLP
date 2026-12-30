#!/usr/bin/env bash
# From the repository root in a fresh RunPod PyTorch 2.8 environment.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=60
workers=${WORKERS:-1}
[[ "$workers" =~ ^[1-4]$ ]] || exit 2
if [[ -d results/transfer/raw || -f results/transfer/summary.json ]]; then
    echo "Archived outputs found. See docs/REPRODUCE.md, section 6." >&2
    exit 2
fi
if [[ -d results/transfer && "${1:-}" != --resume ]]; then
    echo "Use a fresh output directory or --resume on your own partial run." >&2
    exit 2
fi
python -m pip install --no-cache-dir -q -r study/requirements.txt
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m transfer.data
mkdir -p results/transfer cache/logs
pids=()
for ((worker=0;worker<workers;worker++)); do
    python -u -m transfer.train "$worker" "$workers" > "cache/logs/$worker.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
echo "Training finished, error flag $failed"
exit "$failed"
