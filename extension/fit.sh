#!/usr/bin/env bash
# From the project root on a CUDA host. Use --resume on an interrupted new run.
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=60
if [[ "${1:-}" == "" ]]; then
    if [[ -d results/extension ]]; then
        saved=$(mktemp -d ./cache-run.XXXXXXXX)
        mv results/extension "$saved/extension"
        echo "Prior results in $saved/extension"
    fi
elif [[ "$1" != "--resume" ]]; then
    exit 2
fi
python -m pip install --no-cache-dir -q -r extension/requirements.txt
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m extension.data
mkdir -p results/extension
failed=0
python -u -m extension.train || failed=1
python -u -m extension.lora
test -f results/extension/replay.json || python -u -m extension.replay
test -f results/extension/routing.json || python -u -m extension.routing
if [[ $failed == 1 ]]; then
    echo 'Some encoders failed. Check the log and retry with bash extension/fit.sh --resume.' >&2
    exit 1
fi
echo "Run python -m extension.evaluate after retrieving the exports."
