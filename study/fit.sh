#!/usr/bin/env bash
# A normal run always refits. Pass --resume only after an interrupted new run.
set -euo pipefail
case "${1:-}" in
  "") if [[ -d results/v2 ]]; then
        saved=$(mktemp -d ./cache-run.XXXXXXXX)
        mv results/v2 "$saved/v2"
        echo "Previous study exports saved under $saved/v2"
      fi ;;
  --resume) echo "Continuing from the existing study exports" ;;
  *) echo "Usage: bash study/fit.sh [--resume]" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
python -m pip install -q --no-cache-dir -r study/requirements.txt
node --version
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m study.corpus
for name in roberta ru deberta; do
  for seed in 17 31 53; do
    if [[ ! -s results/v2/${name}_graph_${seed}.json ]]; then
      python -m study.run "$name" --seed "$seed"
    fi
  done
  if [[ ! -s results/v2/${name}_pair_17.json ]]; then
    python -m study.run "$name" --pair
  fi
done
