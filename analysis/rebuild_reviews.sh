#!/usr/bin/env bash
# Usage: bash analysis/rebuild_reviews.sh RAW_DIR SST_TRAIN NEW_OUTPUT_DIR
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash analysis/rebuild_reviews.sh RAW_DIR SST_TRAIN NEW_OUTPUT_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
source_text=$(cd "$1" && pwd)
sst=$2
if [[ ! -f "$sst" || -e "$3" || -L "$3" ]]; then
    echo "Provide a local SST training file and a new output directory." >&2
    exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WORKERS=${WORKERS:-4}
export THREADS=${THREADS:-8}
export TOKENIZERS_PARALLELISM=false
python -c 'import numpy, pandas, pyarrow, scipy, sys
if not __debug__: sys.exit("Enable Python assertions.")'
python "$here/verify_inputs.py" --raw "$source_text"
if [[ ${PREPARE_ONLY:-0} != 1 ]]; then
    : "${MODEL_DIR:?Set MODEL_DIR to the local Qwen snapshot with MiniLM under mini/}"
    : "${INFER_PYTHON:?Set INFER_PYTHON to an absolute path to the inference interpreter}"
    MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
    export MODEL_DIR
    python "$here/verify_inputs.py" --model "$MODEL_DIR"
    "$INFER_PYTHON" -c 'import numpy, torch, transformers, tokenizers, sys
if not __debug__: sys.exit("Enable Python assertions for inference.")'
fi
umask 077
mkdir -p -- "$(dirname "$3")"
mkdir -- "$3"
python "$here/review/prompts.py" "$sst" "$3/review"
cd "$3"
mkdir input
export RAW_DIR="$PWD/input"
ln -s "$source_text/yelp.parquet" "$RAW_DIR/yelp.parquet"
ln -s "$source_text/vader.tar.gz" "$RAW_DIR/vader.tar.gz"
cd review
python "$here/review/prepare.py"
if [[ ${PREPARE_ONLY:-0} == 1 ]]; then exit 0; fi
for task in product yelp product2 yelp2; do
    (
        cd "$task"
        case "$task" in
            yelp) parts=4 ;;
            yelp2) parts=3 ;;
            *) parts=1 ;;
        esac
        "$INFER_PYTHON" "$here/review/infer.py" "$task" 0 0 1
        for seed in 17 29 43; do
            for ((idx=0; idx<parts; idx++)); do
                "$INFER_PYTHON" "$here/review/infer.py" "$task" "$seed" "$idx" "$parts"
            done
        done
        python "$here/review/merge.py"
        python "$here/review/analyze.py"
    )
done
