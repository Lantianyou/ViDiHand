#!/usr/bin/env bash
set -euo pipefail

DATASETS="${DATASETS:-h2o arctic}"
DATA_DIR="${DATA_DIR:-/data/shared/datasets/egohandbench}"
CACHE_DIR="${CACHE_DIR:-/data/shared/datasets/egohandbench_phase1_cache}"
OUT_DIR="${OUT_DIR:-runs/phase1_soma_head}"
EPOCHS="${EPOCHS:-80}"
NUM_GPUS="${NUM_GPUS:-8}"

mkdir -p logs "$OUT_DIR"

echo "=== [1/3] Caching frozen ViDiHand2 features across ${NUM_GPUS} GPUs (datasets: ${DATASETS}) ==="
pids=()
for rank in $(seq 0 $((NUM_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$rank" .venv/bin/python train/prepare_phase1_cache.py \
    --datasets $DATASETS \
    --data-dir "$DATA_DIR" \
    --cache-dir "$CACHE_DIR" \
    --rank "$rank" \
    --world-size "$NUM_GPUS" \
    > "logs/cache_rank${rank}.log" 2>&1 &
  pids+=($!)
done

fail=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "ERROR: cache rank $i failed (see logs/cache_rank${i}.log)" >&2
    fail=1
  fi
done
if [ "$fail" -ne 0 ]; then
  exit 1
fi
echo "Cached clips: $(find "$CACHE_DIR" -name '*.pt' | wc -l)"

echo "=== [2/3] Training Phase 1 SomaParamHead (${EPOCHS} epochs) ==="
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train/train_phase1_soma_head.py \
  --cache-dir "$CACHE_DIR" \
  --datasets $DATASETS \
  --out-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  2>&1 | tee "$OUT_DIR/train.log"

echo "=== [3/3] End-to-End Gate 1 verification (ZERO MANO loaded) ==="
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train/eval_phase1_e2e.py \
  --soma-head "$OUT_DIR/soma_head_best.safetensors" \
  --video datasets/sample/plant.mp4 \
  --camera datasets/sample/plant_camera.json \
  --out-dir "$OUT_DIR/e2e_eval" \
  2>&1 | tee "$OUT_DIR/e2e_eval.log"
