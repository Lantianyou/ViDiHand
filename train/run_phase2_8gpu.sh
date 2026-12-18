#!/usr/bin/env bash
set -euo pipefail

DATASETS="${DATASETS:-h2o arctic hot3d}"
DATA_DIR="${DATA_DIR:-/data/shared/datasets/egohandbench}"
LATENT_DIR="${LATENT_DIR:-/data/shared/datasets/egohandbench_phase2_latents}"
INIT_SOMA_HEAD="${INIT_SOMA_HEAD:-runs/phase1_soma_head/soma_head_best.safetensors}"
OUT_DIR_2A="${OUT_DIR_2A:-runs/phase2a_lora_soma}"
OUT_DIR_2B="${OUT_DIR_2B:-runs/phase2b_ar_soma}"
STEPS_2A="${STEPS_2A:-6000}"
STEPS_2B="${STEPS_2B:-1000}"
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29910}"

mkdir -p logs "$OUT_DIR_2A" "$OUT_DIR_2B"

echo "=== [1/4] Precomputing Wan2.2 VAE latents across ${NUM_GPUS} GPUs (${DATASETS}) ==="
pids=()
for rank in $(seq 0 $((NUM_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$rank" .venv/bin/python train/precompute_phase2_latents.py \
    --datasets $DATASETS \
    --data-dir "$DATA_DIR" \
    --out-dir "$LATENT_DIR" \
    --rank "$rank" \
    --world-size "$NUM_GPUS" \
    > "logs/vae_rank${rank}.log" 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { echo "ERROR: vae rank $i failed"; tail -n 30 "logs/vae_rank${i}.log"; exit 1; }
done
echo "Total cached latent clips: $(find "$LATENT_DIR" -name '*.pt' | wc -l)"

echo "=== [2/4] Stage 2a: 8-GPU DDP Joint Fine-Tuning (Tower LoRA + Projector + SomaParamHead, ${STEPS_2A} steps) ==="
HF_HUB_OFFLINE=1 .venv/bin/python -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port="$MASTER_PORT" \
  train/train_phase2_ddp.py \
  --latent-dir "$LATENT_DIR" \
  --datasets $DATASETS \
  --init-soma-head "$INIT_SOMA_HEAD" \
  --out-dir "$OUT_DIR_2A" \
  --steps "$STEPS_2A" \
  --eval-every 500 \
  2>&1 | tee "$OUT_DIR_2A/train.log"

echo "=== [3/4] Stage 2b: 8-GPU DDP Autoregressive Rollout Fine-Tuning (${STEPS_2B} steps) ==="
HF_HUB_OFFLINE=1 .venv/bin/python -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port="$((MASTER_PORT + 1))" \
  train/train_phase2_ddp.py \
  --latent-dir "$LATENT_DIR" \
  --datasets $DATASETS \
  --init-tower-lora "$OUT_DIR_2A/tower_lora_best.safetensors" \
  --init-projector "$OUT_DIR_2A/projector_best.safetensors" \
  --init-soma-head "$OUT_DIR_2A/soma_head_best.safetensors" \
  --out-dir "$OUT_DIR_2B" \
  --steps "$STEPS_2B" \
  --warmup-steps 100 \
  --eval-every 250 \
  --lr-lora 2e-5 \
  --lr-proj 5e-5 \
  --lr-soma 1e-4 \
  --ar-rollout \
  2>&1 | tee "$OUT_DIR_2B/train.log"

echo "=== [4/4] End-to-End Gate 2 Zero-MANO Verification ==="
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train/eval_phase1_e2e.py \
  --tower-lora "$OUT_DIR_2B/tower_lora_best.safetensors" \
  --projector "$OUT_DIR_2B/projector_best.safetensors" \
  --soma-head "$OUT_DIR_2B/soma_head_best.safetensors" \
  --video datasets/sample/plant.mp4 \
  --camera datasets/sample/plant_camera.json \
  --out-dir "$OUT_DIR_2B/e2e_eval" \
  2>&1 | tee "$OUT_DIR_2B/e2e_eval.log"
