#!/usr/bin/env bash
# EAGLE-3 离线训练 (两步: 生成 hidden states + 训练 draft 模型)
#
# 用法: bash scripts/train/train_offline.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# shellcheck disable=SC1091
source "$PROJECT_ROOT/scripts/env.sh"

# ── 配置 ──
TARGET_MODEL="${TARGET_MODEL:-/root/epfs/quantization/target_model/Qwen3_VL_8B_watermark_multitask2}"
DRAFT_CONFIG="${DRAFT_CONFIG:-$PROJECT_ROOT/configs/draft_model_config.json}"
DATA_PATH="${DATA_PATH:-$PROJECT_ROOT/cache/dataset/train.jsonl}"
HIDDEN_STATES_PATH="${HIDDEN_STATES_PATH:-$PROJECT_ROOT/cache/hidden_states/qwen3_vl}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen3_vl_eagle3}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-qwen2-vl}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
NPROC="${NPROC:-1}"
TP_SIZE="${TP_SIZE:-1}"
REPORT_TO="${REPORT_TO:-none}"

SPECFORGE_DIR="$PROJECT_ROOT/third_party/specforge"

echo "=== EAGLE-3 Offline Training ==="
echo "Target model:       $TARGET_MODEL"
echo "Draft config:       $DRAFT_CONFIG"
echo "Training data:      $DATA_PATH"
echo "Hidden states:      $HIDDEN_STATES_PATH"
echo "Output dir:         $OUTPUT_DIR"
echo "Epochs:             $NUM_EPOCHS"
echo "Learning rate:      $LEARNING_RATE"
echo ""

# ── Step 1: 生成 VLM hidden states (如果不存在) ──
if [ ! -d "$HIDDEN_STATES_PATH" ] || [ -z "$(ls -A "$HIDDEN_STATES_PATH" 2>/dev/null)" ]; then
    echo "--- Step 1: Generating VLM hidden states (custom pipeline) ---"
    python "$SCRIPT_DIR/prepare_vlm_hidden_states.py" \
        --target-model-path "$TARGET_MODEL" \
        --data-path "$DATA_PATH" \
        --output-path "$HIDDEN_STATES_PATH" \
        --max-length "$MAX_LENGTH" \
        --resume
else
    echo "--- Step 1: Hidden states already exist at $HIDDEN_STATES_PATH, skipping ---"
fi

# ── Step 2: 训练 draft 模型 ──
echo ""
echo "--- Step 2: Training EAGLE-3 draft model ---"

torchrun \
    --standalone \
    --nproc_per_node "$NPROC" \
    "$SPECFORGE_DIR/scripts/train_eagle3.py" \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$DRAFT_CONFIG" \
    --train-data-path "$DATA_PATH" \
    --train-hidden-states-path "$HIDDEN_STATES_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs "$NUM_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --learning-rate "$LEARNING_RATE" \
    --max-length "$MAX_LENGTH" \
    --chat-template "$CHAT_TEMPLATE" \
    --tp-size "$TP_SIZE" \
    --is-preformatted \
    --report-to "$REPORT_TO"

echo ""
echo "=== Training complete! Draft model saved to: $OUTPUT_DIR ==="
echo ""
echo "Next steps:"
echo "  SGLang: bash scripts/inference/serve_sglang.sh $OUTPUT_DIR"
echo "  vLLM:   bash scripts/inference/serve_vllm.sh $OUTPUT_DIR"
