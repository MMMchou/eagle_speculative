#!/usr/bin/env bash
# EAGLE-3 在线训练 (目标模型常驻 GPU, 训练时在线生成 hidden states)
# 适用于磁盘空间有限但 GPU 充足的场景
#
# 用法: bash scripts/train/train_online.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# shellcheck disable=SC1091
source "$PROJECT_ROOT/scripts/env.sh"

# ── 配置 ──
TARGET_MODEL="${TARGET_MODEL:-/root/epfs/quantization/outputs/models/fp8_static}"
DRAFT_CONFIG="${DRAFT_CONFIG:-$PROJECT_ROOT/configs/draft_model_config.json}"
DATA_PATH="${DATA_PATH:-$PROJECT_ROOT/cache/dataset/train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen3_vl_eagle3_online}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-qwen2}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
NPROC="${NPROC:-1}"
TP_SIZE="${TP_SIZE:-1}"
REPORT_TO="${REPORT_TO:-none}"

SPECFORGE_DIR="$PROJECT_ROOT/third_party/specforge"

echo "=== EAGLE-3 Online Training ==="
echo "Target model:       $TARGET_MODEL"
echo "Draft config:       $DRAFT_CONFIG"
echo "Training data:      $DATA_PATH"
echo "Output dir:         $OUTPUT_DIR"
echo "Epochs:             $NUM_EPOCHS"
echo "Learning rate:      $LEARNING_RATE"
echo ""

if [ ! -f "$DATA_PATH" ]; then
    echo "ERROR: Training data not found at $DATA_PATH"
    echo "Run 'python scripts/train/convert_data.py' first."
    exit 1
fi

torchrun \
    --standalone \
    --nproc_per_node "$NPROC" \
    "$SPECFORGE_DIR/scripts/train_eagle3.py" \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$DRAFT_CONFIG" \
    --train-data-path "$DATA_PATH" \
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
