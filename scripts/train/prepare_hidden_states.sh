#!/usr/bin/env bash
# 离线生成 hidden states (EAGLE-3 离线训练的第一步)
#
# 用法: bash scripts/train/prepare_hidden_states.sh [target_model_path] [data_path]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# shellcheck disable=SC1091
source "$PROJECT_ROOT/scripts/env.sh"

# ── 配置 (可通过命令行参数或环境变量覆盖) ──
TARGET_MODEL="${1:-/root/epfs/quantization/target_model/Qwen3_VL_8B_watermark_multitask2}"
DATA_PATH="${2:-$PROJECT_ROOT/cache/dataset/train.jsonl}"
OUTPUT_PATH="${HIDDEN_STATES_PATH:-$PROJECT_ROOT/cache/hidden_states/qwen3_vl}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-qwen2-vl}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
NPROC="${NPROC:-1}"
TP_SIZE="${TP_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"

echo "=== Prepare Hidden States ==="
echo "Target model:  $TARGET_MODEL"
echo "Data path:     $DATA_PATH"
echo "Output path:   $OUTPUT_PATH"
echo "Max length:    $MAX_LENGTH"
echo "Num processes: $NPROC"
echo ""

if [ ! -f "$DATA_PATH" ]; then
    echo "ERROR: Training data not found at $DATA_PATH"
    echo "Run 'python scripts/train/convert_data.py' first."
    exit 1
fi

SPECFORGE_DIR="$PROJECT_ROOT/third_party/specforge"
if [ ! -d "$SPECFORGE_DIR" ]; then
    echo "ERROR: SpecForge not found at $SPECFORGE_DIR"
    echo "Run 'bash scripts/setup_env.sh' first."
    exit 1
fi

torchrun \
    --standalone \
    --nproc_per_node "$NPROC" \
    "$SPECFORGE_DIR/scripts/prepare_hidden_states.py" \
    --target-model-path "$TARGET_MODEL" \
    --enable-aux-hidden-states \
    --data-path "$DATA_PATH" \
    --output-path "$OUTPUT_PATH" \
    --chat-template "$CHAT_TEMPLATE" \
    --max-length "$MAX_LENGTH" \
    --tp-size "$TP_SIZE" \
    --batch-size "$BATCH_SIZE" \
    --is-preformatted

echo ""
echo "=== Hidden states saved to: $OUTPUT_PATH ==="
