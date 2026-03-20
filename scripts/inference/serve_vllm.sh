#!/usr/bin/env bash
# vLLM 推理服务 (EAGLE-3 投机解码)
#
# 用法:
#   bash scripts/inference/serve_vllm.sh                    # 使用默认配置
#   bash scripts/inference/serve_vllm.sh /path/to/draft     # 指定 draft 模型
#   BASELINE=1 bash scripts/inference/serve_vllm.sh         # 无投机解码 baseline
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# shellcheck disable=SC1091
source "$PROJECT_ROOT/scripts/env.sh"

# ── 配置 ──
TARGET_MODEL="${TARGET_MODEL:-/root/epfs/quantization/outputs/models/fp8_static}"
DRAFT_MODEL="${1:-${DRAFT_MODEL:-$PROJECT_ROOT/outputs/qwen3_vl_eagle3}}"
PORT="${PORT:-30000}"
TP="${TP:-1}"
DTYPE="${DTYPE:-bfloat16}"
BASELINE="${BASELINE:-0}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-5}"

echo "=== vLLM Server ==="
echo "Target model: $TARGET_MODEL"
echo "Port:         $PORT"
echo "TP:           $TP"

if [ "$BASELINE" = "1" ]; then
    echo "Mode:         BASELINE (no speculative decoding)"
    echo ""
    vllm serve "$TARGET_MODEL" \
        --dtype "$DTYPE" \
        --tensor-parallel-size "$TP" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --trust-remote-code
else
    echo "Mode:         EAGLE-3 speculative decoding"
    echo "Draft model:  $DRAFT_MODEL"
    echo ""

    SPEC_CONFIG="{\"method\": \"eagle\", \"model\": \"$DRAFT_MODEL\", \"num_speculative_tokens\": $NUM_SPEC_TOKENS}"

    vllm serve "$TARGET_MODEL" \
        --speculative-config "$SPEC_CONFIG" \
        --dtype "$DTYPE" \
        --tensor-parallel-size "$TP" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --trust-remote-code
fi
