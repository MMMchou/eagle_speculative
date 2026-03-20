#!/usr/bin/env bash
# SGLang 推理服务 (EAGLE-3 投机解码)
#
# 用法:
#   bash scripts/inference/serve_sglang.sh                    # 使用默认配置
#   bash scripts/inference/serve_sglang.sh /path/to/draft     # 指定 draft 模型
#   BASELINE=1 bash scripts/inference/serve_sglang.sh         # 无投机解码 baseline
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
MEM_FRACTION="${MEM_FRACTION:-0.7}"
DTYPE="${DTYPE:-bfloat16}"
BASELINE="${BASELINE:-0}"

# EAGLE-3 参数 (参考 AQ-MedAI/Qwen3-VL-8B-Instruct-eagle3)
SPEC_NUM_STEPS="${SPEC_NUM_STEPS:-3}"
SPEC_TOPK="${SPEC_TOPK:-2}"
SPEC_NUM_DRAFT_TOKENS="${SPEC_NUM_DRAFT_TOKENS:-4}"

echo "=== SGLang Server ==="
echo "Target model: $TARGET_MODEL"
echo "Port:         $PORT"
echo "TP:           $TP"

if [ "$BASELINE" = "1" ]; then
    echo "Mode:         BASELINE (no speculative decoding)"
    echo ""
    python3 -m sglang.launch_server \
        --model-path "$TARGET_MODEL" \
        --dtype "$DTYPE" \
        --tp "$TP" \
        --mem-fraction-static "$MEM_FRACTION" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --trust-remote-code
else
    echo "Mode:         EAGLE-3 speculative decoding"
    echo "Draft model:  $DRAFT_MODEL"
    echo "Steps/TopK/Tokens: $SPEC_NUM_STEPS/$SPEC_TOPK/$SPEC_NUM_DRAFT_TOKENS"
    echo ""
    python3 -m sglang.launch_server \
        --model-path "$TARGET_MODEL" \
        --speculative-draft-model-path "$DRAFT_MODEL" \
        --speculative-algo EAGLE3 \
        --speculative-num-steps "$SPEC_NUM_STEPS" \
        --speculative-eagle-topk "$SPEC_TOPK" \
        --speculative-num-draft-tokens "$SPEC_NUM_DRAFT_TOKENS" \
        --dtype "$DTYPE" \
        --tp "$TP" \
        --mem-fraction-static "$MEM_FRACTION" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --trust-remote-code
fi
