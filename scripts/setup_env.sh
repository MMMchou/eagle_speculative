#!/usr/bin/env bash
# EAGLE-3 环境安装脚本
# 使用 uv 管理虚拟环境, 配置阿里云镜像 + 代理
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
THIRD_PARTY="$PROJECT_ROOT/third_party"
VENV_DIR="$PROJECT_ROOT/.venv"

# ── 代理配置 ─────────────────────────────────────────────────────────
# uv / pip / git 均通过环境变量识别代理
export HTTP_PROXY="http://172.20.145.11:3128"
export HTTPS_PROXY="http://172.20.145.11:3128"
export http_proxy="$HTTP_PROXY"
export https_proxy="$HTTPS_PROXY"
# 内网地址不走代理
export NO_PROXY="localhost,127.0.0.1,172.16.0.0/12,10.0.0.0/8,192.168.0.0/16"
export no_proxy="$NO_PROXY"

# ── 镜像源配置 (uv 通过 uv.toml 读取, 此处作为 pip 回退) ──────────
PIP_INDEX="https://mirrors.aliyun.com/pypi/simple/"
PIP_TRUSTED_HOST="mirrors.aliyun.com"

echo "=== EAGLE-3 Speculative Decoding Environment Setup ==="
echo "Project root: $PROJECT_ROOT"
echo "Proxy:        $HTTP_PROXY"
echo "Mirror:       $PIP_INDEX"
echo ""

# ── 0. 确保 uv 已安装 ───────────────────────────────────────────────
if ! command -v uv &>/dev/null; then
    echo "[0/5] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v uv &>/dev/null; then
        echo "ERROR: uv install failed. Install manually: https://docs.astral.sh/uv/getting-started/installation/"
        exit 1
    fi
fi
echo "[0/5] uv version: $(uv --version)"

# ── 1. 创建虚拟环境 ─────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/5] Creating virtual environment at $VENV_DIR ..."
    uv venv -p 3.11 "$VENV_DIR"
else
    echo "[1/5] Virtual environment already exists at $VENV_DIR"
fi

# 激活虚拟环境
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
echo "  Python: $(python3 --version) @ $(which python3)"

# ── 2. Clone SpecForge (git 自动使用 HTTP_PROXY) ────────────────────
if [ ! -d "$THIRD_PARTY/specforge" ]; then
    echo "[2/5] Cloning SpecForge..."
    git clone https://github.com/sgl-project/SpecForge.git "$THIRD_PARTY/specforge"
else
    echo "[2/5] SpecForge already cloned, pulling latest..."
    cd "$THIRD_PARTY/specforge" && git pull && cd "$PROJECT_ROOT"
fi

# ── 3. 安装 SpecForge ───────────────────────────────────────────────
echo "[3/5] Installing SpecForge..."
uv pip install -v "$THIRD_PARTY/specforge" --prerelease=allow

# ── 4. 安装项目依赖 ─────────────────────────────────────────────────
echo "[4/5] Installing project dependencies..."
uv pip install -e "$PROJECT_ROOT"
uv pip install qwen-vl-utils Pillow openpyxl pandas pyarrow pyyaml tqdm aiohttp openai

# ── 5. 验证环境 ─────────────────────────────────────────────────────
echo "[5/5] Verifying environment..."

python3 -c "
import torch
print(f'  PyTorch:       {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU:           {torch.cuda.get_device_name(0)}')
    mem_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f'  GPU Memory:    {mem_gb:.1f} GB')

import transformers
print(f'  Transformers:  {transformers.__version__}')

try:
    import specforge
    print(f'  SpecForge:     installed')
except ImportError:
    print(f'  SpecForge:     NOT FOUND (run install again)')
"

echo ""
echo "=== Setup complete ==="
echo ""
echo "Activate the environment:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "Next steps:"
echo "  1. Convert data:  python scripts/train/convert_data.py"
echo "  2. Train:         bash scripts/train/train_offline.sh"
echo "  3. Serve:         bash scripts/inference/serve_sglang.sh"
