#!/usr/bin/env bash
# 公共环境配置: 代理 + 镜像 + 虚拟环境激活
# 其他脚本通过 source scripts/env.sh 引入

_ENV_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$_ENV_SCRIPT_DIR/.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"
unset _ENV_SCRIPT_DIR

# ── 代理 ──
export HTTP_PROXY="http://172.20.145.11:3128"
export HTTPS_PROXY="http://172.20.145.11:3128"
export http_proxy="$HTTP_PROXY"
export https_proxy="$HTTPS_PROXY"
export NO_PROXY="localhost,127.0.0.1,172.16.0.0/12,10.0.0.0/8,192.168.0.0/16"
export no_proxy="$NO_PROXY"

# ── 激活虚拟环境 ──
if [ -d "$VENV_DIR" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi
