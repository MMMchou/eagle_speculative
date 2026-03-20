# EAGLE-3 多模态投机采样

基于 SpecForge 框架的 EAGLE-3 投机解码训练与推理项目，适配 Qwen3-VL 等多模态视觉语言模型。

## 环境要求

- Python 3.11+
- CUDA 12.0+
- [uv](https://docs.astral.sh/uv/) (自动安装)

## 快速开始

```bash
# 1. 环境安装 (uv 虚拟环境 + SpecForge + 依赖)
bash scripts/setup_env.sh

# 2. 激活虚拟环境
source .venv/bin/activate

# 3. 数据转换 (LLaMA-Factory JSON -> SpecForge JSONL)
python scripts/train/convert_data.py

# 4. 训练 (离线模式)
bash scripts/train/train_offline.sh

# 5. 推理 (SGLang)
bash scripts/inference/serve_sglang.sh

# 6. 基准测试
python scripts/inference/benchmark.py --port 30000
```

## 网络配置

项目已内置代理和镜像源配置，所有脚本自动生效：

- **代理**: `http://172.20.145.11:3128` (通过 `scripts/env.sh` 统一设置)
- **镜像**: `https://mirrors.aliyun.com/pypi/simple/` (通过 `uv.toml` 配置)
- **Git clone**: 自动通过 `HTTP_PROXY` 环境变量走代理

如需修改，编辑 `scripts/env.sh`（代理）和 `uv.toml`（镜像源）。

## 项目结构

```
eagle_speculative/
├── uv.toml                  # uv 镜像源配置
├── pyproject.toml            # 项目依赖
├── .venv/                    # uv 虚拟环境
├── configs/                  # 模型和训练配置
├── scripts/
│   ├── env.sh               # 公共环境 (代理 + venv)
│   ├── setup_env.sh          # 环境安装
│   ├── train/                # 数据转换 & 训练脚本
│   ├── inference/            # SGLang / vLLM 推理服务
│   └── utils/                # 检查点转换等工具
├── src/eagle_spec/           # 核心代码 (配置管理, 数据转换, VL 适配)
├── third_party/specforge/    # SpecForge 框架
├── cache/                    # 数据缓存 & hidden states
└── outputs/                  # 训练输出
```

## 支持的模型

| 目标模型 | Draft 架构 | 状态 |
|---------|-----------|------|
| Qwen3-VL-8B | LlamaForCausalLMEagle3 | 支持 |
| Qwen3-VL (其他尺寸) | LlamaForCausalLMEagle3 | 需调整 config |

## 参考

- [EAGLE-3 论文](https://arxiv.org/pdf/2503.01840)
- [SpecForge](https://github.com/sgl-project/SpecForge)
- [SafeAILab/EAGLE](https://github.com/SafeAILab/EAGLE)
- [AQ-MedAI/Qwen3-VL-8B-Instruct-eagle3](https://huggingface.co/AQ-MedAI/Qwen3-VL-8B-Instruct-eagle3)
