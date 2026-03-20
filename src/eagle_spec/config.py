"""
统一配置管理: 从 YAML 文件加载模型和训练配置.

配置文件包含:
  - target_model: 目标模型路径和参数
  - draft_model: EAGLE-3 draft 模型架构配置
  - training: 训练超参数
  - inference: SGLang/vLLM 推理参数
  - data: 数据路径和处理配置
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TargetModelConfig:
    path: str = ""
    dtype: str = "bfloat16"
    device_map: str = "auto"
    model_type: str = "qwen3_vl"
    chat_template: str = "qwen2"


@dataclass
class DraftModelConfig:
    config_path: str = ""
    architecture: str = "LlamaForCausalLMEagle3"
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    vocab_size: int = 151936
    mrope_section: list[int] = field(default_factory=lambda: [24, 20, 20])


@dataclass
class TrainingConfig:
    mode: str = "offline"
    num_epochs: int = 10
    batch_size: int = 1
    learning_rate: float = 1e-4
    max_length: int = 4096
    nproc: int = 1
    tp_size: int = 1
    report_to: str = "none"


@dataclass
class InferenceConfig:
    framework: str = "sglang"
    port: int = 30000
    tp: int = 1
    mem_fraction: float = 0.7
    spec_num_steps: int = 3
    spec_topk: int = 2
    spec_num_draft_tokens: int = 4


@dataclass
class DataConfig:
    train_inputs: list[str] = field(default_factory=list)
    test_input: str = ""
    train_jsonl: str = "./cache/dataset/train.jsonl"
    test_jsonl: str = "./cache/dataset/test.jsonl"
    hidden_states_path: str = "./cache/hidden_states/qwen3_vl"


@dataclass
class ProjectConfig:
    target_model: TargetModelConfig = field(default_factory=TargetModelConfig)
    draft_model: DraftModelConfig = field(default_factory=DraftModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    data: DataConfig = field(default_factory=DataConfig)
    output_dir: str = "./outputs/qwen3_vl_eagle3"


def _merge_dataclass(dc, overrides: dict) -> None:
    """用字典覆盖 dataclass 字段."""
    for k, v in overrides.items():
        if hasattr(dc, k):
            setattr(dc, k, v)


def load_config(yaml_path: str) -> ProjectConfig:
    """从 YAML 文件加载配置."""
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f) or {}

    config = ProjectConfig()

    if "target_model" in raw:
        _merge_dataclass(config.target_model, raw["target_model"])
    if "draft_model" in raw:
        _merge_dataclass(config.draft_model, raw["draft_model"])
    if "training" in raw:
        _merge_dataclass(config.training, raw["training"])
    if "inference" in raw:
        _merge_dataclass(config.inference, raw["inference"])
    if "data" in raw:
        _merge_dataclass(config.data, raw["data"])
    if "output_dir" in raw:
        config.output_dir = raw["output_dir"]

    return config


def resolve_paths(config: ProjectConfig, project_root: str | None = None) -> ProjectConfig:
    """将配置中的相对路径转换为绝对路径."""
    if project_root is None:
        project_root = str(Path(__file__).resolve().parents[2])

    def _resolve(p: str) -> str:
        if not p or os.path.isabs(p):
            return p
        return os.path.join(project_root, p)

    config.draft_model.config_path = _resolve(config.draft_model.config_path)
    config.data.train_jsonl = _resolve(config.data.train_jsonl)
    config.data.test_jsonl = _resolve(config.data.test_jsonl)
    config.data.hidden_states_path = _resolve(config.data.hidden_states_path)
    config.data.train_inputs = [_resolve(p) for p in config.data.train_inputs]
    config.data.test_input = _resolve(config.data.test_input)
    config.output_dir = _resolve(config.output_dir)

    return config
