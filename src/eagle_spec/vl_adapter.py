"""
VL 模型适配层: 让 SpecForge 支持 Qwen3-VL 作为 Target Model.

核心思路:
  - EAGLE-3 draft 模型是 Llama 架构 (SpecForge 已原生支持)
  - 需要适配的是 Target Model 端: Qwen3-VL 的加载、forward、hidden states 提取
  - Qwen3-VL 的 language model 部分与 Qwen3 共享架构, hidden states 从 LM decoder layers 提取
  - 提取层: layer 2, num_layers // 2, num_layers - 3 (EAGLE-3 标准)

使用方式:
  1. 将此文件中的适配代码注册到 SpecForge 的 auto.py 中
  2. 或直接在训练脚本中使用 Qwen3VLTargetModelWrapper
"""

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

try:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
except ImportError:
    Qwen3VLForConditionalGeneration = None
    AutoProcessor = None


def get_eagle3_capture_layers(num_layers: int) -> list[int]:
    """EAGLE-3 标准: 从 language model 的第 2 层、中间层、倒数第 3 层提取 hidden states."""
    return [2, num_layers // 2, num_layers - 3]


class Qwen3VLTargetModelWrapper(nn.Module):
    """封装 Qwen3-VL 为 SpecForge 兼容的 Target Model.

    SpecForge 的训练流程需要 Target Model 提供:
      1. forward() 返回 (logits, hidden_states, aux_hidden_states)
      2. embedding 和 lm_head 权重 (用于初始化 draft 模型)

    此 wrapper 将 Qwen3-VL 的 conditional generation model 适配为上述接口.
    """

    def __init__(self, model_path: str, torch_dtype=torch.bfloat16, device_map="auto"):
        super().__init__()

        if Qwen3VLForConditionalGeneration is None:
            raise ImportError("transformers >= 4.45 required for Qwen3VLForConditionalGeneration")

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_path)

        lm = self.model.model
        self.num_layers = lm.config.num_hidden_layers
        self.capture_layers = get_eagle3_capture_layers(self.num_layers)
        self.hidden_size = lm.config.hidden_size
        self.vocab_size = lm.config.vocab_size

        self._hooks = []
        self._captured_states: dict[int, torch.Tensor] = {}
        self._register_hooks()

    def _register_hooks(self):
        """在指定层注册 forward hook 来捕获 hidden states."""
        lm = self.model.model
        for layer_idx in self.capture_layers:
            layer = lm.layers[layer_idx]
            hook = layer.register_forward_hook(self._make_hook(layer_idx))
            self._hooks.append(hook)

    def _make_hook(self, layer_idx: int):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            self._captured_states[layer_idx] = hidden.detach()
        return hook_fn

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Forward pass, 返回 (logits, last_hidden_state, aux_hidden_states)."""
        self._captured_states.clear()

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if pixel_values is not None:
            model_inputs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            model_inputs["image_grid_thw"] = image_grid_thw

        outputs = self.model(
            **model_inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        logits = outputs.logits
        last_hidden_state = outputs.hidden_states[-1]
        aux_hidden_states = [self._captured_states[i] for i in self.capture_layers
                            if i in self._captured_states]

        return logits, last_hidden_state, aux_hidden_states

    def get_embedding_weight(self) -> torch.Tensor:
        """获取 embedding 权重 (用于初始化 draft 模型)."""
        return self.model.model.embed_tokens.weight.data

    def get_lm_head_weight(self) -> torch.Tensor:
        """获取 lm_head 权重 (用于初始化 draft 模型)."""
        return self.model.lm_head.weight.data

    def get_config_for_draft(self) -> dict:
        """生成 draft 模型所需的配置参数."""
        lm_config = self.model.model.config
        return {
            "architectures": ["LlamaForCausalLMEagle3"],
            "model_type": "llama",
            "target_model_type": "qwen3_vl",
            "hidden_size": lm_config.hidden_size,
            "intermediate_size": lm_config.intermediate_size,
            "num_hidden_layers": 1,
            "num_attention_heads": lm_config.num_attention_heads,
            "num_key_value_heads": lm_config.num_key_value_heads,
            "hidden_act": "silu",
            "head_dim": getattr(lm_config, "head_dim", lm_config.hidden_size // lm_config.num_attention_heads),
            "vocab_size": lm_config.vocab_size,
            "draft_vocab_size": 32000,
            "max_position_embeddings": getattr(lm_config, "max_position_embeddings", 262144),
            "rms_norm_eps": getattr(lm_config, "rms_norm_eps", 1e-6),
            "rope_theta": getattr(lm_config, "rope_theta", 5000000),
            "rope_scaling": {
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": getattr(lm_config, "mrope_section", [24, 20, 20]),
            },
            "attention_bias": False,
            "attention_dropout": 0.0,
            "mlp_bias": False,
            "tie_word_embeddings": False,
            "use_cache": True,
            "use_sliding_window": False,
            "dtype": "bfloat16",
            "bos_token_id": lm_config.bos_token_id or 151643,
            "eos_token_id": lm_config.eos_token_id or 151645,
        }

    def save_draft_config(self, output_dir: str):
        """保存 draft 模型配置到指定目录."""
        os.makedirs(output_dir, exist_ok=True)
        config = self.get_config_for_draft()
        with open(os.path.join(output_dir, "draft_model_config.json"), "w") as f:
            json.dump(config, f, indent=4)
        print(f"Draft config saved to {output_dir}/draft_model_config.json")

    def cleanup(self):
        """移除 hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class VLDataCollator:
    """多模态数据 collator, 处理图片 + 文本的 batch 构建.

    与 SpecForge 的 data pipeline 集成, 将 JSONL 中的 images 字段
    转换为 Qwen3-VL 所需的 pixel_values 和 image_grid_thw.
    """

    def __init__(self, processor, max_length: int = 4096):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch: list[dict]) -> dict[str, Any]:
        texts = []
        all_images = []

        for item in batch:
            text = item.get("text", "")
            images = item.get("images", [])
            texts.append(text)

            loaded_images = []
            for img_path in images:
                if os.path.exists(img_path):
                    from PIL import Image
                    try:
                        img = Image.open(img_path).convert("RGB")
                        loaded_images.append(img)
                    except Exception:
                        pass
            all_images.append(loaded_images)

        processed = self.processor(
            text=texts,
            images=all_images if any(all_images) else None,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return dict(processed)
