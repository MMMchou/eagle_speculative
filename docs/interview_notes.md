# EAGLE-3 多模态投机采样项目 — 面试备考笔记

> 本文档以"资深算法面试官会怎么问"的视角，系统梳理项目的技术方案、实现细节、踩过的坑和设计决策。

---

## 目录

1. [项目一句话介绍](#1-项目一句话介绍)
2. [投机采样原理深度解析](#2-投机采样原理深度解析)
3. [EAGLE 系列演进: EAGLE → EAGLE-2 → EAGLE-3](#3-eagle-系列演进)
4. [系统架构与工程设计](#4-系统架构与工程设计)
5. [Qwen3-VL 适配: 核心技术挑战](#5-qwen3-vl-适配-核心技术挑战)
6. [数据工程](#6-数据工程)
7. [训练流程深度解析](#7-训练流程深度解析)
8. [推理部署](#8-推理部署)
9. [工程踩坑实录](#9-工程踩坑实录)
10. [面试高频问答 Q&A](#10-面试高频问答)

---

## 1. 项目一句话介绍

**面试开场白:**

> 我做了一个基于 EAGLE-3 的投机采样（Speculative Decoding）训练与推理系统，目标是将 Qwen3-VL-8B 多模态大模型的推理速度提升 3-5 倍。核心工作包括：（1）将 SpecForge 训练框架从仅支持 Qwen2.5-VL 扩展到 Qwen3-VL；（2）解决多模态模型 hidden states 提取中的图像处理难题；（3）打通从多格式数据转换、离线训练到 SGLang/vLLM 双引擎部署的完整 pipeline。

**面试官可能追问:**

- *为什么选 EAGLE-3 而不是其他投机采样方法？*
- *为什么是 Qwen3-VL 不是纯文本模型？多模态带来了哪些额外挑战？*
- *加速比 3-5x 是怎么得出的？有实际 benchmark 数据吗？*

---

## 2. 投机采样原理深度解析

### 2.1 核心思想

自回归 LLM 的推理瓶颈是**内存带宽**（memory-bound），而非计算瓶颈（compute-bound）。每生成一个 token 都要加载全部模型权重，但 GPU 算力几乎空闲。

投机采样的核心洞察：**用一个小模型"猜"多个 token，大模型一次性验证，验证通过就接受**。

```
传统自回归:  [t1] -> [t2] -> [t3] -> [t4] -> [t5]    (5 次前向传播)
投机采样:    Draft: [t1,t2,t3,t4,t5]  → Target 验证 → 接受 [t1,t2,t3] (2 次前向传播)
```

### 2.2 数学保证: 为什么投机采样不损失质量？

**关键定理**：投机采样的输出分布与原始大模型 **完全一致**（exact）。

验证采用**修正拒绝采样（Modified Rejection Sampling）**：

设 draft 模型在位置 t 的概率分布为 q(x)，target 模型为 p(x)：

- 若 q(x) ≤ p(x)：以概率 p(x)/q(x) 接受
- 若 q(x) > p(x)：以概率 1 - p(x)/q(x) 拒绝，从修正分布 norm(max(0, p(x)-q(x))) 重新采样

**面试关键点：这个机制保证了最终采样分布 = p(x)，不是近似。**

> **刁钻追问**: *为什么 greedy decoding 下这个证明更简单？*
>
> 答：Greedy 下只需要验证 argmax 是否一致。如果 draft 和 target 的 argmax 相同，直接接受；否则用 target 的 argmax。不需要概率分布的比较。

> **刁钻追问**: *投机采样的期望加速比公式是什么？*
>
> 设 draft 模型每个位置的 acceptance rate 为 α，每次投机 K 个 token：
> - 期望接受长度 = (1 - α^(K+1)) / (1 - α)
> - 加速比 ≈ 期望接受长度 / (draft 开销 + 1 次 target 验证开销)
>
> 当 α → 1 时，加速比趋近 K+1（理论上限）。

### 2.3 为什么 LLM 推理是 Memory-Bound？

| 指标 | H100 | H200 |
|------|------|------|
| 计算能力 (BF16) | 989 TFLOPS | 989 TFLOPS |
| 显存带宽 | 3.35 TB/s | 4.8 TB/s |
| 算术强度阈值 | ~295 FLOPS/Byte | ~206 FLOPS/Byte |

对于 batch_size=1 的自回归生成，每个 token 的生成需要加载 ~16GB 权重（8B 模型 × 2 bytes/BF16），但计算量极小（~16 GFLOPS）。算术强度 ≈ 1 FLOP/Byte，远低于阈值，因此是纯粹的 memory-bound 操作。

**投机采样利用了这个特性**：大模型验证 K 个 token 的计算开销几乎等于验证 1 个 token（prefill 阶段是 compute-bound），但可以接受多个 token。

---

## 3. EAGLE 系列演进

### 3.1 EAGLE（v1）

- **核心思想**：不是在 token 空间建模 draft，而是在 **feature 空间（hidden states）** 建模
- **架构**：单层 Transformer decoder，输入 = 上一层 hidden state + token embedding
- **优势**：Draft 模型极小（~0.4B），但由于利用了 target 模型的 hidden states，准确率远高于独立的小模型

### 3.2 EAGLE-2

- 引入**动态 draft tree**：根据 draft 模型的置信度动态调整投机树的宽度和深度
- 置信度高的位置可以探索更多分支，置信度低的位置及早停止

### 3.3 EAGLE-3（本项目使用）

**三大核心改进：**

#### （1）辅助 Hidden States（Auxiliary Hidden States）

EAGLE-1/2 只用最后一层 hidden state。EAGLE-3 额外从 target 模型的**3 个中间层**提取 hidden states：

```
Layer 2 (浅层)       → 捕获词法/语法信息
Layer num_layers//2  → 捕获语义信息
Layer num_layers-3   → 捕获接近输出的深层表示
```

这三层的 hidden states 拼接后投影回 hidden_size：
```
aux_hidden: (batch, seq_len, 3 × hidden_size)  →  project  →  (batch, seq_len, hidden_size)
```

**为什么是这三层？**

论文通过实验发现，浅层+中层+深层的组合比任意其他组合的 acceptance rate 更高。直觉上，不同深度的特征提供了互补的信息。

#### （2）Test-Time Training（TTT）

EAGLE-3 在推理时对 draft 模型进行**在线微调**：

```python
for step in range(ttt_length):   # 默认 7 步
    # 1. 用当前 hidden states + 前一个 token embedding 预测下一个 token
    logits = draft_model(hidden_states, input_embeds)
    # 2. 用 target 模型的 logits 作为 soft label 计算 KL loss
    loss = KL(draft_logits, target_logits)
    # 3. 更新 draft 模型参数
    loss.backward()
    optimizer.step()
```

TTT 让 draft 模型能快速适应当前上下文的分布，提高 acceptance rate。

#### （3）Vocab Mapping

Target 模型（如 Qwen3-VL，vocab=151936）和 draft 模型（draft_vocab=32000）的词表大小不同。
EAGLE-3 学习一个 vocab mapping：

```python
# 从训练数据统计 target vocab 中最常用的 draft_vocab_size 个 token
# t2d[target_token_id] → draft_token_id（-1 表示未映射）
# d2t[draft_token_id] → target_token_id
```

这显著减少了 draft 模型的参数量（embedding + lm_head 从 151936 维降到 32000 维）。

### 3.4 EAGLE-3 Draft 模型架构

```json
{
    "architectures": ["LlamaForCausalLMEagle3"],
    "model_type": "llama",
    "target_model_type": "qwen3_vl",
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_hidden_layers": 1,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 151936,
    "draft_vocab_size": 32000,
    "rope_scaling": {
        "mrope_interleaved": true,
        "mrope_section": [24, 20, 20]
    }
}
```

**面试关键细节：**

- **Draft 用 Llama 架构，不用 Qwen 架构**：因为 draft 模型是在 feature 空间工作的轻量模型，架构选择不关键。Llama 结构更通用，SpecForge 的所有 draft 模型都用 Llama。
- **只有 1 层 decoder**：EAGLE-3 的核心信息来自 target 模型的 hidden states，draft 模型只需要 1 层就够了。
- **M-RoPE 配置要和 target 一致**：`mrope_section: [24, 20, 20]` 对应 Qwen3-VL 的多分辨率 RoPE，draft 模型的位置编码必须与 target 兼容。

> **刁钻追问**: *为什么 draft 模型的 hidden_size 必须是 4096？*
>
> 因为 draft 模型的输入是 target 模型的 hidden states（拼接 token embedding），维度为 `hidden_size × 2`。如果 target 的 hidden_size=4096，draft 的 hidden_size 也必须是 4096，否则无法直接拼接。

> **刁钻追问**: *draft_vocab_size=32000 是怎么选的？*
>
> 需要在参数量和覆盖率之间权衡。32000 是 LLaMA 的原始 vocab size，是一个经验值。从训练数据中选取出现频率最高的 32000 个 token，通常可以覆盖 >99% 的生成概率质量。

---

## 4. 系统架构与工程设计

### 4.1 项目结构

```
eagle_speculative/
├── configs/
│   ├── draft_model_config.json    # Draft 模型架构定义
│   └── qwen3_vl_8b.yaml          # 完整训练配置
├── scripts/
│   ├── env.sh                     # 代理 + 环境变量
│   ├── setup_env.sh               # 一键环境安装
│   ├── train/
│   │   ├── convert_data.py        # 多格式数据转换
│   │   ├── prepare_vlm_hidden_states.py  # ★ 自定义 VLM hidden states 生成
│   │   ├── prepare_hidden_states.sh       # SpecForge 原生（纯文本）
│   │   ├── train_offline.sh               # 离线训练入口
│   │   └── train_online.sh                # 在线训练入口
│   └── inference/
│       ├── serve_sglang.sh        # SGLang 推理服务
│       ├── serve_vllm.sh          # vLLM 推理服务
│       └── benchmark.py           # 性能基准测试
├── src/eagle_spec/
│   ├── data_converter.py          # 核心数据转换模块
│   ├── vl_adapter.py              # Qwen3-VL 适配层
│   └── config.py                  # YAML 配置管理
├── third_party/specforge/         # SpecForge（已修改）
│   ├── scripts/
│   │   ├── prepare_hidden_states.py  # ★ 增加 qwen3_vl 支持
│   │   └── train_eagle3.py           # ★ 增加 qwen3_vl 支持
│   └── specforge/core/
│       └── eagle3.py                 # QwenVLOnlineEagle3Model
└── .venv/lib/.../sglang/srt/models/
    └── qwen3_vl.py                   # ★ 增加 EAGLE-3 hook 方法
```

### 4.2 离线训练流程

```
┌──────────────────────────────────────────────────────────────────┐
│                      train_offline.sh                            │
├────────────────────────────┬─────────────────────────────────────┤
│       Step 1: Hidden States 生成                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  prepare_vlm_hidden_states.py                            │    │
│  │                                                          │    │
│  │  JSONL数据 → 读取图片 → Qwen3VL Processor → 模型前向      │    │
│  │                         ↓                                │    │
│  │  output_hidden_states=True → 提取 layers [2,18,33] + last│    │
│  │                         ↓                                │    │
│  │  DataPoint {input_ids, loss_mask, hidden_state,          │    │
│  │             aux_hidden_state} → .ckpt 文件               │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                  │
│       Step 2: Draft 模型训练                                     │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  SpecForge train_eagle3.py (offline mode)                │    │
│  │                                                          │    │
│  │  .ckpt 文件 → OfflineEagle3Dataset → DataLoader          │    │
│  │  TargetHead (仅 lm_head) + DraftModel                    │    │
│  │  TTT Loop: project_hidden → embed → backbone → logits    │    │
│  │  Loss: KL(draft_logits, target_logits)                   │    │
│  │  输出: draft 模型 checkpoint                              │    │
│  └─────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────┘
```

### 4.3 离线 vs 在线训练

| 维度 | 离线训练 | 在线训练 |
|------|---------|---------|
| 目标模型加载 | 仅 lm_head（~600MB） | 完整模型（~16GB） |
| GPU 显存 | 低（仅 draft + lm_head） | 高（target + draft） |
| 数据预处理 | 需要先跑 Step 1 生成 hidden states | 实时前向 target 模型 |
| 灵活性 | 改 draft 配置不用重跑 target | 每次都要跑 target |
| 推荐场景 | 强 GPU (H200)，或需要多次调参 | 单次训练，GPU 显存充足 |

> **面试要点**: 离线训练的 Step 2 只加载 TargetHead（一个 `nn.Linear`），显存占用极低。预生成 hidden states 可以反复使用，适合调参。

---

## 5. Qwen3-VL 适配: 核心技术挑战

**这是本项目的核心贡献，也是面试最可能被深挖的部分。**

### 5.1 问题背景：SpecForge 只支持 Qwen2.5-VL

SpecForge 的 VLM 支持是**硬编码**的：

```python
# prepare_hidden_states.py (原始)
if args.is_vlm and model_config.model_type == "qwen2_5_vl" and args.tp_size == 1:
    from transformers import Qwen2_5_VLForConditionalGeneration
    ...

# train_eagle3.py (原始)
if args.is_vlm and draft_model_config.target_model_type == "qwen2_5_vl" and ...:
    ...
```

**直接把 `"qwen2_5_vl"` 改成 `"qwen3_vl"` 能解决吗？**

不完全能。还有以下差异需要处理。

### 5.2 Qwen3-VL vs Qwen2.5-VL 架构差异

| 特性 | Qwen2.5-VL | Qwen3-VL |
|------|-----------|----------|
| Config 结构 | 扁平（`config.num_hidden_layers`） | 嵌套（`config.text_config.num_hidden_layers`） |
| 模型类名 | `Qwen2_5_VLForConditionalGeneration` | `Qwen3VLForConditionalGeneration` |
| `from_pretrained` 参数 | `torch_dtype=` | `dtype=`（`torch_dtype` 已弃用） |
| Vision Encoder | ViT-based | ViT-based (增强) |
| M-RoPE section | `[16, 24, 24]` (Qwen2.5-VL-7B) | `[24, 20, 20]` (Qwen3-VL-8B) |
| `get_rope_index` 位置 | `model.get_rope_index()` 顶层 | `model.model.get_rope_index()` 内部 |

### 5.3 五处关键修改

#### 修改 1: `prepare_hidden_states.py` — 模型类型检查

```python
# Before
if args.is_vlm and model_config.model_type == "qwen2_5_vl" and args.tp_size == 1:
    from transformers import Qwen2_5_VLForConditionalGeneration

# After
_SUPPORTED_VLM_TYPES = {"qwen2_5_vl", "qwen3_vl"}
if args.is_vlm and model_config.model_type in _SUPPORTED_VLM_TYPES and args.tp_size == 1:
    from transformers import AutoModelForVision2Seq
```

**设计决策**：用 `AutoModelForVision2Seq` 替代硬编码的类名，这样不管是 Qwen2.5-VL 还是 Qwen3-VL，transformers 都能根据 `config.json` 自动选择正确的类。

#### 修改 2: `train_eagle3.py` — 模型加载 + 训练模型选择

同样将 VLM 类型检查从单一字符串改为集合，在线训练路径使用 `QwenVLOnlineEagle3Model`（该模型类同时兼容 Qwen2.5-VL 和 Qwen3-VL 的 API）。

#### 修改 3: SGLang `qwen3_vl.py` — 添加 EAGLE-3 方法

SGLang 的 `Qwen3VLForConditionalGeneration` 缺少 EAGLE-3 需要的两个方法：

```python
def set_eagle3_layers_to_capture(self, layer_ids=None):
    """告诉模型在前向传播中捕获哪些层的 hidden states"""
    self.capture_aux_hidden_states = True
    self.model.capture_aux_hidden_states = True
    if layer_ids is None:
        num_layers = self.config.num_hidden_layers
        self.model.layers_to_capture = [2, num_layers // 2, num_layers - 3]
    else:
        self.model.layers_to_capture = [val + 1 for val in layer_ids]

def get_embed_and_head(self):
    """返回 embedding 和 lm_head 的权重，用于 draft 模型初始化"""
    return self.model.embed_tokens.weight, self.lm_head.weight
```

> **面试追问**: *为什么 `layers_to_capture` 要 +1？*
>
> 因为 SGLang 的 `forward` 循环从 layer 0 开始，但捕获时 index 0 是 embedding 输出。`set_eagle3_layers_to_capture` 收到的 layer_ids 是从 0 开始的 decoder layer 编号，需要 +1 才能在 for 循环中正确捕获。

#### 修改 4: 自定义 `prepare_vlm_hidden_states.py`（最核心）

**为什么不能直接用 SpecForge 原生的 hidden states 生成？**

SpecForge 原生的 `HiddenStatesGenerator.generate()` 有一个致命缺陷：

```python
# SpecForge 原生代码 (HiddenStatesGenerator.generate)
filtered_batch = {
    "input_ids": batch["input_ids"][valid_indices_in_batch],
    "attention_mask": batch["attention_mask"][valid_indices_in_batch],
    "loss_mask": batch["loss_mask"][valid_indices_in_batch],
}
# ← 没有 pixel_values！没有 image_grid_thw！
self.model.extend(**filtered_batch_gpu, ...)  # 图片信息丢失
```

虽然 `Eagle3TargetModel` 有 `extend_vlm()` 方法可以处理 VLM 输入，但 `HiddenStatesGenerator` 根本没有调用它。**对于 VLM 模型，如果不传图片，vision token 位置的 hidden states 完全没有意义。**

**我的方案**：绕过 SpecForge 的 `HiddenStatesGenerator`，直接通过 transformers 加载 Qwen3-VL，完整处理图文输入：

```python
# 1. 将 <image> 占位符替换为 Qwen3-VL 标准格式
text_for_proc = text.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")

# 2. 用 Qwen3VL Processor 处理文本 + 图片
#    Processor 会自动将 <|image_pad|> 扩展为正确数量的 pad tokens
inputs = processor(text=[text_for_proc], images=[img], return_tensors="pt")
# inputs.input_ids 中包含正确数量的 image_pad tokens
# inputs.pixel_values 包含图片 patch 特征
# inputs.image_grid_thw 包含图片的时空网格信息

# 3. 模型前向（output_hidden_states=True）
outputs = model(**model_inputs, output_hidden_states=True, use_cache=False)

# 4. 提取指定层的 hidden states
all_hidden = outputs.hidden_states      # (num_layers+1,) 个 tensor
last_hidden = all_hidden[-1]            # 最后一层
aux_hidden = cat([all_hidden[3], all_hidden[19], all_hidden[34]], dim=-1)
# 层编号 +1 因为 index 0 是 embedding 输出
```

#### 修改 5: Config 嵌套处理

```python
# Qwen3-VL 的 num_hidden_layers 藏在 text_config 里
if hasattr(model.config, "text_config"):
    num_layers = model.config.text_config.num_hidden_layers  # 36
else:
    num_layers = model.config.num_hidden_layers
```

### 5.4 图像 Token 数量控制

**问题**：一张 1912×2475 的图片会产生 ~4620 个 image pad tokens，加上文本后总长 5409，超过 max_length=4096。

**原因**：Qwen3-VL 的 patch_size=16，merge_size=2。
```
图片 → resize → 划分 16×16 patches → 每 2×2 patches 合并为 1 个 token
1912×2475 → (154×120 patches) / 4 = 4620 tokens
```

**解决方案**：通过 Processor 的 `max_pixels` 参数限制图片分辨率：
```python
processor = AutoProcessor.from_pretrained(
    model_path,
    max_pixels=1024 * 28 * 28,   # ~800K pixels → ~744 image tokens
    min_pixels=256 * 28 * 28,    # ~200K pixels → ~64 image tokens
)
```

设置 `max_pixels=1024*28*28` 后，同一张图片：5409 tokens → 1533 tokens。

> **刁钻追问**: *为什么是 28×28 而不是 16×16？*
>
> Qwen3-VL 的 image processor 内部用 `28×28` 作为"逻辑单元"来计算 min/max pixels。每个 28×28 区域对应一个"visual token group"。`max_pixels=1024*28*28` 意味着最多 1024 个这样的组。

### 5.5 Loss Mask 构建

**为什么需要 loss mask？**

EAGLE-3 draft 模型只需要学习预测 **assistant 的回复**，不需要学习预测 system prompt 或 user 输入。loss_mask=1 表示这个位置参与训练 loss 计算。

**实现**：通过 token ID 精确匹配 `<|im_start|>assistant\n ... <|im_end|>` 模式：

```python
im_start_id = 151644    # <|im_start|>
assistant_token_id = 77091  # "assistant"
newline_token_id = 198      # "\n"
im_end_id = 151645       # <|im_end|>

# 搜索三元组 [151644, 77091, 198] → 之后到 151645 之间的 tokens 标记为 1
```

> **面试追问**: *为什么不用字符串匹配来找 assistant 区间？*
>
> 字符串匹配要先 decode 再 encode，roundtrip 过程中可能丢失特殊 token 的边界信息，尤其是当 VLM 的 image pad tokens 在 decode 时可能被处理为特殊字符。直接在 token ID 序列上搜索三元组 pattern 最可靠。

### 5.6 QwenVLOnlineEagle3Model 兼容性

`QwenVLOnlineEagle3Model`（在线训练模型）使用了以下 Qwen VL 特定 API：

```python
# 1. 获取图像特征 → 替换 input_ids 中的 image tokens
image_embeds = self.target_model.model.get_image_features(pixel_values, image_grid_thw)

# 2. 计算 M-RoPE 位置编码
position_ids, rope_deltas = self.target_model.model.get_rope_index(
    input_ids, image_grid_thw, None, attention_mask=attention_mask
)

# 3. 获取 image_token_id 用于 mask 构建
mask = input_ids == self.target_model.model.config.image_token_id  # 151655
```

Qwen3-VL 的这三个 API 与 Qwen2.5-VL **完全兼容**，所以 `QwenVLOnlineEagle3Model` 无需修改即可支持 Qwen3-VL。

---

## 6. 数据工程

### 6.1 数据来源与规模

| 数据集 | 格式 | 样本数 | 用途 |
|--------|------|--------|------|
| 分类数据 (augmented) | LLaMA-Factory JSON | 7,360 | 训练 |
| 抽取数据 (augmented) | LLaMA-Factory JSON | 7,360 | 训练 |
| verl 测试数据 | Parquet | 199 | 验证 |
| **合计** | | **14,919** | |

> **面试追问**: *14K 数据够训练 EAGLE-3 吗？*
>
> 够的。EAGLE-3 的 draft 模型非常小（单层 Llama，~0.4B参数），而且它的任务不是学习语言本身，而是学习 target 模型的 hidden states 到 next token 的映射。社区实践表明 5K-20K 样本就足够（如 AQ-MedAI/Qwen3-VL-8B-Instruct-eagle3 使用 ShareGPT 数据）。关键是数据覆盖了目标任务的分布（这里是财务票据分类和信息抽取）。

### 6.2 数据格式转换

```
LLaMA-Factory JSON:
  {"messages": [{"role":"user","content":"..."},...], "images": ["path.jpg"]}
        ↓  data_converter.py
SpecForge JSONL (pre-formatted text):
  {"id":"abc123", "text":"<|im_start|>user\n...<image>...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>", "images":["path.jpg"]}
```

**设计决策**：

- 使用 pre-formatted text 模式而非 ShareGPT conversation 模式，因为我们的数据已经有特定的 system prompt 和格式化要求
- `<image>` 占位符而非 Qwen 格式的 `<|vision_start|>...<|vision_end|>`：占位符在 hidden states 生成时由 processor 自动扩展为正确数量的 pad tokens
- 保留 `images` 字段记录图片绝对路径

### 6.3 数据转换器支持的格式

`data_converter.py` 通过文件后缀自动识别格式：

- `.json` → `iter_llamafactory_json()` — ShareGPT 格式
- `.parquet` / `.pq` → `iter_verl_parquet()` — verl 强化学习格式
- `.xlsx` / `.xls` → `iter_excel()` — Excel（含 prompt/response/image 列）

---

## 7. 训练流程深度解析

### 7.1 Hidden States 数据格式

每个 `.ckpt` 文件是一个 `torch.save()` 的字典：

```python
{
    "input_ids":       tensor([seq_len]),           # int64
    "loss_mask":       tensor([seq_len]),           # float32, 0/1
    "hidden_state":    tensor([1, seq_len, 4096]),  # float16, last layer
    "aux_hidden_state": tensor([1, seq_len, 12288]),# float16, 3 layers concatenated
}
```

文件组织：`rows_0-2000/data_0.ckpt`, `rows_0-2000/data_1.ckpt`, ..., `rows_2000-4000/data_2000.ckpt`

> **面试追问**: *为什么 hidden_state 存成 float16 而不是 bfloat16？*
>
> 存储效率考虑。float16 和 bfloat16 都是 2 bytes，但 `torch.save` 对 float16 的序列化更成熟。训练时会自动转换为训练精度（bfloat16），精度损失可忽略。

### 7.2 TTT（Test-Time Training）循环

```python
for idx in range(ttt_length):  # 默认 7
    # 1. 获取当前位置的 input_ids 和 hidden_states
    state = adapter.step_view(idx, ...)

    # 2. Embedding: token id → embedding vector
    inputs_embeds = draft_model.embed_input_ids(state.input_ids)

    # 3. 拼接: [hidden_states, inputs_embeds] → (batch, seq, 2*hidden_size)
    # 然后通过 backbone (1层 Llama decoder)
    hidden_states_out = draft_model.backbone(
        input_embeds=inputs_embeds,
        hidden_states=state.hidden_states,
        cache_hidden=cache_hidden,
        attention_mask=state.attention_mask,
        position_ids=state.position_ids,
    )

    # 4. 预测: hidden_states → logits
    logits = draft_model.compute_logits(hidden_states_out)

    # 5. Loss: KL(draft_logits, target_logits)
    # target_logits 从预存的 hidden_state 通过 TargetHead (lm_head) 计算
    loss = LogSoftmaxLoss(logits, target_p, position_mask)
```

### 7.3 训练超参数

| 参数 | 值 | 理由 |
|------|----|------|
| num_epochs | 10 | 14K 数据，draft 模型小，10 epoch 足够收敛 |
| batch_size | 1 | VLM 样本长度差异大，batch=1 最安全 |
| learning_rate | 1e-4 | SpecForge 推荐值 |
| max_length | 4096 | 平衡图片 token 和文本 token |
| ttt_length | 7 | EAGLE-3 默认值，论文验证 7 步效果好 |
| chat_template | qwen2-vl | SpecForge 的模板注册名 |

### 7.4 Vocab Mapping 机制

```python
# 1. 统计训练数据中每个 token 的出现频率
token_freq = Counter()
for input_ids, loss_mask in dataset:
    for token_id in input_ids[loss_mask > 0]:
        token_freq[token_id] += 1

# 2. 选取频率最高的 draft_vocab_size 个 token
top_tokens = token_freq.most_common(draft_vocab_size)

# 3. 建立映射表
t2d = {target_id: draft_id for draft_id, (target_id, _) in enumerate(top_tokens)}
d2t = {v: k for k, v in t2d.items()}

# 4. 推理时: target_logits[full_vocab] → draft_logits[small_vocab]
```

这使 draft 模型的 lm_head 从 `(4096, 151936)` 缩小到 `(4096, 32000)`，减少 ~75% 参数。

---

## 8. 推理部署

### 8.1 SGLang 部署

```bash
python -m sglang.launch_server \
    --model-path /path/to/qwen3-vl-8b \
    --speculative-algorithm EAGLE \
    --speculative-draft-model-path /path/to/draft_model \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 2 \
    --speculative-num-draft-tokens 16
```

**关键参数**：

| 参数 | 含义 | 推荐值 |
|------|------|--------|
| `num-steps` | 投机步数（draft 模型展开几步） | 3-5 |
| `eagle-topk` | 每步保留的 top-k 候选 | 2-4 |
| `num-draft-tokens` | 总 draft token 数上限 | 16-64 |

> **面试追问**: *num-steps=3, topk=2 意味着什么？*
>
> 意味着 draft 模型展开 3 步，每步保留 top-2 的候选 token，形成一棵宽度为 2、深度为 3 的 draft tree，最多有 2^3=8 个叶子节点。Target 模型一次性验证这 8 条路径，选择最长的匹配前缀。

### 8.2 vLLM 部署

```bash
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/qwen3-vl-8b \
    --speculative-config '{"method":"eagle","model":"/path/to/draft","num_speculative_tokens":3}'
```

### 8.3 Benchmark 指标

```python
# 核心指标
TTFT  = 首 token 延迟 (Time To First Token)
TPOT  = 每 token 延迟 (Time Per Output Token)
E2E   = 端到端延迟
Throughput = 输出 tokens / 总时间
Acceptance_Length = 每次投机平均接受 token 数  # ← EAGLE-3 特有
```

---

## 9. 工程踩坑实录

### 9.1 flash-attn 编译失败（★ 高频面试坑）

**现象**：`uv pip install flash-attn --no-build-isolation` 编译 40+ 分钟后 OOM 或 silent fail。

**根因**：flash-attn 的 CUDA kernel 非常多（~200个），默认并行编译会耗尽内存。

**解决方案**：
```bash
export MAX_JOBS=8                      # 限制并行编译线程
export TORCH_CUDA_ARCH_LIST="9.0"      # 只编译 Hopper 架构 (H100/H200)
uv pip install flash-attn --no-build-isolation
```

**原理**：
- `MAX_JOBS=8`：ninja 默认用所有 CPU 核心并行编译，每个 CUDA kernel 编译需要 ~2GB 内存，128 核机器会尝试 128 个并行任务 → OOM
- `TORCH_CUDA_ARCH_LIST="9.0"`：默认编译所有架构（7.0, 7.5, 8.0, 8.6, 8.9, 9.0），只需要当前 GPU 架构就够了。减少 ~83% 的编译任务

> **刁钻追问**: *H200 的 CUDA 架构是 9.0 还是 9.0a？*
>
> H200 基于 Hopper 架构，CUDA compute capability 是 9.0（与 H100 相同）。`9.0a` 不是标准写法。如果需要 Hopper 特有优化，用 `9.0+PTX` 可以保留 PTX 代码供 JIT 编译。

### 9.2 libnuma.so.1 缺失

**现象**：`ImportError: libnuma.so.1: cannot open shared object file`

**根因**：`sgl_kernel`（SGLang 的 CUDA 算子库）依赖 `libnuma`，Docker 容器中未预装。

**解决**：
```bash
apt-get update --allow-releaseinfo-change \
    -o Dir::Etc::sourcelist="/dev/null" \
    -o Dir::Etc::sourceparts="/dev/null" \
    -o APT::Get::List-Cleanup="0"
apt-get install -y libnuma1
```

特殊处理原因：容器中的 NVIDIA apt source 证书过期，需要绕过。

### 9.3 C++20 concepts 编译错误

**现象**：
```
fatal error: concepts: No such file or directory
```

**根因**：SGLang 的 FP8 量化 JIT kernel 使用了 C++20 `concepts` 语法，但系统 GCC 9.4 不支持（需要 GCC 10+）。

**解决方案**：改用非量化模型（BF16），绕过 FP8 JIT 编译路径。

> **面试追问**: *如果一定要用 FP8 模型怎么办？*
>
> 1. 升级 GCC 到 10+（`apt install g++-10` 或 conda）
> 2. 设置 `CXX=/usr/bin/g++-10` 环境变量
> 3. 或者用 SGLang 的预编译 wheel，其中 FP8 kernel 已经编译好

### 9.4 模型加载后缺少 `set_eagle3_layers_to_capture`

**现象**：`AttributeError: 'Qwen3VLForConditionalGeneration' object has no attribute 'set_eagle3_layers_to_capture'`

**根因**：SGLang 的 Qwen3-VL 模型实现中没有添加 EAGLE-3 所需的 hook 方法（Qwen2.5-VL 和 Qwen3 纯文本模型有，但 Qwen3-VL 漏了）。

**解决**：直接 patch SGLang 安装包中的 `qwen3_vl.py`，参照 `qwen3.py` 的实现添加 `set_eagle3_layers_to_capture()` 和 `get_embed_and_head()`。

### 9.5 Chat Template 注册失败

**现象**：`AssertionError: Chat template qwen2 not found in TEMPLATE_REGISTRY`

**根因**：SpecForge 内部维护了一个 chat template 注册表，`"qwen2"` 不在其中，需要使用 `"qwen2-vl"`。

**解决**：将 `CHAT_TEMPLATE` 从 `qwen2` 改为 `qwen2-vl`。

### 9.6 Qwen3VLConfig 的嵌套结构

**现象**：`AttributeError: 'Qwen3VLConfig' object has no attribute 'num_hidden_layers'`

**根因**：Qwen3-VL 作为多模态模型，config 被拆分为 `text_config`（语言模型配置）和 `vision_config`（视觉编码器配置）。`num_hidden_layers` 在 `text_config` 下。

**解决**：
```python
if hasattr(model.config, "text_config"):
    num_layers = model.config.text_config.num_hidden_layers
```

### 9.7 图像占位符格式不匹配

**现象**：预格式化文本中使用 `<image>` 占位符，但 tokenize 后没有 `<|image_pad|>` tokens，导致模型无法插入图像 embedding。

**根因**：数据转换时用 `<image>` 作为通用占位符，但 Qwen3-VL 的 processor 期望 `<|vision_start|><|image_pad|><|vision_end|>` 格式。processor 只有在看到这个格式时才会将 `<|image_pad|>` 扩展为正确数量的 pad tokens。

**解决**：在 hidden states 生成前进行替换：
```python
text = text.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
```

processor 会自动根据图片实际尺寸将一个 `<|image_pad|>` 扩展为 N 个（N 由 patch 数量决定）。

### 9.8 `env.sh` 变量名冲突

**现象**：`prepare_hidden_states.sh` 中的 `SCRIPT_DIR` 被 `env.sh` 的同名变量覆盖，导致路径错误。

**解决**：`env.sh` 中使用 `_ENV_SCRIPT_DIR`（带下划线前缀的内部变量名），使用后 `unset`。

---

## 10. 面试高频问答

### Q1: 投机采样和蒸馏有什么区别？

| | 投机采样 | 知识蒸馏 |
|---|---------|---------|
| 目标 | 加速推理，**不改变输出分布** | 压缩模型，允许质量损失 |
| 质量保证 | **精确等价**（数学证明） | 近似（由 KL 散度衡量） |
| 小模型用途 | 运行时辅助（草稿） | 替代大模型 |
| 训练目标 | 提高 acceptance rate | 最小化 teacher-student 差距 |

### Q2: 为什么不用 Medusa/Lookahead 等方法？

| 方法 | 机制 | 优点 | 缺点 |
|------|------|------|------|
| Medusa | 多个 lm_head 并行预测 | 无需额外模型 | 只用最后一层特征，准确率有限 |
| Lookahead | N-gram 缓存 | 零训练成本 | 依赖 N-gram 重复，对新任务效果差 |
| EAGLE-3 | Feature-level draft + TTT | 最高 acceptance rate | 需要训练 draft 模型 |

EAGLE-3 在论文中实验结果：
- MT-bench 上 3.00-5.60x 加速
- HumanEval 上平均接受长度 5+ tokens

### Q3: 如果我换一个目标模型（比如 Llama-4），需要改什么？

1. **Draft Config**：修改 `hidden_size`、`vocab_size`、`rope_scaling` 等匹配新模型
2. **数据转换**：适配新模型的 chat template（不再是 `<|im_start|>` 格式）
3. **Hidden States 生成**：如果是纯文本模型，可以直接用 SpecForge 原生流程
4. **SGLang 支持**：确保 SGLang 的对应模型实现有 `set_eagle3_layers_to_capture` 方法
5. **训练脚本**：基本不用改（通用的 `train_eagle3.py`）

### Q4: hidden states 为什么要从 3 个层提取？

EAGLE-3 论文的消融实验表明：
- **只用最后一层**：acceptance rate ~65%
- **加上 3 个 aux 层**：acceptance rate ~75%（+10%）

直觉解释：
- 浅层（layer 2）：捕获词法和语法 pattern，有助于预测高频词和格式
- 中层（layer 18）：捕获语义信息，帮助预测内容
- 深层（layer 33）：接近输出的表征，补充最后一层可能丢失的信息

### Q5: 你的 loss mask 实现有什么缺陷？能想到更鲁棒的方案吗？

**当前实现的局限**：
- 硬编码了 `<|im_start|>assistant\n` 的 token 三元组匹配
- 如果 chat template 变化（如 thinking tokens `<|im_start|>think\n`），需要修改代码
- 不支持 multi-turn 中部分 assistant turn 的选择性训练

**更鲁棒的方案**：
- 使用 SpecForge 的 `chat_template` 机制自动识别 assistant spans
- 或者在数据转换阶段就预计算好 loss_mask 并存入 JSONL

### Q6: 离线训练的 Step 2 为什么不需要图片？

离线训练的 Step 2 (`train_eagle3.py` offline mode) 做的事情：

1. 加载预生成的 `.ckpt` 文件（已包含带图片信息的 hidden states）
2. 只加载 `TargetHead`（lm_head 权重），用于计算 target logits
3. 训练 draft 模型

**关键洞察**：hidden states 已经编码了图片理解的结果。Step 1 在生成 hidden states 时已经将图片通过 vision encoder 处理并融入了 hidden states。Step 2 只需要这些 hidden states 即可训练，不需要重新处理图片。

### Q7: 这个项目的工程复杂度在哪里？

1. **跨框架集成**：需要同时理解 transformers、SpecForge、SGLang 三个框架的内部实现
2. **多模态适配**：SpecForge 的 VLM 支持不完整（硬编码 model_type、不传 pixel_values），需要深入阅读源码找到问题根因
3. **环境工程**：H200 + CUDA 12.x + Python 3.11 + flash-attn + GCC 版本等兼容性问题链条很长
4. **数据流一致性**：从 LLaMA-Factory JSON → JSONL → image token 替换 → processor 扩展 → model forward → hidden states → .ckpt，每一步的数据格式都要严格对齐

### Q8: 如果数据量从 15K 增长到 100K，你会怎么优化 hidden states 生成？

当前：单 GPU 顺序处理，~30 秒/样本，15K 样本需要 ~5 天。

优化方案（按优先级）：
1. **多 GPU 并行**：每个 GPU 处理不同的数据分片（SpecForge 原生支持 DP 并行）
2. **Batch 处理**：当前 batch_size=1，对于相似尺寸的图片可以 batch 处理（需要 padding）
3. **动态图片分辨率**：根据文本长度动态调整 `max_pixels`，避免图片 token 浪费
4. **增量生成**：用 `--resume` 跳过已生成的文件，支持中断恢复
5. **FP8 量化**：用 FP8 量化的 target 模型加速前向传播（需要解决 GCC 版本问题）

### Q9: M-RoPE 是什么？为什么 draft 模型也需要？

M-RoPE（Multi-resolution Rotary Position Embedding）是 Qwen3-VL 的位置编码方案。

**标准 RoPE**：每个 token 有一个标量位置 id。
**M-RoPE**：每个 token 有三个位置 id — (temporal, height, width)。

```
mrope_section: [24, 20, 20]
# 128 维 head_dim 被分为 3 段:
# - 前 24×2=48 维 用 temporal 位置编码
# - 中 20×2=40 维 用 height 位置编码
# - 后 20×2=40 维 用 width 位置编码
```

**为什么 draft 也需要**：draft 模型的 attention 层需要计算与 target 模型一致的位置编码。如果 draft 用标准 RoPE 而 target 用 M-RoPE，两者的注意力模式不一致，draft 的预测质量会下降。

> **刁钻追问**: *文本 token 的 temporal/height/width 位置是怎么算的？*
>
> 对于纯文本 token，三个维度的位置 id 相同（都等于文本位置）。对于图片 token，temporal=图片帧号，height=patch 行号，width=patch 列号。`model.get_rope_index()` 负责计算这些 3D 位置。

### Q10: 你如何验证修改的正确性？

1. **单样本端到端测试**：用 3 个样本跑完整 hidden states 生成流程，验证：
   - 输出格式正确（4 个字段，shape 匹配）
   - loss_mask 正确标记了 assistant 区间（decode 验证）
   - hidden_state 维度 = `(1, seq_len, 4096)`
   - aux_hidden_state 维度 = `(1, seq_len, 12288)` = 3 × 4096
   - 无 NaN 值

2. **API 兼容性验证**：
   ```python
   # 验证 Qwen3-VL 有 QwenVLOnlineEagle3Model 需要的所有方法
   assert hasattr(model, 'get_image_features')
   assert hasattr(model.model, 'get_rope_index')
   assert hasattr(model.model.config, 'image_token_id')
   ```

3. **Token 数量验证**：
   - 未限制 `max_pixels` 时：5409 tokens（超出 4096）
   - 限制后：1533 tokens（安全）
   - image_pad tokens 数量与 `pixel_values` patches 数量一致

---

## 附录 A: 关键数值速查

| 项目 | 值 | 来源 |
|------|-----|------|
| Qwen3-VL-8B hidden_size | 4096 | config.json |
| Qwen3-VL-8B num_hidden_layers | 36 | text_config |
| Qwen3-VL-8B vocab_size | 151936 | config.json |
| Draft model layers | 1 | draft_model_config.json |
| Draft vocab_size | 32000 | draft_model_config.json |
| Aux layer ids | [2, 18, 33] | 计算: [2, 36//2, 36-3] |
| `<\|im_start\|>` token id | 151644 | tokenizer |
| `<\|im_end\|>` token id | 151645 | tokenizer |
| `<\|image_pad\|>` token id | 151655 | tokenizer |
| "assistant" token id | 77091 | tokenizer |
| "\n" token id | 198 | tokenizer |
| patch_size | 16 | image_processor |
| merge_size | 2 | image_processor |
| mrope_section | [24, 20, 20] | config.json |
| Hidden states 生成速度 | ~30 秒/样本 | 实测 (H200, BF16) |

## 附录 B: 项目技术栈

| 组件 | 版本/工具 | 用途 |
|------|----------|------|
| Python | 3.11 | 运行时 |
| PyTorch | ≥2.0 | 训练 + 推理 |
| transformers | ≥4.45 | 模型加载 |
| flash-attn | 最新 | 高效 attention |
| SpecForge | 0.2.0 (modified) | EAGLE-3 训练框架 |
| SGLang | 最新 (modified) | 推理服务 |
| vLLM | 最新 | 推理服务(备选) |
| uv | 最新 | 包管理 + 虚拟环境 |
| GPU | NVIDIA H200 | Hopper 架构, 141GB HBM3e |
| CUDA arch | 9.0 | Hopper |

## 附录 C: 完整修改文件清单

| 文件 | 修改类型 | 说明 |
|------|---------|------|
| `scripts/train/prepare_vlm_hidden_states.py` | **新建** | 自定义 VLM hidden states 生成 |
| `scripts/train/train_offline.sh` | 修改 | Step 1 改用自定义 VLM 脚本 |
| `third_party/specforge/scripts/prepare_hidden_states.py` | 修改 | 扩展 VLM 类型支持集合 |
| `third_party/specforge/scripts/train_eagle3.py` | 修改 | 扩展 VLM 类型支持集合 |
| `.venv/.../sglang/srt/models/qwen3_vl.py` | 修改 | 添加 EAGLE-3 hook 方法 |
| `configs/draft_model_config.json` | 已有 | target_model_type=qwen3_vl |
| `scripts/env.sh` | 修改 | 变量名冲突修复 |
| `scripts/train/prepare_hidden_states.sh` | 修改 | chat_template + 模型路径 |
