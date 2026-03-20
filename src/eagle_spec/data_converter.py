"""
多格式数据转换: LLaMA-Factory JSON / verl Parquet / Excel -> SpecForge JSONL

SpecForge 支持两种 JSONL 格式:
  1. conversation 格式: {"id": "...", "conversations": [{"role": "user", "content": "..."}, ...]}
  2. pre-formatted text 格式: {"id": "...", "text": "<|im_start|>user\n...<|im_end|>\n..."}

对于 VL 多模态数据, 使用 pre-formatted text 格式, 图片路径在单独字段中保留.
"""

import json
import os
import uuid
from pathlib import Path
from typing import Iterator

import pandas as pd


def _make_id() -> str:
    return uuid.uuid4().hex[:12]


def _format_qwen_chat(messages: list[dict], images: list[str] | None = None) -> str:
    """将 messages 列表格式化为 Qwen chat template 文本."""
    parts = []
    img_idx = 0
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>")
        elif role == "user":
            if images and img_idx < len(images):
                if "<image>" not in content:
                    content = content + "\n<image>"
                img_idx += 1
            parts.append(f"<|im_start|>user\n{content}<|im_end|>")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
    return "\n".join(parts)


def iter_llamafactory_json(path: str) -> Iterator[dict]:
    """解析 LLaMA-Factory ShareGPT 格式 JSON.

    Input format: [{"messages": [...], "images": [...]}, ...]
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data:
        messages = item.get("messages", [])
        images = item.get("images", [])
        if not messages:
            continue

        if isinstance(images, list):
            images = [img if isinstance(img, str) else img.get("image", "") for img in images]
        else:
            images = []

        text = _format_qwen_chat(messages, images)
        yield {
            "id": _make_id(),
            "text": text,
            "images": images,
        }


def iter_verl_parquet(path: str) -> Iterator[dict]:
    """解析 verl 格式 Parquet.

    Columns: prompt, images, data_source, reward_model, extra_info, messages
    """
    df = pd.read_parquet(path)
    for _, row in df.iterrows():
        messages_raw = row.get("messages")
        if messages_raw is None:
            continue

        if hasattr(messages_raw, "tolist"):
            messages = messages_raw.tolist()
        elif isinstance(messages_raw, (list, tuple)):
            messages = list(messages_raw)
        else:
            continue

        msgs = []
        for m in messages:
            if isinstance(m, dict):
                msgs.append({"role": m.get("role", "user"), "content": m.get("content", "")})

        images_raw = row.get("images")
        images = []
        if images_raw is not None:
            if hasattr(images_raw, "tolist"):
                images_raw = images_raw.tolist()
            if isinstance(images_raw, (list, tuple)):
                for img in images_raw:
                    if isinstance(img, str):
                        images.append(img)
                    elif isinstance(img, dict):
                        images.append(img.get("image", ""))

        text = _format_qwen_chat(msgs, images)
        yield {
            "id": _make_id(),
            "text": text,
            "images": images,
        }


def iter_excel(path: str, prompt_col: str = "prompt", response_col: str = "response",
               image_col: str = "image", image_base_dir: str = "") -> Iterator[dict]:
    """解析 Excel 文件."""
    df = pd.read_excel(path)
    for _, row in df.iterrows():
        user_content = str(row.get(prompt_col, "")) if pd.notna(row.get(prompt_col)) else ""
        if not user_content.strip():
            continue

        assistant_content = ""
        if response_col in df.columns and pd.notna(row.get(response_col)):
            assistant_content = str(row[response_col])

        images = []
        if image_col in df.columns and pd.notna(row.get(image_col)):
            for p in str(row[image_col]).replace(";", ",").split(","):
                p = p.strip()
                if p:
                    if not os.path.isabs(p) and image_base_dir:
                        p = os.path.join(image_base_dir, p)
                    images.append(p)

        messages = [
            {"role": "user", "content": user_content},
        ]
        if assistant_content:
            messages.append({"role": "assistant", "content": assistant_content})

        text = _format_qwen_chat(messages, images)
        yield {
            "id": _make_id(),
            "text": text,
            "images": images,
        }


def convert_to_specforge_jsonl(
    input_paths: list[str],
    output_path: str,
    *,
    excel_kwargs: dict | None = None,
) -> int:
    """将多个输入文件转换为 SpecForge JSONL 格式.

    Returns:
        写入的记录总数.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    count = 0

    with open(output_path, "w", encoding="utf-8") as fout:
        for path in input_paths:
            ext = Path(path).suffix.lower()
            if ext == ".json":
                records = iter_llamafactory_json(path)
            elif ext in (".parquet", ".pq"):
                records = iter_verl_parquet(path)
            elif ext in (".xlsx", ".xls"):
                kwargs = excel_kwargs or {}
                records = iter_excel(path, **kwargs)
            else:
                print(f"  [SKIP] Unsupported format: {path}")
                continue

            print(f"  Processing: {path}")
            for rec in records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1

    print(f"  Total records written: {count} -> {output_path}")
    return count
