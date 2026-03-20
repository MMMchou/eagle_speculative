#!/usr/bin/env python3
"""
检查点转换工具: SpecForge <-> speculators (vLLM) 格式.

用法:
  # SpecForge -> speculators 格式 (用于 vLLM)
  python scripts/utils/convert_checkpoint.py \
      --input ./outputs/qwen3_vl_eagle3 \
      --output ./outputs/qwen3_vl_eagle3_speculators \
      --format speculators

  # 从 HuggingFace 下载社区 draft 模型
  python scripts/utils/convert_checkpoint.py \
      --download AQ-MedAI/Qwen3-VL-8B-Instruct-eagle3 \
      --output ./outputs/community_eagle3
"""

import argparse
import json
import os
import shutil
from pathlib import Path


def download_from_hf(repo_id: str, output_dir: str):
    """从 HuggingFace 下载 draft 模型."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
        return

    print(f"Downloading {repo_id} -> {output_dir}")
    snapshot_download(repo_id=repo_id, local_dir=output_dir)
    print(f"Done! Model saved to {output_dir}")


def convert_to_speculators(input_dir: str, output_dir: str):
    """将 SpecForge 格式转换为 speculators 格式 (vLLM 自动检测)."""
    os.makedirs(output_dir, exist_ok=True)

    config_path = os.path.join(input_dir, "config.json")
    if not os.path.exists(config_path):
        print(f"ERROR: config.json not found in {input_dir}")
        return

    with open(config_path) as f:
        config = json.load(f)

    speculators_config = {
        **config,
        "speculator_type": "eagle3",
    }

    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(speculators_config, f, indent=2)

    for fname in os.listdir(input_dir):
        if fname.endswith(".safetensors") or fname.endswith(".bin"):
            src = os.path.join(input_dir, fname)
            dst = os.path.join(output_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                print(f"  Copied: {fname}")

    print(f"Converted to speculators format: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Checkpoint conversion utility")
    parser.add_argument("--input", help="Input checkpoint directory")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--format", choices=["speculators"], default="speculators",
                        help="Target format")
    parser.add_argument("--download", help="HuggingFace repo ID to download")
    args = parser.parse_args()

    if args.download:
        download_from_hf(args.download, args.output)
    elif args.input:
        if args.format == "speculators":
            convert_to_speculators(args.input, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
