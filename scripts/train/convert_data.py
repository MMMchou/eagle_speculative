#!/usr/bin/env python3
"""
数据转换 CLI: 将 LLaMA-Factory JSON / verl Parquet / Excel 转换为 SpecForge JSONL.

用法:
  # 转换 LLaMA-Factory JSON (默认路径)
  python scripts/train/convert_data.py

  # 指定输入文件
  python scripts/train/convert_data.py \
      --inputs file1.json file2.parquet \
      --output ./cache/dataset/train.jsonl

  # 转换 Excel
  python scripts/train/convert_data.py \
      --inputs data.xlsx \
      --output ./cache/dataset/train.jsonl \
      --excel-prompt-col prompt --excel-response-col response
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from eagle_spec.data_converter import convert_to_specforge_jsonl

DEFAULT_DATA_DIR = "/root/epfs/zhouzhihan/RL/datasets/v20260107/v20260107"
DEFAULT_TRAIN_INPUTS = [
    f"{DEFAULT_DATA_DIR}/llama-factory/cat_260107_train_736_epv5_aug_7360__#doc_category_v2#_train.json",
    f"{DEFAULT_DATA_DIR}/llama-factory/ext_260107_train_736_epv5_aug_7360__#info_extract#_train.json",
]
DEFAULT_TEST_INPUT = f"{DEFAULT_DATA_DIR}/verl/cat&ext_260107_test_199_epv5__#info_extract#_val.parquet"


def main():
    parser = argparse.ArgumentParser(description="Convert multimodal data to SpecForge JSONL")
    parser.add_argument("--inputs", nargs="+", default=None,
                        help="Input file paths (JSON/Parquet/Excel). Default: RL project augmented data")
    parser.add_argument("--output", default="./cache/dataset/train.jsonl",
                        help="Output JSONL path (default: ./cache/dataset/train.jsonl)")
    parser.add_argument("--test-input", default=None,
                        help="Test set input path. Default: RL project val parquet")
    parser.add_argument("--test-output", default="./cache/dataset/test.jsonl",
                        help="Test set output JSONL path")
    parser.add_argument("--excel-prompt-col", default="prompt")
    parser.add_argument("--excel-response-col", default="response")
    parser.add_argument("--excel-image-col", default="image")
    parser.add_argument("--excel-image-base-dir", default="")
    args = parser.parse_args()

    excel_kwargs = {
        "prompt_col": args.excel_prompt_col,
        "response_col": args.excel_response_col,
        "image_col": args.excel_image_col,
        "image_base_dir": args.excel_image_base_dir,
    }

    inputs = args.inputs or DEFAULT_TRAIN_INPUTS
    print(f"=== Converting training data ({len(inputs)} files) ===")
    for p in inputs:
        print(f"  -> {p}")
    n_train = convert_to_specforge_jsonl(inputs, args.output, excel_kwargs=excel_kwargs)

    test_input = args.test_input or DEFAULT_TEST_INPUT
    if Path(test_input).exists():
        print(f"\n=== Converting test data ===")
        print(f"  -> {test_input}")
        n_test = convert_to_specforge_jsonl([test_input], args.test_output, excel_kwargs=excel_kwargs)
        print(f"\nDone: {n_train} train + {n_test} test records")
    else:
        print(f"\nDone: {n_train} train records (test input not found: {test_input})")


if __name__ == "__main__":
    main()
