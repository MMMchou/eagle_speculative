#!/usr/bin/env python3
"""
Custom VLM hidden states generation for EAGLE-3 training.

Loads a Qwen3-VL model via transformers, processes each sample with its
actual image through the vision encoder, producing accurate hidden states
for offline EAGLE-3 draft model training.

Output format: SpecForge DataPoint (.ckpt) files compatible with
build_offline_eagle3_dataset() in SpecForge's offline training pipeline.

Usage:
    python scripts/train/prepare_vlm_hidden_states.py \
        --target-model-path /path/to/qwen3-vl \
        --data-path ./cache/dataset/train.jsonl \
        --output-path ./cache/hidden_states/qwen3_vl
"""

import argparse
import gc
import json
import os
from dataclasses import asdict, dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import torch
from PIL import Image
from tqdm import tqdm


@dataclass
class DataPoint:
    """Must match SpecForge's DataPoint for offline training compatibility."""
    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    hidden_state: torch.Tensor
    aux_hidden_state: Optional[torch.Tensor] = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate VLM hidden states for EAGLE-3 offline training"
    )
    parser.add_argument("--target-model-path", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--file-group-size", type=int, default=2000)
    parser.add_argument("--num-io-threads", type=int, default=8)
    parser.add_argument(
        "--aux-layers", type=str, default=None,
        help="Comma-separated layer indices for aux hidden states (e.g. '2,16,33'). "
             "Default: [2, num_layers//2, num_layers-3]",
    )
    parser.add_argument(
        "--image-placeholder", type=str, default="<image>",
        help="Placeholder token for images in preformatted text",
    )
    parser.add_argument(
        "--max-pixels", type=int, default=1024 * 28 * 28,
        help="Max pixels per image (controls image token count). "
             "Default 1024*28*28 ≈ 800K pixels → ~744 image tokens",
    )
    parser.add_argument(
        "--min-pixels", type=int, default=256 * 28 * 28,
        help="Min pixels per image. Default 256*28*28 ≈ 200K pixels",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip samples whose output files already exist",
    )
    return parser.parse_args()


def load_jsonl(path: str) -> List[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def replace_image_placeholder(text: str, placeholder: str, qwen_image_token: str) -> str:
    """Replace custom image placeholders with Qwen VL image tokens.

    The Qwen processor expects <|vision_start|><|image_pad|><|vision_end|> and
    will expand the pad tokens to the correct count during processing.
    """
    return text.replace(placeholder, qwen_image_token)


def build_loss_mask_from_ids(
    input_ids: torch.Tensor,
    im_start_id: int,
    assistant_token_id: int,
    newline_token_id: int,
    im_end_id: int,
) -> torch.Tensor:
    """Build loss mask: 1 for assistant response tokens, 0 for everything else.

    Pattern: <|im_start|>(assistant)(\\n) content... <|im_end|>
    Marks 'content...' tokens as 1.
    """
    ids = input_ids.tolist()
    seq_len = len(ids)
    loss_mask = torch.zeros(seq_len, dtype=torch.float32)

    i = 0
    while i < seq_len - 2:
        if (
            ids[i] == im_start_id
            and ids[i + 1] == assistant_token_id
            and ids[i + 2] == newline_token_id
        ):
            j = i + 3
            while j < seq_len and ids[j] != im_end_id:
                loss_mask[j] = 1.0
                j += 1
            i = j + 1
        else:
            i += 1

    return loss_mask


def get_output_file(output_path: str, idx: int, file_group_size: int) -> str:
    group_start = (idx // file_group_size) * file_group_size
    subdir = f"rows_{group_start}-{group_start + file_group_size}"
    return os.path.join(output_path, subdir, f"data_{idx}.ckpt")


def main():
    args = parse_args()

    print("=" * 60)
    print("VLM Hidden States Generation for EAGLE-3")
    print("=" * 60)
    print(f"Target model:  {args.target_model_path}")
    print(f"Data path:     {args.data_path}")
    print(f"Output path:   {args.output_path}")
    print(f"Max length:    {args.max_length}")
    print()

    # ── Load data ──
    print("Loading dataset...")
    records = load_jsonl(args.data_path)
    print(f"  {len(records)} samples loaded")

    # ── Load model & processor ──
    print("Loading model and processor...")
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.target_model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).eval().cuda()

    processor = AutoProcessor.from_pretrained(
        args.target_model_path,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
    )
    tokenizer = processor.tokenizer

    # Special token IDs for loss mask construction
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant_token_id = tokenizer.encode("assistant", add_special_tokens=False)[0]
    newline_token_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    print(f"  <|im_start|>={im_start_id}, <|im_end|>={im_end_id}, "
          f"assistant={assistant_token_id}, \\n={newline_token_id}")

    # Qwen VL image token format
    qwen_image_token = "<|vision_start|><|image_pad|><|vision_end|>"

    # Qwen3-VL has a nested config: num_hidden_layers is in text_config
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "num_hidden_layers"):
        num_layers = model.config.text_config.num_hidden_layers
    else:
        num_layers = model.config.num_hidden_layers
    if args.aux_layers:
        aux_layer_ids = [int(x) for x in args.aux_layers.split(",")]
    else:
        aux_layer_ids = [2, num_layers // 2, num_layers - 3]
    print(f"  num_hidden_layers = {num_layers}")
    print(f"  aux_layer_ids = {aux_layer_ids}")
    print()

    # ── Prepare output directories ──
    os.makedirs(args.output_path, exist_ok=True)
    for group_start in range(0, len(records), args.file_group_size):
        subdir = f"rows_{group_start}-{group_start + args.file_group_size}"
        os.makedirs(os.path.join(args.output_path, subdir), exist_ok=True)

    # ── Async I/O for saving ──
    io_executor = ThreadPoolExecutor(max_workers=args.num_io_threads)
    pending_futures: list = []

    def save_async(data_point: DataPoint, output_file: str):
        def _save():
            if data_point.hidden_state is not None and torch.any(
                torch.isnan(data_point.hidden_state)
            ):
                print(f"  Warning: NaN in hidden_state for {output_file}, skipping")
                return
            torch.save(asdict(data_point), output_file)

        pending_futures.append(io_executor.submit(_save))
        # Backpressure: wait for oldest if queue is full
        if len(pending_futures) >= 50:
            done = [f for f in pending_futures if f.done()]
            for f in done:
                f.result()
                pending_futures.remove(f)

    # ── Process samples ──
    skipped = 0
    processed = 0
    errors = 0
    progress = tqdm(range(len(records)), desc="Generating hidden states")

    for idx in progress:
        rec = records[idx]
        output_file = get_output_file(args.output_path, idx, args.file_group_size)

        if args.resume and os.path.exists(output_file):
            skipped += 1
            progress.set_postfix(p=processed, s=skipped, e=errors)
            continue

        try:
            text = rec["text"]
            image_paths = rec.get("images", [])

            # Replace <image> placeholders with Qwen VL tokens
            text_for_proc = replace_image_placeholder(
                text, args.image_placeholder, qwen_image_token
            )

            # Load images
            images = []
            for img_path in image_paths:
                try:
                    images.append(Image.open(img_path).convert("RGB"))
                except Exception as e:
                    print(f"\n  Warning: Cannot load image {img_path}: {e}")
                    images.append(Image.new("RGB", (224, 224), (128, 128, 128)))

            # Use the processor to create model inputs
            # The processor handles:
            # - Tokenization with correct image pad token expansion
            # - Image processing (resize, normalize, patch extraction)
            # - image_grid_thw computation
            if images:
                inputs = processor(
                    text=[text_for_proc],
                    images=images,
                    return_tensors="pt",
                    padding=False,
                )
            else:
                inputs = processor(
                    text=[text_for_proc],
                    return_tensors="pt",
                    padding=False,
                )

            input_ids = inputs.input_ids[0]

            # Truncate if needed
            if input_ids.shape[0] > args.max_length:
                input_ids = input_ids[: args.max_length]
                if "pixel_values" in inputs:
                    # Cannot simply truncate VLM inputs with images
                    # Skip this sample instead
                    print(f"\n  Warning: Sample {idx} exceeds max_length ({input_ids.shape[0]}), skipping")
                    errors += 1
                    continue

            # Build loss mask
            loss_mask = build_loss_mask_from_ids(
                input_ids, im_start_id, assistant_token_id, newline_token_id, im_end_id
            )

            # Forward pass
            with torch.no_grad():
                model_inputs = {
                    "input_ids": input_ids.unsqueeze(0).cuda(),
                    "attention_mask": torch.ones(1, input_ids.shape[0], device="cuda"),
                    "output_hidden_states": True,
                    "use_cache": False,
                }
                if "pixel_values" in inputs:
                    model_inputs["pixel_values"] = inputs.pixel_values.to(
                        model.device, model.dtype
                    )
                    model_inputs["image_grid_thw"] = inputs.image_grid_thw.to(
                        model.device
                    )

                outputs = model(**model_inputs)

            # Extract hidden states
            # outputs.hidden_states: tuple of (num_layers + 1) tensors
            # Index 0 = embedding layer output, index i = output of decoder layer i
            all_hidden = outputs.hidden_states
            last_hidden = all_hidden[-1]  # (1, seq_len, hidden_size)

            aux_states = []
            for layer_id in aux_layer_ids:
                layer_idx = layer_id + 1  # +1 because index 0 is embedding
                if layer_idx < len(all_hidden):
                    aux_states.append(all_hidden[layer_idx])
                else:
                    print(f"\n  Warning: Layer {layer_id} out of range")
                    aux_states.append(all_hidden[-1])

            # (1, seq_len, num_aux_layers * hidden_size)
            aux_hidden = torch.cat(aux_states, dim=-1)

            data_point = DataPoint(
                input_ids=input_ids.cpu(),
                loss_mask=loss_mask.cpu(),
                hidden_state=last_hidden.cpu().to(torch.float16),
                aux_hidden_state=aux_hidden.cpu().to(torch.float16),
            )

            save_async(data_point, output_file)
            processed += 1

            del outputs, all_hidden, last_hidden, aux_hidden, model_inputs, inputs
            if idx % 10 == 0:
                torch.cuda.empty_cache()
                gc.collect()

        except Exception as e:
            errors += 1
            print(f"\n  Error processing sample {idx}: {e}")
            import traceback
            traceback.print_exc()

        progress.set_postfix(p=processed, s=skipped, e=errors)

    # Wait for all I/O
    print("\nWaiting for I/O to complete...")
    for f in tqdm(pending_futures, desc="Finalizing writes"):
        f.result()
    io_executor.shutdown(wait=True)

    print(f"\nDone! Processed: {processed}, Skipped: {skipped}, Errors: {errors}")
    print(f"Hidden states saved to: {args.output_path}")


if __name__ == "__main__":
    main()
