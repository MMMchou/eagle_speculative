#!/usr/bin/env python3
"""
EAGLE-3 基准测试: 对比 baseline 和投机解码的推理性能.

指标:
  - TTFT (Time To First Token)
  - TPOT (Time Per Output Token)
  - E2E Latency
  - Throughput (tokens/s)
  - Acceptance Length (仅投机解码)

用法:
  # 测试单个请求延迟
  python scripts/inference/benchmark.py --port 30000

  # 批量吞吐量测试
  python scripts/inference/benchmark.py --port 30000 --num-requests 50 --parallel 8

  # 使用测试集数据
  python scripts/inference/benchmark.py --port 30000 --data-path ./cache/dataset/test.jsonl

  # 对比模式 (baseline vs eagle3)
  python scripts/inference/benchmark.py --port 30000 --compare --baseline-port 30001
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp


async def send_request(
    session: aiohttp.ClientSession,
    url: str,
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    image_url: str | None = None,
) -> dict:
    """发送单个请求并记录延迟."""
    messages = []
    if image_url:
        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ],
        })
    else:
        messages.append({"role": "user", "content": prompt})

    payload = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }

    start = time.perf_counter()
    first_token_time = None
    output_tokens = 0
    full_response = ""

    try:
        async with session.post(f"{url}/v1/chat/completions", json=payload) as resp:
            async for line in resp.content:
                line = line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        output_tokens += 1
                        full_response += content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
    except Exception as e:
        return {"error": str(e), "output_tokens": 0}

    end = time.perf_counter()
    ttft = (first_token_time - start) if first_token_time else None
    e2e = end - start
    tpot = ((end - first_token_time) / max(output_tokens - 1, 1)) if first_token_time and output_tokens > 1 else None

    return {
        "ttft_ms": ttft * 1000 if ttft else None,
        "tpot_ms": tpot * 1000 if tpot else None,
        "e2e_ms": e2e * 1000,
        "output_tokens": output_tokens,
        "throughput_tps": output_tokens / e2e if e2e > 0 else 0,
    }


async def run_benchmark(
    url: str,
    prompts: list[dict],
    max_tokens: int,
    parallel: int,
    temperature: float,
) -> list[dict]:
    """并发执行多个请求."""
    sem = asyncio.Semaphore(parallel)
    results = []

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        async def bounded_request(p):
            async with sem:
                return await send_request(
                    session, url,
                    prompt=p.get("text", p.get("prompt", "Hello")),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    image_url=p.get("image_url"),
                )

        tasks = [bounded_request(p) for p in prompts]
        results = await asyncio.gather(*tasks)

    return list(results)


def load_prompts(data_path: str | None, num_requests: int) -> list[dict]:
    """加载测试 prompts."""
    if data_path and Path(data_path).exists():
        prompts = []
        with open(data_path, "r") as f:
            for line in f:
                item = json.loads(line.strip())
                prompts.append({"text": item.get("text", "")[:2000]})
                if len(prompts) >= num_requests:
                    break
        return prompts

    default_prompts = [
        {"text": "请详细描述图片中的内容，包括所有文字信息。"},
        {"text": "Extract all structured information from this document."},
        {"text": "这张图片中包含哪些关键字段？请以JSON格式输出。"},
        {"text": "Summarize the key information in this image."},
        {"text": "请识别图片中的所有数字和金额信息。"},
    ]
    return (default_prompts * ((num_requests // len(default_prompts)) + 1))[:num_requests]


def print_report(results: list[dict], label: str = ""):
    """打印性能报告."""
    valid = [r for r in results if "error" not in r and r.get("output_tokens", 0) > 0]
    if not valid:
        print(f"  [{label}] No valid results!")
        return

    ttfts = [r["ttft_ms"] for r in valid if r.get("ttft_ms") is not None]
    tpots = [r["tpot_ms"] for r in valid if r.get("tpot_ms") is not None]
    e2es = [r["e2e_ms"] for r in valid]
    throughputs = [r["throughput_tps"] for r in valid]
    total_tokens = sum(r["output_tokens"] for r in valid)
    total_time = sum(r["e2e_ms"] for r in valid) / 1000

    def stats(arr):
        if not arr:
            return "N/A"
        arr.sort()
        avg = sum(arr) / len(arr)
        p50 = arr[len(arr) // 2]
        p99 = arr[int(len(arr) * 0.99)]
        return f"avg={avg:.2f}  p50={p50:.2f}  p99={p99:.2f}"

    print(f"\n{'=' * 60}")
    print(f"  {label or 'Benchmark Report'}")
    print(f"{'=' * 60}")
    print(f"  Requests:     {len(valid)} / {len(results)}")
    print(f"  Total tokens: {total_tokens}")
    print(f"  TTFT (ms):    {stats(ttfts)}")
    print(f"  TPOT (ms):    {stats(tpots)}")
    print(f"  E2E  (ms):    {stats(e2es)}")
    print(f"  Throughput:   {stats(throughputs)} tok/s per request")
    if total_time > 0:
        print(f"  Aggregate:    {total_tokens / total_time:.2f} tok/s total")
    print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(description="EAGLE-3 Benchmark")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--num-requests", type=int, default=20)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--data-path", default=None, help="JSONL file with test prompts")
    parser.add_argument("--compare", action="store_true", help="Compare with baseline")
    parser.add_argument("--baseline-port", type=int, default=30001)
    parser.add_argument("--output", default=None, help="Save results to JSON file")
    args = parser.parse_args()

    prompts = load_prompts(args.data_path, args.num_requests)
    url = f"http://{args.host}:{args.port}"

    print(f"Running benchmark: {len(prompts)} requests, parallel={args.parallel}")
    print(f"Server: {url}")

    results = asyncio.run(run_benchmark(url, prompts, args.max_tokens, args.parallel, args.temperature))
    print_report(results, label=f"EAGLE-3 (port {args.port})")

    all_results = {"eagle3": results}

    if args.compare:
        baseline_url = f"http://{args.host}:{args.baseline_port}"
        print(f"\nRunning baseline: {baseline_url}")
        baseline_results = asyncio.run(
            run_benchmark(baseline_url, prompts, args.max_tokens, args.parallel, args.temperature)
        )
        print_report(baseline_results, label=f"Baseline (port {args.baseline_port})")
        all_results["baseline"] = baseline_results

        eagle_valid = [r for r in results if "error" not in r and r.get("output_tokens", 0) > 0]
        base_valid = [r for r in baseline_results if "error" not in r and r.get("output_tokens", 0) > 0]
        if eagle_valid and base_valid:
            eagle_avg_tps = sum(r["throughput_tps"] for r in eagle_valid) / len(eagle_valid)
            base_avg_tps = sum(r["throughput_tps"] for r in base_valid) / len(base_valid)
            if base_avg_tps > 0:
                print(f"  Speedup: {eagle_avg_tps / base_avg_tps:.2f}x")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
