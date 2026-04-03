#!/usr/bin/env python3
"""
LLM Inference Benchmarking Suite for Ollama

Measures:
- Tokens per second (throughput)
- Time to first token (latency)
- Total generation time
- VRAM usage

Usage:
    python benchmark.py [--model MODEL] [--runs N]
"""

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from statistics import mean, stdev

import requests


@dataclass
class BenchmarkResult:
    """Single benchmark run result."""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    time_to_first_token_ms: float
    total_time_ms: float
    tokens_per_second: float


def get_gpu_memory() -> dict:
    """Get current GPU memory usage via nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        used, total = map(int, result.stdout.strip().split(", "))
        return {"used_mb": used, "total_mb": total, "percent": round(used / total * 100, 1)}
    except Exception as e:
        return {"error": str(e)}


def run_single_benchmark(
    model: str,
    prompt: str,
    base_url: str = "http://localhost:11434",
    think: bool = True,
) -> BenchmarkResult:
    """
    Run a single benchmark against Ollama API.

    Uses the /api/generate endpoint with streaming to measure TTFT.

    Args:
        model: Model name
        prompt: Input prompt
        base_url: Ollama server URL
        think: Enable/disable thinking mode (Qwen 3.5 feature)
    """
    url = f"{base_url}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,  # Need streaming to measure TTFT
        "think": think,  # Control thinking mode
    }

    start_time = time.perf_counter()
    first_token_time = None
    completion_tokens = 0

    # Make streaming request
    response = requests.post(url, json=payload, stream=True)
    response.raise_for_status()

    for line in response.iter_lines():
        if line:
            data = json.loads(line)

            # Record time to first token
            if first_token_time is None and data.get("response"):
                first_token_time = time.perf_counter()

            # Count tokens (each streamed response is ~1 token)
            if data.get("response"):
                completion_tokens += 1

            # Check if done
            if data.get("done"):
                break

    end_time = time.perf_counter()

    # Calculate metrics
    total_time_ms = (end_time - start_time) * 1000
    ttft_ms = (first_token_time - start_time) * 1000 if first_token_time else total_time_ms

    # Estimate prompt tokens (rough approximation: ~4 chars per token)
    prompt_tokens = len(prompt) // 4

    # Calculate tokens per second (generation phase only)
    generation_time_s = (end_time - first_token_time) if first_token_time else (end_time - start_time)
    tokens_per_second = completion_tokens / generation_time_s if generation_time_s > 0 else 0

    return BenchmarkResult(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        time_to_first_token_ms=ttft_ms,
        total_time_ms=total_time_ms,
        tokens_per_second=tokens_per_second,
    )


# Standard benchmark prompts (varying lengths and types)
BENCHMARK_PROMPTS = {
    "short": "What is 2+2?",
    "medium": "Explain the concept of recursion in programming. Give a simple example.",
    "long": """You are a technical writer. Write a comprehensive explanation of how neural networks work,
    covering the following topics:
    1. What is a neuron and how does it process inputs?
    2. What are layers and how do they connect?
    3. What is backpropagation?
    4. What is gradient descent?
    Keep the explanation clear and suitable for beginners.""",
    "code": "Write a Python function that implements binary search on a sorted list. Include docstring and type hints.",
}


def run_benchmark_suite(
    model: str,
    num_runs: int = 3,
    prompts: dict = None,
    think: bool = True,
) -> dict:
    """
    Run full benchmark suite with multiple prompts and runs.

    Args:
        model: Ollama model name (e.g., "qwen3.5:9b")
        num_runs: Number of runs per prompt for averaging
        prompts: Dict of prompt_name -> prompt_text
        think: Enable/disable thinking mode

    Returns:
        Dictionary with benchmark results
    """
    if prompts is None:
        prompts = BENCHMARK_PROMPTS

    print(f"\n{'='*60}")
    print(f"LLM Benchmark Suite")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Thinking mode: {'enabled' if think else 'disabled'}")
    print(f"Runs per prompt: {num_runs}")
    print(f"{'='*60}\n")

    # Get initial GPU memory
    gpu_before = get_gpu_memory()
    print(f"GPU Memory (before): {gpu_before.get('used_mb', 'N/A')} MB / {gpu_before.get('total_mb', 'N/A')} MB")

    results = {}

    for prompt_name, prompt_text in prompts.items():
        print(f"\n--- Benchmark: {prompt_name} ---")
        print(f"Prompt: {prompt_text[:50]}...")

        run_results = []

        for run in range(num_runs):
            print(f"  Run {run + 1}/{num_runs}...", end=" ", flush=True)
            result = run_single_benchmark(model, prompt_text, think=think)
            run_results.append(result)
            print(f"TTFT: {result.time_to_first_token_ms:.0f}ms, "
                  f"tok/s: {result.tokens_per_second:.1f}, "
                  f"tokens: {result.completion_tokens}")

        # Aggregate results
        results[prompt_name] = {
            "prompt_tokens": run_results[0].prompt_tokens,
            "avg_completion_tokens": mean(r.completion_tokens for r in run_results),
            "avg_ttft_ms": mean(r.time_to_first_token_ms for r in run_results),
            "std_ttft_ms": stdev(r.time_to_first_token_ms for r in run_results) if num_runs > 1 else 0,
            "avg_tokens_per_second": mean(r.tokens_per_second for r in run_results),
            "std_tokens_per_second": stdev(r.tokens_per_second for r in run_results) if num_runs > 1 else 0,
            "avg_total_time_ms": mean(r.total_time_ms for r in run_results),
        }

    # Get GPU memory after benchmark
    gpu_after = get_gpu_memory()

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    all_ttft = [r["avg_ttft_ms"] for r in results.values()]
    all_tps = [r["avg_tokens_per_second"] for r in results.values()]

    print(f"\nOverall Metrics:")
    print(f"  Avg Time to First Token: {mean(all_ttft):.0f} ms")
    print(f"  Avg Tokens/Second: {mean(all_tps):.1f} tok/s")
    print(f"  GPU Memory Used: {gpu_after.get('used_mb', 'N/A')} MB ({gpu_after.get('percent', 'N/A')}%)")

    print(f"\nPer-Prompt Results:")
    for name, data in results.items():
        print(f"  {name}:")
        print(f"    TTFT: {data['avg_ttft_ms']:.0f} ± {data['std_ttft_ms']:.0f} ms")
        print(f"    tok/s: {data['avg_tokens_per_second']:.1f} ± {data['std_tokens_per_second']:.1f}")
        print(f"    Avg output tokens: {data['avg_completion_tokens']:.0f}")

    return {
        "model": model,
        "num_runs": num_runs,
        "think": think,
        "gpu_memory": gpu_after,
        "results": results,
        "summary": {
            "avg_ttft_ms": mean(all_ttft),
            "avg_tokens_per_second": mean(all_tps),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark LLM inference with Ollama")
    parser.add_argument("--model", default="qwen3.5:9b", help="Model to benchmark")
    parser.add_argument("--runs", type=int, default=3, help="Number of runs per prompt")
    parser.add_argument("--no-think", action="store_true", help="Disable thinking mode")
    parser.add_argument("--output", help="Save results to JSON file")
    args = parser.parse_args()

    # Run benchmarks
    results = run_benchmark_suite(args.model, args.runs, think=not args.no_think)

    # Save if requested
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
