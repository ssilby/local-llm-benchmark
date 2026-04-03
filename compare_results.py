#!/usr/bin/env python3
"""
Compare benchmark results between different configurations.
"""

import json
import sys


def load_results(filepath: str) -> dict:
    with open(filepath) as f:
        return json.load(f)


def compare(baseline_file: str, optimized_file: str):
    baseline = load_results(baseline_file)
    optimized = load_results(optimized_file)

    print("\n" + "=" * 70)
    print("BENCHMARK COMPARISON")
    print("=" * 70)

    print(f"\nBaseline: {baseline['model']} (think={baseline.get('think', True)})")
    print(f"Optimized: {optimized['model']} (think={optimized.get('think', True)})")

    print("\n" + "-" * 70)
    print(f"{'Metric':<30} {'Baseline':>15} {'Optimized':>15} {'Change':>10}")
    print("-" * 70)

    # Overall metrics
    b_ttft = baseline["summary"]["avg_ttft_ms"]
    o_ttft = optimized["summary"]["avg_ttft_ms"]
    ttft_change = ((o_ttft - b_ttft) / b_ttft) * 100

    b_tps = baseline["summary"]["avg_tokens_per_second"]
    o_tps = optimized["summary"]["avg_tokens_per_second"]
    tps_change = ((o_tps - b_tps) / b_tps) * 100

    print(f"{'Avg TTFT (ms)':<30} {b_ttft:>15.0f} {o_ttft:>15.0f} {ttft_change:>+9.1f}%")
    print(f"{'Avg Tokens/Second':<30} {b_tps:>15.1f} {o_tps:>15.1f} {tps_change:>+9.1f}%")

    b_mem = baseline["gpu_memory"].get("used_mb", 0)
    o_mem = optimized["gpu_memory"].get("used_mb", 0)
    print(f"{'GPU Memory (MB)':<30} {b_mem:>15} {o_mem:>15}")

    print("\n" + "-" * 70)
    print("Per-Prompt Comparison (TTFT ms)")
    print("-" * 70)

    for prompt_name in baseline["results"]:
        if prompt_name in optimized["results"]:
            b_val = baseline["results"][prompt_name]["avg_ttft_ms"]
            o_val = optimized["results"][prompt_name]["avg_ttft_ms"]
            change = ((o_val - b_val) / b_val) * 100
            speedup = b_val / o_val if o_val > 0 else 0
            print(f"  {prompt_name:<26} {b_val:>12.0f} {o_val:>15.0f} {speedup:>8.1f}x faster")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python compare_results.py <baseline.json> <optimized.json>")
        sys.exit(1)

    compare(sys.argv[1], sys.argv[2])
