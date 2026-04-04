"""
quality_eval.py — Compare Qwen3.5 output quality with thinking mode on vs. off.

Usage:
    python quality_eval.py [--model qwen3.5:9b] [--output quality_results.json]
"""
import argparse
import json
import os
import textwrap
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

PROMPTS = [
    {
        "id": "factual",
        "category": "Factual Recall",
        "think_appropriate": False,
        "prompt": "What is the capital of Australia?",
    },
    {
        "id": "code_simple",
        "category": "Code Generation",
        "think_appropriate": False,
        "prompt": (
            "Write a Python function that takes a list of integers and returns "
            "the two numbers that sum closest to zero. Include a docstring."
        ),
    },
    {
        "id": "reasoning_math",
        "category": "Multi-step Math",
        "think_appropriate": True,
        "prompt": (
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than "
            "the ball. How much does the ball cost? Show your reasoning."
        ),
    },
    {
        "id": "reasoning_logic",
        "category": "Logic Puzzle",
        "think_appropriate": True,
        "prompt": (
            "Alice, Bob, and Carol each have a different pet: a cat, a dog, and a fish. "
            "Alice does not have the cat. Bob does not have the dog. Carol does not have the fish. "
            "Who has which pet? Show your reasoning."
        ),
    },
    {
        "id": "explanation",
        "category": "Concept Explanation",
        "think_appropriate": False,
        "prompt": "Explain what a transformer attention mechanism does in 3 sentences.",
    },
    {
        "id": "code_debug",
        "category": "Code Debugging",
        "think_appropriate": True,
        "prompt": (
            "What is wrong with this Python code?\n\n"
            "def fibonacci(n):\n"
            "    if n == 0: return 0\n"
            "    if n == 1: return 1\n"
            "    return fibonacci(n-1) + fibonacci(n-2)\n\n"
            "result = fibonacci(100)\nprint(result)"
        ),
    },
    {
        "id": "conversation",
        "category": "Conversational",
        "think_appropriate": False,
        "prompt": "What are three good habits for staying focused while working from home?",
    },
    {
        "id": "tricky_reasoning",
        "category": "Tricky Reasoning",
        "think_appropriate": True,
        "prompt": (
            "I have a 3-gallon jug and a 5-gallon jug and need exactly 4 gallons of water. "
            "How do I do it? Give step-by-step instructions."
        ),
    },
]


def generate(model: str, prompt: str, think: bool) -> str:
    payload = {"model": model, "prompt": prompt, "think": think, "stream": False}
    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def wrap(text: str, width: int = 60) -> list[str]:
    lines = []
    for paragraph in text.split("\n"):
        if paragraph.strip():
            lines.extend(textwrap.wrap(paragraph, width) or [""])
        else:
            lines.append("")
    return lines


def print_comparison(entry: dict) -> None:
    flag = "[think recommended]" if entry["think_appropriate"] else "[think not needed]"
    print(f"\n{'='*130}")
    print(f"  {entry['category'].upper()}  {flag}")
    print(f"  Prompt: {entry['prompt'][:100]}{'...' if len(entry['prompt']) > 100 else ''}")
    print(f"{'='*130}")

    think_lines = wrap(entry["think_response"])
    nothink_lines = wrap(entry["nothink_response"])
    max_rows = max(len(think_lines), len(nothink_lines))

    header = f"{'THINKING ON':<63} | {'THINKING OFF':<63}"
    print(header)
    print("-" * 130)

    for i in range(max_rows):
        left = think_lines[i] if i < len(think_lines) else ""
        right = nothink_lines[i] if i < len(nothink_lines) else ""
        print(f"{left:<63} | {right:<63}")


def main():
    parser = argparse.ArgumentParser(description="Compare Qwen3.5 quality: think on vs. off")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--output", default="quality_results.json")
    args = parser.parse_args()

    results = []
    total = len(PROMPTS)

    for i, p in enumerate(PROMPTS, 1):
        print(f"\n[{i}/{total}] Running '{p['category']}' ({p['id']})...")

        print("  → thinking ON ...")
        think_resp = generate(args.model, p["prompt"], think=True)

        print("  → thinking OFF ...")
        nothink_resp = generate(args.model, p["prompt"], think=False)

        entry = {**p, "think_response": think_resp, "nothink_response": nothink_resp}
        results.append(entry)
        print_comparison(entry)

    os.makedirs("quality_results", exist_ok=True)
    out_path = os.path.join("quality_results", args.output)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n\nResults saved to {out_path}")
    print("\nSUMMARY: Tasks where thinking mode is recommended:")
    for r in results:
        marker = "YES" if r["think_appropriate"] else "no "
        print(f"  [{marker}] {r['category']}: {r['prompt'][:70]}...")


if __name__ == "__main__":
    main()
