"""
chat.py — Interactive CLI chatbot using Qwen3.5 with adaptive thinking mode.

Thinking mode auto-enables for prompts that need reasoning; stays off otherwise.
Type 'quit' or Ctrl+C to exit. Type '/think on|off|auto' to override mode.

Usage:
    python chat.py [--model qwen3.5:9b]
"""
import argparse
import sys
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

# Keywords that suggest the user needs deliberate reasoning
REASONING_KEYWORDS = {
    "why", "how does", "explain", "compare", "difference between",
    "reason", "proof", "prove", "logic", "step by step", "solve",
    "calculate", "figure out", "debug", "what's wrong", "optimize",
}


def needs_thinking(prompt: str) -> bool:
    lowered = prompt.lower()
    return any(kw in lowered for kw in REASONING_KEYWORDS)


def stream_response(model: str, prompt: str, think: bool) -> str:
    payload = {"model": model, "prompt": prompt, "think": think, "stream": True}
    full_response = []

    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = __import__("json").loads(line)
            token = chunk.get("response", "")
            if token:
                print(token, end="", flush=True)
                full_response.append(token)
            if chunk.get("done"):
                break

    print()
    return "".join(full_response)


def main():
    parser = argparse.ArgumentParser(description="Adaptive thinking mode chatbot")
    parser.add_argument("--model", default="qwen3.5:9b")
    args = parser.parse_args()

    think_override = None  # None = auto, True = always on, False = always off

    print(f"Qwen3.5 Chat ({args.model}) — adaptive thinking mode")
    print("Commands: /think on | /think off | /think auto | quit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            sys.exit(0)

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Bye.")
            break

        if user_input.lower().startswith("/think "):
            mode = user_input.split()[-1].lower()
            if mode == "on":
                think_override = True
                print("[thinking mode: always ON]")
            elif mode == "off":
                think_override = False
                print("[thinking mode: always OFF]")
            elif mode == "auto":
                think_override = None
                print("[thinking mode: AUTO (keyword-based)]")
            else:
                print("Usage: /think on | /think off | /think auto")
            continue

        if think_override is not None:
            think = think_override
        else:
            think = needs_thinking(user_input)

        mode_label = "thinking" if think else "fast"
        print(f"Assistant [{mode_label}]: ", end="", flush=True)
        stream_response(args.model, user_input, think=think)
        print()


if __name__ == "__main__":
    main()
