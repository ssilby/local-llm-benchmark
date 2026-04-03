# Project 1: Local LLM Serving & Optimization

## Goal
Serve Qwen 3.5 locally on a 4090 24GB, benchmark performance, and optimize inference.

## Setup
- **Model**: Qwen3.5-9B (6.6GB, Q4_K_M quantization)
- **Serving**: Ollama (wraps llama.cpp)
- **Hardware**: RTX 4090 24GB, WSL2

## Benchmark Results

### Baseline (Thinking Mode Enabled)
| Metric | Value |
|--------|-------|
| Avg TTFT | 4,872 ms |
| Avg Tokens/sec | 91.0 |
| VRAM Usage | 10.1 GB (41%) |

### Optimized (Thinking Mode Disabled)
| Metric | Value | Improvement |
|--------|-------|-------------|
| Avg TTFT | 179 ms | **27x faster** |
| Avg Tokens/sec | 91.5 | Same |
| VRAM Usage | 10.3 GB | Same |

### Key Finding
Qwen 3.5's thinking mode adds significant latency (chain-of-thought reasoning).
Disabling it via `think: false` in the API gives 27x faster TTFT with no throughput penalty.

## Files
- `benchmark.py` - Benchmarking suite (TTFT, tok/s, VRAM)
- `compare_results.py` - Compare different configurations
- `baseline_results.json` - Results with thinking enabled
- `nothink_results.json` - Results with thinking disabled

## Usage
```bash
# Activate environment
source venv/bin/activate

# Run benchmark (thinking enabled)
python benchmark.py --model qwen3.5:9b --runs 3 --output results.json

# Run benchmark (thinking disabled)
python benchmark.py --model qwen3.5:9b --runs 3 --no-think --output results.json

# Compare results
python compare_results.py baseline.json optimized.json
```

## Learnings
1. **Ollama** provides easy local LLM serving with llama.cpp under the hood
2. **Thinking mode** trades latency for reasoning quality - disable for chatbots
3. **VRAM efficiency** - 9B model uses only 41% of 4090's memory
4. **Cold start** - First inference is slower due to CUDA kernel compilation
