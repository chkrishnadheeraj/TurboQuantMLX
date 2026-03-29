# TurboQuant for Mac Studio M1 Max (32GB)

Maximize local LLM performance using Google's TurboQuant KV cache compression on Apple Silicon.

## What This Does

TurboQuant compresses the KV cache (the memory bottleneck during LLM inference) from FP16 down to 3-bit, achieving **~5x memory reduction** with **99.5% attention fidelity**. On your 32GB Mac Studio, this means:

- Run **larger models** (up to ~30B+ parameter 4-bit quantized models)
- Handle **5x longer contexts** (e.g., 128K tokens instead of 25K)
- Faster inference through reduced memory bandwidth pressure

## Quick Start

```bash
cd turboquant-mac-studio
chmod +x setup.sh
./setup.sh
```

Then run the interactive chat:
```bash
source .venv/bin/activate
python run_model.py
```

Or start an OpenAI-compatible API server:
```bash
source .venv/bin/activate
python server.py
```

## Recommended Models for 32GB

| Model | VRAM Used | Context Window | Quality |
|-------|-----------|---------------|---------|
| Llama 3 8B 4-bit + TQ3 KV | ~6 GB | 128K tokens | Excellent |
| Mistral Nemo 12B 4-bit + TQ3 KV | ~8 GB | 64K tokens | Excellent |
| DeepSeek-R1-Distill 8B 4-bit + TQ3 KV | ~6 GB | 128K tokens | Excellent |
| Llama 3.1 70B 3-bit + TQ3 KV | ~28 GB | 16K tokens | Good |

## Files

- `setup.sh` — One-click environment setup
- `run_model.py` — Interactive chat with TurboQuant compression
- `server.py` — OpenAI-compatible API server
- `benchmark.py` — Memory and speed benchmarks for your hardware
- `turboquant_config.py` — Configuration tuned for M1 Max 32GB
