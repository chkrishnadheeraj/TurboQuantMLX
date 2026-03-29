#!/usr/bin/env python3
"""
Benchmark TurboQuant KV cache compression on your Mac Studio.

Measures memory usage, compression ratios, and inference speed
at various context lengths with and without TurboQuant.

Usage:
    python benchmark.py                     # Full benchmark suite
    python benchmark.py --model llama3-8b   # Specific model
    python benchmark.py --quick             # Quick benchmark (fewer context lengths)
"""

import argparse
import gc
import time
import sys

import mlx.core as mx
from mlx_lm import load, generate

from turboquant_config import (
    RECOMMENDED_MODELS,
    TurboQuantConfig,
    estimate_kv_memory,
)


def get_metal_memory_mb() -> float:
    try:
        return mx.metal.get_active_memory() / (1024**2)
    except Exception:
        return 0.0


def format_size(mb: float) -> str:
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb:.0f} MB"


def benchmark_model(model_key: str, bits: int = 3, context_lengths=None):
    """Run benchmark for a specific model."""
    if model_key not in RECOMMENDED_MODELS:
        print(f"Unknown model: {model_key}")
        return

    info = RECOMMENDED_MODELS[model_key]
    config = info["config"]()
    config.kv_bits = bits

    if context_lengths is None:
        context_lengths = [512, 1024, 2048, 4096, 8192, 16384]

    print(f"\n{'=' * 70}")
    print(f"Benchmarking: {model_key} ({info['hf_id']})")
    print(f"TurboQuant: {bits}-bit KV cache | Sink: {config.fp16_sink_size} tokens")
    print(f"{'=' * 70}\n")

    # Load model
    print("Loading model...")
    baseline_mem = get_metal_memory_mb()
    model, tokenizer = load(info["hf_id"])
    model_mem = get_metal_memory_mb()
    print(f"  Model size in memory: {format_size(model_mem - baseline_mem)}")

    # Apply TurboQuant
    tq_enabled = False
    try:
        from mlx_core.cache import apply_turboquant_cache
        apply_turboquant_cache(model, bits=config.kv_bits, fp16_sink_size=config.fp16_sink_size)
        tq_enabled = True
        print(f"  TurboQuant {bits}-bit enabled.\n")
    except ImportError:
        print("  WARNING: turboquant_mlx not available. Benchmarking without TurboQuant.\n")

    # Print memory estimation table
    print(f"{'Context':>10} | {'FP16 KV':>10} | {'TQ{b} KV':>10} | {'Ratio':>6} | {'Saved':>10} | {'Total Est.':>10}".format(b=bits))
    print("-" * 75)

    model_size_mb = model_mem - baseline_mem

    for ctx_len in context_lengths:
        mem = estimate_kv_memory(ctx_len, bits=bits, fp16_sink_size=config.fp16_sink_size)
        total_est = model_size_mb + mem["turboquant_mb"]
        total_est_gb = total_est / 1024

        fits = "OK" if total_est_gb < 28 else "TIGHT" if total_est_gb < 31 else "OOM"

        print(
            f"{ctx_len:>10,} | "
            f"{format_size(mem['fp16_mb']):>10} | "
            f"{format_size(mem['turboquant_mb']):>10} | "
            f"{mem['ratio']:>5.1f}x | "
            f"{format_size(mem['saved_mb']):>10} | "
            f"{format_size(total_est):>8} {fits}"
        )

    # Speed benchmark
    print(f"\nSpeed Benchmark (generating 100 tokens at each context length):")
    print(f"{'Context':>10} | {'Time (s)':>10} | {'Tokens/s':>10} | {'Memory':>10}")
    print("-" * 55)

    test_contexts = [512, 2048, 8192]

    for ctx_len in test_contexts:
        # Create a prompt of approximately the right length
        filler = "The quick brown fox jumps over the lazy dog. " * (ctx_len // 10)
        prompt = f"Summarize this text briefly: {filler}\n\nSummary:"

        # Truncate to approximate token count
        tokens = tokenizer.encode(prompt)
        if len(tokens) > ctx_len:
            tokens = tokens[:ctx_len]
            prompt = tokenizer.decode(tokens)

        gc.collect()
        mx.metal.clear_cache()

        try:
            start = time.time()
            output = generate(
                model, tokenizer,
                prompt=prompt,
                max_tokens=100,
                temp=0.0,
                verbose=False,
            )
            elapsed = time.time() - start

            output_tokens = len(tokenizer.encode(output))
            tps = output_tokens / elapsed if elapsed > 0 else 0
            mem_now = format_size(get_metal_memory_mb())

            print(f"{ctx_len:>10,} | {elapsed:>9.1f}s | {tps:>9.1f} | {mem_now:>10}")

        except Exception as e:
            print(f"{ctx_len:>10,} | {'ERROR':>10} | {str(e)[:30]}")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Machine: Mac Studio M1 Max 32GB")
    print(f"  Model: {model_key} ({format_size(model_size_mb)})")
    print(f"  KV compression: TurboQuant {bits}-bit ({'active' if tq_enabled else 'NOT ACTIVE'})")

    # Calculate max practical context
    available_for_kv = (28 * 1024) - model_size_mb  # 28GB usable - model
    # Rough estimate: at 3-bit, each token uses ~(3.5 * layers * heads * dim / 8) bytes
    bytes_per_token_tq3 = 3.5 * 32 * 8 * 128 / 8  # approximate
    max_tokens = int(available_for_kv * 1024 * 1024 / bytes_per_token_tq3)

    print(f"  Available for KV cache: ~{format_size(available_for_kv)}")
    print(f"  Estimated max context: ~{max_tokens:,} tokens")
    print(f"  That's roughly {max_tokens * 3 // 4:,} words of context\n")


def main():
    parser = argparse.ArgumentParser(description="TurboQuant benchmark suite")
    parser.add_argument("--model", default="llama3-8b",
                        help=f"Model: {', '.join(RECOMMENDED_MODELS.keys())}")
    parser.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--quick", action="store_true", help="Quick benchmark")
    parser.add_argument("--all-models", action="store_true", help="Benchmark all models")
    args = parser.parse_args()

    print("=" * 70)
    print("TurboQuant Benchmark Suite — Mac Studio M1 Max 32GB")
    print("=" * 70)
    print(f"Metal memory available: {format_size(32 * 1024)}")
    print(f"Current usage: {format_size(get_metal_memory_mb())}")

    contexts = [512, 2048, 8192] if args.quick else None

    if args.all_models:
        for model_key in RECOMMENDED_MODELS:
            benchmark_model(model_key, bits=args.bits, context_lengths=contexts)
            gc.collect()
            mx.metal.clear_cache()
    else:
        benchmark_model(args.model, bits=args.bits, context_lengths=contexts)


if __name__ == "__main__":
    main()
