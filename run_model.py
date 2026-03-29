#!/usr/bin/env python3
"""
Interactive chat with TurboQuant KV cache compression on Apple Silicon.

Usage:
    python run_model.py                          # Default: Llama 3 8B
    python run_model.py --model mistral-nemo-12b # Use Mistral Nemo
    python run_model.py --model deepseek-r1-8b   # Use DeepSeek R1
    python run_model.py --bits 4                  # 4-bit KV (higher quality)
    python run_model.py --bits 2                  # 2-bit KV (max compression)
    python run_model.py --custom-model mlx-community/Some-Model-4bit
"""

import argparse
import sys
import time

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.utils import generate_step

from turboquant_config import (
    RECOMMENDED_MODELS,
    TurboQuantConfig,
    estimate_kv_memory,
)


def get_memory_usage_gb() -> float:
    """Get current Metal memory usage in GB."""
    try:
        return mx.metal.get_active_memory() / (1024**3)
    except Exception:
        return 0.0


def print_memory_status(label: str = ""):
    """Print current memory usage."""
    used = get_memory_usage_gb()
    print(f"  [{label}] Metal memory: {used:.1f} GB / 32.0 GB")


def setup_model(args):
    """Load model and apply TurboQuant cache compression."""

    # Resolve model
    if args.custom_model:
        model_id = args.custom_model
        config = TurboQuantConfig(kv_bits=args.bits, fp16_sink_size=args.sink_size)
        print(f"Loading custom model: {model_id}")
    elif args.model in RECOMMENDED_MODELS:
        info = RECOMMENDED_MODELS[args.model]
        model_id = info["hf_id"]
        config = info["config"]()
        if args.bits != 3:
            config.kv_bits = args.bits
        print(f"Loading {args.model}: {info['description']}")
        print(f"  Model memory: ~{info['model_memory_gb']} GB")
        print(f"  Max context with TQ{config.kv_bits}: ~{info['max_context_with_tq3']:,} tokens")
    else:
        print(f"Unknown model: {args.model}")
        print(f"Available: {', '.join(RECOMMENDED_MODELS.keys())}")
        sys.exit(1)

    print(f"\n  TurboQuant config: {config.kv_bits}-bit KV, {config.fp16_sink_size} sink tokens")

    # Load model
    print(f"\n  Loading model weights...")
    print_memory_status("before load")

    model, tokenizer = load(model_id)

    print_memory_status("after load")

    # Apply TurboQuant KV cache compression
    print(f"  Applying TurboQuant {config.kv_bits}-bit KV cache compression...")
    try:
        from mlx_core.cache import apply_turboquant_cache
        apply_turboquant_cache(
            model,
            bits=config.kv_bits,
            fp16_sink_size=config.fp16_sink_size,
        )
        print("  TurboQuant cache enabled.")
    except ImportError:
        print("  WARNING: turboquant_mlx not installed. Using standard cache.")
        print("  Run: cd turboquant_mlx && pip install -e .")

    print_memory_status("ready")
    print()

    return model, tokenizer, config


def chat_loop(model, tokenizer, config, args):
    """Interactive chat loop with streaming output."""

    print("=" * 60)
    print("TurboQuant Interactive Chat")
    print(f"KV Cache: {config.kv_bits}-bit | Sink: {config.fp16_sink_size} tokens")
    print("Type 'quit' to exit | '/memory' to check usage | '/clear' to reset")
    print("=" * 60)
    print()

    conversation = []
    system_prompt = args.system_prompt or "You are a helpful assistant."

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "/memory":
            print_memory_status("current")
            # Estimate KV cache usage
            total_tokens = sum(
                len(tokenizer.encode(m["content"])) for m in conversation
            )
            mem = estimate_kv_memory(total_tokens, bits=config.kv_bits)
            print(f"  Conversation tokens: ~{total_tokens}")
            print(f"  KV cache (FP16 would be): {mem['fp16_mb']:.0f} MB")
            print(f"  KV cache (TurboQuant): {mem['turboquant_mb']:.0f} MB")
            print(f"  Compression ratio: {mem['ratio']}x")
            continue

        if user_input.lower() == "/clear":
            conversation = []
            print("Conversation cleared.\n")
            continue

        # Build messages
        conversation.append({"role": "user", "content": user_input})

        messages = [{"role": "system", "content": system_prompt}] + conversation

        # Apply chat template
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Generate response with streaming
        print("Assistant: ", end="", flush=True)

        start_time = time.time()
        response_text = ""

        tokens = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=args.max_tokens,
            temp=args.temperature,
            verbose=False,
        )

        response_text = tokens
        elapsed = time.time() - start_time

        print(response_text)

        # Token stats
        response_tokens = len(tokenizer.encode(response_text))
        tps = response_tokens / elapsed if elapsed > 0 else 0
        print(f"  [{response_tokens} tokens, {tps:.1f} tok/s, {elapsed:.1f}s]\n")

        conversation.append({"role": "assistant", "content": response_text})


def main():
    parser = argparse.ArgumentParser(
        description="Run local LLMs with TurboQuant KV cache compression"
    )
    parser.add_argument(
        "--model",
        default="llama3-8b",
        help=f"Model preset: {', '.join(RECOMMENDED_MODELS.keys())}",
    )
    parser.add_argument(
        "--custom-model",
        default=None,
        help="HuggingFace model ID (overrides --model)",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=3,
        choices=[2, 3, 4],
        help="KV cache quantization bits (default: 3)",
    )
    parser.add_argument(
        "--sink-size",
        type=int,
        default=128,
        help="Number of FP16 sink tokens (default: 128)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max tokens per response (default: 2048)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="Custom system prompt",
    )

    args = parser.parse_args()

    model, tokenizer, config = setup_model(args)
    chat_loop(model, tokenizer, config, args)


if __name__ == "__main__":
    main()
