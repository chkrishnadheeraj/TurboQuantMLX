#!/usr/bin/env python3
"""
OpenAI-compatible API server with TurboQuant KV cache compression.

Runs locally on your Mac Studio and exposes an API at http://localhost:8080/v1
Compatible with any OpenAI client library, ChatGPT frontends, Chatbox, etc.

Usage:
    python server.py                                    # Default: Llama 3 8B, port 8080
    python server.py --model mistral-nemo-12b           # Different model
    python server.py --port 9000                        # Different port
    python server.py --bits 4                           # Higher quality KV cache

Client usage:
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8080/v1", api_key="local")
    response = client.chat.completions.create(
        model="local",
        messages=[{"role": "user", "content": "Hello!"}]
    )
"""

import argparse
import json
import time
import uuid
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Lock

import mlx.core as mx
from mlx_lm import load, generate

from turboquant_config import RECOMMENDED_MODELS, TurboQuantConfig


# Global state
MODEL = None
TOKENIZER = None
CONFIG = None
GENERATE_LOCK = Lock()


def setup_model(model_key: str, bits: int, sink_size: int):
    """Load model with TurboQuant compression."""
    global MODEL, TOKENIZER, CONFIG

    if model_key in RECOMMENDED_MODELS:
        info = RECOMMENDED_MODELS[model_key]
        model_id = info["hf_id"]
        CONFIG = info["config"]()
        CONFIG.kv_bits = bits
    else:
        model_id = model_key
        CONFIG = TurboQuantConfig(kv_bits=bits, fp16_sink_size=sink_size)

    print(f"Loading model: {model_id}")
    MODEL, TOKENIZER = load(model_id)

    # Apply TurboQuant
    try:
        from mlx_core.cache import apply_turboquant_cache
        apply_turboquant_cache(MODEL, bits=CONFIG.kv_bits, fp16_sink_size=CONFIG.fp16_sink_size)
        print(f"TurboQuant {CONFIG.kv_bits}-bit KV cache enabled.")
    except ImportError:
        print("WARNING: turboquant_mlx not installed. Using standard cache.")

    mem = mx.metal.get_active_memory() / (1024**3)
    print(f"Model loaded. Metal memory: {mem:.1f} GB")


class OpenAIHandler(BaseHTTPRequestHandler):
    """Handles OpenAI-compatible API requests."""

    def log_message(self, format, *args):
        """Suppress default logging for cleaner output."""
        pass

    def send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_json({
                "object": "list",
                "data": [{
                    "id": "local",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local",
                }]
            })
        elif self.path == "/health":
            mem = mx.metal.get_active_memory() / (1024**3)
            self.send_json({
                "status": "healthy",
                "model_loaded": MODEL is not None,
                "metal_memory_gb": round(mem, 1),
                "turboquant_bits": CONFIG.kv_bits if CONFIG else None,
            })
        else:
            self.send_json({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_json({"error": "Not found"}, 404)
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(content_length))

        messages = body.get("messages", [])
        max_tokens = body.get("max_tokens", 2048)
        temperature = body.get("temperature", 0.7)
        stream = body.get("stream", False)

        # Build prompt
        prompt = TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Generate (thread-safe)
        with GENERATE_LOCK:
            start = time.time()

            if stream:
                self._handle_stream(prompt, max_tokens, temperature)
                return

            response_text = generate(
                MODEL, TOKENIZER,
                prompt=prompt,
                max_tokens=max_tokens,
                temp=temperature,
                verbose=False,
            )
            elapsed = time.time() - start

        # Count tokens
        prompt_tokens = len(TOKENIZER.encode(prompt))
        completion_tokens = len(TOKENIZER.encode(response_text))

        result = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "local",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "turboquant": {
                "kv_bits": CONFIG.kv_bits,
                "inference_time_s": round(elapsed, 2),
                "tokens_per_second": round(completion_tokens / elapsed, 1) if elapsed > 0 else 0,
            },
        }

        print(f"  [{completion_tokens} tokens, {result['turboquant']['tokens_per_second']} tok/s]")
        self.send_json(result)

    def _handle_stream(self, prompt, max_tokens, temperature):
        """Server-Sent Events streaming."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        chat_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

        # For streaming, generate full response then send in chunks
        # (mlx_lm's generate doesn't natively support token-by-token streaming via this API)
        response_text = generate(
            MODEL, TOKENIZER,
            prompt=prompt,
            max_tokens=max_tokens,
            temp=temperature,
            verbose=False,
        )

        # Send as a single chunk (simplification for compatibility)
        chunk = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "local",
            "choices": [{
                "index": 0,
                "delta": {"content": response_text},
                "finish_reason": None,
            }],
        }
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())

        # Send stop
        stop_chunk = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "local",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        self.wfile.write(f"data: {json.dumps(stop_chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def main():
    parser = argparse.ArgumentParser(description="TurboQuant OpenAI-compatible server")
    parser.add_argument("--model", default="llama3-8b",
                        help=f"Model: {', '.join(RECOMMENDED_MODELS.keys())} or HF model ID")
    parser.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--sink-size", type=int, default=128)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")

    args = parser.parse_args()

    setup_model(args.model, args.bits, args.sink_size)

    server = HTTPServer((args.host, args.port), OpenAIHandler)
    print(f"\nServer running at http://{args.host}:{args.port}/v1")
    print(f"Health check: http://{args.host}:{args.port}/health")
    print(f"\nExample:")
    print(f'  curl http://localhost:{args.port}/v1/chat/completions \\')
    print(f'    -H "Content-Type: application/json" \\')
    print(f'    -d \'{{"model":"local","messages":[{{"role":"user","content":"Hello!"}}]}}\'')
    print(f"\nPress Ctrl+C to stop.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
