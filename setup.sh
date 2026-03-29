#!/bin/bash
set -e

echo "=== TurboQuant Mac Studio Setup ==="
echo "Optimized for M1 Max with 32GB unified memory"
echo ""

# Check we're on macOS with Apple Silicon
if [[ "$(uname)" != "Darwin" ]]; then
    echo "ERROR: This script is designed for macOS on Apple Silicon."
    exit 1
fi

ARCH=$(uname -m)
if [[ "$ARCH" != "arm64" ]]; then
    echo "ERROR: Apple Silicon (arm64) required. Detected: $ARCH"
    exit 1
fi

# Create virtual environment
echo "[1/4] Creating Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip --quiet

# Install MLX ecosystem
echo "[2/4] Installing MLX framework and dependencies..."
pip install --quiet \
    mlx>=0.22.0 \
    mlx-lm>=0.22.0 \
    numpy \
    scipy \
    transformers \
    huggingface_hub \
    tokenizers \
    sentencepiece \
    protobuf

# Install TurboQuant MLX
echo "[3/4] Installing TurboQuant MLX..."
if [ -d "turboquant_mlx" ]; then
    echo "  turboquant_mlx already cloned, updating..."
    cd turboquant_mlx && git pull --quiet && cd ..
else
    git clone https://github.com/helgklaizar/turboquant_mlx.git
fi
cd turboquant_mlx
pip install -e . --quiet
cd ..

# Download recommended model
echo "[4/4] Pre-downloading recommended model (Llama 3 8B 4-bit)..."
python3 -c "
from huggingface_hub import snapshot_download
print('  Downloading mlx-community/Meta-Llama-3-8B-Instruct-4bit...')
snapshot_download('mlx-community/Meta-Llama-3-8B-Instruct-4bit', local_dir=None)
print('  Model cached successfully.')
"

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To get started:"
echo "  source .venv/bin/activate"
echo "  python run_model.py"
echo ""
echo "Or start the API server:"
echo "  python server.py"
echo ""
echo "Or benchmark your system:"
echo "  python benchmark.py"
