#!/bin/bash
# setup_mac.sh - Setup environment for CodeSwitch-ASR on Apple Silicon

echo "Starting CodeSwitch-ASR Mac Adaptation Setup..."

# 1. Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install MLX (The core for Mac inference)
pip install mlx mlx-whisper mlx-lm

# 3. Install PyTorch with MPS support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu

# 4. Install other dependencies
pip install webrtcvad pyctcdecode grpcio grpcio-tools transformers indic-nlp-library

# 5. Build gRPC Protobufs
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. protos/codeswitch_asr.proto

echo "Setup Complete. To run the streaming simulation:"
echo "python scripts/streaming_inference.py"
