#!/bin/bash
# setup_nvidia.sh - Setup environment for CodeSwitch-ASR on NVIDIA GPUs

echo "Starting CodeSwitch-ASR NVIDIA Adaptation Setup..."

# 1. Install CUDA and TensorRT dependencies (System level)
# Assumes Ubuntu/Debian environment
# sudo apt-get update && sudo apt-get install -y openmpi-bin libopenmpi-dev

# 2. Install TensorRT-LLM Python package
pip install tensorrt_llm -U --pre --extra-index-url https://pypi.nvidia.com

# 3. Install other dependencies
pip install torch transformers peft datasets
pip install webrtcvad pyctcdecode grpcio grpcio-tools

# 4. Clone TensorRT-LLM for example scripts
if [ ! -d "TensorRT-LLM" ]; then
    git clone https://github.com/NVIDIA/TensorRT-LLM.git
fi

echo "NVIDIA Setup Complete."
echo "To build the engine: python models/trtllm_build.py"
echo "To start the C++ server, compile server/nvidia_server.cpp with TRT-LLM libs."
