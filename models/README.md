# Models

This directory contains the neural architectures and optimization logic for CodeSwitch-ASR.

## Contents
- **`mlx_whisper.py`**: State-cached streaming encoder for Apple Silicon using the MLX framework.
- **`phoneme_lora.py`**: Implementation of the novel Phoneme-bridged LoRA adapter (IPA intermediate layer).
- **`trtllm_build.py`**: Build script for compiling optimized TensorRT-LLM engines on NVIDIA GPUs.
