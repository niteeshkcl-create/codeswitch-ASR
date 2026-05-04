# Server

Production-grade serving infrastructure for CodeSwitch-ASR.

## Contents
- **`mac_server.cpp`**: C++ gRPC server optimized for macOS, linking against the MLX C++ API.
- **`nvidia_server.cpp`**: C++ gRPC server optimized for NVIDIA, linking against the TensorRT-LLM C++ runtime.
- **`codeswitch_asr.proto`**: Protocol buffer definition for streaming audio and transcripts.
