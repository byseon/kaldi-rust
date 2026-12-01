# Prebuilt wheels

[Download the GPU-enabled kaldi-rust wheel](kaldi_rust-0.1.0a5-1-cp310-abi3-macosx_11_0_arm64.whl). Build 1 of `0.1.0a5` uses the CPython 3.10+ stable ABI on macOS arm64. It includes native wgpu training on Metal. Install the `torch` extra for PyTorch MPS or use the `mfa` extra with CPython 3.12 for alignment. [Install and train](../README.md#train-a-chain-tdnn-on-cpu-or-gpu) · [MFA walkthrough](../README.md#align-speech-with-montreal-forced-aligner)

[Download the Linux x86_64 wheel](kaldi_rust-0.1.0a5-1-cp310-abi3-manylinux_2_28_x86_64.whl) for CPython 3.10+ on glibc 2.28 or newer. Install its `torch` extra with CUDA-enabled PyTorch to use an NVIDIA GPU. [Install and train on Linux](../README.md#linux-with-nvidia-cuda)
