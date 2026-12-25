# Release wheels

For 0.1.0a10 install `uv pip install --find-links ./dist 'kaldi-rust[mfa]==0.1.0a10'` from the repository root.
The two core wheels use CPython 3.10+ ABI3. The extra installs official MFA for CPython 3.11–3.13 on
Apple Silicon macOS 26+ or Linux x86_64 with glibc 2.28+. [Runtime details](../docs/mfa.md)

`kaldi-rust` 0.1.0a6 has two Apple Silicon wheels. The core wheel uses the CPython 3.10+ stable ABI and supports macOS 11 or later. The CPython 3.12 wheel for macOS 26 or later also includes the MFA 3.4.4 runtime and its native bindings. Both contain the same Rust extension. uv selects the compatible file and the `[mfa]` extra pulls in MFA’s Python dependencies. [Install the core tools](../README.md#install-the-standalone-kaldi-tools) · [Install MFA](../docs/mfa.md)

`SHA256SUMS` identifies the files for the current PyPI release. Build 1 of the earlier 0.1.0a5 core wheel remains available for reproducing the original Metal training experiment.

The Linux core wheel targets x86_64, glibc 2.28 or later and CPython 3.10+. The [CUDA training result](../README.md#linux-with-nvidia-cuda) used the 0.1.0a5 Linux wheel and PyTorch on a Tesla T4.
