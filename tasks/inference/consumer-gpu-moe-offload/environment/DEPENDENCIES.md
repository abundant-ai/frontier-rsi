# Baked external assets

The Docker build pins two downloads and checks each one by SHA-256 before it is used.

- llama.cpp release v1.3.0 (commit f1abd29bce8675f9c57a8d970e8a520b37f87b2a), source archive https://github.com/ggml-org/llama.cpp/archive/refs/tags/v1.3.0.tar.gz, SHA-256 dd8df5a3c2ce85d42f6a5fbaedfaac9211916fa39c1ed5b2ddf34bbc6b1f097c (see llama.sha256). It is built with CUDA for compute capabilities 7.5, 8.0, 8.6, 8.9, 9.0 and 12.0 (the last covers RTX 50 series cards). The source stays at /opt/llama.cpp so the agent can rebuild it with other flags, and the binaries are copied to /opt/llama/bin.
- Qwen/Qwen3-30B-A3B-GGUF, file Qwen3-30B-A3B-Q4_K_M.gguf, Hugging Face revision e4d4bafdfb96a411a163846265362aceb0b9c63a, SHA-256 0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5 (see model.sha256). The digest is the LFS object ID published by the Hugging Face API for that revision. The model is licensed Apache-2.0.

The base image is nvidia/cuda:12.8.1-devel-ubuntu24.04, pinned by digest sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66.

The build installs @openai/codex@0.159.2 as an agent harness dependency, as the other public tasks do. npm registry integrity values for that exact version are:

- @openai/codex@0.159.2: sha512-SE13C3nZCYoVL569BdegoOl6vwjb7o2sXOo7ivwVzaVoY0cswwi0/6pIE0TyO/C0vIkQh3jslExitET7PBTfIg==
- Linux x64 native package @openai/codex@0.159.2-linux-x64: sha512-RrCZ1X52wpa1lOsXtCtSyhjOFdQPh7LH5Ccv8HsKmd/2UXbUwxXFqWXFK3JzatquUNGtW/TLox5Y7qVOGkV0/Q==

The example requests in app/sample_requests.json and the hidden requests in tests/holdout_requests.json are excerpts from public-domain Project Gutenberg texts (ebooks 11, 74, 84, 98, 345, 1342, 1661 and 2701).
