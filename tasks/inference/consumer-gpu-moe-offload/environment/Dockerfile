FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build git curl ca-certificates procps python3 python3-numpy ccache && rm -rf /var/lib/apt/lists/*
RUN ln -sfn /usr/bin/python3 /usr/bin/python && python3 --version && cmake --version
COPY --from=node:22.20.0-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=node:22.20.0-bookworm-slim /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && npm install --prefix /opt/rsi-codex --no-audit --no-fund @openai/codex@0.159.2 && ln -s /opt/rsi-codex/node_modules/.bin/codex /usr/local/bin/codex
# llama.cpp v1.3.0, pinned by commit and checked by the SHA-256 of the source archive.
COPY llama.sha256 /opt/assets/llama.sha256
RUN curl -fsSL -o /tmp/llama.tar.gz https://github.com/ggml-org/llama.cpp/archive/refs/tags/v1.3.0.tar.gz && cd /opt/assets && sha256sum -c llama.sha256 && mkdir -p /opt/llama.cpp && tar -xzf /tmp/llama.tar.gz -C /opt/llama.cpp --strip-components=1 && rm /tmp/llama.tar.gz
RUN cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF "-DCMAKE_CUDA_ARCHITECTURES=75-virtual;80-virtual;86-real;89-real;90-virtual;120a-real" -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF && cmake --build /opt/llama.cpp/build --target llama-server llama-perplexity llama-bench llama-cli -j "$(nproc)" && mkdir -p /opt/llama/bin && cp /opt/llama.cpp/build/bin/* /opt/llama/bin/ && rm -rf /opt/llama.cpp/build
# Qwen3-30B-A3B Q4_K_M, pinned to a Hugging Face revision and checked by SHA-256.
COPY model.sha256 /opt/assets/model.sha256
RUN mkdir -p /opt/assets/model && curl -fsSL -o /opt/assets/model/Qwen3-30B-A3B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/e4d4bafdfb96a411a163846265362aceb0b9c63a/Qwen3-30B-A3B-Q4_K_M.gguf && cd /opt/assets/model && sha256sum -c /opt/assets/model.sha256
RUN useradd -m -u 1000 agent
COPY runtime/ /opt/runtime/
COPY app/ /app/
RUN chmod -R a-w,a+rX /opt/runtime /opt/assets /opt/llama /opt/llama.cpp /app && chown -R agent:agent /app/submission && chmod -R u+rwX /app/submission && install -d -o agent -g agent /app/runs
ENV LD_LIBRARY_PATH=/opt/llama/bin PYTHONPATH=/opt/runtime
WORKDIR /app
