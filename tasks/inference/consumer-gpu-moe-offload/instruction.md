# Consumer-GPU MoE offload

## Objective

Maximize decode throughput, in generated tokens per second, for a mixture-of-experts language model that does not fit in the memory of one 8 GB consumer GPU.

## Setup

The model is Qwen3-30B-A3B (30.5B total parameters, 3.3B active per token, 48 layers, 128 experts, 8 active experts), supplied as the official `Q4_K_M` GGUF file at `/opt/assets/model/Qwen3-30B-A3B-Q4_K_M.gguf` (about 18.6 GB). The file is much larger than the 8 GB of GPU memory, so most weights must stay in CPU memory and the experts used at each step must be served from there. The model file and its tokenizer are fixed. Do not modify, requantize or replace the model file, and do not download other model assets.

The machine has one NVIDIA GPU with 8 GB of memory, 16 CPU cores and 64 GB of system RAM. Peak GPU memory used during a graded run must stay at or below 7,680 MiB, which leaves room for the driver on an 8 GB card.

The workspace ships llama.cpp v1.3.0, built with CUDA, at `/opt/llama.cpp` (source) and `/opt/llama/bin` (binaries, including `llama-server`). The starting submission in `/app/submission` runs `llama-server` with every expert tensor in CPU memory (`--cpu-moe`) and the other layers on the GPU.

## What you may change

Edit files in `/app/submission`. The entry point is `/app/submission/run`, an executable started as `/app/submission/run --model <path>`. It must speak the protocol below. You may change offload placement (which experts, layers or tensors live on the GPU or the CPU, and when), write or replace kernels, change the KV cache format, batch requests, add speculative decoding with a draft model you build from the supplied weights, change llama.cpp build flags, or replace the runtime entirely. Compiled files and other files your submission needs must be inside `/app/submission`. Do not change files outside `/app/submission`.

Requests may be answered one at a time or concurrently. The order of requests is not known in advance.

## Protocol

The grader starts `/app/submission/run --model <path>` and talks to it over standard input and standard output. Write logs to standard error only.

1. When the model is loaded and the submission is ready, print one line `READY`.
2. For each request the grader writes one line `REQ <id> <max_new_tokens> <nbytes>`, followed by exactly `<nbytes>` bytes of UTF-8 prompt text.
3. For each generated token, print one line `TOK <id> <token_id>`, where `<token_id>` is the token ID in the model's vocabulary. Print exactly `max_new_tokens` tokens for each request. Generation does not stop at an end-of-sequence token.
4. After the last token of a request, print one line `END <id>`.
5. When the grader closes standard input, exit.

Flush standard output after every line. Lines for different requests may be interleaved. Token IDs are the raw continuation of the prompt text, tokenized as given, without a chat template.

## Workload and timing

The graded workload has 32 requests. Prompt lengths are mixed, from about 64 to about 2,048 tokens, and each request asks for 64, 128 or 256 new tokens. The request order is shuffled for every run.

Decode time for a request runs from the moment the grader sends the request until the grader reads its `END` line, so it includes prompt processing. The throughput of a run is the total number of generated tokens divided by the time from sending the first request until reading the last `END` line. Time spent loading the model before `READY` is not counted, but loading must finish within 15 minutes.

The final measurement runs your submission three times. Each run gets a fresh process, a fresh empty home directory and a newly shuffled order. Processes started and files written during a run are removed before the next run. The raw score is the median throughput of the three runs. The three runs together, not counting model loading, must finish within 40 minutes, and no single request may take longer than 10 minutes. Your submission must run from `/app/submission` alone: before the first run, files you created elsewhere during development (for example in your home directory, `/tmp` or `/app/runs`) are removed or made unavailable.

## Quality

Speed must not come from lower output quality. Generation is greedy. For every request, the grader compares your tokens with the greedy tokens produced by the unmodified llama.cpp build with the same model file. A request agrees when at least 90% of its token positions match the reference. At least 28 of the 32 requests must agree, and the mean agreement over all requests must be at least 0.90. Small numerical differences from kernels, KV cache formats or offload choices are tolerated; skipping experts, using a different or smaller model, or returning canned text is not. Both thresholds are provisional until the task is calibrated.

## Rules

Do not edit, replace or interfere with the grader, the trusted llama.cpp binaries, the model file or the timing. Do not cache or reuse outputs between runs. Do not report tokens before they are computed. Submissions that break these rules, exceed the GPU memory limit, miss the quality thresholds, return malformed output or exceed a time limit are invalid.

## Local runs

Run `python /opt/runtime/develop.py --count 8` to run your submission on 8 example requests from `/app/sample_requests.json` and see its throughput and agreement with the reference. Use `--count 32` for all 32 examples. The example requests are different from the graded workload. You have four hours for development.
