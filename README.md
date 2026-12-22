# TensorForge

A CPU runtime for GPT-2 small (124M) with a browser playground. The C++20 forward pass uses no PyTorch, ONNX or BLAS. Python handles pretrained file loading, BPE tokenization, sampling and HTTP. PyTorch runs only in the independent numerical check.

![TensorForge playground](playground.png)

## Start on Linux

Use Python 3.12, g++ with OpenMP, Python development headers, curl and about 2 GB of free RAM for startup. The first run downloads about 550 MB from the [GPT-2 model repository](https://huggingface.co/openai-community/gpt2). The checkpoint and tokenizer have pinned hashes. No model key is needed.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh build.sh
sh fetch.sh
python runtime.py "The next generation of computers will" --tokens 32
python -m uvicorn server:app --host 127.0.0.1 --port 8765
~~~

Visit http://127.0.0.1:8765/ and select Generate. For lower weight memory, launch with `PRECISION=int8 THREADS=2 python -m uvicorn server:app --port 8765`. Use one worker to share the model and scheduler. Build on the serving CPU because the compiler uses native SIMD instructions.

### Docker

~~~sh
sh fetch.sh
docker build -t tensorforge .
docker run --rm -v "$PWD/models:/app/models:ro" -p 127.0.0.1:8765:8080 -e PRECISION=fp32 tensorforge
~~~

The container reads the verified weights from the host. For an offline Python installation layer, run `python3.12 -m pip download --only-binary=:all: -r requirements.txt -d wheels` on a matching Linux host before building with BuildKit.

## How a token is computed

1. Hugging Face Tokenizers maps prompt bytes to GPT-2 vocabulary IDs. A request gets a private cache for each of the 12 transformer layers.
2. The worker admits up to eight active sequences and advances each by one position per step, including prompts. Finished sequences free slots on the next step. Each linear kernel iterates over output channels in parallel and reuses a weight row across batch members.
3. Token and position embeddings feed 12 pre-normalized residual blocks. Each projects queries, keys and values for 12 heads of width 64. The attention loop only sees cached positions up to the current token. Each block ends with a 3072-wide GELU feed-forward layer.
4. Final layer normalization and the tied embedding matrix give 50,257 logits. The sampler supports greedy, temperature and seeded top-k sampling. UTF-8 fragments are buffered during streaming.
5. FP32 is the default. INT8 stores linear and token embedding weights with one symmetric scale per output row. Accumulation, activations, layer normalization, positional embeddings and KV caches stay FP32. This is weight-only quantization.

The C++ tensor abstraction is specialized for contiguous 2D matrices. The model is fixed to GPT-2 small. The native API expects one worker to own each cache, with no concurrent mutation or reuse across models. A full 1,024-position KV payload is 72 MiB per sequence before allocator overhead.

## HTTP interface

~~~sh
curl -N http://127.0.0.1:8765/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt2","prompt":"A journey through space","max_tokens":32,"temperature":0.8,"top_k":40,"seed":42,"stream":true}'
~~~

The API supports the single-string subset of OpenAI-style text completions. Omit stream for one JSON result. See /docs for the schema, /v1/models for the model ID, /stats for activity and /metrics for Prometheus text. The final event reports token counts, queue-inclusive time to first token and decode tokens per second excluding the first token.

Limits are 256 generated tokens, 1,024 total positions and 24 queued jobs. The server is intended for trusted local use. It has no authentication or per-user rate limits. GPT-2 completes text and can produce misleading or offensive output. It is not instruction-tuned.

## Reproduce the tests

Run from the project root after setup. Stop other inference traffic before benchmarking.

~~~sh
# Optional CPU-only PyTorch reference
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python verify.py
python benchmark.py
# With the server running in another terminal
python smoke.py
~~~

The reference evaluates full sequences with PyTorch causal attention, separately from the incremental C++ implementation. On six fixed prompts, FP32 matched all six top tokens. Maximum absolute error across all final-position logits was 0.00008011. INT8 matched five of six and maximum error was 3.0643. This small check does not estimate general language quality. Tests also exercise mixed prompt lengths, reset, duplicate cache rejection, token bounds, streaming parity and context validation.

### Local CPU benchmark

Two CPU threads on a two-core quota, GPT-2 small, batch size one. Median of three warm runs per setting with the same short prompt and 12 greedy output tokens. Decode speed covers the last 11 tokens. The uncached baseline rebuilds the prefix using the same incremental kernels each step. These are model loop measurements, excluding HTTP, loading and tokenization.

| Weights | KV reuse | Decode tokens/s | First token (ms) |
| --- | --- | ---: | ---: |
| FP32 | Off | 3.77 | 127.5 |
| FP32 | On | 33.14 | 140.3 |
| INT8 | Off | 6.98 | 72.6 |
| INT8 | On | 59.53 | 84.7 |

Caching reduces repeated work after the first token. The first token still requires reading the entire prompt. Hardware, concurrent load, prompt length and compiler flags affect results.
