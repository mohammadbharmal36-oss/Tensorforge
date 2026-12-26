# TensorForge

[Live playground](https://tensorforge-bharmal.vercel.app/) · [API reference](https://tensorforge-bharmal.vercel.app/docs) · [Local setup](#start-on-linux) · [Benchmark](#local-cpu-benchmark)

TensorForge runs GPT-2 small (124 million parameters) on a CPU. It implements the forward pass in C++20, exposes it through a Python extension and streams generated text to a browser. No paid inference service or GPU is required.

Try **The first computer was built to** in the playground. Set temperature to zero to select the most likely token, then try 0.8 with a fixed seed. Watch the first-token delay and the subsequent decoding speed separately. The prompt requires processing its entire prefix before the first output appears.

![TensorForge playground](playground.png)

## Architecture

~~~text
Browser or API client
        |
        v
FastAPI request queue --> per-request sampler --> JSON or SSE
        |                        ^
        v                        |
Continuous batch scheduler       |
        |                        |
        v                        |
pybind11  ->  C++20 model  ->  next-token logits
                   |
          private K/V per sequence
~~~

| Component | Responsibility |
| --- | --- |
| [engine.cpp](engine.cpp) | C++ tensor storage, linear kernels, layer normalization, causal attention, GELU, residuals, cached decoding and tied embeddings |
| [runtime.py](runtime.py) | Tokenizer, safetensors loading, sampling and CLI |
| [server.py](server.py) | Admission control, batching, request cancellation, metrics and streaming |
| [index.html](index.html) | Browser controls, output stream and performance counters |
| [verify.py](verify.py) | Full-sequence PyTorch reference and cache isolation checks |
| [benchmark.py](benchmark.py) | Repeated cached and uncached CPU runs |
| [smoke.py](smoke.py) | Compares streaming with non-streaming output on a single server |
| [pack.py](pack.py) | Converts the verified checkpoint to row-wise INT8 for hosting |

The C++ forward pass has no PyTorch, ONNX or BLAS dependency. TensorForge uses Hugging Face Tokenizers for byte-pair encoding and safetensors for model loading. PyTorch is only needed for numerical verification.

### Try the live API

~~~sh
curl -N https://tensorforge-bharmal.vercel.app/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt2","prompt":"The first computer was built to","max_tokens":16,"temperature":0,"stream":true}'
~~~

This is a text completion model. A sentence fragment usually works better than a chat instruction.

## Start on Linux

Use Python 3.12, g++ with OpenMP, Python development headers, curl and about 2 GB of free RAM for startup. The first run downloads about 550 MB from the [GPT-2 model repository](https://huggingface.co/openai-community/gpt2). The checkpoint and tokenizer have pinned hashes. No model key is needed.

~~~sh
git clone https://github.com/mohammadbharmal36-oss/Tensorforge.git
cd Tensorforge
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

## Vercel deployment

The hosted playground runs the same C++ transformer with a smaller request budget. The deployed model is **GPT-2 small with INT8 weights**. The first request to a cold instance can take longer while the extension and weights load.

| Setting | Local default | Live demo |
| --- | ---: | ---: |
| Weight format | FP32 | INT8 |
| Prompt plus output | 1,024 tokens | 192 tokens |
| Maximum output | 256 tokens | 64 tokens |
| CPU execution | Two OpenMP threads | Single thread with SIMD |
| Waiting jobs per instance | 24 | 4 |

To deploy a fork, import the repository root into Vercel with the **Other** preset. Keep the settings from [vercel.json](vercel.json). The Linux build requires network access to PyPI and Hugging Face. No credentials are needed for these public model files.

1. [deploy.sh](deploy.sh) creates the static UI and compiles the native extension for Python 3.12.
2. [fetch.sh](fetch.sh) verifies SHA-256 digests of the model and tokenizer at a pinned revision.
3. [pack.py](pack.py) omits unused attention masks, transposes projection weights and writes the 122 MiB INT8 checkpoint. The deployment excludes the 523 MiB FP32 file.
4. [api/index.py](api/index.py) selects the demo settings. Each function instance maintains its own queue and metrics. Requests routed to different instances do not share counters or batches.

### Request behavior

- A seed controls sampling for an individual request. The hosted adapter uses Python’s random generator and heap-based top-k selection to avoid bundling NumPy. The local version uses NumPy, so the same seed can produce different text across environments. Temperature zero and top-k one both select greedy decoding.
- Streaming clients receive JSON events with incremental text, then a final event with usage and timing, followed by `[DONE]`.
- HTTP 422 indicates invalid input or a token budget violation. Shorten the prompt or lower `max_tokens`. HTTP 429 indicates a full queue. Retry later.
- Server timing excludes the network round trip. The benchmark above measures the model loop on a local machine, so its numbers should not be interpreted as hosted throughput.
- The hosted demo sends prompts to the Vercel function. Keep confidential prompts local. For a sustained public workload, configure abuse controls and spending limits at the hosting layer.

### Model attribution

The pretrained weights and tokenizer come from [OpenAI GPT-2 via Hugging Face](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). See the [model card](https://huggingface.co/openai-community/gpt2) for licensing, training context and limitations. The source archive excludes all model weights.
