"""A single model worker owns all caches and batches one token per active sequence."""

import asyncio, time, os, json, uuid
from collections import deque
from contextlib import asynccontextmanager, suppress
import random
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse, PlainTextResponse
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
import forge

if os.getenv("FORGE_DEMO") == "1":
    from hosted import load, tokenizer, sample

    new_rng = random.Random
else:
    from runtime import load, tokenizer, sample
    from numpy.random import default_rng as new_rng

DEMO = os.getenv("FORGE_DEMO") == "1"
CONTEXT = 192 if DEMO else 1024
precision = os.getenv("PRECISION", "fp32")
tok = tokenizer()
pending = deque()
active = []
totals = dict(tokens=0, completed=0, batches=0, peak_batch=0)
clock = time.perf_counter


class Request(BaseModel):
    model: Literal["gpt2"] = "gpt2"
    prompt: str = Field(min_length=1, max_length=8192)
    max_tokens: int = Field(default=48, ge=1, le=64 if DEMO else 256)
    temperature: float = Field(default=0.8, ge=0, le=2)
    top_k: int = Field(default=40, ge=1, le=200)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    stream: bool = False
    model_config = ConfigDict(extra="forbid")


class Job:
    def __init__(self, r, ids):
        self.r = r
        self.ids = ids
        self.inputs = deque(ids)
        self.out = []
        self.sent = ""
        self.cache = forge.Cache()
        self.rng = new_rng(r.seed)
        self.events = asyncio.Queue()
        self.start = clock()
        self.first = None
        self.closed = False
        self.id = "cmpl-" + uuid.uuid4().hex
        self.created = int(time.time())

    def accept(self, logits):
        token = sample(logits, self.r.temperature, self.r.top_k, self.rng)
        now = clock()
        if self.first is None:
            self.first = now
        self.out.append(token)
        reason = (
            "stop"
            if token == 50256
            else "length" if len(self.out) >= self.r.max_tokens else None
        )
        text = tok.decode(self.out)
        if not reason:
            text = text.rstrip("\ufffd")
        delta = text[len(self.sent) :]
        self.sent = text
        totals["tokens"] += 1
        event = dict(
            id=self.id,
            object="text_completion",
            created=self.created,
            model="gpt2",
            choices=[
                dict(
                    index=0,
                    text=delta if self.r.stream else text,
                    finish_reason=reason,
                    logprobs=None,
                )
            ],
        )
        if reason:
            self.closed = True
            totals["completed"] += 1
            event["usage"] = dict(
                prompt_tokens=len(self.ids),
                completion_tokens=len(self.out),
                total_tokens=len(self.out) + len(self.ids),
            )
            event["metrics"] = dict(
                ttft_ms=round(1000 * (self.first - self.start), 1),
                elapsed_ms=round(1000 * (now - self.start), 1),
                decode_tps=round((len(self.out) - 1) / max(now - self.first, 1e-9), 2),
                precision=precision,
            )
        else:
            self.inputs.append(token)
        if self.r.stream or reason:
            self.events.put_nowait(event)


async def scheduler(model):
    while True:
        active[:] = [j for j in active if not j.closed]
        while pending and len(active) < 8:
            job = pending.popleft()
            if not job.closed:
                active.append(job)
        if not active:
            await asyncio.sleep(0.005)
            continue
        try:
            ids = [j.inputs.popleft() for j in active]
            ready = [not j.inputs for j in active]
            scores = await asyncio.to_thread(
                model.step, ids, [j.cache for j in active], any(ready)
            )
            totals["batches"] += 1
            totals["peak_batch"] = max(len(active), totals["peak_batch"])
            for j, row, emit in zip(active, scores, ready):
                if emit and not j.closed:
                    j.accept(row)
        except Exception as e:
            for j in active:
                j.closed = True
                j.events.put_nowait({"error": "Inference failed"})
            print("Worker error", repr(e), flush=True)


@asynccontextmanager
async def lifespan(app):
    model = load(precision, int(os.getenv("THREADS", "2")))
    worker = asyncio.create_task(scheduler(model))
    try:
        yield
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


app = FastAPI(title="TensorForge", lifespan=lifespan)


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/stats")
async def stats():
    return dict(**totals, active=len(active), queued=len(pending), precision=precision)


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    return "".join(
        f"tensorforge_{k} {v}\n"
        for k, v in (await stats()).items()
        if isinstance(v, int)
    )


@app.get("/v1/models")
async def models():
    return dict(
        object="list",
        data=[dict(id="gpt2", object="model", created=0, owned_by="openai")],
    )


@app.post("/v1/completions")
async def complete(r: Request):
    ids = tok.encode(r.prompt).ids
    if not ids or len(ids) + r.max_tokens > CONTEXT:
        raise HTTPException(422, f"Use 1–{CONTEXT} total tokens")
    if len(pending) >= (4 if DEMO else 24):
        raise HTTPException(429, "Queue full")
    job = Job(r, ids)
    pending.append(job)
    if not r.stream:
        try:
            result = await job.events.get()
            if "error" in result:
                raise HTTPException(500, result["error"])
            return result
        finally:
            job.closed = True

    async def events():
        try:
            while True:
                data = await job.events.get()
                yield "data: " + json.dumps(data) + "\n\n"
                if "error" in data or data["choices"][0]["finish_reason"]:
                    break
            yield "data: [DONE]\n\n"
        finally:
            job.closed = True

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )
