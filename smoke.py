"""Run against a local TensorForge server."""

from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import json, sys

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"


def request(prompt, stream=False):
    body = dict(prompt=prompt, temperature=0, stream=stream, max_tokens=10)
    with urlopen(
        Request(
            url + "/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=60,
    ) as r:
        if not stream:
            return json.load(r)["choices"][0]["text"]
        parts = []
        for line in r:
            if line.strip() == b"data: [DONE]":
                return "".join(parts)
            if line.startswith(b"data: "):
                parts.append(json.loads(line[6:])["choices"][0]["text"])
        raise AssertionError("stream ended early")


prompts = ["Once upon a time", "The capital of France is", "My name is", "The universe"]
expected = [request(p) for p in prompts]
with ThreadPoolExecutor(4) as pool:
    assert list(pool.map(lambda p: request(p, True), prompts)) == expected
with urlopen(url + "/stats") as f:
    stats = json.load(f)
    print(stats)
    assert stats["peak_batch"] >= 2
try:
    request("hello " * 1024)
except HTTPError as e:
    assert e.code == 422
else:
    raise AssertionError("accepted oversized input")
print("Streaming, batch isolation and context validation passed")
