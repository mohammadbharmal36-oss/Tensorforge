import numpy as np
from pathlib import Path
from safetensors.numpy import load_file
from tokenizers import Tokenizer
import forge


def load(precision="fp32", threads=2):
    if precision not in ("int8", "fp32"):
        raise ValueError("Expected fp32 or int8")
    return forge.Model(
        load_file(
            "models/int8.safetensors"
            if precision == "int8" and Path("models/int8.safetensors").exists()
            else "models/model.safetensors"
        ),
        precision == "int8",
        threads,
    )


def tokenizer():
    return Tokenizer.from_file("models/tokenizer.json")


def sample(logits, temp, k, rng):
    if temp == 0 or k == 1:
        return int(logits.argmax())
    ids = np.argpartition(logits, -k)[-k:]
    p = np.exp((logits[ids] - logits[ids].max()) / temp)
    return int(rng.choice(ids, p=p / p.sum()))


def forward(model, ids, cache):
    for i, t in enumerate(ids):
        result = model.step([t], [cache], i == len(ids) - 1)
    return result[0]


if __name__ == "__main__":
    import argparse

    args = argparse.ArgumentParser()
    args.add_argument("prompt")
    args.add_argument("--precision", choices=["fp32", "int8"], default="fp32")
    args.add_argument("--tokens", type=int, default=32)
    args.add_argument("--seed", type=int, default=42)
    opts = args.parse_args()
    tok = tokenizer()
    ids = tok.encode(opts.prompt).ids
    if not ids or opts.tokens < 1 or len(ids) + opts.tokens > 1024:
        args.error("Use a nonempty prompt and 1–1024 total tokens")
    model = load(opts.precision)
    cache = forge.Cache()
    rng = np.random.default_rng(opts.seed)
    inputs = ids.copy()
    for _ in range(opts.tokens):
        t = sample(forward(model, inputs, cache), 0.8, 40, rng)
        if t == 50256:
            break
        ids.append(t)
        inputs = [t]
    print(tok.decode(ids))
