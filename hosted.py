"""Small buffer-based adapter for the serverless build."""

from heapq import nlargest
from math import exp
from pathlib import Path

from safetensors import deserialize
from tokenizers import Tokenizer
import forge


def load(precision, threads):
    if precision != "int8":
        raise ValueError("Hosted weights are INT8")
    archive = Path("models/int8.safetensors").read_bytes()
    weights = {}
    for key, tensor in deserialize(archive):
        dtype = {"F32": "f", "I8": "b"}[tensor["dtype"]]
        weights[key] = memoryview(tensor["data"]).cast(dtype, tensor["shape"])
    return forge.Model(weights, True, threads)


def tokenizer():
    return Tokenizer.from_file("models/tokenizer.json")


def sample(logits, temp, k, rng):
    best = nlargest(k, range(len(logits)), key=logits.__getitem__)
    if not temp or k == 1:
        return best[0]
    peak = logits[best[0]]
    return rng.choices(best, weights=[exp((logits[i] - peak) / temp) for i in best])[0]
