"""Cross-check against an independent, full-sequence PyTorch implementation."""

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import forge
from runtime import load, forward, tokenizer

torch.set_num_threads(2)
w = load_file("models/model.safetensors")


@torch.no_grad()
def reference(ids):
    n = len(ids)
    x = w["wte.weight"][ids] + w["wpe.weight"][:n]

    def norm(x, p):
        return F.layer_norm(x, (768,), w[p + ".weight"], w[p + ".bias"])

    def fc(x, p):
        return torch.addmm(w[p + ".bias"], x, w[p + ".weight"])

    for i in range(12):
        p = f"h.{i}."
        qkv = fc(norm(x, p + "ln_1"), p + "attn.c_attn")
        q, k, v = [a.reshape(n, 12, 64).transpose(0, 1) for a in qkv.chunk(3, dim=-1)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + fc(a.transpose(0, 1).reshape(n, 768), p + "attn.c_proj")
        y = F.gelu(fc(norm(x, p + "ln_2"), p + "mlp.c_fc"), approximate="tanh")
        x = x + fc(y, p + "mlp.c_proj")
    return (norm(x, "ln_f")[-1] @ w["wte.weight"].T).numpy()


prompts = [
    "Hello",
    "The capital of France is",
    "Once upon a time in a small coastal town",
    "A computer is a machine that",
    "What happens when two stars collide?",
    "Programming in C++ requires",
]
tok = tokenizer()
tokens = [tok.encode(p).ids for p in prompts]
refs = [reference(ids) for ids in tokens]
for precision in ["fp32", "int8"]:
    model = load(precision)
    errors = []
    agreements = []
    for ids, ref in zip(tokens, refs):
        got = forward(model, ids, forge.Cache())
        errors.append(np.max(abs(got - ref)))
        agreements.append(got.argmax() == ref.argmax())
        if precision == "fp32":
            np.testing.assert_allclose(got, ref, atol=0.01, rtol=0)
        assert np.isfinite(got).all()
    print(
        precision,
        "max absolute error",
        max(errors),
        "top-1 matches",
        sum(agreements),
        "/",
        len(refs),
    )
    caches = [forge.Cache(), forge.Cache()]
    forward(model, tokens[1][:-1], caches[1])
    batch = model.step([tokens[0][-1], tokens[1][-1]], caches)
    for n in range(2):
        np.testing.assert_allclose(
            batch[n], forward(model, tokens[n], forge.Cache()), rtol=0, atol=0.001
        )
    caches[0].reset()
    assert caches[0].length == 0 and caches[1].length == len(tokens[1])
    for ids, states in [
        ([-1], [caches[0]]),
        ([50257], [caches[0]]),
        ([1, 2], [caches[0]] * 2),
    ]:
        try:
            model.step(ids, states)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    del model
