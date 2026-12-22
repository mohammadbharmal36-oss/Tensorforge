import time, statistics
from runtime import tokenizer, load, forward
import forge

tok = tokenizer()
prompt = tok.encode("The first computer was built to").ids
for precision in ("fp32", "int8"):
    model = load(precision)
    forward(model, [123], forge.Cache())
    for cached in (True, False):
        rates = []
        first = []
        for _ in range(3):
            ids = prompt.copy()
            t0 = time.perf_counter()
            cache = forge.Cache()
            for i in range(12):
                if not cached:
                    cache.reset()
                logits = forward(
                    model, ids if not cached or i == 0 else ids[-1:], cache
                )
                ids.append(int(logits.argmax()))
                if i == 0:
                    t1 = time.perf_counter()
            rates.append(11 / (time.perf_counter() - t1))
            first.append((t1 - t0) * 1000)
        print(
            precision,
            "cached",
            cached,
            "median tok/s",
            round(statistics.median(rates), 2),
            "first ms",
            round(statistics.median(first), 1),
            flush=True,
        )
    del model
