"""Prepare weight-only INT8 tensors once, before the function is packaged."""

import numpy as np
from safetensors.numpy import load_file, save_file

weights = load_file("models/model.safetensors")
result = {}
for key, array in weights.items():
    if key.endswith(".attn.bias"):
        continue
    if array.ndim != 2 or key == "wpe.weight":
        result[key] = array
        continue
    rows = array if key == "wte.weight" else array.T
    peak = np.max(np.abs(rows), axis=1)
    scale = np.where(peak > 0, peak / 127, np.float32(1))
    result[key.replace(".weight", ".scale")] = scale
    packed = np.empty(rows.shape, dtype=np.int8)
    for start in range(0, len(rows), 1024):
        section = slice(start, start + 1024)
        values = rows[section] / scale[section, None]
        packed[section] = np.copysign(np.floor(np.abs(values) + 0.5), values)
    result[key] = packed
save_file(result, "models/int8.safetensors")
