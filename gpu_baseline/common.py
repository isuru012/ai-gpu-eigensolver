"""File formats shared by the fixture generator, runner, and validator."""

import hashlib
import json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(directory, case, config):
    import numpy as np

    path = directory / f"{case['id']}.npz"
    if sha256(path) != case["input_sha256"]:
        raise ValueError(f"Input digest mismatch for {case['id']}")
    with np.load(path, allow_pickle=False) as data:
        matrix, initial = data["matrix"], data["initial"]
    n, block = config["dimension"], config["block_size"]
    if matrix.shape != (n, n) or initial.shape != (n, block):
        raise ValueError(f"Unexpected input dimensions for {case['id']}")
    if any(array.dtype != np.float64 or not np.isfinite(array).all()
           for array in (matrix, initial)):
        raise ValueError(f"Inputs must be finite float64 for {case['id']}")
    return matrix, initial
