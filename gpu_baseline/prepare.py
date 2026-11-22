"""Export exact matrix entries and initialization blocks for both CPU and CUDA."""

import argparse
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.sparse import issparse

from benchmarks.matrix_cases import make_matrix
from gpu_baseline.common import read_json, sha256, write_json


CONFIG = Path(__file__).with_name("benchmark.json")


def prepare(output, config_path=CONFIG):
    config = read_json(config_path)
    if config["schema_version"] != 1 or config["precision"] != "float64":
        raise ValueError("Expected benchmark schema 1 and float64 inputs")
    output.mkdir(parents=True)
    cases = []
    n = config["dimension"]
    for spec in config["matrices"]:
        kind = spec["kind"]
        matrix = make_matrix(kind, n=n, seed=config["matrix_seed"])
        dense = matrix.toarray() if issparse(matrix) else matrix
        for seed in config["initialization_seeds"]:
            case_id = f"{kind}-{seed}"
            initial = np.random.default_rng(seed).standard_normal((n, config["block_size"]))
            path = output / f"{case_id}.npz"
            np.savez_compressed(path, matrix=dense, initial=initial)
            cases.append({
                "id": case_id,
                "matrix_type": kind,
                "initialization_seed": seed,
                "cpu_layout": spec["cpu_layout"],
                "torch_layout": spec["torch_layout"],
                "nonzeros": int(np.count_nonzero(dense)),
                "input_sha256": sha256(path),
            })
    write_json(output / "manifest.json", {
        "config": config,
        "generator": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "numpy_build": np.show_config(mode="dicts"),
        },
        "cases": cases,
    })
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Prepared {len(prepare(args.output))} inputs in {args.output}")


if __name__ == "__main__":
    main()
