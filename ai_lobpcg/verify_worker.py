"""Check the worker distribution inventory and CPU-only import provenance."""
import hashlib
import inspect
import json
from importlib import metadata
from pathlib import Path
import re
import sys


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def inventory(pins):
    expected = {}
    for line in [*pins.read_text(encoding="ascii").splitlines(), "torch==2.11.0+cu126"]:
        if not line.strip():
            continue
        name, version = line.strip().split("==", 1)
        expected[normalize(name)] = version
    actual = {}
    for dist in metadata.distributions():
        name = normalize(dist.metadata["Name"])
        if name in actual:
            raise SystemExit(f"Duplicate installed distribution: {name}")
        actual[name] = dist.version
    diff = {
        "missing": sorted(expected.keys()-actual.keys()),
        "additional": sorted(actual.keys()-expected.keys()),
        "mismatched": {name: {"expected": expected[name], "actual": actual[name]}
                       for name in sorted(expected.keys() & actual.keys()) if expected[name]!=actual[name]},
    }
    if any(diff.values()):
        raise SystemExit(json.dumps(diff, indent=2))
    return len(actual)


def main():
    import numpy
    import scipy
    import torch

    if sys.version_info[:3] != (3, 10, 6):
        raise SystemExit("Expected Python 3.10.6")
    base = Path(sys.argv[1]).resolve()
    if Path(sys.base_prefix).resolve() != base or sys.prefix == sys.base_prefix:
        raise SystemExit("Unexpected Python base or missing virtual environment")
    count = inventory(Path(sys.argv[2]))
    if (numpy.__version__, scipy.__version__, torch.__version__) != ("2.2.6", "1.15.3", "2.11.0+cu126"):
        raise SystemExit("Imported versions differ from exact pins")
    if torch.version.git_version != "70d99e998b4955e0049d13a98d77ae1b14db1f45" or torch.version.cuda != "12.6":
        raise SystemExit("PyTorch revision or CUDA build differs from pins")
    for module in (numpy, scipy, torch):
        if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise SystemExit(f"Import escaped the worker environment: {module.__name__}")
    path = Path(inspect.getsourcefile(torch.lobpcg))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != "a26a20a42eab31cf2fedbbe70a94bb90249941d50965c24348775df0a754bff2":
        raise SystemExit("Installed LOBPCG source hash differs from the upstream pin")
    print(json.dumps(dict(python=sys.executable, base=str(base), torch=torch.__version__,
                          revision=torch.version.git_version, cuda_build=torch.version.cuda,
                          numpy=numpy.__version__, scipy=scipy.__version__, solver_sha256=sha,
                          distributions=count)))


if __name__ == "__main__":
    main()
