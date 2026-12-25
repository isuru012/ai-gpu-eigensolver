#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
python3 -B - <<'PY'
import sys
from amd_rocm.common import read
from amd_rocm.package import identity
from pathlib import Path
assert sys.platform == "linux" and sys.version_info[:2] == (3, 12), "Use Linux Python 3.12"
assert read(Path("PORTABLE_MANIFEST.json")) == identity(), "Portable source manifest mismatch"
PY
python3 -m venv .rocm-venv
if [[ ! -e environment/pip-freeze.txt ]]; then
  mkdir -p environment
  .rocm-venv/bin/python -m pip install --only-binary=:all: \
      --report environment/torch-install.json --index-url https://download.pytorch.org/whl/rocm7.2 torch==2.11.0
  .rocm-venv/bin/python -m pip install --only-binary=:all: \
      --report environment/reference-install.json --index-url https://pypi.org/simple numpy==2.2.6 scipy==1.15.3
  .rocm-venv/bin/python -m pip check
  .rocm-venv/bin/python -m pip freeze --all > environment/pip-freeze.txt
fi
.rocm-venv/bin/python -m pip check
diff -u environment/pip-freeze.txt <(.rocm-venv/bin/python -m pip freeze --all)
command -v rocminfo >/dev/null
rocminfo > environment/rocminfo.txt
if command -v amd-smi >/dev/null; then amd-smi version > environment/amd-smi-version.txt; fi
.rocm-venv/bin/python -B -m unittest amd_rocm.test_portable
