#!/usr/bin/env bash
set -euo pipefail
umask 077
python3 -B -m stage_k.package
python3 -m venv .cuda-venv
mkdir -p environment
.cuda-venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu126 --report environment/torch.json torch==2.11.0
.cuda-venv/bin/python -m pip install --only-binary=:all: --report environment/reference.json numpy==2.2.6 scipy==1.15.3
.cuda-venv/bin/python -m pip check
.cuda-venv/bin/python -m pip freeze --all > environment/freeze.txt
nvidia-smi -q > environment/nvidia-smi.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .cuda-venv/bin/python -B -m unittest stage_k.test_stage_k
