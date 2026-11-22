"""Provision the pinned upstream CUDA wheel in a new Python 3.10 environment."""

import argparse
from pathlib import Path
import subprocess
import sys
import venv

from gpu_baseline.common import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", type=Path)
    parser.add_argument("--constraints", type=Path, help="Package freeze from a prior build")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 10):
        parser.error("Run this setup with Python 3.10")
    args.environment.mkdir(parents=True)
    venv.EnvBuilder(with_pip=True).create(args.environment)
    executable = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    python = args.environment / executable
    install = [python, "-m", "pip", "install", "--only-binary=:all:"]
    if args.constraints is not None:
        install += ["--constraint", args.constraints]
    config = read_json(Path(__file__).with_name("benchmark.json"))
    version = config["gpu_solver"]["version"]
    subprocess.run(install + ["numpy==2.2.6", "scipy==1.15.3"], check=True)
    subprocess.run(install + [
        "--index-url", "https://download.pytorch.org/whl/cu126", f"torch=={version}",
    ], check=True)
    subprocess.run([python, "-m", "pip", "check"], check=True)
    packages = subprocess.check_output([python, "-m", "pip", "freeze", "--all"], text=True)
    (args.environment / "resolved-packages.txt").write_text(packages, encoding="utf-8")
    subprocess.run([python, "-c",
                    "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"],
                   check=True)


if __name__ == "__main__":
    main()
