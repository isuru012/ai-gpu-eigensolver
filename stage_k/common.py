import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

GIB = 1024**3
QUALIFICATION_INTERRUPTED = 75
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b""):
            result.update(block)
        return result.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    # Create-only publication. A crash cannot leave a half-written receipt.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write((json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if os.name == "nt":
            temp.rename(path)  # Windows rename fails when the destination exists.
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def inventory(folder, exclude=()):
    return {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.relative_to(folder).as_posix() not in exclude}


def require(check, message):
    if not check:
        raise ValueError(message)


def free_host():
    rows = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(rows["MemAvailable"].split()[0]) * 1024
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.exists() and limit.read_text().strip() != "max":
        available = min(available, int(limit.read_text()) -
                        int(limit.with_name("memory.current").read_text()))
    return available


def resources(n, nnz, sparse, prepare=False):
    matrix = 32 * nnz if sparse else 8 * n**2
    # FP64+FP32 operators, duplicated inputs, work blocks and reserve.
    gpu = 2 * matrix + 8 * n * 13 * 32 + 2 * GIB
    host = (4 if prepare else 3) * matrix + 8 * n * 13 * 16 + 2 * GIB
    return dict(gpu=gpu, host=host, disk=2 * matrix + GIB)


def preflight(path, estimate, gpu_free=None):
    require(free_host() >= estimate["host"], "Insufficient available host memory")
    require(shutil.disk_usage(path).free >= estimate["disk"], "Insufficient free disk")
    if gpu_free is not None:
        require(gpu_free >= estimate["gpu"], "Insufficient free GPU memory")
