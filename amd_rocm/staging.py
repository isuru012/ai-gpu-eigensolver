from hashlib import sha256
from pathlib import Path
from amd_rocm.common import read, require
from phase3_review.prepare import payload

ROOT = Path(__file__).resolve().parents[1]
MODES = ("M0", "F17", "F25", "M3d")


def staged(mode, diagnostic=False):
    code = payload(mode).split(b"def adapter(fn, policy, profile):")[0]
    code += (ROOT / "phase3_screen/adapter.py").read_bytes()
    code += f"\nlobpcg=screen(lobpcg,{mode!r})\n".encode()
    if diagnostic:
        code += (ROOT / "phase3_calibrate/probes.py").read_bytes()
        code += f"\nlobpcg = instrument(lobpcg, {mode!r})\n".encode()
    pins = read(ROOT / "amd_rocm/nvidia_payloads.json")
    expected = pins["i" if diagnostic else "h"]["payloads"].get(mode)
    require(expected is None or sha256(code).hexdigest()==expected, "Archived NVIDIA payload changed")
    compile(code, "solver.py", "exec")
    return code
