"""Pin wheel URLs and hashes from the first successful ROCm installation."""
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from amd_rocm.common import read, require

HOSTS = {"download.pytorch.org", "download-r2.pytorch.org", "files.pythonhosted.org"}


def lock(reports, output):
    lines = {}
    for report in reports:
        for item in read(report)["install"]:
            name = item["metadata"]["name"]
            info = item["download_info"]
            url = info["url"]
            parsed = urlsplit(url)
            pin = info["archive_info"]["hashes"]["sha256"]
            require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and
                    parsed.scheme == "https" and parsed.netloc in HOSTS and
                    parsed.path.endswith(".whl") and not parsed.query and not parsed.fragment and
                    not any(c.isspace() for c in url) and re.fullmatch(r"[0-9a-f]{64}", pin),
                    f"Unexpected wheel origin or hash: {name}")
            key = re.sub(r"[-_.]+", "-", name.lower())
            line = f"{name} @ {url} --hash=sha256:{pin}"
            require(key not in lines or lines[key] == line, f"Conflicting wheel resolutions: {name}")
            lines[key] = line
    require({"torch", "numpy", "scipy"} <= lines.keys(), "Incomplete ROCm wheel lock")
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        draft = Path(stream.name)
        stream.write("".join(lines[name] + "\n" for name in sorted(lines)).encode("ascii"))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if os.name == "nt":
            draft.rename(output)
        else:
            os.link(draft, output)
    finally:
        draft.unlink(missing_ok=True)


if __name__ == "__main__":
    root = Path("environment")
    lock((root / "torch-install.json", root / "reference-install.json"), Path("rocm-wheels.lock"))
