"""Generate on the server or verify byte-identical Stage H fixtures."""
import argparse
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

import numpy as np
from scipy import sparse
from gpu_convergence.analysis import grid_reference
from gpu_performance.cases import make_problem
from phase3_transfer.fixtures import CASES, THERMAL_SHA256, build
from amd_rocm.common import ROOT, digest, inventory, preflight, read, require, resources, save

LARGE = {"hadamard16384": (16384, False, False), "hadamard32768": (32768, False, False),
         "grid512x640": (512*640, False, True), "grid1024x1280": (1024*1280, False, True)}
QUALIFICATION = {"qual-dense": (512, False, False), "qual-coo": (512, False, True)}
FORMATS = {**CASES, **LARGE, **QUALIFICATION}
SOURCE = {
    "train-images-idx3-ubyte.gz": (
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"),
    "thermal1.tar.gz": (
        "https://suitesparse-collection-website.herokuapp.com/MM/Schmid/thermal1.tar.gz",
        "4ebbb19456524192a32195108954a4442db45833088e1c016a5ebc05b7d0a444"),
}
PIN = ROOT / "amd_rocm/stage_h_reference.json"


def download(dest, url, sha):
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            temp = Path(out.name)
            try:
                with urlopen(url, timeout=60) as source:
                    shutil.copyfileobj(source, out)
                out.close()
                require(digest(temp) == sha, f"Download digest mismatch: {dest.name}")
                temp.rename(dest)
            finally:
                temp.unlink(missing_ok=True)
    require(digest(dest) == sha, f"Cached source digest mismatch: {dest.name}")


def fetch():
    dest = Path("artifacts/application-inputs")
    dest.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in SOURCE.items():
        download(dest / name, url, sha)
    matrix = dest / "thermal1.mtx"
    if not matrix.exists():
        with tarfile.open(dest / "thermal1.tar.gz", "r:gz") as source:
            member = source.getmember("thermal1/thermal1.mtx")
            require(member.isfile(), "Unexpected thermal1 member")
            with source.extractfile(member) as data:
                content = data.read()
        from hashlib import sha256
        require(sha256(content).hexdigest() == THERMAL_SHA256, "thermal1 member digest")
        with matrix.open("xb") as stream:
            stream.write(content)
    require(digest(matrix) == THERMAL_SHA256, "Cached thermal1 member digest")


def large(case, out):
    n, _, is_sparse = LARGE[case]
    if is_sparse:
        grid = tuple(map(int, case[4:].split("x")))
        a, _, _ = make_problem(dict(family="grid", grid=grid, k=8, block=13), 0, 0)
        d, _, end, _, u = grid_reference(grid, 8)
        require(end == 8, "Grid target cuts a repeated cluster")
        norm = float(d[-1])
        meta = dict(grid=grid)
    else:
        d = np.r_[np.linspace(.25, .5, 8), np.linspace(.52, 2., n-8)]
        transformer = d.copy()
        for j in (2**i for i in range(n.bit_length()-1)):
            block = transformer.reshape(-1, 2*j)
            left, right = block[:, :j].copy(), block[:, j:].copy()
            block[:, :j], block[:, j:] = left+right, left-right
        transformer /= n
        index = np.arange(n, dtype=np.uint64)
        a = np.lib.format.open_memmap(out / "matrix.npy", "w+", np.float64, (n, n))
        for start in range(0, n, 128):
            a[start:start+128] = transformer[index[start:start+128, None] ^ index]
        a.flush()
        u = (1. - 2.*(np.bitwise_count(index[:, None] & index[:8]) % 2))/np.sqrt(n)
        norm, meta = 2., dict(orientation="normalized Walsh-Hadamard")
    x = np.random.default_rng(8201).standard_normal((n, 13))
    residual = float(np.max(np.linalg.norm(a@u - u*d[:8], axis=0)))
    orth = float(np.linalg.norm(u.T@u - np.eye(8), "fro"))
    gap = float(d[8]-d[7])
    require(residual <= 1e-9 and orth <= 1e-10 and gap > 100*max(residual, np.finfo(float).eps*norm),
            "Large fixture reference resolution")
    return a, x, d[:8], u, dict(meta, norm=norm, gap=gap, reference_residual=residual,
                                reference_orth=orth, tol=min(5e-9, 1e-7/(2*norm*np.sqrt(1+1e-8))))


def source_files(root):
    return inventory(root, ("manifest.json",))


def qualification(root):
    root.mkdir(parents=True)
    for name, (n, _, is_sparse) in QUALIFICATION.items():
        dest = root / name
        dest.mkdir()
        rng = np.random.default_rng(8201)
        spectrum = np.r_[np.linspace(.25, .5, 8), np.linspace(1., 2., n-8)]
        if is_sparse:
            diagonal = np.arange(n, dtype=np.int64)
            np.savez(dest / "a.npz", indices=np.vstack((diagonal, diagonal)), data=spectrum)
            basis = np.eye(n, 8)
        else:
            q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            a = (q * spectrum) @ q.T
            a = (a + a.T) / 2
            basis = q[:, :8]
            np.savez(dest / "a.npz", matrix=a)
        np.save(dest / "x.npy", rng.standard_normal((n, 13)), allow_pickle=False)
        np.savez(dest / "reference.npz", values=spectrum[:8], vectors=basis)
        save(dest / "meta.json", dict(norm=2., gap=.5, tol=5e-9))
    save(root / "manifest.json", dict(identity="synthetic-qualification", files=source_files(root)))
    verify(root)


def verify(root):
    manifest = read(root / "manifest.json")
    require(manifest["files"] == source_files(root), "Fixture file identity mismatch")
    if manifest["identity"] == "exact-nvidia-stage-h":
        require(manifest["files"] == read(PIN)["files"], "Exact fixture pin mismatch")
    return manifest


def prepare(root, group, exact=None):
    registration = read(PIN)
    if exact:
        require(group == "matched" and digest(exact / "manifest.json") == registration["manifest_sha256"],
                "Unexpected exact source")
        require(source_files(exact) == registration["files"], "Exact source file digests")
    root.mkdir(parents=True)
    cases = CASES if group == "matched" else LARGE
    for case, (n, _, is_sparse) in cases.items():
        dest = root / case
        preflight(root, resources(n, 5*n if is_sparse else 0, is_sparse, prepare=True))
        if exact:
            shutil.copytree(exact / case, dest)
            continue
        dest.mkdir()
        print(f"Preparing {case}", flush=True)
        if case in CASES:
            a, x, values, basis, meta = build(case)
            for metric in ("norm", "gap", "tol"):
                require(np.isclose(meta[metric], registration["cases"][case][metric], rtol=1e-9, atol=0),
                        f"Registered {metric} mismatch in {case}")
            meta["tol"] = registration["cases"][case]["tol"]
        else:
            a, x, values, basis, meta = large(case, dest)
        if is_sparse:
            coo = a.tocoo()
            np.savez(dest / "a.npz", indices=np.vstack((coo.row, coo.col)).astype(np.int64), data=coo.data)
        elif case in CASES:
            np.savez(dest / "a.npz", matrix=a)
        np.save(dest / "x.npy", x)
        np.savez(dest / "reference.npz", values=values, vectors=basis)
        save(dest / "meta.json", meta)
        del a, x, values, basis
    identity = "exact-nvidia-stage-h" if exact else "matched-recipe" if group == "matched" else "amd-extension"
    save(root / "manifest.json", dict(identity=identity, files=source_files(root)))
    verify(root)


def matrix(folder, case, coo=False):
    n, _, is_sparse = FORMATS[case]
    if (folder / "matrix.npy").exists():
        return np.load(folder / "matrix.npy", mmap_mode="r", allow_pickle=False)
    with np.load(folder / "a.npz", allow_pickle=False) as data:
        if not is_sparse:
            return data["matrix"]
        if coo:
            return data["indices"], data["data"]
        return sparse.coo_matrix((data["data"], data["indices"]), shape=(n,n)).tocsr()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("qualification","matched","large","fetch","verify"))
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--exact", type=Path)
    args = parser.parse_args()
    if args.group == "fetch":
        fetch()
    elif args.group == "verify":
        print(verify(args.root)["identity"])
    elif args.group == "qualification":
        qualification(args.root)
    else:
        prepare(args.root, args.group, args.exact)
