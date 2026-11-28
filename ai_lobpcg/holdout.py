"""Prepare private, fresh holdout fixtures and publish only an integrity commitment."""
import argparse
import gzip
import hashlib
from pathlib import Path
import secrets
import struct

import numpy as np
from scipy.linalg import eigh

from ai_lobpcg.inputs import LIMITS_PATH
from gpu_application.fixtures import FASHION, centered_kernel, digest
from gpu_application.run import native_tolerance
from gpu_baseline.common import read_json,write_json
from gpu_performance.cases import make_problem


def seal(root, data):
    root.mkdir(parents=True,exist_ok=False)
    # Official training indices outside the nested 2048/4096 development draw.
    name,md5,count=FASHION["train"]
    source=data/name
    if hashlib.md5(source.read_bytes()).hexdigest()!=md5:
        raise ValueError("Fashion-MNIST archive digest mismatch")
    with gzip.open(source,"rb") as stream:
        if struct.unpack(">IIII",stream.read(16))!=(2051,count,28,28):
            raise ValueError("Unexpected Fashion-MNIST IDX header")
        pixels=np.frombuffer(stream.read(),dtype=np.uint8).reshape(count,784)
    used=np.random.default_rng(42).permutation(count)[:4096]
    pool=np.setdiff1d(np.arange(count),used)
    private_seed=secrets.randbits(64)
    rng=np.random.default_rng(private_seed)
    indices=rng.choice(pool,size=4096,replace=False)
    matrix,_=centered_kernel(pixels[indices].astype(float)/255)
    values,basis=eigh(matrix,subset_by_index=(4096-9,4096-1),driver="evr")
    residuals=np.linalg.norm(matrix@basis-basis*values,axis=0)
    if values[1]-values[0]<=100*max(float(residuals.max()),np.finfo(float).eps*values[-1]):
        raise ValueError("Unresolved held-out Fashion cutoff")
    np.savez(root/"fashion.npz",matrix=matrix,values=values[:0:-1],basis=basis[:,:0:-1],indices=indices)
    # Keep k=17 and width 28 while varying the grid geometry.
    grid={"id":"sealed-grid","family":"grid","grid":[112,136],"k":17,"block":28}
    a,_,spectrum=make_problem(grid,42,0)
    if spectrum[17]-spectrum[16]<=64*np.finfo(float).eps*spectrum[-1]:
        raise ValueError("Sealed grid cuts a repeated cluster")
    np.savez(root/"grid.npz",data=a.data,indices=a.indices,indptr=a.indptr,spectrum=spectrum)
    metadata=dict(private_seed=private_seed,initial_seeds=[secrets.randbits(64),secrets.randbits(64)],
                  files={name:digest(root/name) for name in ("fashion.npz","grid.npz")},
                  grid=grid,source_sha256=digest(source))
    write_json(root/"seal.json",metadata)
    print(digest(root/"seal.json"))


def load_sealed(root, limits):
    from scipy import sparse
    metadata=read_json(root/"seal.json")
    for name,sha in metadata["files"].items():
        if digest(root/name)!=sha:
            raise ValueError("Sealed data checksum changed")
    with np.load(root/"fashion.npz",allow_pickle=False) as f:
        matrix,values,basis=f["matrix"],f["values"],f["basis"]
    norm=float(values[0])
    candidate={"tol":5e-9,"scaled":True,"tolerance_factor":0.5}
    yield {"id":"sealed-fashion","family":"kernel","k":8},matrix,values,basis,norm,13,native_tolerance(candidate,norm,limits),True,metadata["files"]["fashion.npz"]
    grid=metadata["grid"]
    with np.load(root/"grid.npz",allow_pickle=False) as f:
        n=int(np.prod(grid["grid"]))
        a=sparse.csr_matrix((f["data"],f["indices"],f["indptr"]),shape=(n,n))
        spectrum=f["spectrum"]
    yield grid,a,spectrum,None,float(spectrum[-1]),28,5e-9,False,metadata["files"]["grid.npz"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_output",type=Path)
    parser.add_argument("--data",type=Path,default=Path("artifacts/application-inputs"))
    args=parser.parse_args()
    seal(args.private_output,args.data)
