"""Trusted CPU-only holdout creation. Print only the commitment."""
import gzip
import hashlib
from pathlib import Path
import secrets
import struct
import tarfile
import tempfile

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.io import mmread
from scipy.sparse.linalg import eigsh

from gpu_application.fixtures import centered_kernel
from precision_policy_search import experiment as design

h=design.stage_i.h
ROOT=design.HOLDOUT
SOURCES=h.REPO/"artifacts/stage-j-source-inputs"
ARCHIVES={
    "kmnist-test.gz":"edd7a857845ad6bb1d0ba43fe7e794d164fe2dce499a1694695a792adfac43c5",
    "thermomech_TK.tar.gz":"514e759328be965d3251535476445139780b34c4cf19bdfab4c2365367dcd0c4",
}


def check_reference(a,values,vectors,norm):
    residual=float(max(np.linalg.norm(a@vectors-vectors*values,axis=0)))
    orth=float(np.linalg.norm(vectors.T@vectors-np.eye(9),"fro"))
    gap=float(abs(values[8]-values[7]))
    if not np.isfinite([residual,orth,gap,norm]).all() or norm<=0 or residual>1e-9 or orth>1e-10:
        raise ValueError("Holdout CPU reference failed")
    if gap<=100*max(residual,np.finfo(float).eps*norm):
        raise ValueError("Holdout cutoff is unresolved")
    return dict(norm=norm, gap=gap, reference_residual=residual,reference_orth=orth,
                tol=min(5e-9,1e-7/(2*norm*np.sqrt(1+1e-8))))


def kernel(rng):
    path=SOURCES/"kmnist-test.gz"
    if hashlib.md5(path.read_bytes()).hexdigest()!="5c965bf0a639b31b8f53240b1b52f4d7":
        raise ValueError("KMNIST IDX MD5 mismatch")
    with gzip.open(path,"rb") as f:
        if struct.unpack(">IIII",f.read(16))!=(2051,10000,28,28):
            raise ValueError("KMNIST header mismatch")
        pixels=np.frombuffer(f.read(),np.uint8).reshape(10000,784)
    indices=rng.choice(len(pixels),4096,replace=False)
    a,scale=centered_kernel(pixels[indices].astype(np.float64)/255)
    values,vectors=eigh(a,subset_by_index=(len(a)-9,len(a)-1),driver="evr")
    return a,values[::-1],vectors[:,::-1],float(values[-1]),dict(indices=indices.tolist(),scale=scale)


def thermal(rng):
    with tarfile.open(SOURCES/"thermomech_TK.tar.gz") as archive:
        member=archive.getmember("thermomech_TK/thermomech_TK.mtx")
        if not member.isfile():
            raise ValueError("Unexpected Matrix Market entry")
        with archive.extractfile(member) as f:
            a=sparse.csr_matrix(mmread(f),dtype=np.float64)
    a.sum_duplicates()
    a.eliminate_zeros()
    if a.shape!=(102158,102158) or a.nnz!=711558 or (a-a.T).nnz:
        raise ValueError("SuiteSparse catalog mismatch")
    values,vectors=eigsh(a,k=9,which="LA",v0=rng.standard_normal(a.shape[0]),tol=1e-12,maxiter=10000)
    cross=eigsh(a,k=11,which="LM",v0=rng.standard_normal(a.shape[0]),tol=1e-12,
                maxiter=10000,return_eigenvectors=False)
    np.testing.assert_allclose(np.sort(cross)[-9:],values,rtol=1e-10,atol=1e-10)
    return a,values[::-1],vectors[:,::-1],float(values[-1]),{}


def controlled(rng):
    n=3072
    q,r=np.linalg.qr(rng.standard_normal((n,n)))
    q*=np.sign(np.diag(r))
    spectrum=np.r_[np.linspace(.25,.5,8),np.linspace(.501,.73,5),.95+1.05*np.linspace(0,1,n-13)**1.4]
    a=(q*spectrum)@q.T
    a=(a+a.T)*.5
    return a,spectrum[:9],q[:,:9],float(spectrum[-1]),{}


def prepare():
    h.require(not ROOT.exists(),"Holdout already sealed")
    h.require(h.digest(design.DESIGN)==design.DIGEST.read_text().strip(),"Stage J design identity")
    for name,expected in ARCHIVES.items():
        h.require(h.digest(SOURCES/name)==expected,"Holdout source digest changed")
    seed=secrets.randbits(64)
    rng=np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(prefix="phase3-j-holdout-",dir=ROOT.parent) as temp:
        pending=Path(temp)/ROOT.name
        pending.mkdir()
        cases=[]
        for i,(build,largest) in enumerate(((kernel,True),(thermal,True),(controlled,False)),1):
            a,values,basis,norm,extra=build(rng)
            shape=a.shape
            fmt=sparse.issparse(a)
            meta=check_reference(a,values,basis,norm)
            initial=rng.standard_normal((shape[0],13))
            name=f"fixture-{i}.npz"
            operator={"matrix":a}
            if fmt:
                coo=a.tocoo()
                operator=dict(indices=np.vstack((coo.row,coo.col)).astype(np.int64),data=coo.data)
            np.savez(pending/name,**operator,initial=initial,values=values[:8],basis=basis[:,:8])
            cases.append(dict(id=i,n=shape[0],largest=largest,sparse=fmt,k=8,block=13,
                              file=name,**meta,**extra))
        h.save(pending/"seal.json",dict(design=h.digest(design.DESIGN),source_hashes=ARCHIVES,private_seed=seed,
               cases=cases,files={p.name:h.digest(p) for p in pending.iterdir()}))
        pending.rename(ROOT)
    print(h.digest(ROOT/"seal.json"))


if __name__=="__main__":
    prepare()
