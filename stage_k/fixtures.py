"""CPU-only fixture preparation."""
import argparse
from pathlib import Path
import tarfile
import shutil
import numpy as np
from scipy.io import mmread
from scipy.sparse.linalg import eigsh
from stage_k.common import digest,save,require

SCIENCE={"bmw7st_1":(141347,7318399),"audikw_1":(943695,77651847)}

def spectrum(n,k,seed):
    require(n&(n-1)==0 and 0<k<n-1,"Power of two with an exterior gap required")
    d=np.r_[.25+.01*np.arange(33),np.linspace(.60,2,n-33)]
    g=d.copy()
    for j in (2**i for i in range(n.bit_length()-1)):
        z=g.reshape(-1,2*j)
        left,right=z[:,:j].copy(),z[:,j:].copy()
        z[:,:j],z[:,j:]=left+right,left-right
    p=np.random.default_rng(seed).permutation(n).astype("uint64")
    q=(1.-2.*(np.bitwise_count(p[:,None]&np.arange(k+1,dtype="uint64"))%2))/np.sqrt(n)
    return p,g/n,d[:k+1],q

def prepare(out,kind,n,k,b,seed,archive=None,pin=None):
    require(0<k<=b and 3*b<=n,"Block must satisfy k <= b <= n/3")
    require(shutil.disk_usage(out.parent).free>(9*n*n if kind=="dense" else 4*1024**3),"Fixture disk preflight")
    out.mkdir()
    largest=kind!="dense"
    if not largest:
        p,g,e,u=spectrum(n,k,seed)
        a=np.lib.format.open_memmap(out/"matrix.npy","w+",np.float64,(n,n))
        for i in range(0,n,128):
            a[i:i+128]=g[p[i:i+128,None]^p]
        a.flush()
        norm=2.
    else:
        require(pin and digest(archive)==pin,"SuiteSparse archive pin")
        with tarfile.open(archive) as tf, tf.extractfile(f"{kind}/{kind}.mtx") as stream:
            a=mmread(stream).tocsr().astype(np.float64)
        a.sum_duplicates()
        a.eliminate_zeros()
        require(a.shape==(n,n) and (n,a.nnz)==SCIENCE[kind] and (a-a.T).nnz==0,"Catalog or symmetry mismatch")
        v=np.random.default_rng(seed).standard_normal(n)
        e,u=eigsh(a,k=k+1,which="LA",tol=1e-13,v0=v,maxiter=10000)
        e,u=e[::-1],u[:,::-1]
        check=eigsh(a,k=k+2,which="LM",tol=1e-13,v0=v[::-1].copy(),maxiter=10000,return_eigenvectors=False)
        np.testing.assert_allclose(e,np.sort(check)[::-1][:k+1],rtol=1e-10,atol=1e-10)
        norm=float(e[0])
        coo=a.tocoo()
        np.savez(out/"a.npz",indices=np.vstack((coo.row,coo.col)).astype("int64"),data=coo.data)
    r=float(np.linalg.norm(a@u-u*e,axis=0).max())
    gap=float(abs(e[k]-e[k-1]))
    require(r<=1e-9 and np.linalg.norm(u.T@u-np.eye(k+1),"fro")<=1e-10 and
            gap>100*max(r,np.finfo(float).eps*norm),"Reference qualification failed")
    np.save(out/"x.npy",np.random.default_rng(seed+1).standard_normal((n,max(64,b)))[:,:b].copy())
    np.savez(out/"reference.npz",values=e[:k],vectors=u[:,:k])
    save(out/"meta.json",dict(n=n,k=k,block=b,seed=seed,norm=norm,gap=gap,reference_residual=r,
         sparse=largest,largest=largest,tol=min(5e-9,1e-7/(2*norm*np.sqrt(1+1e-8))),
         nnz=a.nnz if largest else n*n,archive_sha256=pin))
    save(out/"manifest.json",{f.name:digest(f) for f in out.iterdir()})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("kind",choices=("dense",*SCIENCE))
    for key in ("n","k","b","seed"): p.add_argument(key,type=int)
    p.add_argument("--archive",type=Path)
    p.add_argument("--pin")
    prepare(**vars(p.parse_args()))
