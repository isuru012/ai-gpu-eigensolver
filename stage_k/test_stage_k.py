import unittest
import numpy as np
from stage_k.fixtures import spectrum
from stage_k.model import forecast,extend
from stage_k.run import estimate,source

class Offline(unittest.TestCase):
    def test_known_spectrum(self):
        p,g,d,u=spectrum(128,16,72)
        a=g[p[:,None]^p]
        np.testing.assert_allclose(a@u,u*d,atol=1e-14)
    def test_forecast(self):
        self.assertLess(forecast([1.,1.],[.1,.2],5,.01,.8,900),90)
        self.assertFalse(extend(dict(rho=.8,fp64=1.,mixed=1.,monitor=5.),[1.],[1.],5,.01))
    def test_payloads(self):
        m=dict(n=512,nnz=512**2,k=16,block=24,sparse=False)
        cost=dict(rho=.8,fp64=1.,mixed=.1,monitor=.1,baseline=100,finish17=30,cast=.1,repair=.1)
        for method in ("M0","F17","F25","size","K"):
            _,data=source(method,m,None,cost=cost)
            compile(data,"solver.py","exec")
        self.assertGreater(estimate(m,True),estimate(m,False))
    def test_cpu_fixed(self):
        import torch
        from pathlib import Path
        import tempfile
        p,g,d,q=spectrum(128,16,73)
        m=dict(n=128,k=16,block=24,sparse=False)
        cost=dict(rho=.8,fp64=1.,mixed=.1,monitor=.1,baseline=100,finish17=30,cast=.1,repair=.1)
        for method in ("F17","K"):
            _,data=source(method,m,None,cost=cost)
            with tempfile.TemporaryDirectory() as tmp:
                ns={"__file__":str(Path(tmp)/"solver.py"),"__name__":"test_payload"}
                exec(data,ns)
                torch.set_num_threads(1)
                e,v=ns["lobpcg"](torch.from_numpy(g[p[:,None]^p]),k=16,
                    X=torch.from_numpy(np.random.default_rng(74).normal(size=(128,24))),
                    largest=False,niter=900,tol=5e-9,method="ortho",tracker=lambda w:None)
                np.testing.assert_allclose(e.numpy(),d[:16],atol=1e-5,rtol=0)
