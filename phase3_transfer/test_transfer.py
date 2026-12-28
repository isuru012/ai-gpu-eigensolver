import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from .adaptive import decide
from .broker import schedule, staged, summarize, task
from .fixtures import build


class TransferTests(unittest.TestCase):
    def test_budget_and_both_ends(self):
        jobs = schedule()
        self.assertEqual(len(jobs),20)
        self.assertEqual(sum(len(task(j, {"tol":1e-10})["jobs"]) for j in jobs),80)
        self.assertEqual({(j["largest"],j["sparse"]) for j in jobs},
                         {(True,True),(True,False),(False,True),(False,False)})

    def test_references(self):
        for case in ("controlled512","grid48x60"):
            a,x,e,u,meta = build(case)
            self.assertEqual(u.shape,(len(x),8))
            self.assertGreater(meta["gap"],0)
            self.assertLessEqual(meta["tol"], 5e-9)

    def test_sparse_largest_mixed_smoke(self):
        # Exact positive diagonal, known largest values. Exercises actual staged source.
        n = 64
        i = torch.arange(n)
        values = torch.linspace(.5,2,n,dtype=torch.float64)
        a = torch.sparse_coo_tensor(torch.stack((i,i)),values,(n,n),check_invariants=True).coalesce()
        x = torch.from_numpy(np.random.default_rng(42).normal(size=(n,13)))
        for mode in ("M0","F17","F25","M3d"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as nonce:
                file = Path(nonce)/"solver.py"
                file.write_bytes(staged(mode))
                solver = runpy.run_path(str(file))["lobpcg"]
                with torch.no_grad():
                    e,v = solver(a, k=8, X=x.clone(), largest=True, niter=900, tol=5e-9,
                                 method="ortho",tracker=lambda _:None)
                np.testing.assert_allclose(e.numpy(), values.flip(0)[:8].numpy(), atol=1e-5)
                self.assertLess(torch.linalg.vector_norm(a@v-v*e,dim=0).max().item(),1e-7)

    def test_per_column_bottleneck(self):
        params = dict(rho64=.5,low_cost=1,high_cost=5,monitor_cost=.1,step=17,reserve=450)
        good = [[a,a] for a in (.008,.004,.002,.001)]
        stuck = [[a,.002] for a in (.008,.004,.002,.001)]
        self.assertEqual(decide(good,[1e-7]*2,[1e-9]*2,**params),"continue")
        self.assertEqual(decide(stuck,[1e-7]*2,[1e-9]*2,**params),"switch")
        self.assertEqual(decide(good,[1e-7]*2,[1e-9]*2,**(params|{"step":449})),"switch")

    def test_summary_requires_valid_reference_and_reuses_route(self):
        records = [dict(batch=j, rows=[dict(warmup=False, valid=j["mode"]!="M0",
                       valid_seconds=1., solver_seconds=.6, total_seconds=.8)]*3)
                   for j in schedule()]
        output = summarize(records)
        self.assertTrue(all(r["valid_speedup_vs_m0"] is None for r in output["results"]))
        self.assertEqual(len(output["size_policy_reuses"]), 5)
