import tempfile
from pathlib import Path
import json
import unittest
import torch
from .prepare import payload
from .policies import POLICIES,pair_signal
from phase3_mixed_precision.study import fixture,validate


class Review(unittest.TestCase):
    def test_mask(self):
        h=torch.tensor([1e-3,1e-7,0.],dtype=torch.float64)
        g=torch.tensor([1e-8,2e-7,0.],dtype=torch.float64)
        ratio,alarm=pair_signal(h,g,torch.ones_like(h),512)
        self.assertTrue(alarm and torch.isfinite(ratio).all())
        self.assertFalse(g.max()>=h.max())

    def test_payloads(self):
        torch.set_num_threads(1)
        a,x,d,u=fixture(128,[.1,.1],171)
        for p in sorted(POLICIES|{"M0"}):
            with self.subTest(policy=p),tempfile.TemporaryDirectory() as temp,torch.no_grad():
                compile(payload(p,True),"solver.py","exec")
                scope={"__file__":str(Path(temp)/"solver.py"),"__name__":"candidate"}
                exec(compile(payload(p),"solver.py","exec"),scope)
                steps=[]
                e,v=scope["lobpcg"](torch.from_numpy(a),X=torch.from_numpy(x.copy()),k=8,
                    niter=900,tol=5e-9,method="ortho",largest=False,
                    tracker=lambda w:steps.append((w.ivars["istep"],w.ivars["converged_count"])))
                row=json.loads((Path(temp)/"development.jsonl").read_text())
                self.assertEqual([s for s,c in steps],list(range(1,len(steps)+1)))
                self.assertLessEqual(len(steps),900)
                self.assertTrue(validate(a,d,u,e.numpy(),v.numpy(),steps[-1][1])["valid"])
                if p!="M0":
                    print(p,row["switch"],row["steps64"],len(row["history"]))
                    self.assertEqual(len(steps),row["switch"]+row["steps64"])
                    if p.startswith("F") or p=="Cold17":
                        self.assertFalse(row["history"])
