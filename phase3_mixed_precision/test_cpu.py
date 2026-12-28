import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from .study import fixture, stage, validate, policy, schedule
from .engine import Products


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = fixture(128,[.1,.1],171)

    def call(self, mode, cap=900):
        a,x,d,u = self.data
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"solver.py"
            scope = {"__file__":str(path),"__name__":"candidate"}
            exec(compile(stage(mode),str(path),"exec"),scope)
            run = scope["lobpcg"]
            t = []
            with torch.no_grad():
                e,v = run(torch.from_numpy(a),k=8,X=torch.from_numpy(x.copy()),largest=False,
                          tol=5e-9,niter=cap,method="ortho",tracker=lambda w:t.append(w.ivars["istep"]))
            self.assertEqual(t,list(range(1,len(t)+1)))
            self.assertLessEqual(len(t),cap)
            self.assertEqual(e.dtype,torch.float32 if mode=="M1" else torch.float64)
            info = run.receipts[0]
            result = validate(a,d,u,e.numpy(),v.numpy(),info["stages"][-1]["native"])
            print(mode,len(t),info["recovery"],result)
            return result,info

    def test_modes(self):
        for m in ["M0","M1","M2","M3"]:
            with self.subTest(mode=m):
                result,info = self.call(m)
                if m in ("M0","M3"):
                    self.assertTrue(result["valid"])
                if m in ("M2","M3"):
                    self.assertGreater(info["stages"][0]["products32"],0)
                if m=="M3":
                    self.assertEqual(len(info["stages"]),2)
                    self.assertTrue(info["recovery"])
                    self.assertEqual(info["stages"][1]["arithmetic"],"torch.float64")

    def test_budget(self):
        self.assertFalse(self.call("M3",4)[0]["valid"])

    def test_dtype(self):
        a = torch.eye(4,dtype=torch.float64)
        with self.assertRaises(TypeError):
            Products(a).matmul(a,a.float())

    def test_validation(self):
        a,x,d,u = self.data
        self.assertTrue(validate(a,d,u,d[:8],u,8)["valid"])
        for val in (np.nan,np.inf,1.):
            v=u.copy()
            v[0,0]=val
            self.assertFalse(validate(a,d,u,d[:8],v,8)["valid"])
        self.assertFalse(validate(a,d,u,d[:8],u,7)["valid"])
        self.assertFalse(validate(a,d,u,d[:8],np.zeros_like(u),8)["valid"])

    def test_contract(self):
        self.assertEqual(len(schedule("qualification")),8)
        with self.assertRaises(ValueError):
            policy({"code":"x"})
        with self.assertRaises(ValueError):
            stage("M4")
        for a,b in zip(self.data,fixture(128,[.1,.1],171)):
            np.testing.assert_array_equal(a,b)

    def test_resume(self):
        from .run import existing, seal, atomic
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"batch"
            self.assertIsNone(existing(folder,{}))
            folder.mkdir()
            with self.assertRaises(ValueError):
                existing(folder,{})
            b={"reps":1}
            atomic(folder/"result.json",dict(batch=b,rows=[{"status":"ERROR"}]))
            atomic(folder/"manifest.json",seal(folder))
            self.assertEqual(existing(folder,b)["rows"][0]["status"],"ERROR")
            (folder/"result.json").write_text("{}")
            with self.assertRaises(ValueError):
                existing(folder,b)

    def test_protected_harness_cpu_payload(self):
        # Only the public harness code runs here. No impersonation or CUDA.
        import sys
        from unittest.mock import patch
        from ai_lobpcg import worker
        from . import run
        def local(path,*args):
            task=run.read(path/"worker.json")
            task["device"]="cpu"
            run.atomic(path/"worker.json",task)
            with patch.object(sys,"argv",["worker.py",str(path),"local"]):
                worker.main(path)
            run.atomic(path/"integrity.json",dict(runtime_before=run.PIN,runtime_after=run.PIN))
            return "OK",0.
        with tempfile.TemporaryDirectory() as tmp, patch.object(run.restricted,"run",local):
            folder=Path(tmp)
            record=run.execute(folder,folder,schedule("qualification")[3])
            run.inspect_record(folder,record)
            self.assertTrue(all(r["valid"] for r in record["rows"]))

    def test_gaps(self):
        for gaps in ([.0001,.1],[.1,.0001]):
            a,x,d,u=fixture(128,gaps,172)
            np.testing.assert_allclose(np.diff(d)[[7,12]],gaps)

    def test_invalid_excluded(self):
        from .analysis import cells
        r=dict(n=128,gaps=[.1,.1],seed=1,mode="M0",warmup=False,valid=True,
               solver_seconds=1,total_seconds=2,valid_seconds=3)
        table=list(cells([r,dict(r,mode="M1",valid=False,valid_seconds=None),
                          dict(r,mode="M3",valid_seconds=2)]))
        self.assertIsNone(table[1]["speedup"])
        self.assertEqual(table[2]["speedup"],1.5)
