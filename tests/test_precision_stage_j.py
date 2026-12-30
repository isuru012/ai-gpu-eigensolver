import tempfile
import unittest
import runpy
from pathlib import Path
import torch

from phase3_calibrate.model import Costs
from precision_policy_search import experiment as e
from precision_policy_search.policy import Estimate,choose,should_continue
from stage_i_results.predict import forecast_steps,future_residual
from stage_j_holdout.payload import render
from stage_j_execution.controller import develop


class StageJTests(unittest.TestCase):
    def test_equal_budget_and_schedule(self):
        jobs=e.schedule()
        self.assertEqual(len(jobs),24)
        for t in e.TRAJECTORIES:
            for m in e.ARMS:
                self.assertEqual(sum(r["trajectory"]==t and r["arm"]==m for r in jobs),4)
        self.assertEqual(len(jobs)*len(e.DEVELOPMENT)*4+24+72+36,420)

    def test_result_feedback_is_whitelisted(self):
        row=dict(workload="c1",repeat=1,status="RETURNED",solver_seconds=.2,total_seconds=.3,
                 valid=False,valid_seconds=None,reason="residual",residual=.02)
        a=e.feedback("runtime_only",[row])[0]
        b=e.feedback("correctness_aware",[row])[0]
        self.assertEqual(a,{k:v for k,v in b.items() if k!="numerical"})
        self.assertTrue(set(a).isdisjoint({"reason","valid","valid_seconds","residual"}))
        self.assertFalse(b["numerical"]["valid"])
        with self.assertRaises(ValueError):
            e.feedback("runtime_only",[{**row,"status":"INVALID"}])

    def test_holdout_is_not_opened_before_nomination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(ValueError,"remains sealed"):
                e.released_holdout(root,"none",{},[])
            slots=[(r["trajectory"],r["round"],r["arm"]) for r in e.schedule()]
            noms={(t,a):"M0" for t in e.TRAJECTORIES for a in e.ARMS}
            (root/"case.npz").write_bytes(b"test")
            e.stage_i.h.save(root/"seal.json",{"files":{"case.npz":e.stage_i.h.digest(root/"case.npz")}})
            pin=e.stage_i.h.digest(root/"seal.json")
            self.assertIn("case.npz",e.released_holdout(root,pin,noms,slots))
            (root/"case.npz").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError,"changed"):
                e.released_holdout(root,pin,noms,slots)

    def test_invalid_candidate_cannot_win(self):
        rows=[dict(valid=True, valid_seconds=.5)]*3
        invalid=[dict(valid=False,valid_seconds=None)]*3
        self.assertEqual(e.nominate({1:{"x":invalid},2:{"x":rows}},{"x":1.}),2)
        self.assertEqual(e.nominate({1:{"x":invalid}},{"x":1.}),"M0")

    def test_no_future_finishing_data_and_memory_fallback(self):
        profile=Estimate(Costs(.02,.004,.01,.002,.0001),90,15,12,.75)
        raw='{"family":"cost","cadence":5,"horizon":3,"floor_multiplier":1,"margin_percent":0}'
        self.assertEqual(choose(raw,4096,False,False,profile),("M0",None))
        kind,rule=choose(raw,4096,False,True,profile)
        self.assertEqual(kind,"cost")
        self.assertTrue(should_continue(rule,profile,15,10,[.1,.09],[.01,.02],1e-7,1e-8))
        self.assertFalse(should_continue(rule,profile,15,10,[.1,.09],[.01,.09],1e-7,1e-8))
        self.assertFalse(should_continue(rule,profile,449,444,[.1],[.01],1e-7,1e-8))
        self.assertEqual(forecast_steps(1e-6,1e-7,.5),4)
        self.assertEqual(future_residual(.1,.2,5,3,1e-7),.2)

    def test_trusted_bounded_policy_payload_cpu(self):
        profile=Estimate(Costs(.02,.004,.01,.002,.0001),90,15,12,.75)
        raw='{"family":"cost","cadence":5,"horizon":3,"floor_multiplier":1,"margin_percent":0}'
        n=42
        values=torch.linspace(.25,2,n,dtype=torch.float64)
        x=torch.randn(n,13,dtype=torch.float64,generator=torch.Generator().manual_seed(41))
        for sparse in (False,True):
            with self.subTest(sparse=sparse), tempfile.TemporaryDirectory() as d:
                matrix=torch.diag(values)
                if sparse:
                    matrix=matrix.to_sparse_coo().coalesce()
                method,source=render(raw,n,sparse,True,profile)
                self.assertEqual(method,"cost")
                file=Path(d)/"solver.py"
                file.write_bytes(source)
                solver=runpy.run_path(str(file))["lobpcg"]
                with torch.no_grad():
                    e,v=solver(matrix,k=8,X=x,largest=True,niter=900,tol=5e-9,
                               method="ortho",tracker=lambda _:None)
                torch.testing.assert_close(e,values[-8:].flip(0),rtol=0,atol=1e-9)
                self.assertLess(torch.linalg.norm(matrix@v-v*e,dim=0).max().item(),1e-7)

    def test_mock_registered_trajectories_complete_then_resume_without_repeats(self):
        menu=[dict(family="fp64"),dict(family="size"),dict(family="fixed",step=17),dict(family="fixed",step=25)]
        queue={str(t):menu for t in e.TRAJECTORIES}
        references={str(t):{name:1. for name in e.DEVELOPMENT} for t in e.TRAJECTORIES}
        calls=[]
        def proposer(job,previous):
            self.assertEqual(len(previous),job["round"]-1)
            if job["arm"]=="runtime_only":
                self.assertNotIn("numerical",str(previous))
            return __import__("json").dumps(menu[job["round"]-1])
        def evaluate(job,config):
            calls.append(job)
            return {name:[dict(valid=True,valid_seconds=.5,solver_seconds=.4,total_seconds=.45,
                               status="RETURNED") for _ in range(3)] for name in e.DEVELOPMENT}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"campaign"
            first=develop(root,"mock-design",references,queue,proposer,evaluate)
            self.assertEqual(len(calls),24)
            self.assertEqual(len(first[0]),6)
            second=develop(root,"mock-design",references,queue,proposer,evaluate)
            self.assertEqual(first,second)
            self.assertEqual(len(calls),24)
