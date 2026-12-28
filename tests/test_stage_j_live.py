import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from phase3_calibrate.model import Costs
from precision_policy_search.policy import Estimate
from stage_j_execution import dispatch,live,proposal
from stage_j_execution.controller import console_feedback


class StageJLiveTests(unittest.TestCase):
    def test_adapter_drops_tool_traces(self):
        answer='{"family":"fp64"}'
        event=dict(type="item.completed",item=dict(type="agent_message",text=answer))
        text=json.dumps(event)+"\n"+json.dumps(dict(type="turn.completed"))
        self.assertEqual(proposal.extract(text),answer)
        tool=json.dumps(dict(type="item.started",item=dict(type="command_execution")))
        with self.assertRaisesRegex(ValueError,"tool event"):
            proposal.extract(tool+"\n"+text)

    def test_sparse_bounded_payload_dispatch_under_worker_import(self):
        policy=dict(family="cost",cadence=5,horizon=3,floor_multiplier=1,margin_percent=0)
        estimate=Estimate(Costs(.02,.004,.001,.002,.0001),90,15,12,.75)
        n=42
        values=torch.linspace(.25,2,n,dtype=torch.float64)
        initial=torch.randn(n,13,dtype=torch.float64,generator=torch.Generator().manual_seed(41))
        for sparse in (False,True):
            matrix=torch.diag(values)
            if sparse:
                matrix=matrix.to_sparse_coo().coalesce()
            mode,source=dispatch.payload(policy,dict(n=n,sparse=sparse),estimate)
            self.assertEqual(mode,"BoundedCost")
            with tempfile.TemporaryDirectory() as temp:
                file=Path(temp)/"solver.py"
                file.write_bytes(source)
                spec=importlib.util.spec_from_file_location("candidate",file)
                module=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                with torch.no_grad():
                    vals,vecs=module.lobpcg(matrix,k=8,X=initial.clone(),largest=True,
                                            niter=900,tol=5e-9,method="ortho",tracker=lambda _:None)
                self.assertLess(torch.linalg.norm(matrix@vecs-vecs*vals,dim=0).max().item(),1e-7)
                rec=dispatch.lines(file.parent/"screen.jsonl")[0]
                self.assertEqual(rec["mode"],mode)

    def test_correctness_feedback_fields_do_not_leak(self):
        sample=dict(workload="dev",repeat=1,status="RETURNED",solver_seconds=.2,total_seconds=.3,
                    valid=False,residual=.01,residual_trend=[1,.5,.1],accuracy_margins={"residual":3.},
                    switch_diagnostics={"mixed_steps":17,"fp64_steps":2})
        a=console_feedback("runtime_only",[sample])[0]
        b=console_feedback("correctness_aware",[sample])[0]
        self.assertEqual(a,{k:v for k,v in b.items() if k!="numerical"})
        self.assertEqual(b["numerical"]["switch_diagnostics"]["mixed_steps"],17)
        self.assertEqual(b["numerical"]["accuracy_margins"]["residual"],3.)

    def test_full_session_with_harmless_providers_and_archive_verification(self):
        configs=[dict(family="fp64"),dict(family="size"),dict(family="fixed",step=17),dict(family="fixed",step=25)]
        reg=dict(pin="test",costs={k:None for k in live.e.DEVELOPMENT},queue={str(t):configs for t in live.e.TRAJECTORIES})
        n=12
        def propose(root,job,history,reg,canary=False):
            if canary:
                return '{"family":"fp64"}'
            return json.dumps(configs[job["round"]-1])
        captures=[]
        def record(folder,job,prepared,policy,estimate,reg,verify=False):
            captures.append((job["case"],verify))
            return [dict(valid=True,valid_seconds=.3,solver_seconds=.15,total_seconds=.2,status="RETURNED")]*3
        def holdouts(root,reg,nominations,closed,verify):
            self.assertEqual(len(nominations),6)
            self.assertEqual(len(closed),24)
            self.assertTrue((live.ROOT/"development/nominations.json").exists())
            return [(dict(case="held",n=n,sparse=False,largest=False),root)]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/"campaign"
            root.mkdir()
            with (patch.object(live,"ROOT",root),patch.object(live,"archive_inputs"),
                  patch.object(live,"submit",side_effect=propose) as submit,
                  patch.object(live.dispatch,"cpu_canary") as cpu,
                  patch.object(live.dispatch,"batch",side_effect=record),
                  patch.object(live,"holdout_inputs",side_effect=holdouts),
                  patch("builtins.print")):
                live.run_session(reg,False)
                self.assertEqual(submit.call_count,18)
                cpu.assert_called_once()
                self.assertEqual(sum(k!="held" for k,_ in captures),78)
                captures.clear()
                live.run_session(reg,True)
                self.assertEqual(submit.call_count,18)
                self.assertTrue(all(verify for _,verify in captures))
            self.assertTrue((root/"final.json").is_file())
