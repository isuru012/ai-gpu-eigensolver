import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from stage_k.common import digest, inventory, read, save
from stage_m.fixtures import generate
from stage_n import controller, design, live, prepare, worker

COST=dict(baseline=44,finish17=31,rho=.6456,cast=.00014,repair=.00156,fp64=.0088,mixed=.005,monitor=.00131)


class Offline(live.Session):
    def __init__(self,root,spec):
        super().__init__(root,spec)
        self.proposals=0
        self.launched=0
        self.interrupt=False

    def propose(self,path,job,request):
        self.proposals+=1
        if self.interrupt:
            raise KeyboardInterrupt
        self.assert_hidden(job,request)
        return dict(raw=json.dumps({"id":design.MENU[job["round"]-1]}),status="RECEIVED",seconds=2,usage=None)

    def assert_hidden(self,job,request):
        assert not (self.root/"holdout").exists()
        for packet in request["history"]:
            assert packet["round"]<job["round"]
            for row in packet["calls"]:
                assert ("numerical" in row)==(job["arm"]=="correctness_aware")
                assert "valid_seconds" not in row

    def collect(self,folder,fixture,label,fit):
        self.launched+=1
        save(folder/"exit.json",dict(state="OK",process_exit_code=0))

    def validate(self,folder,fixture,label,fit,prior=None):
        t=.8 if label=="F17" else 1.
        return [dict(call=i,execution="RETURNED",solver_seconds=t,total_seconds=t+.01,
            valid_seconds=t+.02,valid=True,steps_mixed=17 if label=="F17" else 0,
            steps64=10,iterations=27,fp64_history=[],forecasts=[]) for i in range(3)]


class StageNTest(unittest.TestCase):
    def test_budget_menu_and_feedback(self):
        self.assertEqual(len(design.schedule()),72)
        self.assertEqual(len(design.MENU),12)
        self.assertEqual(design.CALL_LIMIT,3*(30+144+56))
        for invalid in ('{"id":"unknown"}','{"id":"K","id":"R"}','{"id":"K","code":"x"}'):
            with self.assertRaises(ValueError):
                design.parse(invalid)
        r=dict(policy="M0",status="ATTEMPTED",evaluations={"fixture":[dict(call=1,execution="RETURNED",
            solver_seconds=1,total_seconds=2,valid_seconds=3,valid=False,fp64_history=[1],warnings=["private"])]})
        a=design.packet("runtime_only",r)
        b=design.packet("correctness_aware",r)
        self.assertEqual(set(a["calls"][0]),{"workload","call","execution","solver_seconds","total_seconds"})
        self.assertTrue(b["calls"][0]["numerical"]["fp64_history"])
        self.assertNotIn("valid_seconds",b["calls"][0])

    def test_all_policy_payloads_and_unknown_route(self):
        m=dict(n=2048,sparse=False,k=8,block=13,family="dense")
        fit={"dense":dict(enter_mixed=True,finish17=31)}
        for policy in design.MENU:
            mode,code=design.render(policy,m,COST,fit)
            compile(code,"solver.py","exec")
        self.assertEqual(design.render("M-5-0",dict(m,family="layered"),COST,fit)[0],"M0")
        meta=dict(m,tol=5e-9,largest=False,nnz=2048**2)
        jobs=worker.task(meta)["jobs"]
        self.assertEqual([j["id"] for j in jobs],["call-0","call-1","call-2"])
        self.assertTrue(all(j["cap"]==900 and j["tol"]==5e-9 for j in jobs))

    def test_full_offline_interrupt_resume_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp).resolve()
            root=home/"run"
            cost=home/"cost.json"
            save(cost,COST)
            def small(r):
                return (r[0],r[1],(64,) if r[1]=="dense" else (9,11),*r[3:])
            dev=tuple(tuple(small(r) for r in block) for block in design.DEV)
            held=tuple(small(r) for r in design.HOLDOUT)
            with patch.object(prepare,"DEV",dev),patch.object(prepare,"HOLDOUT",held),                     patch.object(design,"DEV",dev),patch.object(design,"HOLDOUT",held),                     patch.dict(prepare.FROZEN,{"local":digest(cost)}):
                prepare.prepare(root,cost)
                spec=read(root/"design.json")
                provider=Offline(root,spec)
                with self.assertRaises(ValueError):
                    provider.open_holdout(dict(nominees={},slots={}))
                provider.interrupt=True
                with self.assertRaises(KeyboardInterrupt):
                    controller.execute(provider)
                self.assertFalse((root/"holdout").exists())
                provider.interrupt=False
                # Simulate an unclean interruption after a GPU reservation was saved.
                original=provider.collect
                def partial(folder,fixture,policy,fit):
                    if "b1-r1" in folder.name:
                        raise KeyboardInterrupt
                    return original(folder,fixture,policy,fit)
                provider.collect=partial
                with self.assertRaises(KeyboardInterrupt):
                    controller.execute(provider)
                live.recover(root,True)
                provider.collect=original
                report=controller.execute(provider)
                self.assertEqual(report["closed_slots"],72)
                self.assertEqual(report["reserved_gpu_slots"],684)
                self.assertEqual(provider.proposals,48)
                self.assertEqual(sum(1 for p in (root/"slots").iterdir()
                                     if read(p/"result.json")["status"]=="INTERRUPTED_PROPOSAL"),1)
                self.assertTrue((root/"holdout").exists())
                self.assertEqual(len(report["final"]),56)
                before=inventory(root)
                controller.execute(provider,verify=True)
                self.assertEqual(inventory(root),before)

    def test_non_evaluable_proposals_keep_slots_without_gpu_work(self):
        from collections import defaultdict
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"slots").mkdir()
            seen=defaultdict(set)
            seen[1,"runtime_only"].add("K")
            context=SimpleNamespace(root=root,initial={1:[]},verifying=False,seen=seen)
            for i,(raw,status,terminal) in enumerate((
                    ('{"id":"K"}',"RECEIVED","DUPLICATE"),
                    ('{"id":"INVALID"}',"RECEIVED","INVALID_CONFIGURATION"),
                    ('nonsense',"RECEIVED","MALFORMED_RESPONSE"),
                    (None,"AUTHENTICATION_FAILED","AUTHENTICATION_FAILED"),
                    (None,"INFERENCE_TIMEOUT","INFERENCE_TIMEOUT")),1):
                context.propose=lambda *args, raw=raw,status=status:dict(raw=raw,status=status,seconds=1,usage=None)
                job=dict(block=1,round=i,arm="runtime_only")
                outcome=controller.slot(context,job,[],{},False)
                self.assertEqual(outcome["status"],terminal)
                self.assertEqual(outcome["evaluations"],{})
            self.assertEqual(len(list((root/"slots").glob("*/manifest.json"))),5)

    def test_protected_validator_cpu_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            f=root/"fixture"
            prepare.fixture(f,("fixture","anisotropic",(9,11),123,321))
            meta=read(f/"meta.json")
            batch=root/"batch"
            batch.mkdir()
            save(batch/"worker.json",worker.task(meta))
            save(batch/"integrity.json",dict(runtime_before=worker.h.PIN,runtime_after=worker.h.PIN,
                                            validator_sha256={}))
            save(batch/"exit.json",dict(state="OK",process_exit_code=0))
            save(batch/"environment.json",dict(torch="2.11.0+cu126",
                torch_git="70d99e998b4955e0049d13a98d77ae1b14db1f45",
                device="cuda:0",gpu="NVIDIA GeForce RTX 3060 Ti",worker_account="HOST\\LobWorker"))
            import shutil
            rows=[]
            traces=[]
            for i in range(3):
                shutil.copyfile(f/"reference.npz",batch/f"call-{i}.npz")
                rows.append(dict(id=f"call-{i}",status="RETURNED",solver_seconds=1.,total_seconds=2.,
                                 native_count=8,iterations=22,peak_reserved_bytes=2,peak_allocated_bytes=1))
                traces.append(dict(index=i+1,mode="M0",history=[],backend="ieee"))
            (batch/"worker-rows.jsonl").write_text("\n".join(map(json.dumps,rows)))
            (batch/"screen.jsonl").write_text("\n".join(map(json.dumps,traces)))
            first=worker.evaluate(batch,f,"M0",COST,{}, {})
            self.assertTrue(all(r["valid"] for r in first))
            self.assertEqual(first,worker.evaluate(batch,f,"M0",COST,{}, {},first))


if __name__=="__main__":
    unittest.main()

