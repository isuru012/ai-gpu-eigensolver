"""Offline holdout coverage. CUDA transport fields are test doubles, never GPU measurements."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from stage_j_final import batches, inputs, run

h,e = run.h,run.e
VALIDATORS = {"test-validator":" test fixture"}
CALIBRATION = dict(costs=dict(fp64_step=1.,mixed_step=.1,cast=.01,repair=.01,monitor=.01),
                   baseline_steps=100.,finish17=20.,finish25=15.,rho64=.9)
COST = dict(family="cost",cadence=5,horizon=3,floor_multiplier=1,margin_percent=0)


class HoldoutFinalTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sealed = self.root/"sealed"
        self.sealed.mkdir()
        self.stage = self.root/"final-inputs"
        self.stage.mkdir()
        (self.root/"evaluations").mkdir()
        (self.root/"development").mkdir()
        n=48
        v=np.linspace(.25,2,n)
        x=np.random.default_rng(71).standard_normal((n,13))
        ix=np.arange(n,dtype=np.int64)
        cases=[]
        for i,fmt,largest in ((1,False,True),(2,True,True),(3,False,False)):
            name=f"fixture-{i}.npz"
            order=ix[:-9:-1] if largest else ix[:8]
            fields=dict(indices=np.array([ix,ix]),data=v) if fmt else {"matrix":np.diag(v)}
            np.savez(self.sealed/name,**fields,initial=x,values=v[order],basis=np.eye(n)[:,order])
            cases.append(dict(id=i,n=n,largest=largest,sparse=fmt,norm=2.,gap=v[1]-v[0],tol=5e-9,
                              file=name,k=8,block=13))
        h.save(self.sealed/"seal.json",dict(design="test",cases=cases,files=h.seal(self.sealed)))
        self.reg=dict(holdout=h.digest(self.sealed/"seal.json"),design="test",pin="test-only",
                      validators=VALIDATORS,costs={key:CALIBRATION for key in e.DEVELOPMENT})
        self.slots=[(j["trajectory"],j["round"],j["arm"]) for j in e.schedule()]
        self.nominations={(t,arm):"M0" for t in e.TRAJECTORIES for arm in e.ARMS}

    def stage_inputs(self, write=True):
        return inputs.read_and_stage(self.stage,self.sealed,self.reg,self.nominations,self.slots,stage=write)

    def run_fake_protected_worker(self, work, entry, budget, stop):
        self.assertEqual((entry,budget),("local",300))
        self.assertFalse((work/"reference.npz").exists())
        self.assertFalse((work/"meta.json").exists())
        with tempfile.TemporaryDirectory() as directory:
            cpu=Path(directory)
            for name in ("worker.json","a.npz","x.npy","solver.py"):
                (cpu/name).write_bytes((work/name).read_bytes())
            task=h.read(cpu/"worker.json")
            task["device"]="cpu"
            (cpu/"worker.json").write_text(json.dumps(task),encoding="utf8")
            # Actual pinned worker and solver on CPU. Only the researcher-side
            # CUDA-specific receipt fields are simulated for the dispatch tests.
            result=subprocess.run([sys.executable,"-B",str(h.REPO/"ai_lobpcg/worker.py"),str(cpu),entry],
                                  capture_output=True,check=True)
            rows=[json.loads(line) for line in (cpu/"worker-rows.jsonl").read_text().splitlines()]
            traces=[json.loads(line) for line in (cpu/"screen.jsonl").read_text().splitlines()]
            for row,trace in zip(rows,traces):
                self.assertEqual(row["status"],"RETURNED",row)
                row.update(free_bytes=3*h.G,peak_reserved_bytes=8192,peak_allocated_bytes=4096)
                trace["backend"]="ieee"
                (work/(row["id"]+".npz")).write_bytes((cpu/(row["id"]+".npz")).read_bytes())
            for file,recs in (("worker-rows.jsonl",rows),("screen.jsonl",traces)):
                (work/file).write_text("".join(json.dumps(r)+"\n" for r in recs),encoding="utf8")
            (work/"stdout.txt").write_bytes(result.stdout)
            (work/"stderr.txt").write_bytes(result.stderr)
        h.save(work/"environment.json",dict(torch=task["torch"],torch_git=task["revision"],gpu="NVIDIA GeForce RTX 3060 Ti",
                                       device="cuda:0",worker_account="mock\\lobworker"))
        h.save(work/"integrity.json",dict(runtime_before=h.PIN,runtime_after=h.PIN,validator_sha256=VALIDATORS))
        h.save(work/"trusted-process.json",dict(exit_code=0))
        return "OK", .8

    def test_schema_mapping_preexisting_staging_and_isolation(self):
        with patch.object(e,"released_holdout",wraps=e.released_holdout) as gate:
            with self.assertRaisesRegex(ValueError,"remains sealed"):
                inputs.read_and_stage(self.stage,self.sealed,self.reg,{},[],stage=True)
            gate.assert_called_once()
        self.assertEqual(list(self.stage.iterdir()),[])
        (self.stage/"pending-fixture-2-test").mkdir()
        jobs=self.stage_inputs()
        self.assertEqual(self.stage_inputs(),jobs)
        self.assertTrue((self.stage/"pending-fixture-2-test").is_dir())
        for job,path in jobs:
            with np.load(path/"reference.npz",allow_pickle=False) as ref:
                self.assertEqual(set(ref.files),{"values","vectors"})
            with np.load(path/"a.npz",allow_pickle=False) as operator:
                self.assertEqual(set(operator.files),{"indices","data"} if job["sparse"] else {"matrix"})
        (jobs[0][1]/"x.npy").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"staged manifest"):
            self.stage_inputs()

    def test_render_all_registered_policies_for_each_real_layout(self):
        from precision_policy_search.config import deterministic_candidates
        for case in h.read(self.sealed/"seal.json")["cases"]:
            for n in (case["n"],4096,102158):
                for policy in deterministic_candidates():
                    m,source = run.dispatch.payload(policy,dict(n=n,sparse=case["sparse"]),
                                                    run.dispatch.profile(CALIBRATION))
                    compile(source,"solver.py","exec")
                    self.assertTrue(m)

    def test_all_final_labels_real_cpu_exports_and_verified_replay(self):
        fixtures=self.stage_inputs()
        self.nominations[1,"runtime_only"]=1
        with patch.object(run,"slot_record",return_value={"config":COST}):
            jobs, labels=run.plan(self.root,fixtures,self.nominations,self.reg)
        self.assertEqual(len(jobs),12)
        self.assertEqual(len(labels),30)
        with patch.object(h,"free_host_bytes",return_value=100*h.G), \
             patch.object(batches.shutil,"disk_usage",return_value=type("Disk",(),{"free":100*h.G})()), \
             patch.object(h.restricted,"run",side_effect=self.run_fake_protected_worker) as transport:
            run.dispatch_final(self.root,jobs,labels,self.reg,"resume")
            self.assertEqual(transport.call_count,12)
            run.dispatch_final(self.root,jobs,labels,self.reg,"verify")
            self.assertEqual(transport.call_count,12)
        report=h.read(self.root/"final.json")
        self.assertEqual(len(report),30)
        self.assertTrue(all(all(row["valid"] for row in item["rows"]) for item in report))

    def test_recovery_after_worker_exit_preserves_completed_calls(self):
        job,prepared=self.stage_inputs()[0]
        reservation,payload=batches.planned(job,prepared,{"family":"fp64"},None,self.reg)
        folder=self.root/"evaluations"/"final-fixture-1-M0"
        with patch.object(h,"free_host_bytes",return_value=100*h.G), \
             patch.object(batches.shutil,"disk_usage",return_value=type("Disk",(),{"free":100*h.G})()), \
             patch.object(h.restricted,"run",side_effect=self.run_fake_protected_worker) as transport, \
             patch.object(batches,"finish",side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                batches.execute(folder,reservation,prepared,payload,self.reg,folder/"STOP")
            self.assertEqual(transport.call_count,1)
        scratch=Path(h.read(folder/"launch.json")["scratch"])
        self.addCleanup(lambda: __import__("shutil").rmtree(scratch,ignore_errors=True))
        with patch.object(h.restricted,"run",side_effect=AssertionError("forbidden repeat")):
            received=batches.recover(folder,reservation,prepared,self.reg)
            self.assertEqual(received,batches.replay(folder,reservation,prepared,self.reg))
        self.assertTrue(all(row["valid"] for row in received))

    def test_failed_native_receipt_and_invalid_export_are_distinct(self):
        from shutil import rmtree
        job,prepared=self.stage_inputs()[0]
        reservation,payload=batches.planned(job,prepared,{"family":"fp64"},None,self.reg)
        for outcome in ("timeout","wrong_eigenpair"):
            folder=self.root/"evaluations"/outcome
            scratch=[]
            def transport(work, entry, budget, stop):
                scratch.append(work)
                if outcome=="timeout":
                    (work/"stderr.txt").write_text("TimeoutError: offline test",encoding="utf8")
                    return "TIMEOUT",300.
                state=self.run_fake_protected_worker(work,entry,budget,stop)
                with np.load(work/"call-1.npz",allow_pickle=False) as eigen:
                    vals,vecs=eigen["values"],eigen["vectors"]
                np.savez(work/"call-1.npz",values=vals+1e-4,vectors=vecs)
                return state
            with patch.object(h,"free_host_bytes",return_value=100*h.G), \
                 patch.object(batches.shutil,"disk_usage",return_value=type("Disk",(),{"free":100*h.G})()), \
                 patch.object(h.restricted,"run",side_effect=transport) as fake:
                if outcome=="timeout":
                    with self.assertRaisesRegex(ValueError,"TIMEOUT"):
                        batches.execute(folder,reservation,prepared,payload,self.reg,folder/"STOP")
                    with self.assertRaisesRegex(ValueError,"recorded exit is incomplete or failed"):
                        batches.trusted_partial(folder,reservation,prepared,self.reg)
                    self.assertFalse((folder/"manifest.json").exists())
                else:
                    scores=batches.execute(folder,reservation,prepared,payload,self.reg,folder/"STOP")
                    self.assertEqual([row["valid"] for row in scores],[False,True,True])
                    self.assertEqual(batches.replay(folder,reservation,prepared,self.reg),scores)
                self.assertEqual(fake.call_count,1)
            for work in scratch:
                rmtree(work,ignore_errors=True)

    def test_partial_and_unknown_reservations_fail_closed_before_dispatch(self):
        fixtures=self.stage_inputs()
        jobs,labels=run.plan(self.root,fixtures,self.nominations,self.reg)
        bad=self.root/"evaluations"/"final-unregistered"
        bad.mkdir()
        with patch.object(h.restricted,"run",side_effect=AssertionError("unexpected launch")):
            with self.assertRaisesRegex(ValueError,"Unexpected final"):
                run.dispatch_final(self.root,jobs,labels,self.reg,"resume")
        bad.rmdir()
        name,(job,prepared,policy,estimate)=next(iter(jobs.items()))
        folder=self.root/"evaluations"/name
        folder.mkdir()
        reservation,_=batches.planned(job,prepared,policy,estimate,self.reg)
        h.save(folder/"reservation.json",reservation)
        with self.assertRaises((FileNotFoundError,ValueError)):
            run.dispatch_final(self.root,jobs,labels,self.reg,"resume")


if __name__=="__main__":
    unittest.main()
