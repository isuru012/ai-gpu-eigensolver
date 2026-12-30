import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from stage_k.common import digest, inventory, read, save
from stage_l import run as shared
from stage_m import run, policy
from stage_m.fixtures import generate


class StageMTest(unittest.TestCase):
    def test_budget_payload_and_reference(self):
        self.assertEqual([len(run.schedule(s))*3 for s in run.METHODS], [24,72])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for family,shape in (("dense",(64,)),("anisotropic",(9,11)),("layered",(9,11))):
                folder=root/family
                generate(folder,family,shape,199,299)
                meta=shared.fixtures(folder)
                self.assertFalse(shared.validate_export(folder,meta,folder/"reference.npz")["failures"])
                self.assertEqual(meta["tol"],5e-9)
                cost=dict(baseline=44,finish17=31,rho=.64,cast=.00014,repair=.00156,fp64=.0088,
                          mixed=.005,monitor=.00131)
                fit={family:dict(enter_mixed=True,finish17=70)}
                self.assertEqual(policy.payload("R",meta,True,cost,fit),shared.source("F17",meta,None))
                mode,source=policy.payload("M",meta,True,cost,fit)
                self.assertEqual(mode,"M3d")
                self.assertIn(b"fresh=a@x-x*w.E",source)
                compile(source,"candidate.py","exec")
                self.assertEqual(policy.payload("M",meta,False,cost,fit)[0],"M0")

    def test_cpu_solver_routes_pass_independent_validation(self):
        import importlib.util
        import torch
        torch.set_num_threads(1)
        cost=dict(baseline=44,finish17=31,rho=.64,cast=.00014,repair=.00156,
                  fp64=.0088,mixed=.005,monitor=.00131)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/"dense"
            generate(folder,"dense",(64,),591,691)
            meta=shared.fixtures(folder)
            a=torch.from_numpy(np.array(shared.operator(folder,meta),copy=True))
            x=torch.from_numpy(np.load(folder/"x.npy"))
            for label in ("M0","K","R","M"):
                target=root/label
                target.mkdir()
                _,code=policy.payload(label,meta,True,cost,{"dense":{"enter_mixed":True,"finish17":70}})
                path=target/"solver.py"
                path.write_bytes(code)
                spec=importlib.util.spec_from_file_location("stage_m_cpu_test",path)
                mod=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                state={}
                def track(w):
                    state["native"]=w.ivars["converged_count"]
                with torch.no_grad():
                    e,v=mod.lobpcg(a,k=8,X=x,largest=False,niter=900,tol=5e-9,method="ortho",tracker=track)
                out=target/"export.npz"
                np.savez(out,values=e.numpy(),vectors=v.numpy())
                self.assertGreaterEqual(state["native"],8)
                self.assertFalse(shared.validate_export(folder,meta,out)["failures"])

    def test_nonfinite_and_stagnating_forecast(self):
        cost=dict(rho=.64,historical_finish17=31,finish17=100,fp64=.01,mixed=.004,monitor=.001)
        records=[]
        self.assertFalse(policy.extend_m(cost,[np.inf],[1.],17,1e-8,records))
        self.assertFalse(records)
        self.assertFalse(policy.extend_m(cost,[1.],[1.],20,1e-8,records))
        self.assertEqual(records[0]["fp64_now"],875)

    def test_restore_partial_batch_preserves_existing_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp).resolve()
            root=home/"work"
            root.mkdir()
            folder=root/"development"/"case"
            folder.parent.mkdir()
            fixture_pin=generate(folder,"dense",(64,),111,222)
            design={"plans":{"development":[dict(name="case",label="M0")]},
                    "development":{"case":fixture_pin}}
            save(root/"design.json",design)
            save(root/"registration.json",dict(design=digest(root/"design.json"),absolute_path=str(root)))
            save(root/"K-local.json",{})
            batch=root/"runs-development"/"batch-000"
            batch.mkdir(parents=True)
            job=dict(name="case",label="M0",fixture=str(folder),fixture_pin=fixture_pin,cost={},fit={})
            save(batch/"reservation.json",job)
            shutil.copyfile(folder/"reference.npz",batch/"call-0.npz")
            save(batch/"call-0.json",dict(call=0,warmup=True,native=8,iterations=60,solver_seconds=1.,total_seconds=2.))
            (batch/"screen.jsonl").write_text('{"index":1,"backend":"ieee","mode":"M0"}\n')
            mode,code=shared.source("M0",shared.fixtures(folder),None)
            (batch/"solver.py").write_bytes(code)
            save(batch/"environment.json",dict(eligible=True,mode=mode,solver_sha256=digest(batch/"solver.py")))
            shutil.copytree(root,home/"backup")
            root.rename(home/"old")
            shutil.copytree(home/"backup",root)
            with patch.object(run,"check",return_value=design), patch.object(run,"METHODS",{"development":("M0",)}):
                with self.assertRaisesRegex(ValueError,"Open reservation"):
                    run.run(root,"run",45)
                run.run(root,"reconcile",45,True)
                self.assertEqual([r["status"] for r in read(batch/"results.json")],["VALID","NOT_RUN","NOT_RUN"])
                previous=inventory(batch)
                run.run(root,"verify",45)
                self.assertEqual(inventory(batch),previous)
                self.assertFalse((root/"holdout").exists())

    def test_full_controller_with_cpu_receipts_and_sealed_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace=Path(tmp).resolve()
            root=workspace/"work"
            frozen=workspace/"frozen.json"
            cost=dict(baseline=44,finish17=31,rho=.64,cast=.00014,repair=.00156,
                      fp64=.0088,mixed=.005,monitor=.00131)
            save(frozen,cost)
            old_recipes=run.RECIPES.copy()
            recipes={s:tuple((a,b,(64,) if b=="dense" else (9,11),d,e)
                              for a,b,c,d,e in rs) for s,rs in old_recipes.items()}

            class FixtureWorker:
                pid=12345
                returncode=0

                def __init__(self, argv, **kwargs):
                    batch=Path(argv[-1])
                    job=read(batch/"reservation.json")
                    folder=Path(job["fixture"])
                    if "runs-holdout" in str(batch):
                        self_test.assertTrue((root/"frozen-policy.json").exists())
                    else:
                        self_test.assertFalse((root/"holdout").exists())
                    mode,code=policy.payload(job["label"],shared.fixtures(folder),True,job["cost"],job["fit"])
                    (batch/"solver.py").write_bytes(code)
                    save(batch/"environment.json",dict(eligible=True,mode=mode,solver_sha256=digest(batch/"solver.py")))
                    traces=[]
                    for i in range(3):
                        shutil.copyfile(folder/"reference.npz",batch/f"call-{i}.npz")
                        seconds=.5 if job["label"]=="F17" else 1.
                        save(batch/f"call-{i}.json",dict(call=i,warmup=i==0,native=8,iterations=60,
                                                       solver_seconds=seconds,total_seconds=seconds+.01))
                        traces.append(dict(index=i+1,backend="ieee",mode=mode,
                                           switch=17 if mode=="F17" else 0,steps64=43 if mode=="F17" else 60))
                    import json
                    (batch/"screen.jsonl").write_text("\n".join(map(json.dumps,traces)))

                def poll(self):
                    return 0

                def wait(self):
                    return 0

            self_test=self
            with patch.dict(run.RECIPES,recipes), patch.dict(run.FROZEN,{"local":digest(frozen)}), \
                    patch.object(run,"host_preflight"), patch.object(run.subprocess,"Popen",FixtureWorker):
                run.prepare(root,frozen)
                self.assertFalse((root/"holdout").exists())
                self.assertFalse((root/"registration.json").exists())
                run.run(root,"run",45)
                self.assertEqual(len(list(root.glob("runs-*/batch-*/manifest.json"))),32)
                before=inventory(root)
                run.run(root,"verify",45)
                self.assertEqual(inventory(root),before)

    def test_fit_withholds_mixed_on_missing_measurements(self):
        def r(label, t):
            return dict(status="VALID",label=label,valid_seconds=t,switch=17,finish=44,iterations=61)
        groups={family:dict(family=family,M0=[r("M0",2)]*2,F17=[r("F17",1)]*2)
                for family in ("dense","anisotropic","layered")}
        groups["layered"]["F17"]=[]
        fit=policy.fit(groups)
        self.assertTrue(fit["dense"]["enter_mixed"])
        self.assertFalse(fit["layered"]["enter_mixed"])


if __name__=="__main__":
    unittest.main()



