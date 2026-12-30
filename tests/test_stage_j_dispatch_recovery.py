import hashlib
import importlib.util
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from phase3_calibrate.model import Costs
from precision_policy_search.policy import Estimate
from stage_j_execution import dispatch,live


class StageJDispatchRecoveryTests(unittest.TestCase):
    def load(self,path,source):
        path.write_bytes(source)
        spec=importlib.util.spec_from_file_location("candidate",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_reproduce_exact_failed_payload_and_fix(self):
        reference=dispatch.h.read(Path(__file__).resolve().parents[1]/"stage_j_execution/recovery.json")
        values=reference["costs"]["fashion8192"]
        estimate=Estimate(**{**values,"costs":Costs(**values["costs"]),"rho64":np.float64(values["rho64"])})
        job=dict(n=8192,largest=True,sparse=False)
        policy=dict(family="fixed",step=17)
        old=runpy.run_path(str(live.HERE/"history/dispatch.py.v2.txt"))
        mode,source=old["payload"](policy,job,estimate)
        self.assertEqual(mode,"F17")
        self.assertEqual(hashlib.sha256(source).hexdigest(),
                         "5036ed3801c44b056efa594e7816278903d39162b6ecee0741f53ad006dadb19")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"solver.py"
            with self.assertRaisesRegex(NameError,"name 'np' is not defined"):
                self.load(path,source)
            mode,corrected=dispatch.payload(policy,job,estimate)
            self.assertEqual(mode,"F17")
            self.assertNotIn(b"np.float64(",corrected)
            solver=self.load(path,corrected)
            self.assertEqual(solver._policy_calibration.rho64,float(estimate.rho64))
            a=torch.diag(torch.linspace(.25,2,42,dtype=torch.float64))
            x=torch.randn(42,13,dtype=torch.float64,generator=torch.Generator().manual_seed(41))
            with torch.no_grad():
                values,vectors=solver.lobpcg(a,k=8,X=x,largest=True,niter=900,tol=5e-9,
                                             method="ortho",tracker=lambda _:None)
            self.assertLess(torch.linalg.norm(a@vectors-vectors*values,dim=0).max().item(),1e-7)
            row,=dispatch.lines(path.parent/"screen.jsonl")
            self.assertEqual(row["mode"],"F17")
            self.assertLessEqual(row["switch"],17)
            self.assertEqual(row["reason"],"fixed" if row["switch"]==17 else "native")

    def test_diagnostics_hide_raw_traceback_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"stderr.txt"
            path.write_text('Traceback (most recent call last):\n'
                '  File "C:\\private\\solver.py", line 1534, in <module>\n'
                '    never print this source or directory\nNameError: name \'np\' is not defined\n',
                encoding="utf-8")
            self.assertEqual(dispatch.worker_diagnostic(path),
                             dict(exception="NameError",frame="solver.py:1534",undefined_name="np"))
            path.write_text('RuntimeError: raw arbitrary credential-like text\n',encoding="utf-8")
            self.assertEqual(dispatch.worker_diagnostic(path),
                             dict(exception="RuntimeError",frame=None,undefined_name=None))

    def test_pending_slot_migration_preserves_original_proposal_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old,new=root/"v2", root/"v3"
            slot=old/"development/t1-r1-deterministic"
            slot.mkdir(parents=True)
            new.mkdir()
            job=live.e.schedule()[0]
            refs={"1":{"x":.1}}
            deterministic={"1":[{"family":"fixed","step":17}]}
            dispatch.h.save(slot.parent/"registration.json",dict(design_commitment=live.PRIOR_PIN,
                schedule=live.e.schedule(),references=refs,deterministic=deterministic))
            dispatch.h.save(slot/"reservation.json",job)
            dispatch.h.save(slot/"proposal.json",dict(raw='{"family":"fixed","step":17}'))
            pins=dispatch.h.seal(slot)
            reg=dict(pin="continuation",queue=deterministic,dispatch_recovery={"proposal_files":pins})
            with patch.object(live,"ROOT",new),patch.object(live,"PRIOR_ROOT",old):
                live.seed_reserved_slot(reg,refs,False)
                live.seed_reserved_slot(reg,refs,True)
            self.assertEqual(dispatch.h.seal(slot),pins)
            self.assertEqual(dispatch.h.seal(new/"development"/slot.name),pins)
