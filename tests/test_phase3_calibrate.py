import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from phase3_calibrate import broker as b
from phase3_calibrate.model import Costs, route, extend


class CalibrationTests(unittest.TestCase):
    def test_schedule_and_task(self):
        jobs = b.schedule()
        self.assertEqual(len(jobs), 8)
        self.assertEqual({(j["case"],j["mode"]) for j in jobs},
                         {(case,m) for case in b.CASES for m in ("M0","F25")})
        for job in jobs:
            task=b.h.task(job,{"tol":2e-10})
            self.assertEqual(len(task["jobs"]),4)
            self.assertTrue(all(c["tol"]==2e-10 and c["largest"]==job["largest"]
                                and c["sparse"]==job["sparse"] for c in task["jobs"]))

    def test_payload_probes_only_first_call_cpu(self):
        n=42
        values=torch.linspace(.25,2,n,dtype=torch.float64)
        initial=torch.randn(n,13,dtype=torch.float64,generator=torch.Generator().manual_seed(401))
        for layout in ("dense","sparse"):
            for mode in ("M0","F25"):
                with self.subTest(layout=layout,mode=mode), tempfile.TemporaryDirectory() as temp:
                    matrix=torch.diag(values)
                    if layout=="sparse":
                        matrix=matrix.to_sparse_coo().coalesce()
                    folder=Path(temp)
                    source=folder/"solver.py"
                    source.write_bytes(b.payload(mode))
                    solver=runpy.run_path(str(source))["lobpcg"]
                    for _ in range(2):
                        with torch.no_grad():
                            e,v=solver(matrix,k=8,X=initial.clone(),largest=True,niter=900,
                                       tol=5e-9,method="ortho",tracker=lambda _:None)
                        torch.testing.assert_close(e,values[-8:].flip(0),rtol=0,atol=1e-9)
                        self.assertLess(torch.linalg.norm(matrix@v-v*e,dim=0).max().item(),1e-7)
                    report=json.loads((folder/"calibration.json").read_text())
                    self.assertEqual(report["mode"],mode)
                    self.assertEqual(report["microbench"] is None,mode=="M0")
                    self.assertEqual(len((folder/"screen.jsonl").read_text().splitlines()),2)

    def test_partial_reservation_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/"batch-000"
            self.assertFalse(b.require_manifest(folder))
            folder.mkdir()
            (folder/"reservation.json").touch()
            with self.assertRaisesRegex(ValueError,"Interrupted or changed"):
                b.require_manifest(folder)

    def test_resume_skips_sealed_batch_and_obeys_new_pause(self):
        with tempfile.TemporaryDirectory() as temp:
            here=Path(temp)
            root=here/"campaign"
            root.mkdir()
            reg=dict(jobs=b.schedule(),inputs="test fixture")
            for pin in (here/"registration.json",root/"registration.json"):
                b.h.save(pin,reg)
            (here/"registration.sha256").write_text(b.h.digest(here/"registration.json"),encoding="ascii")
            sealed=root/"batch-000"
            sealed.mkdir()
            for name in b.FILES:
                (sealed/name).touch()
            b.h.save(sealed/"manifest.json",b.h.seal(sealed))
            (root/"PAUSE").touch()
            def pause_during_revalidation(*args):
                (root/"PAUSE").touch()
            with (patch.object(b,"HERE",here),patch.object(b,"ROOT",root),
                  patch.object(b,"active_registration",return_value=(reg,here/"registration.json")),
                  patch.dict(b.os.environ,LOBPCG_RUNTIME_SHA256=b.h.PIN,LOBPCG_RESEARCH_PIPE="offline-test"),
                  patch.object(b.h,"replay",side_effect=pause_during_revalidation) as replay,
                  patch.object(b,"check_calibration"),patch.object(b,"collect") as collect):
                b.run("resume")
            replay.assert_called_once()
            collect.assert_not_called()
            self.assertFalse((root/"batch-001").exists())
            self.assertEqual(len(list(root.glob("pause-*"))),1)

    def test_initialization_can_resume_without_replacing_the_pin(self):
        with tempfile.TemporaryDirectory() as temp:
            here=Path(temp)
            root=here/"campaign"
            root.mkdir()
            pin=here/"continuation.json"
            pin.write_bytes(b"registered")
            (root/"campaign.lock").touch()
            b.initialize_locked(root,pin,live=True)
            b.initialize_locked(root,pin,live=True)
            self.assertEqual((root/"registration.json").read_bytes(),b"registered")
            (root/"registration.json").write_bytes(b"other registration")
            with self.assertRaisesRegex(ValueError,"Private pin mismatch"):
                b.initialize_locked(root,pin,live=True)
            self.assertEqual((root/"registration.json").read_bytes(),b"other registration")

    def test_missing_pin_with_evidence_and_noncontiguous_batches_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"batch-001").mkdir()
            with self.assertRaisesRegex(ValueError,"existing evidence"):
                b.initialize_locked(root,root/"unused.json",live=True)
            with self.assertRaisesRegex(ValueError,"noncontiguous"):
                b.sealed_prefix(root,b.schedule())

    def test_cost_and_reserve(self):
        costs=Costs(.04,.01,.1,.05,.02,.01)
        self.assertEqual(route(costs,50,{17:7,25:6},memory_ok=True)[0],"F17")
        self.assertEqual(route(costs,50,{17:7},memory_ok=False)[0],"M0")
        self.assertTrue(extend(costs,13,7,horizon=8,step=17,reserve=450))
        self.assertFalse(extend(costs,13,12,horizon=8,step=17,reserve=450))
        self.assertFalse(extend(costs,13,7,horizon=8,step=445,reserve=450))
        self.assertFalse(extend(costs,float("nan"),7,horizon=8,step=17,reserve=450))
