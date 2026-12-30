import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from phase3_transfer import broker as b


class TransferRecoveryTests(unittest.TestCase):
    def check_case(self, case, largest, use_sparse, outcome):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            n = 24
            vals = np.linspace(1., 2., n)
            order = np.arange(n-1, n-9, -1) if largest else np.arange(8)
            expected, basis = vals[order], np.eye(n)[:, order]
            job = dict(case=case, n=n, sparse=use_sparse, largest=largest, mode="M0")
            version = b.gap.screen.VERSION
            meta = dict(norm=2., tol=5e-9)
            b.save(folder/"meta.json", meta)
            b.save(folder/"worker.json", b.task(job, meta))
            b.save(folder/"exit.json", dict(state="OK"))
            b.save(folder/"environment.json", dict(torch=version["version"], torch_git=version["revision"],
                   gpu="NVIDIA GeForce RTX 3060 Ti", device="cuda:0", worker_account="test\\LobWorker"))
            b.save(folder/"integrity.json", dict(runtime_before=b.PIN, runtime_after=b.PIN, validator_sha256={}))
            if use_sparse:
                coo = sparse.diags(vals, format="coo")
                np.savez(folder/"a.npz", indices=np.stack((coo.row,coo.col)), data=coo.data)
            else:
                np.savez(folder/"a.npz", matrix=np.diag(vals))
            np.savez(folder/"reference.npz", values=expected, vectors=basis)
            rows, traces = [], []
            for j in range(4):
                rows.append(dict(id=f"call-{j}", status="RETURNED", native_count=8,
                                 solver_seconds=.2, total_seconds=.3, iterations=1, free_bytes=3*b.G,
                                 peak_allocated_bytes=10, peak_reserved_bytes=20))
                traces.append(dict(index=j+1,mode="M0",backend="ieee",working_norms=[[0.]*8],
                                   stages=[dict(steps=1)],history=[]))
                if outcome!="incomplete-export" or j!=3:
                    np.savez(folder/f"call-{j}.npz",values=expected+(.01 if outcome=="invalid" else 0.),
                             vectors=basis)
            if outcome == "interrupted":
                rows[-1]["status"] = "INTERRUPTED"
                traces.pop()
            if outcome == "incomplete-receipt":
                rows.pop()
            for name, data in (("worker-rows.jsonl",rows),("screen.jsonl",traces)):
                (folder/name).write_text("".join(json.dumps(item)+"\n" for item in data), encoding="utf-8")
            if outcome == "incomplete-export":
                with self.assertRaises(FileNotFoundError):
                    b.check(folder,job,folder,dict(validators={}))
            elif outcome in ("interrupted","incomplete-receipt"):
                with self.assertRaisesRegex(Exception,"Worker call did not return|Incomplete calls or traces"):
                    b.check(folder,job,folder,dict(validators={}))
            else:
                result = b.check(folder,job,folder,dict(validators={}))
                self.assertEqual(len(result["rows"]),4)
                for j, row in enumerate(result["rows"]):
                    self.assertEqual(row["warmup"],j==0)
                    self.assertEqual(row["valid"],outcome=="valid")
                    if outcome=="invalid":
                        self.assertGreater(row["residual"],1e-7)
                        self.assertIsNone(row["valid_seconds"])
                    else:
                        self.assertEqual(row["valid_seconds"],.3+row["validation_seconds"])

    def test_all_workload_families_and_receipt_outcomes(self):
        for case,(_,largest,use_sparse) in b.CASES.items():
            for outcome in ("valid","invalid","interrupted","incomplete-receipt","incomplete-export"):
                with self.subTest(case=case,outcome=outcome):
                    self.check_case(case,largest,use_sparse,outcome)

    def test_archived_flat_schema_fails_closed_when_a_metric_is_missing(self):
        report = dict(maximum_absolute_residual=3.998844706803935e-8,
                      maximum_absolute_eigenvalue_error=1.7053025658242404e-13,
                      orthogonality_error_frobenius=8.770448481387554e-15,
                      subspace_sine=3.115439988366299e-10,failures=[],validation_status="PASS",
                      backward_errors=[1.119298443644371e-10]*8)
        self.assertTrue(b.validation_fields(report,8)["valid"])
        self.assertFalse(b.validation_fields(report,7)["valid"])
        report.pop("maximum_absolute_residual")
        with self.assertRaisesRegex(Exception,"Incomplete independent validation result"):
            b.validation_fields(report,8)
