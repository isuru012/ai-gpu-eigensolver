import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from amd_rocm.common import digest, inventory, read, save
from amd_rocm.fixtures import FORMATS, large
from amd_rocm.plans import schedule, source
from amd_rocm.run import replay, seal
from amd_rocm.staging import ROOT, staged
from amd_rocm.transfer import ARMS, CASES, check_bundle
from phase3_transfer.fixtures import build


def small_fixture(root):
    a,x,e,v,meta = build("controlled512")
    dest = root / "controlled512"
    dest.mkdir()
    np.savez(dest / "a.npz", matrix=a)
    np.savez(dest / "reference.npz", values=e, vectors=v)
    save(dest / "meta.json", meta)
    return a,x,e,v,meta


class Portable(unittest.TestCase):
    def test_registered_schedules_and_source(self):
        self.assertEqual([len(schedule(s))*4 for s in ("h","i","large")],[80,32,32])
        hashes = read(ROOT / "ai_lobpcg/vendor/source.json")
        self.assertEqual(digest(ROOT / "ai_lobpcg/vendor/solver.py"), hashes["solver.py"])
        self.assertEqual(digest(ROOT / "ai_lobpcg/vendor/LICENSE"), hashes["LICENSE"])
        for stage in ("qualification","h","i","large"):
            for job in schedule(stage):
                compile(source(job)[1], "solver.py", "exec")

    def test_qualification_payloads_and_fixture_archives(self):
        from amd_rocm.fixtures import matrix, qualification

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qualification(root / "fixtures")
            for i, job in enumerate(schedule("qualification")[1:]):
                batch = root / str(i)
                batch.mkdir()
                folder = root / "fixtures" / job["case"]
                a = matrix(folder, job["case"])
                operator = (torch.from_numpy(a) if isinstance(a, np.ndarray) else
                            torch.from_numpy(a.toarray()).to_sparse_coo())
                path = batch / "solver.py"
                path.write_bytes(source(job)[1])
                spec = importlib.util.spec_from_file_location("qualification_solver", path)
                solver = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(solver)
                last = {}
                e, v = solver.lobpcg(operator, k=8, X=torch.from_numpy(np.load(folder / "x.npy")),
                                     largest=False, niter=900, tol=5e-9, method="ortho",
                                     tracker=lambda w: last.update(w.ivars))
                np.savez(batch / "call-0.npz", values=e.numpy(), vectors=v.numpy())
                save(batch / "call-0.json", dict(call=0, warmup=True, status="RETURNED",
                                                solver_seconds=1., total_seconds=1.,
                                                iterations=last["istep"], native_count=last["converged_count"]))
                job["fixture"] = str(root / "fixtures")
                seal(batch, job)
                self.assertEqual(read(batch / "results.json")[0]["outcome"], "VALID")

    def test_policy_payload_and_budget(self):
        from precision_policy_search.config import deterministic_candidates
        from amd_rocm.policy import payload, profile
        cost=dict(fp64_step=1.,mixed_step=.25,cast=.1,repair=.1,monitor=.1)
        estimate=dict(costs=cost,baseline_steps=210.,finish17=25.,finish25=20.,rho64=.95)
        bundle = {field:"a"*64 for field in ("registration","freeze","final","holdout_commitment")}
        bundle.update(format=1, costs={case:estimate for case in CASES},
                      nominations={f"{t}:{arm}":dict(policy={"family":"fp64"},slot="M0",manifest=None)
                                   for t in (1,2) for arm in ARMS})
        check_bundle(bundle)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"bundle.json"
            save(path,bundle)
            jobs=schedule("transfer",path)
            self.assertEqual(len(jobs)*4,168)
            self.assertEqual({row["seed"] for row in jobs},{9921,9922})
        configs=list(deterministic_candidates())
        self.assertEqual(len(configs),29)
        for row in configs:
            _, data=payload(row,{"n":8192,"sparse":False},profile(estimate))
            compile(data,"solver.py","exec")

    def test_dense_sparse_and_fixed_policy_cpu(self):
        from amd_rocm.policy import payload
        from gpu_application.fixtures import validate
        from phase3_transfer.fixtures import LIMITS
        import scipy.sparse

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            a,x,ref,basis,meta=small_fixture(root)
            # Deliberately use a well-separated diagonal case for the sparse backend.
            d=np.r_[np.linspace(.25,.5,8),np.linspace(1.,2.,504)]
            for operator, matrix, targets, vectors,norm,mode in (
                    (torch.as_tensor(a),a,ref,basis,meta["norm"],"M0"),
                    (torch.diag(torch.from_numpy(d)).to_sparse(),scipy.sparse.diags(d),d[:8],np.eye(512,8),2.,"F17")):
                folder=root/mode
                folder.mkdir()
                path=folder/"solver.py"
                # Exercise the real Stage J fixed policy wrapper, not just the shared solver.
                code = staged(mode) if mode=="M0" else payload({"family":"fixed","step":17},
                           {"n":512,"sparse":True},None)[1]
                path.write_bytes(code)
                spec=importlib.util.spec_from_file_location("test_solver",path)
                module=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                last={}
                e,v=module.lobpcg(operator,k=8,X=torch.as_tensor(x.copy()),largest=False,niter=900,tol=5e-9,
                                 method="ortho",tracker=lambda w:last.update(w.ivars))
                result=validate(matrix,e.numpy(),v.numpy(),targets,vectors,norm,LIMITS,False)
                self.assertEqual(result["validation_status"],"PASS")
                self.assertGreaterEqual(last["converged_count"],8)

    def test_partial_seal_and_no_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            _,_,ref,basis,_=small_fixture(root)
            batch=root/"batch-000"
            batch.mkdir()
            (batch/"solver.py").write_bytes(staged("M0"))
            job=dict(case="controlled512",fixture=str(root),solver_sha256=digest(batch/"solver.py"))
            save(batch/"reservation.json",job)
            np.savez(batch/"call-0.npz", values=ref, vectors=basis)
            save(batch/"call-0.json", dict(call=0,warmup=True,status="RETURNED",solver_seconds=1.,
                                         total_seconds=1.2,iterations=30,native_count=8))
            seal(batch,job)
            records=replay(batch,job,True)
            self.assertEqual([r["outcome"] for r in records],["VALID"]+["NOT_RUN"]*3)
            before=inventory(batch)
            with self.assertRaises(FileExistsError):
                seal(batch,job)
            self.assertEqual(before,inventory(batch))

    def test_large_generator_recipe_at_cpu_safe_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("amd_rocm.fixtures.LARGE", {"hadamard64":(64,False,False)}):
                a,x,d,u,meta=large("hadamard64",Path(directory))
                np.testing.assert_allclose(a@u,u*d,atol=1e-13,rtol=0)
                self.assertEqual(x.shape,(64,13))
                self.assertAlmostEqual(meta["gap"],.02)
                del a

    def test_portable_archive_allowlist(self):
        from hashlib import sha256
        import tarfile
        from amd_rocm.package import build, identity
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/"source.tar.gz"
            build(archive)
            with tarfile.open(archive) as src:
                archive_manifest = json.load(src.extractfile("PORTABLE_MANIFEST.json"))
                self.assertEqual(archive_manifest,identity())
                self.assertEqual(set(src.getnames()),set(archive_manifest)|{"PORTABLE_MANIFEST.json"})
                for name, pin in archive_manifest.items():
                    self.assertTrue(src.getmember(name).isfile())
                    self.assertEqual(sha256(src.extractfile(name).read()).hexdigest(),pin)

    def test_sparse_extension_boundary(self):
        from gpu_convergence.analysis import grid_reference
        for grid in ((512,640),(1024,1280)):
            spectrum,_,end,_,_=grid_reference(grid,8)
            self.assertEqual(end,8)
            self.assertGreater(spectrum[8]-spectrum[7],0)


if __name__=="__main__":
    unittest.main()
