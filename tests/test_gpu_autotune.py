import tempfile
from pathlib import Path
import unittest

import numpy as np

from gpu_autotune.dataset import export_dataset, verify
from gpu_autotune.plan import array_digest, rank
from gpu_autotune.run import CONFIG, assess, atomic, fixture, lock, schedule
from gpu_baseline.common import read_json, sha256


class AutotuneTests(unittest.TestCase):
    def test_schedule_keeps_holdouts_separate_and_caps_counts(self):
        config = read_json(CONFIG)
        selected = {"grid": ["control", "basic", "scaled"],
                    "gaussian": ["control", "padded", "scaled"]}
        screen = list(schedule(config, "screen", None))
        confirm = list(schedule(config, "confirm", selected))
        holdout = list(schedule(config, "holdout", {"grid": ["control"], "gaussian": ["control"]}))
        self.assertEqual([len(screen), len(confirm), len(holdout)], [44, 105, 14])
        self.assertEqual(len({j["id"] for j in screen + confirm + holdout}), 163)
        self.assertTrue(all(j["initial_seed"] in (45, 46) for j in holdout))
        row = dict(screen[0], status="INVALID")
        good = dict(row, candidate={"id": "good"}, status="VALID", time_to_valid_solution_seconds=2)
        self.assertEqual(rank([row, good], "grid")[0]["candidate"], "good")

    def test_archive_revalidation_and_tamper_detection(self):
        limits = {"maximum_absolute_residual": 1e-7, "maximum_absolute_eigenvalue_error": 1e-5,
                  "orthogonality_error_frobenius": 1e-8}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = {"workload": {"id": "fixture", "family": "grid", "grid": [4, 5], "k": 2},
                   "n": 20, "block": 2, "matrix_seed": None, "initial_seed": 43}
            matrix, initial, spectrum, ref, path, digest = fixture(job, root)
            vals, vecs = np.linalg.eigh(matrix.toarray())
            values, vectors = vals[:2], vecs[:, :2]
            export = root / "attempt-fixture-1.npz"
            np.savez(export, eigenvalues=values, eigenvectors=vectors)
            row = dict(job, **assess(job, matrix, spectrum, ref, values, vectors, limits),
                       attempt_id="attempt-fixture-1", input_file=path.name, input_sha256=digest,
                       initial_sha256=array_digest(initial), eigenpairs_file=export.name,
                       eigenpairs_sha256=sha256(export))
            atomic(root / "run.json", {"identity": {"limits": limits}})
            atomic(root / "attempt-fixture-1.json", row)
            export_dataset(root)
            verify(root)
            export.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Archive mismatch"):
                verify(root)

    def test_lock_releases_after_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".lock"
            with self.assertRaises(KeyboardInterrupt):
                with lock(path):
                    raise KeyboardInterrupt
            with lock(path):
                pass
