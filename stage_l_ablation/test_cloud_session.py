import argparse
from pathlib import Path
import tempfile
import unittest

from stage_k.common import digest, inventory, read, save
from stage_l_ablation.cloud_session import unpack
from stage_l.run import campaign


class CloudRestoreTest(unittest.TestCase):
    def test_checksum_before_unpack_and_create_only(self):
        import tarfile
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            payload = root / "source"
            payload.write_bytes(b"fixture")
            archive = root / "input.tar"
            with tarfile.open(archive, "x:") as stream:
                stream.add(payload, arcname="fixtures/x")
            target = root / "restore"
            with self.assertRaisesRegex(ValueError, "checksum"):
                unpack(archive, target, "bad")
            self.assertFalse(target.exists())
            unpack(archive, target, digest(archive))
            self.assertEqual((target / "fixtures/x").read_bytes(), b"fixture")
            with self.assertRaises(FileExistsError):
                unpack(archive, target, digest(archive))

    def test_resume_reconciles_reserved_batch_without_worker(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            fixture = root / "fixture"
            fixture.mkdir()
            plan = root / "plan.json"
            job = {"fixture": str(fixture.resolve()), "method": "M0"}
            save(plan, [job])
            output = root / "runs"
            args = argparse.Namespace(plan=plan, output=output, action="run", timeout=600, deadline=0)
            with self.assertRaisesRegex(ValueError, "remaining instance time"):
                campaign(args)
            batch = output / "batch-000"
            batch.mkdir()
            save(batch / "reservation.json", {**job, "inputs": inventory(fixture)})
            with self.assertRaisesRegex(ValueError, "incomplete"):
                campaign(args)
            args.action = "reconcile"
            args.worker_stopped = True
            campaign(args)
            rows = read(batch / "results.json")
            self.assertEqual([row["status"] for row in rows], ["UNSCORED_INTERRUPTED"] * 4)
            before = inventory(batch)
            for action in ("run", "verify"):
                args.action = action
                campaign(args)
                self.assertEqual(inventory(batch), before)


if __name__ == "__main__":
    unittest.main()

