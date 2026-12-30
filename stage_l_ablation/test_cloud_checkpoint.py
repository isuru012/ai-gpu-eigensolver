import argparse
from pathlib import Path
from shutil import move
import tempfile
import unittest
from unittest.mock import patch

from stage_k.common import digest, inventory, read, save
from stage_l.run import campaign
from stage_l_ablation import cloud_checkpoint as checkpoint


class CheckpointTest(unittest.TestCase):
    def test_restore_same_path_with_seal_and_open_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            root = home / "stage-l"
            fixture = root / "fixture"
            fixture.mkdir(parents=True)
            plan = root / "plan.json"
            job = dict(fixture=str(fixture.resolve()), method="M0")
            save(plan, [job] * 2)
            run = root / "runs" / "3090-cost-only"
            run.parent.mkdir()
            args = argparse.Namespace(plan=plan, output=run, action="run", timeout=600, deadline=0)
            with self.assertRaisesRegex(ValueError, "remaining instance time"):
                campaign(args)
            for number in range(2):
                batch = run / f"batch-{number:03}"
                batch.mkdir()
                save(batch / "reservation.json", {**job, "inputs": inventory(fixture)})
                if number == 0:
                    args.action, args.worker_stopped = "reconcile", True
                    campaign(args)
            save(run / "batch-001/process.json", {"pid": 123, "host": "previous-pod"})
            before = inventory(run, (".lock",))
            archive = home / "checkpoint.tar"
            with patch.dict(checkpoint.PLANS, {"3090-cost-only": Path("plan.json")}):
                checkpoint.backup(root, archive)
                with self.assertRaisesRegex(ValueError, "unused"):
                    checkpoint.restore(root, archive, digest(archive))
                move(root / "runs", home / "previous-runs")
                checkpoint.restore(root, archive, digest(archive))
                self.assertEqual(inventory(run, (".lock",)), before)
                self.assertEqual(read(run / "batch-001/process.json")["host"], "previous-pod")
                args.action = "run"
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    campaign(args)
                args.action = "reconcile"
                campaign(args)
                args.action = "verify"
                campaign(args)
                self.assertEqual(digest(run / "batch-000/manifest.json"), before["batch-000/manifest.json"])


if __name__ == "__main__":
    unittest.main()
