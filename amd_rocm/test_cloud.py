"""CPU-only lifecycle tests. Provider and SSH mutations are simulated."""
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

from amd_rocm.cloud import API, Cloud, SIZE, timestamp
from amd_rocm.cloud_checkpoint import contents, restore, snapshot, verify
from amd_rocm.common import digest, read, save
from amd_rocm.wheel_lock import lock


class FakeCloud(Cloud):
    def __init__(self, directory):
        super().__init__(directory)
        self.instances = []
        self.requests = []
        self.server = directory / "server"
        self.server.mkdir()
        self.lost_create_reply = False
        self.frozen = None

    def doctl(self, *args, capture=True):
        self.requests.append(args)
        if args[2] == "list":
            return json.dumps(self.instances)
        if args[2] == "create":
            self.instances.append(dict(name=args[3], id=42, size_slug=SIZE, status="active",
                                       image={"id": 7}, region={"slug": "test1"},
                                       created_at=timestamp(time.time()),
                                       networks={"v4": [{"type": "public", "ip_address": "192.0.2.1"}]}))
            if self.lost_create_reply:
                raise RuntimeError("simulated lost create response")
        if args[2] == "delete":
            self.instances.clear()

    def agent(self, session, action, *args, **kwargs):
        archive = self.server / f"backup-{args[0]}.tar.gz"
        if action == "backup":
            snapshot(self.server, archive, session["session"], self.source)
            self.frozen = args[0]
        else:
            assert self.frozen == args[0]
            self.assert_current(archive, session)
        return digest(archive)

    def assert_current(self, archive, session):
        if verify(archive, self.source, session=session["session"])["files"] != contents(self.server):
            raise ValueError("Workspace changed since backup")

    def scp(self, session, local, remote, upload):
        assert not upload
        shutil.copyfile(self.server / Path(remote).name, local)


class ManagedSessionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        archive = self.root / "source.tar.gz"
        archive.write_bytes(b"mock source")
        save(self.root / "config.json", dict(source_sha256=digest(archive), region="test1",
                                             image="7", ssh_key_id="9"))
        save(self.root / "ledger.json", dict(budget_seconds=180000, sessions=[], events=[]))
        self.cloud = FakeCloud(self.root)

    def test_approval_single_allocation_and_lost_response_recovery(self):
        with self.assertRaisesRegex(ValueError, "Explicit approval"):
            self.cloud.create(120, None)
        with self.assertRaisesRegex(ValueError, "Invalid session duration"):
            self.cloud.create(121, "CREATE MI300X")
        self.assertEqual(self.cloud.requests, [])
        self.cloud.lost_create_reply = True
        with self.assertRaisesRegex(RuntimeError, "lost create"):
            self.cloud.create(120, "CREATE MI300X")
        with self.assertRaisesRegex(ValueError, "pending session"):
            self.cloud.create(120, "CREATE MI300X")
        session = self.cloud.current()
        self.cloud.reconcile(session)
        self.assertEqual(session["id"], 42)
        self.assertEqual(sum(row[2] == "create" for row in self.cloud.requests), 1)
        self.assertEqual(self.cloud.remaining(session["requested_at"] + 600), 180000 - 600)

    def test_destroy_requires_approval_and_fresh_verified_backup(self):
        session = self.cloud.create(120, "CREATE MI300X")
        with self.assertRaisesRegex(ValueError, "verified backup"):
            self.cloud.destroy(session, "DESTROY 42")
        run = self.cloud.server / "runs" / "h" / "batch-000"
        run.mkdir(parents=True)
        (run / "manifest.json").write_bytes(b"completed receipt")
        archive = self.cloud.backup(session)
        with self.assertRaisesRegex(ValueError, "Explicit approval"):
            self.cloud.destroy(session, "DESTROY 99")
        original = archive.read_bytes()
        archive.write_bytes(original + b"tamper")
        with self.assertRaisesRegex(ValueError, "Local backup hash"):
            self.cloud.destroy(session, "DESTROY 42")
        archive.write_bytes(original)
        late = run / "process.log"
        late.write_text("late write")
        with self.assertRaisesRegex(ValueError, "Workspace changed"):
            self.cloud.destroy(session, "DESTROY 42")
        late.unlink()
        self.assertNotIn("delete", [row[2] for row in self.cloud.requests])
        self.cloud.destroy(session, "DESTROY 42")
        self.assertIn("destroyed_at", session)
        self.assertTrue(archive.exists())
        self.assertEqual(read(self.root / "ledger.json")["events"][-1]["action"], "release-confirmed")

    def test_provider_context_and_launch_gates(self):
        self.cloud.config["context"] = "amd-only"
        with patch.dict("os.environ", DIGITALOCEAN_ACCESS_TOKEN="mock-non-amd-token"):
            with patch("amd_rocm.cloud.command", return_value="[]") as run:
                Cloud.doctl(self.cloud, "compute", "droplet", "list")
        args, kwargs = run.call_args
        self.assertEqual(args[0][:7], ["doctl", "--context", "amd-only", "--api-url",
                                      API, "--http-retry-max", "0"])
        self.assertNotIn("DIGITALOCEAN_ACCESS_TOKEN", kwargs["env"])
        session = self.cloud.create(120, "CREATE MI300X")
        session["ready"] = True
        with patch.object(self.cloud, "agent") as agent:
            with self.assertRaisesRegex(ValueError, "passing qualification"):
                self.cloud.launch(session, "h")
            agent.assert_not_called()
            self.cloud.launch(session, "qualification")
            sent = agent.call_args.args
            self.assertEqual(sent[1:3], ("start", "qualification"))
            self.assertEqual(sent[4], timestamp(session["allocated"] + 75*60))

    def test_checkpoint_restoration_retains_partial_and_completed_receipts(self):
        session = self.cloud.create(120, "CREATE MI300X")
        for path in ("runs/h/batch-000/manifest.json", "runs/h/batch-001/reservation.json",
                     "runs/h/batch-001/call-0.npz", "history/first/failed.log", "fixtures/matched/manifest.json"):
            target = self.cloud.server / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(path)
        archive = self.cloud.backup(session)
        restored = self.root / "fresh"
        restored.mkdir()
        (restored / "PORTABLE_MANIFEST.json").write_text("immutable source")
        restore(restored, archive, self.cloud.source, "new")
        restore(restored, archive, self.cloud.source, "new")  # Lost SSH reply.
        current = contents(restored)
        for name, pin in contents(self.cloud.server).items():
            self.assertEqual(current[name], pin)
        with self.assertRaisesRegex(ValueError, "Checkpoint provenance"):
            verify(archive, "other source")
        self.assertEqual((restored / "PORTABLE_MANIFEST.json").read_text(), "immutable source")

    def test_checkpoint_rejects_links(self):
        source = self.root / "input"
        (source / "runs").mkdir(parents=True)
        (source / "runs" / "case").write_text("data")
        normal = self.root / "normal.tar.gz"
        snapshot(source, normal, "session", "source")
        bad = self.root / "bad.tar.gz"
        with tarfile.open(normal) as original, tarfile.open(bad, "x:gz") as target:
            manifest = original.getmember("CHECKPOINT.json")
            target.addfile(manifest, original.extractfile(manifest))
            link = tarfile.TarInfo("runs/case")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../secret"
            target.addfile(link)
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint entry"):
            verify(bad, "source")

    def test_wheel_lock_retains_exact_urls_and_archive_hashes(self):
        report = self.root / "pip.json"
        def wheel(name, host):
            return dict(metadata={"name": name}, download_info=dict(
                url=f"https://{host}/{name}-1.0.whl", archive_info={"hashes": {"sha256": "a"*64}}))
        items = [wheel("torch", "download-r2.pytorch.org"), wheel("numpy", "files.pythonhosted.org"),
                 wheel("scipy", "files.pythonhosted.org")]
        save(report, {"install": items})
        output = self.root / "wheels.lock"
        lock([report], output)
        self.assertIn("torch @ https://download-r2.pytorch.org/torch-1.0.whl --hash=sha256:", output.read_text())
        bad = self.root / "bad-pip.json"
        save(bad, {"install": [wheel("torch", "example.com")]})
        with self.assertRaisesRegex(ValueError, "Unexpected wheel origin"):
            lock([bad], self.root / "bad.lock")


if __name__ == "__main__":
    unittest.main()
