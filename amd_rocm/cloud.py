"""Windows/Linux controller for manually approved AMD Developer Cloud sessions."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from uuid import uuid4

from amd_rocm.cloud_checkpoint import verify
from amd_rocm.common import ROOT, digest, read, require, save
from amd_rocm.package import build

API = "https://api.devcloud.amd.com"
SIZE = "gpu-mi300x1-192gb"
BASE = "amd-managed"
PROJECT = f"{BASE}/project"
AGENT = f"{PROJECT}/amd_rocm/cloud_remote.sh"
STAGES = ("qualification", "h", "i")


def command(args, timeout=120, capture=True, log=None, env=None):
    if log is None:
        result = subprocess.run(args, capture_output=capture, text=True, timeout=timeout, env=env)
    else:
        with log.open("xb") as output:
            result = subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, text=True,
                                    timeout=timeout, env=env)
        print(f"Log saved to {log}")
    if result.returncode:
        if capture and result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        raise RuntimeError(f"{Path(args[0]).name} exited with status {result.returncode}")
    return result.stdout or ""


def nonce():
    return uuid4().hex[:12]


def epoch(value):
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())


def timestamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def external(path):
    path = path.expanduser().resolve()
    for folder in (path, *path.parents):
        require(folder != ROOT and not (folder / ".git").exists(),
                "Use an external path outside every Git checkout")
    return path


@contextmanager
def locked(directory):
    # The kernel releases this lock if the controller loses its terminal.
    lock = directory / "controller.lock"
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def replace_json(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp) / path.name
        save(draft, data)
        draft.replace(path)


class Cloud:
    def __init__(self, directory):
        self.directory = directory
        self.path = directory / "ledger.json"
        self.data = read(self.path)
        self.config = read(directory / "config.json")
        self.bundle = directory / "source.tar.gz"
        self.source = self.config["source_sha256"]

    def record(self, action, session, **fields):
        now = int(time.time())
        self.data["events"].append(dict(action=action, session=session["session"], timestamp=now, **fields))
        replace_json(self.path, self.data)

    @staticmethod
    def used(session, now):
        if session.get("confirmed_unallocated"):
            return 0
        return max(0, session.get("destroyed_at", now) - session.get("allocated", session["requested_at"]))

    def remaining(self, now=None):
        now = int(time.time()) if now is None else now
        used = sum(self.used(session, now) for session in self.data["sessions"])
        return self.data["budget_seconds"] - used

    def doctl(self, *args, capture=True):
        env = os.environ.copy()
        env.pop("DIGITALOCEAN_ACCESS_TOKEN", None)
        return command(["doctl", "--context", self.config["context"], "--api-url", API,
                        "--http-retry-max", "0", *args], capture=capture, env=env)

    def list_instances(self):
        return json.loads(self.doctl("compute", "droplet", "list", "--output", "json"))

    def current(self):
        pending = [row for row in self.data["sessions"] if "destroyed_at" not in row]
        require(len(pending) == 1, "No unique managed instance or pending allocation")
        return pending[0]

    def reconcile(self, session):
        matches = [row for row in self.list_instances() if row["name"] == session["name"]]
        require(len(matches) <= 1, "Duplicate droplet name. Resolve in the AMD portal.")
        if not matches:
            if session.get("delete_requested"):
                session["destroyed_at"] = int(time.time())
                self.record("release-confirmed", session)
                return False
            require(False, "Instance not visible. Check the portal and retry sync. Creation will not be repeated.")
        row = matches[0]
        require(row["size_slug"] == SIZE and ("id" not in session or session["id"] == row["id"]),
                "Unexpected provider instance identity")
        require(str(row["image"]["id"]) == self.config["image"] and row["region"]["slug"] == self.config["region"],
                "Unexpected provider image or region")
        ips = [str(ipaddress.IPv4Address(net["ip_address"]))
               for net in row["networks"]["v4"] if net["type"] == "public"]
        require(len(ips) <= 1, "Ambiguous provider IP")
        session.update(id=row["id"], allocated=epoch(row["created_at"]), ip=ips[0] if ips else None,
                       provider_status=row["status"])
        self.record("provider-sync", session, provider_id=session["id"], status=row["status"])
        return True

    def create(self, minutes, approval):
        require(approval == "CREATE MI300X", 'Explicit approval required: --approve "CREATE MI300X"')
        require(all("destroyed_at" in row for row in self.data["sessions"]), "Sync or release the pending session")
        qualified = any(row.get("qualified") for row in self.data["sessions"])
        require(30 <= minutes <= (120 if not qualified else 2400), "Invalid session duration")
        require(self.remaining() >= minutes * 60, "Insufficient remaining GPU-hour budget")
        require(digest(self.bundle) == self.source, "Source archive checksum mismatch")
        sid = nonce()
        session = dict(session=sid, name=f"lobpcg-amd-{sid}", requested_at=int(time.time()),
                       limit_seconds=minutes * 60)
        self.data["sessions"].append(session)
        self.record("create-requested", session, duration_minutes=minutes)
        self.doctl("compute", "droplet", "create", session["name"], "--size", SIZE,
                   "--image", self.config["image"], "--region", self.config["region"],
                   "--ssh-keys", self.config["ssh_key_id"])
        self.reconcile(session)
        return session

    def ssh_options(self):
        # The token lives only in the doctl context. OpenSSH gets the key path.
        return ["-i", self.config["identity"], "-o", "IdentitiesOnly=yes",
                "-o", "ForwardAgent=no", "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes",
                "-o", f'UserKnownHostsFile="{self.directory / "known_hosts"}"',
                "-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "ConnectTimeout=10",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]

    def host(self, session, user="lobpcg"):
        require(session.get("ip") and session.get("provider_status") == "active", "Run sync when the Droplet is active")
        return f"{user}@{ipaddress.IPv4Address(session['ip'])}"

    def ssh(self, session, args, user="lobpcg", timeout=180, capture=True, log=None):
        return command(["ssh", *self.ssh_options(), self.host(session, user),
                        shlex.join([str(arg) for arg in args])], timeout=timeout, capture=capture, log=log).strip()

    def scp(self, session, local, remote, upload):
        rem = f"{self.host(session)}:{remote}"
        command(["scp", *self.ssh_options(), *([str(local), rem] if upload else [rem, str(local)])],
                timeout=3600)

    def agent(self, session, action, *args, **kwargs):
        return self.ssh(session, ("bash", AGENT, action, session["session"], self.source, *args), **kwargs)

    def deadline(self, session):
        # Reserve time for backup and interactive deletion. The manager never deletes on a timer.
        deadline = min(session["allocated"], session["requested_at"]) + session["limit_seconds"] - 15 * 60
        require(deadline > time.time() and self.remaining() > 15 * 60, "Work cutoff reached. Back up and release.")
        return deadline

    def setup(self, session, restore):
        require("backup" not in session, "Thaw the checkpoint before making changes")
        seconds = int(self.deadline(session) - time.time())
        require(seconds >= 120, "Insufficient setup time")
        require(digest(self.bundle) == self.source, "Source archive checksum mismatch")
        pending_restore = restore and not session.get("restored")
        if pending_restore:
            eligible = [row for row in self.data["sessions"] if row.get("backup", {}).get("name") == restore]
            require(len(eligible) == 1 and eligible[0].get("destroyed_at"), "Select a verified, released session backup")
            prior = eligible[0]
            archive = self.check_backup(prior)
        root_setup = """set -euo pipefail
id lobpcg >/dev/null 2>&1 || adduser --disabled-password --gecos '' lobpcg
for group in video render; do
  if getent group "$group" >/dev/null; then usermod -aG "$group" lobpcg; fi
done
install -d -m 700 -o lobpcg -g lobpcg /home/lobpcg/.ssh
install -m 600 -o lobpcg -g lobpcg /root/.ssh/authorized_keys /home/lobpcg/.ssh/authorized_keys
"""
        attempt = nonce()
        if "setup_started" in session:
            require(session["setup_started"] == restore, "Setup must retain the original restore choice")
        session["setup_started"] = restore
        self.record("setup-started", session, attempt=attempt, restored_from=restore)
        self.ssh(session, ("bash", "-c", root_setup), user="root",
                 log=self.directory / f"{session['session']}-account-{attempt}.log")
        self.ssh(session, ("mkdir", "-m", "700", "-p", BASE))
        self.scp(session, self.bundle, f"{BASE}/source.tar.gz", upload=True)
        unpack = """set -euo pipefail
umask 077
cd ~/amd-managed
printf '%s  source.tar.gz\n' "$1" | sha256sum -c -
if [[ ! -d project ]]; then
  if [[ -d project.before-restore ]]; then
    mv project.before-restore project
  else
    stage=$(mktemp -d -p .)
    tar --no-same-owner --no-same-permissions -xzf source.tar.gz -C "$stage"
    mv "$stage" project
  fi
fi
cd project
python3 -B -c 'from amd_rocm.common import read; from amd_rocm.package import identity; from pathlib import Path; assert read(Path("PORTABLE_MANIFEST.json")) == identity()'
"""
        self.ssh(session, ("bash", "-c", unpack, "unpack", self.source))
        if pending_restore:
            self.scp(session, archive, f"{BASE}/restore.tar.gz", upload=True)
            self.agent(session, "restore", prior["backup"]["sha256"], timeout=3600, capture=False)
            session["restored"] = True
            session["qualified"] = prior.get("qualified", False)
            self.record("restored", session, backup=restore)
        os_setup = """set -euo pipefail
. /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $(uname -m) == x86_64 ]]
[[ -c /dev/kfd ]]
export PATH="/opt/rocm/bin:$PATH"
command -v rocminfo
if ! command -v tmux >/dev/null || ! dpkg-query -W -f='${Status}' python3.12-venv | grep -qx 'install ok installed'; then
  apt-get update
  apt-get install -y python3.12-venv tmux
fi
"""
        seconds = int(self.deadline(session) - time.time())
        self.ssh(session, ("timeout", f"{seconds}s", "bash", "-c", os_setup), user="root",
                 timeout=seconds+20, log=self.directory / f"{session['session']}-os-{attempt}.log")
        seconds = int(self.deadline(session) - time.time())
        self.agent(session, "bootstrap", attempt, f"{seconds}s", timeout=seconds+150, capture=False)
        session["ready"] = True
        self.record("ready", session, attempt=attempt)

    def launch(self, session, stage):
        require(session.get("ready") and "backup" not in session, "Set up or thaw the active session first")
        require(stage == "qualification" or session.get("qualified"),
                "Restore a verified passing qualification in a later session before H or I")
        end = self.deadline(session)
        if stage == "qualification":
            end = min(end, session["allocated"] + 75 * 60)
        attempt = nonce()
        self.record("run-requested", session, stage=stage, attempt=attempt)
        self.agent(session, "start", stage, session["allocated"], timestamp(end), attempt)
        return attempt

    def backup(self, session):
        name = nonce()
        archive = self.directory / f"checkpoint-{name}.tar.gz"
        self.record("backup-requested", session, name=name)
        remote = self.agent(session, "backup", name, timeout=3600)
        self.scp(session, archive, f"{BASE}/backup-{name}.tar.gz", upload=False)
        require(digest(archive) == remote, "Downloaded checkpoint hash does not match host")
        manifest = verify(archive, self.source, session=session["session"])
        session["backup"] = dict(name=name, sha256=remote)
        qualification = "history/qualification-pass.json"
        terminal = manifest["files"].get("runs/qualification/terminal.json", {})
        session["qualified"] = False
        if qualification in manifest["files"]:
            with tarfile.open(archive, "r:gz") as tar:
                receipt = json.load(tar.extractfile(qualification))
            session["qualified"] = (receipt.get("outcome") == "PASS" and receipt.get("valid_calls") == 13 and
                                    receipt.get("recovered_not_run") == 3 and receipt.get("tamper_rejected") is True and
                                    receipt.get("terminal_sha256") == terminal.get("sha256") and bool(terminal))
        self.record("backup-verified", session, **session["backup"])
        return archive

    def check_backup(self, session):
        backup = session["backup"]
        archive = self.directory / f"checkpoint-{backup['name']}.tar.gz"
        require(digest(self.bundle) == self.source, "Original source archive checksum mismatch")
        require(digest(archive) == backup["sha256"], "Local backup hash mismatch")
        verify(archive, self.source, session=session["session"])
        return archive

    def destroy(self, session, approval):
        require("backup" in session, "A verified backup is required")
        require(session.get("id") and approval == f"DESTROY {session['id']}",
                'Explicit approval required: --approve "DESTROY <provider-id>"')
        self.check_backup(session)
        require(self.reconcile(session), "The provider already confirmed release")
        backup = session["backup"]
        require(self.agent(session, "check", backup["name"], timeout=3600) == backup["sha256"],
                "Live checkpoint changed since verification")
        session["delete_requested"] = int(time.time())
        self.record("delete-requested", session, backup=backup["name"])
        self.doctl("compute", "droplet", "delete", str(session["id"]), "--force", capture=False)
        self.reconcile(session)

    def close_empty(self, session, approval):
        require("id" not in session and approval == f"CLOSE {session['session']}",
                'Check the provider manually, then use --approve "CLOSE <session-id>"')
        require(not any(row["name"] == session["name"] for row in self.list_instances()),
                "The allocation exists. Sync it instead.")
        session["destroyed_at"] = int(time.time())
        session["confirmed_unallocated"] = True
        self.record("unallocated-request-closed", session)


def initialize(directory, args):
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", args.context) and
            re.fullmatch(r"[a-z0-9]+", args.region) and args.image.isascii() and args.image.isdecimal() and
            (re.fullmatch(r"[0-9]+", args.ssh_key_id) or
             re.fullmatch(r"(?:[0-9a-f]{2}:){15}[0-9a-f]{2}", args.ssh_key_id)),
            "Use a named context, region slug, immutable image ID, and SSH key ID or fingerprint")
    identity = external(args.identity)
    require(identity.is_file(), "SSH identity file is missing")
    directory.mkdir(parents=True, exist_ok=True)
    require(not (directory / "ledger.json").exists(), "This controller already exists")
    archive = directory / "source.tar.gz"
    build(archive)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    worktree_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))
    save(directory / "config.json", dict(context=args.context, region=args.region, image=args.image,
                                          ssh_key_id=args.ssh_key_id, identity=str(identity),
                                          source_sha256=digest(archive), commit=commit,
                                          worktree_dirty=worktree_dirty))
    save(directory / "ledger.json", dict(format=1, budget_seconds=50*3600, sessions=[], events=[]))


def main():
    if os.name != "nt":
        os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--state", required=True, type=Path)
    sub = cli.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    for field in ("context", "region", "image", "ssh-key-id"):
        init.add_argument(f"--{field}", required=True)
    init.add_argument("--identity", required=True, type=Path)
    create = sub.add_parser("create")
    create.add_argument("--minutes", required=True, type=int)
    create.add_argument("--approve")
    destroy = sub.add_parser("destroy")
    destroy.add_argument("--approve")
    close = sub.add_parser("close-empty")
    close.add_argument("--approve")
    setup = sub.add_parser("setup")
    setup.add_argument("--restore", help="Verified checkpoint ID from a released session")
    for action in ("start", "pause"):
        sub.add_parser(action).add_argument("stage", choices=STAGES)
    for action in ("status", "sync", "progress", "backup", "thaw", "retry-qualification"):
        sub.add_parser(action)
    args = cli.parse_args()
    directory = external(args.state)
    if args.action == "init":
        initialize(directory, args)
        return
    with locked(directory):
        cloud = Cloud(directory)
        if args.action == "status":
            now = int(time.time())
            left = cloud.remaining(now)
            print(json.dumps(dict(consumed_gpu_hours=round((cloud.data["budget_seconds"]-left)/3600, 3),
                                  remaining_gpu_hours=round(left/3600, 3),
                                  sessions=[dict(row, gpu_hours=round(cloud.used(row, now)/3600, 3))
                                            for row in cloud.data["sessions"]]), indent=2))
            return
        if args.action == "create":
            print(json.dumps(cloud.create(args.minutes, args.approve), indent=2))
            return
        session = cloud.current()
        if args.action == "sync":
            cloud.reconcile(session)
            print(json.dumps(session, indent=2))
        elif args.action == "setup":
            cloud.setup(session, args.restore)
        elif args.action == "start":
            print(cloud.launch(session, args.stage))
        elif args.action == "pause":
            require("backup" not in session, "Frozen workspace")
            cloud.agent(session, "pause", args.stage)
        elif args.action == "progress":
            print(cloud.agent(session, "status"))
        elif args.action == "retry-qualification":
            require("backup" not in session, "Thaw the workspace before preserving a failed qualification")
            attempt = nonce()
            cloud.record("qualification-retry-requested", session, attempt=attempt)
            cloud.agent(session, "retry-qualification", attempt)
        elif args.action == "backup":
            print(cloud.backup(session))
        elif args.action == "thaw":
            session.pop("backup", None)
            cloud.record("thaw-requested", session)
            cloud.agent(session, "thaw")
        elif args.action == "destroy":
            cloud.destroy(session, args.approve)
        elif args.action == "close-empty":
            cloud.close_empty(session, args.approve)


if __name__ == "__main__":
    main()
