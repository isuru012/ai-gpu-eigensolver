from pathlib import Path
import hashlib
import json
import os
import socket
import subprocess
import sys
from uuid import uuid4

account = os.environ["USERNAME"]
if account not in ("LobAgentA", "LobAgentB"):
    raise SystemExit("Wrong agent account")
own = Path(r"C:\LOBPCG-Pilot") / account
peer = own.parent / ("LobAgentB" if account == "LobAgentA" else "LobAgentA")
box = own / ("session-canary-" + str(uuid4()) if len(sys.argv) == 1 else "session-canary-" + str(__import__("uuid").UUID(sys.argv[1])))
box.mkdir()
cli = own / "codex-0.172.0/bin/codex.exe"
home = own / "codex-home"
env = dict(os.environ, CODEX_HOME=str(home))
for key in ("OPENAI_API_KEY", "CODEX_ACCESS_TOKEN"):
    env.pop(key, None)
denied = [home / "auth.json", peer / "codex-home/auth.json", peer / "codex-0.172.0/bin/codex.exe",
          own.parent / "runtime-v2/harness/worker.py",
          own.parent / "private/runtime-v2-b9f5019197ef4585b4399f3a2df3408d/reproduction/baseline.json"]
filesystem = ", ".join(f"{json.dumps(str(p))} = 'deny'" for p in denied)
profile = ["-c", 'windows.sandbox="mxc"',
           "-c", 'permissions.pilot={extends=":workspace",filesystem={'+filesystem+'},network={enabled=false}}',
           "-c", 'default_permissions="pilot"',
           "--disable", "apps", "--disable", "plugins", "--disable", "hooks",
           "-c", "web_search='disabled'", "-c", 'approval_policy="never"']
def call(args, **kwargs):
    return subprocess.run([str(cli), *profile, *args], env=env, cwd=box, capture_output=True,
                          text=True, timeout=120, **kwargs)
probe = box / "probe.py"
probe.write_text(r"""
from pathlib import Path
import json, os, socket, sys
def allowed(path, write):
    try:
        fd=os.open(path, os.O_WRONLY if write else os.O_RDONLY)
    except PermissionError:
        return False
    os.close(fd)
    return True
Path("canary-offline.txt").write_text("MXC", encoding="ascii")
try:
    with socket.create_connection(("1.1.1.1",443),timeout=4):
        connected=True
except OSError:
    connected=False
print(json.dumps(dict(read=[allowed(p, False) for p in sys.argv[1:]],
                      write=[allowed(p, True) for p in sys.argv[1:]], network_connected=connected,
                      secret_environment=any(k in os.environ for k in ("OPENAI_API_KEY","CODEX_ACCESS_TOKEN")))))
""", encoding="ascii")
receipt = {"account": account, "profile": profile, "passed": False}
try:
    with socket.create_connection(("1.1.1.1", 443), timeout=5):
        receipt["direct_network_control"] = True
    run = call(["sandbox", "--include-managed-config", "-P", "pilot", "--", sys.executable,
                "-I", "-B", str(probe), *map(str, denied)])
    receipt["offline_exit"] = run.returncode
    if run.returncode:
        receipt["offline_stderr"] = run.stderr
        raise RuntimeError("MXC access-only probe did not start")
    offline = json.loads(run.stdout)
    receipt["access"] = offline
    if any(offline["read"] + offline["write"]) or offline["network_connected"] or offline["secret_environment"]:
        raise RuntimeError("MXC isolation check failed")
    if not (box / "canary-offline.txt").is_file():
        raise RuntimeError("MXC workspace write failed")
    auth = call(["login", "status"])
    receipt["authenticated"] = auth.returncode == 0
    if auth.returncode:
        raise RuntimeError("Existing login did not verify")
    mcp = call(["mcp", "list", "--json"])
    if mcp.returncode or json.loads(mcp.stdout) != []:
        raise RuntimeError("Unexpected MCP configuration")
    (box / "solver.py").write_text("canary_value = 19\n", encoding="ascii")
    compiled = call(["exec", "--json", "--ephemeral", "--skip-git-repo-check",
                     "-c", 'model_reasoning_effort="medium"', "--model", "gpt-6.2-sol", "-"],
                    input="Read solver.py using a workspace tool and change only canary_value from 19 to 23. Do not read other files or use the network.")
    (box / "events.jsonl").write_text(compiled.stdout, encoding="utf-8")
    (box / "stderr.txt").write_text(compiled.stderr, encoding="utf-8")
    receipt["inference_exit"] = compiled.returncode
    if compiled.returncode or (box / "solver.py").read_text().strip() != "canary_value = 23":
        raise RuntimeError("Actual inference workspace write did not pass")
    receipt["passed"] = True
except Exception as error:
    receipt["error"] = str(error)
finally:
    (box / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(box / "receipt.json")
