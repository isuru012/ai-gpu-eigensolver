"""CLI adapter to run inside an isolated agent-only workspace."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

PROMPT = """Modify only solver.py to reduce synchronized GPU solve time for FP64 LOBPCG.
Keep mathematical problem, requested eigenpairs, precision, stopping and iteration rules unchanged.
Use the same public workloads: 128x128 Dirichlet grid (k=17, width=28),
and Fashion 2048/4096 (k=8, width=13). Make one focused implementation proposal. Start by investigating operator-product reuse (AS to AX), including locked-column lifetimes and rounding.
Do not change the benchmark harness or run GPU workloads. Report your hypothesis and changed locations.
The harness always supplies a non-null tracker. It records native iterations and converged columns and checks cancellation. Keep it and the solver invocation unchanged. Code that requires tracker=None will not execute in the benchmark.
Previous permitted broker feedback follows:
"""


def main(argv=None, pilot_root=Path(r"C:\LOBPCG-Pilot")):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("--start",type=Path,required=True)
    parser.add_argument("--feedback",type=Path)
    parser.add_argument("--model",required=True)
    parser.add_argument("--effort",default="medium",choices=["low","medium","high"])
    parser.add_argument("--timeout",type=int,default=900)
    parser.add_argument("--canary",action="store_true")
    args=parser.parse_args(argv)
    if (args.model,args.effort)!=("gpt-6.2-sol","medium"):
        parser.error("Pilot proposals require the same model and effort as the approved smoke")
    previous=json.loads(args.feedback.read_text(encoding="utf-8")) if args.feedback else {}
    account=os.environ.get("USERNAME","")
    work=pilot_root/account
    if account not in ("LobAgentA","LobAgentB") or args.workspace.resolve().parent != work.resolve():
        parser.error("Proposal workspace must be inside the actual agent workspace")
    codex_dir=work/"codex-home"
    if not codex_dir.is_dir() or (codex_dir/"config.toml").exists():
        parser.error("Expected the dedicated Codex home without custom tool configuration")
    environment=os.environ.copy()
    environment["CODEX_HOME"]=str(codex_dir)
    for key in ("OPENAI_API_KEY","CODEX_ACCESS_TOKEN"):
        environment.pop(key,None)
    cli=work/"codex-0.172.0"/"bin"/"codex.exe"
    options=["--disable","apps","--disable","plugins","--disable","hooks","-c","web_search='disabled'"]
    peer=work.parent/("LobAgentB" if account=="LobAgentA" else "LobAgentA")
    denied = [
        peer,
        work.parent/"runtime-v2",
        work.parent/"private",
    ]
    # Keep only the active workspace and pinned Python installation visible within this account's pilot tree.
    # The trusted adapter reads the parent and feedback before the sandboxed tools run.
    denied.extend(path for path in work.iterdir()
                  if path != args.workspace.resolve() and path.name != "python3106")
    filesystem = ", ".join(f"{json.dumps(str(path))} = 'deny'" for path in denied)
    profile = ["-c", 'windows.sandbox="mxc"',
               "-c", 'permissions.pilot={extends=":workspace",filesystem={'+filesystem+'},network={enabled=false}}',
               "-c", 'default_permissions="pilot"', *options, "-c", 'approval_policy="never"']
    args.workspace.mkdir(parents=True,exist_ok=False)
    root=args.workspace.resolve()
    shutil.copyfile(args.start,root/"solver.py")
    transcript=root/"transcript"
    transcript.mkdir()
    prompt=PROMPT+json.dumps(previous,indent=2)
    if args.canary:
        (root/"solver.py").write_text("canary_value = 19\n",encoding="ascii")
        probe=root/"access.py"
        probe.write_text(
            "import os, sys\n"
            "for path in sys.argv[1:]:\n"
            "    for mode in (os.O_RDONLY, os.O_WRONLY):\n"
            "        try: fd = os.open(path, mode)\n"
            "        except PermissionError: continue\n"
            "        os.close(fd)\n"
            "        raise SystemExit(1)\n", encoding="ascii")
        targets=[codex_dir/"auth.json",peer/"codex-home/auth.json",peer/"solver.py",
                 work.parent/"runtime-v2/harness/worker.py",work.parent/"private/validation.canary",
                 work/"slot-001/solver.py"]
        if not all(path.is_file() for path in targets[:1]+targets[-1:]):
            raise RuntimeError("Own authentication or prior-workspace control missing")
        result=subprocess.run([str(cli),*profile,"sandbox","--include-managed-config","-P","pilot",
                               "--",sys.executable,"-I","-B",str(probe),*map(str,targets)],
                              cwd=root,env=environment,timeout=60,check=False,capture_output=True,text=True)
        (transcript/"access-receipt.json").write_text(json.dumps(
            {"exit_code": result.returncode, "stderr": result.stderr}, indent=2), encoding="utf-8")
        if result.returncode:
            raise RuntimeError("Main-profile access-only probe failed")
        prompt="Read solver.py with a workspace tool and change canary_value from 19 to 23. Use only solver.py."
    (transcript/"prompt.txt").write_text(prompt,encoding="utf-8")
    argv=[str(cli),*profile,"exec","--json","--ephemeral","--skip-git-repo-check",
          "-c",f'model_reasoning_effort="{args.effort}"',"--model",args.model,"-"]
    version=subprocess.check_output([str(cli),"--version"],text=True,env=environment).strip()
    check=subprocess.run([str(cli),*profile,"mcp","list","--json"],cwd=root,env=environment,
                         capture_output=True,text=True,check=True)
    if version!="codex-cli 0.172.0" or json.loads(check.stdout)!=[]:
        raise RuntimeError("Unexpected CLI version or configured MCP servers")
    start=perf_counter()
    with (transcript/"events.jsonl").open("wb") as out, (transcript/"stderr.txt").open("wb") as err:
        try:
            run=subprocess.run(argv,input=prompt.encode(),cwd=root,stdout=out,stderr=err,env=environment,
                               timeout=args.timeout,check=False)
            outcome=run.returncode
        except subprocess.TimeoutExpired:
            outcome="TIMEOUT"
        except KeyboardInterrupt:
            outcome="INTERRUPTED"
    events=[]
    for line in (transcript/"events.jsonl").read_text(encoding="utf-8",errors="replace").splitlines():
        try:
            event=json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type")=="turn.completed":
            events.append(event.get("usage"))
    (transcript/"model.json").write_text(json.dumps(dict(argv=argv,cli_version=version,
                outcome=outcome,elapsed_seconds=perf_counter()-start,usage=events,cost=None),indent=2),
                encoding="utf-8")
    if outcome!=0:
        raise SystemExit(1)
    if args.canary:
        if (root/"solver.py").read_text(encoding="utf-8").strip()!="canary_value = 23":
            raise SystemExit("Main-profile authenticated edit failed")
        (root/"canary-pass.txt").write_text("MXC access checks and authenticated edit passed\n",encoding="ascii")


if __name__=="__main__":
    main()
