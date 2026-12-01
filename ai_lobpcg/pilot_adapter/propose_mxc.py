"""CLI adapter to run inside an isolated agent-only workspace."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

PROMPT = """Modify only solver.py to reduce synchronized GPU solve time for FP64 LOBPCG.
Keep mathematical problem, requested eigenpairs, precision, stopping and iteration rules unchanged.
Use the same public workloads: 128x128 Dirichlet grid (k=17, width=28),
and Fashion 2048/4096 (k=8, width=13). Make one focused implementation proposal. Start by investigating operator-product reuse (AS to AX), including locked-column lifetimes and rounding.
Do not change the benchmark harness or run GPU workloads. Report your hypothesis and changed locations.
Previous permitted broker feedback follows:
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("--start",type=Path,required=True)
    parser.add_argument("--feedback",type=Path)
    parser.add_argument("--model",required=True)
    parser.add_argument("--effort",default="medium",choices=["low","medium","high"])
    parser.add_argument("--timeout",type=int,default=900)
    args=parser.parse_args()
    if (args.model,args.effort)!=("gpt-6.2-sol","medium"):
        parser.error("Pilot proposals require the same model and effort as the approved smoke")
    previous=json.loads(args.feedback.read_text(encoding="utf-8")) if args.feedback else {}
    account=os.environ.get("USERNAME","")
    work=Path(r"C:\LOBPCG-Pilot")/account
    if account not in ("LobAgentA","LobAgentB") or not args.workspace.resolve().is_relative_to(work.resolve()):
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
        codex_dir/"auth.json",
        peer/"codex-home/auth.json",
        peer/"codex-0.172.0/bin/codex.exe",
        work.parent/"runtime-v2/harness/worker.py",
        work.parent/"private/runtime-v2-b9f5019197ef4585b4399f3a2df3408d/reproduction/baseline.json",
    ]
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


if __name__=="__main__":
    main()
