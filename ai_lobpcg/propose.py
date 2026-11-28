"""CLI adapter to run inside an isolated agent-only workspace."""
import argparse
import json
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
    previous=json.loads(args.feedback.read_text(encoding="utf-8")) if args.feedback else {}
    args.workspace.mkdir(parents=True,exist_ok=False)
    root=args.workspace.resolve()
    shutil.copyfile(args.start,root/"solver.py")
    transcript=root/"transcript"
    transcript.mkdir()
    prompt=PROMPT+json.dumps(previous,indent=2)
    (transcript/"prompt.txt").write_text(prompt,encoding="utf-8")
    argv=["codex","exec","--json","--ephemeral","--skip-git-repo-check","--sandbox","workspace-write",
          "-c",'approval_policy="never"',"-c",f'model_reasoning_effort="{args.effort}"',
          "--model",args.model,"-"]
    version=subprocess.check_output(["codex","--version"],text=True).strip()
    start=perf_counter()
    with (transcript/"events.jsonl").open("wb") as out, (transcript/"stderr.txt").open("wb") as err:
        try:
            run=subprocess.run(argv,input=prompt.encode(),cwd=root,stdout=out,stderr=err,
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
