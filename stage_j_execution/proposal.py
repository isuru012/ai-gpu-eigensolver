"""Agent-account adapter. The researcher passes only a bounded public request."""
import json
import os
from pathlib import Path
import subprocess
import sys

MODEL="gpt-6.2-sol"
EFFORT="medium"
TIMEOUT=900
PUBLIC=("Return exactly one JSON precision-policy configuration from the supplied menu. "
        "The fixed worker always supplies a tracker, uses IEEE FP32 products only in mixed steps, "
        "retains FP64 state and warm restarts in FP64. Do not call tools. Use your own feedback only. "
        "Minimize solve time and retain numerical accuracy. No source-code changes.")

def extract(log):
    files=[json.loads(line) for line in log.splitlines() if line.strip()]
    messages=[]
    for event in files:
        item=event.get("item",{})
        if event.get("type") in ("item.started","item.updated","item.completed"):
            kind=item.get("type")
            if kind not in ("agent_message","reasoning","plan"):
                raise ValueError("Unexpected model tool event")
            if kind=="agent_message" and event["type"]=="item.completed":
                messages.append(item["text"])
    if len(messages)!=1 or not any(e.get("type")=="turn.completed" for e in files):
        raise ValueError("Expected exactly one completed model answer")
    return messages[0]

def command(root,workspace):
    deny=[root.parent/"private",root.parent/"runtime-v2",
          root.parent/("LobAgentB" if root.name=="LobAgentA" else "LobAgentA")]
    deny.extend(p for p in root.iterdir() if p!=workspace)
    fs=", ".join(f"{json.dumps(str(p))} = 'deny'" for p in deny)
    return [str(root/"codex-0.172.0/bin/codex.exe"),
            "-c",'windows.sandbox="mxc"','-c',
            'permissions.pilot={extends=":workspace",filesystem={'+fs+'},network={enabled=false}}',
            "-c",'default_permissions="pilot"',"-c",'approval_policy="never"',
            "--disable","apps","--disable","plugins","--disable","hooks",
            "--disable","shell_tool","--disable","unified_exec","--disable","multi_agent",
            "--disable","goals","--disable","memories",
            "-c","web_search='disabled'"]

def main():
    workspace=Path(sys.argv[1]).resolve()
    root=workspace.parent
    if root.name not in ("LobAgentA","LobAgentB") or os.environ.get("USERNAME","").casefold()!=root.name.casefold():
        raise ValueError("Wrong isolated account")
    home=root/"codex-home"
    if not home.is_dir() or (home/"config.toml").exists():
        raise ValueError("Expected isolated authentication home")
    request=json.loads((workspace/"request.json").read_text(encoding="utf-8"))
    if set(request)!={"menu","calibration","history","canary"}:
        raise ValueError("Unexpected request fields")
    env=os.environ.copy()
    env["CODEX_HOME"]=str(home)
    for key in ("OPENAI_API_KEY","CODEX_ACCESS_TOKEN"):
        env.pop(key,None)
    args=command(root,workspace)
    kwargs=dict(cwd=workspace,env=env,capture_output=True,timeout=30,check=True,text=True,encoding="utf-8")
    if subprocess.run([args[0],"--version"],**kwargs).stdout.strip()!="codex-cli 0.172.0":
        raise ValueError("CLI identity")
    if json.loads(subprocess.run([*args,"mcp","list","--json"],**kwargs).stdout)!=[]:
        raise ValueError("External MCP connectors")
    # Use Codex's own status under the actual restricted account. Save no
    # stdout, stderr, token or credential details from this check.
    auth=subprocess.run([args[0],"login","status"],**{**kwargs,"check":False})
    with (workspace/"agent-status.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(cli_version="0.172.0",mcp_empty=True,auth_exit_code=auth.returncode,
                       authenticated=auth.returncode==0),stream)
    if auth.returncode:
        with (workspace/"response.json").open("x",encoding="utf-8") as stream:
            json.dump(dict(outcome="AUTH_STATUS_FAILED",answer=None,model=MODEL,effort=EFFORT),stream)
        return
    prompt=("Return exactly {\"family\":\"fp64\"}. Do not call tools." if request["canary"]
            else PUBLIC+"\n"+json.dumps({k:v for k,v in request.items() if k!="canary"}))
    with (workspace/"events.jsonl").open("xb") as events, (workspace/"stderr.txt").open("xb") as errors:
        try:
            outcome=subprocess.run([*args,"exec","--json","--ephemeral","--skip-git-repo-check",
                        "--model",MODEL,"-c",f'model_reasoning_effort="{EFFORT}"',"-"],
                        input=prompt.encode("utf-8"),stdout=events,stderr=errors,cwd=workspace,env=env,
                        timeout=TIMEOUT,check=False).returncode
        except subprocess.TimeoutExpired:
            outcome="TIMEOUT"
    answer=None
    if outcome==0:
        try:
            answer=extract((workspace/"events.jsonl").read_text(encoding="utf-8"))
        except (KeyError,ValueError):
            outcome="REJECTED"
    with (workspace/"response.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(outcome=outcome,answer=answer,model=MODEL,effort=EFFORT),stream,allow_nan=False)

if __name__=="__main__":
    main()
