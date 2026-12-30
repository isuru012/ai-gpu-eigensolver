"""Offline round-trip tests of the actual PowerShell proposal client."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from stage_j_execution import live
from stage_j_execution.live import canary_receipt
from stage_j_execution.proposal import MODEL, EFFORT


class TransportTests(unittest.TestCase):
    def test_recover_checks_canaries_and_does_not_enter_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"run"
            pin=Path(tmp)/"recovery.json"
            pin.write_text("{}",encoding="ascii")
            registration=dict(pin=live.h.digest(pin))
            with (patch.object(live,"ROOT",root),patch.object(live,"REG",pin),
                  patch.object(live,"committed",return_value=registration),
                  patch.dict(live.os.environ,LOBPCG_RESEARCH_PIPE="offline",
                             LOBPCG_RUNTIME_SHA256=live.h.PIN),
                  patch.object(live,"authenticate") as authenticate,
                  patch.object(live,"run_session") as session):
                live.run("recover")
            authenticate.assert_called_once_with(root/"canaries",registration)
            session.assert_not_called()

    def test_real_named_pipe_envelopes_and_invalid_replies(self):
        server=r'''
param($Client,$Inbox,$Account,$Pattern)
$ErrorActionPreference='Stop'
$env:LOBPCG_RESEARCH_PIPE='offline-stage-j-'+[guid]::NewGuid().ToString('N')
$server=[IO.Pipes.NamedPipeServerStream]::new($env:LOBPCG_RESEARCH_PIPE,
    [IO.Pipes.PipeDirection]::InOut,1,[IO.Pipes.PipeTransmissionMode]::Byte,[IO.Pipes.PipeOptions]::Asynchronous)
try {
    $connection=$server.WaitForConnectionAsync()
    $p=Start-Process -FilePath powershell.exe -PassThru -WindowStyle Hidden -ArgumentList @(
     '-NoProfile','-ExecutionPolicy','RemoteSigned','-File',('"'+$Client+'"'),'-Account',$Account,'-Inbox',('"'+$Inbox+'"'))
    $null=$p.Handle
    if (!$connection.Wait(10000)) {throw 'Offline connection timeout'}
    $reader=[IO.StreamReader]::new($server)
    $writer=[IO.StreamWriter]::new($server)
    $writer.AutoFlush=$true
    $read=$reader.ReadLineAsync()
    if (!$read.Wait(5000)) {throw 'Offline read timeout'}
    $request=$read.Result | ConvertFrom-Json
    $reply=@{protocol='stage-j-proposal-v2';request_id=$request.request_id;account=$Account;
             status='process_exited';exit_code=0}
    if ($Pattern -eq 'null-code') { $reply.exit_code=$null }
    if ($Pattern -eq 'wrong-account') { $reply.account='Other' }
    if ($Pattern -eq 'auth-process-error') { $reply.exit_code=3 }
    if ($Pattern -eq 'missing-exit') { $reply.status='exit_code_unavailable'; $reply.exit_code=$null }
    if ($Pattern -eq 'empty-line') { $writer.WriteLine('') }
    elseif ($Pattern -ne 'disconnect') { $writer.WriteLine(($reply | ConvertTo-Json -Compress)) }
    else { $server.Dispose() }
    if (!$p.WaitForExit(10000)) {throw 'Offline client did not exit'}
    exit $p.ExitCode
} finally {
    $server.Dispose()
    if ($p) { if (!$p.HasExited) {$p.Kill()}; $p.Dispose() }
}
'''
        client=Path(__file__).resolve().parents[1]/"stage_j_execution"/"ProposalClient.ps1"
        cases={
            "valid":("process_exited",0),
            "null-code":("malformed_transport_receipt",1),
            "wrong-account":("malformed_transport_receipt",1),
            "empty-line":("malformed_transport_receipt",1),
            "disconnect":("pipe_disconnected",1),
            "missing-exit":("exit_code_unavailable",1),
            "auth-process-error":("process_exited",3),
        }
        # Windows treats the app-container temp path as a remote script origin.
        # Use the developer workspace, with the production execution policy.
        with tempfile.TemporaryDirectory(dir=client.parents[1]) as tmp:
            root=Path(tmp)
            helper=root/"server.ps1"
            helper.write_text(server,encoding="utf-8")
            for pattern,(status,code) in cases.items():
                with self.subTest(pattern=pattern):
                    inbox=root/pattern
                    inbox.mkdir()
                    run=subprocess.run(["powershell.exe","-NoProfile","-ExecutionPolicy","RemoteSigned","-File",str(helper),str(client),
                                        str(inbox),"LobAgentA",pattern],
                                       capture_output=True,timeout=30,text=True)
                    self.assertEqual(run.returncode,code,run.stderr)
                    receipt=json.loads((inbox/"transport.json").read_text(encoding="utf-8"))
                    self.assertEqual(receipt["status"],status)
                    self.assertEqual(receipt["account"],"LobAgentA")

    def test_authentication_failure_is_distinct_from_transport_and_receipt_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            def write(name,value):
                (path/name).write_text(json.dumps(value),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"transport_receipt_missing"):
                canary_receipt(path,"LobAgentA")
            write("transport.json",dict(protocol="stage-j-proposal-v2",status="process_exited",account="LobAgentA",
                                       request_id="a"*32,exit_code=0))
            write("agent-status.json",dict(authenticated=False,auth_exit_code=1))
            with self.assertRaisesRegex(ValueError,"authentication_status_failed"):
                canary_receipt(path,"LobAgentA",0)
            write("agent-status.json",dict(authenticated=True,auth_exit_code=0,cli_version="0.172.0",mcp_empty=True))
            with self.assertRaisesRegex(ValueError,"malformed_agent_receipt"):
                canary_receipt(path,"LobAgentA",0)
            answer='{"family":"fp64"}'
            write("response.json",dict(model=MODEL,effort=EFFORT,answer=answer,outcome=0))
            (path/"events.jsonl").write_text(json.dumps(dict(type="item.completed",
                item=dict(type="agent_message",text=answer)))+"\n"+json.dumps(dict(type="turn.completed")),encoding="utf-8")
            self.assertEqual(canary_receipt(path,"LobAgentA",0),answer)
