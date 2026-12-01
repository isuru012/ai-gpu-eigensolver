[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
$Account=$env:USERNAME
$Identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if ($Account -notin @('LobAgentA','LobAgentB') -or
    $Identity.Name -ine "$env:COMPUTERNAME\$Account" -or
    ([Security.Principal.WindowsPrincipal]::new($Identity)).IsInRole(
       [Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Use a non-elevated agent account.' }
$Root="C:\LOBPCG-Pilot\$Account"
$Cli=Join-Path $Root 'codex-0.172.0\bin\codex.exe'
if ((Get-FileHash -LiteralPath $Cli).Hash -ine '3f42b12274b353ecb3ec555e6c8d0a43f6c6cb29c3a546179bc12dee4855deb6') {
    throw 'Pinned Codex executable hash mismatch.'
}
$env:CODEX_HOME=Join-Path $Root 'codex-home'
$CodexDir=Get-Item -LiteralPath $env:CODEX_HOME -Force
if (!$CodexDir.PSIsContainer -or ($CodexDir.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Expected a dedicated local CODEX_HOME directory.'
}
if (Test-Path -LiteralPath (Join-Path $env:CODEX_HOME 'config.toml')) {
    throw 'Custom configuration exists; review it before attempting this smoke.'
}
Remove-Item Env:OPENAI_API_KEY,Env:CODEX_ACCESS_TOKEN -ErrorAction SilentlyContinue
$Model='gpt-6.2-sol'
$Options=@('--disable','apps','--disable','plugins','--disable','hooks','-c',"web_search='disabled'")
$Attempt=Join-Path $Root 'pong-smoke-authorized-1.json'
if(Test-Path -LiteralPath $Attempt){throw 'The approved one-call slot has already been used.'}
$PromptRoot=Join-Path $Root ('pong-empty-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $PromptRoot | Out-Null
Set-Location -LiteralPath $PromptRoot
$Configured=& $Cli mcp list --json @Options | Out-String
if ($LASTEXITCODE -or $Configured.Trim() -notmatch '^\[\s*\]$') {
    throw 'Cannot establish an empty MCP configuration. No inference performed.'
}
# Keep login and device authorization output in the live console only.
& $Cli login status
if ($LASTEXITCODE) {
    & $Cli login --device-auth
    if ($LASTEXITCODE) { throw 'Sign-in failed. The inference slot remains unused.' }
    & $Cli login status
    if ($LASTEXITCODE) { throw 'Sign-in is not ready. The inference slot remains unused.' }
}
$Receipt=[ordered]@{
 account=$Account; model=$Model; effort='medium'; status='STARTED'
 apps=$false; plugins=$false; hooks=$false; web_search='disabled'; mcp_servers=0
 sandbox='read-only'; ephemeral=$true; started_utc=[DateTime]::UtcNow.ToString('o')
}
# Reserve before the model call. Failure or interruption must not trigger a retry.
$Stream=[IO.File]::Open($Attempt,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write)
try {
    $Bytes=[Text.Encoding]::UTF8.GetBytes(($Receipt | ConvertTo-Json))
    $Stream.Write($Bytes,0,$Bytes.Length)
} finally { $Stream.Dispose() }
try {
    $Call=@('exec','--json','--ephemeral','--skip-git-repo-check','--sandbox','read-only','--model',$Model)+
        $Options+@('-c',"approval_policy='never'",'-c',"model_reasoning_effort='medium'",
                   'Reply with PONG only. Do not use tools or read files.')
    $Raw=@(& $Cli @Call)
    $Receipt.exit_code=$LASTEXITCODE
    $Events=@($Raw | ForEach-Object { $_ | ConvertFrom-Json -ErrorAction Stop })
    $ToolEvents=@($Events | Where-Object {
        $_.type -like 'item.*' -and $_.item.type -notin @('agent_message','reasoning','todo_list')
    })
    $Messages=@($Events | Where-Object {$_.type -eq 'item.completed' -and $_.item.type -eq 'agent_message'})
    $Receipt.tool_events=$ToolEvents.Count
    $Receipt.status=if ($Receipt.exit_code -eq 0 -and $ToolEvents.Count -eq 0 -and
        $Messages.Count -eq 1 -and $Messages[0].item.text.Trim() -ceq 'PONG') {'PASS'} else {'FAIL'}
} catch {
    $Receipt.status='ERROR'
    throw
} finally {
    $Receipt.finished_utc=[DateTime]::UtcNow.ToString('o')
    $Receipt | ConvertTo-Json | Set-Content -LiteralPath $Attempt -Encoding utf8
}
$Receipt | ConvertTo-Json
if($Receipt.status -ne 'PASS'){throw 'Smoke did not pass. Do not retry without approval.'}
