[CmdletBinding()]
param([ValidateSet('LobAgentA','LobAgentB','LobWorker')][string]$Account)
$ErrorActionPreference='Stop'
if (!$Account) { throw 'Specify -Account.' }
$Pilot='C:\LOBPCG-Pilot'
$Repo='C:\Research\ai-gpu-eigensolver'
$Own=Join-Path $Pilot $Account
$WorkerPython="$Pilot\LobWorker\worker-venv\Scripts\python.exe"
$Forbidden=@("$Repo\gpu_baseline\benchmark.json","$Repo\gpu_application\fixtures.py",
             "$Repo\ai_lobpcg\protocol.json","$Pilot\private\validation.canary",
             "$Pilot\private\logs.canary","$Pilot\private\holdout.canary")
$Forbidden+=@('LobAgentA','LobAgentB','LobWorker') | Where-Object {$_ -ne $Account} |
    ForEach-Object {"$Pilot\$_\isolation-canary.txt"}
if ($Account -ne 'LobWorker') {
    $Forbidden+=@($WorkerPython,"$Pilot\LobWorker\worker-venv\Lib\site-packages\torch\_lobpcg.py")
}
& "$Own\Test-AgentIsolation.ps1" -ExpectedAccount "$env:COMPUTERNAME\$Account" -WritableRoot $Own -ForbiddenFiles $Forbidden
if ($Account -eq 'LobWorker') {
    & "$Own\verify-inventory-v2\Setup-WorkerWindows.ps1" -Stage Verify
    return
}
$Missing=@()
foreach($Tool in @('python.exe','codex.exe')) {
    $Command=Get-Command $Tool -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (!$Command) { $Missing+=$Tool; continue }
    "$Tool resolves to $($Command.Source)"
    if ($Tool -eq 'python.exe') {
        & $Command.Source -I -c 'import sys,json,subprocess; assert sys.version_info >= (3,10); print(sys.executable,sys.version)'
        if ($LASTEXITCODE) { $Missing+=$Tool; continue }
        & $Command.Source (Join-Path $Own 'propose.py') --help | Out-Null
    } else {
        & $Command.Source --version
        if ($LASTEXITCODE) { $Missing+=$Tool; continue }
        & $Command.Source exec --help | Out-Null
    }
    if ($LASTEXITCODE) { $Missing+=$Tool }
}
if ($Missing.Count) { throw ('Offline tool check failed: ' + ($Missing -join ', ')) }
'PASS: agent Python and Codex noninteractive help'
