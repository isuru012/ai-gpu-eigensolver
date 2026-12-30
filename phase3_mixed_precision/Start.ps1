[CmdletBinding()]
param([ValidateSet('Plan','CPU','Qualification','Benchmark','Resume','Verify','Analysis')][string]$Stage='Plan',
      [ValidateSet('qualification','benchmark')][string]$Study='qualification')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$python=Join-Path $repo '.venv\Scripts\python.exe'
if ($Stage -eq 'CPU') {
    & $python -B -m unittest -v phase3_mixed_precision.test_cpu
    exit $LASTEXITCODE
}
$action=$Stage.ToLowerInvariant()
if ($action -in @('plan','verify','analysis')) {
    & $python -B -u -m phase3_mixed_precision.run $action $Study
    exit $LASTEXITCODE
}
if ($action -ne 'resume') { $Study=$action; $action='start' }
$identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if ($identity.User.Value -ne (Get-Content -Raw 'C:\LOBPCG-Pilot\.lobpcg-pilot-researcher-sid').Trim() -or
    !([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Open an elevated Windows PowerShell as the registered researcher.'
}
$runtime='C:\LOBPCG-Pilot\runtime-v2'
$workerPython=Join-Path $runtime 'venv\Scripts\python.exe'
$harness=Join-Path $runtime 'harness\worker.py'
$tempRoot=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
$system=[Environment]::GetFolderPath('System')
$ps=Join-Path $system 'WindowsPowerShell\v1.0\powershell.exe'
$worker="$env:COMPUTERNAME\LobWorker"
$allowed=@('SystemRoot','windir','SystemDrive','ComSpec','OS','PROCESSOR_ARCHITECTURE','NUMBER_OF_PROCESSORS',
           'ProgramData','ProgramFiles','ProgramFiles(x86)','CommonProgramFiles','CommonProgramFiles(x86)','PUBLIC','ALLUSERSPROFILE')
$pipeName='lobpcg-research-'+[guid]::NewGuid().ToString('N')
$security=[IO.Pipes.PipeSecurity]::new()
$security.SetAccessRuleProtection($true,$false)
$security.AddAccessRule([IO.Pipes.PipeAccessRule]::new($identity.User,[IO.Pipes.PipeAccessRights]::FullControl,[Security.AccessControl.AccessControlType]::Allow))
# Import only the two worker transport functions; do not run the Phase 1 launcher.
$source=Join-Path $repo 'ai_lobpcg\Start-ResearchSession.ps1'
if ((Get-FileHash $source).Hash -ne 'EDA77B01D5406BCEAD1835DBE4F0EBA623BFE7394127A005CFB2C47439AF0118') {throw 'Phase 1 worker transport changed'}
$tokens=$null
$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($source,[ref]$tokens,[ref]$errors)
if ($errors.Count) {throw 'Worker transport parse failed'}
foreach ($name in 'Start-Worker','Invoke-Broker') {
    $node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name},$false)
    . ([scriptblock]::Create($node.Extent.Text))
}
$cred=Get-Credential -UserName $worker -Message 'Phase 3 restricted GPU worker'
if (!$cred -or $cred.UserName -ne $worker) {throw 'Wrong worker identity'}
$credentials=@{LobWorker=$cred}
try {
    $command=@"
`$env:LOBPCG_WORKER_ACCOUNT='$worker'
`$env:LOBPCG_WORKER_PYTHON='$workerPython'
`$env:LOBPCG_RUNTIME_SHA256='80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e'
& '.\.venv\Scripts\python.exe' -B -u -m phase3_mixed_precision.run $action $Study
exit `$LASTEXITCODE
"@
    Invoke-Broker @('-NoProfile','-EncodedCommand',[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command)))
} finally { $cred.Password.Dispose(); $credentials.Clear() }

