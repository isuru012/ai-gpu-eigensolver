
[CmdletBinding()]
param([ValidateSet('Resume','Check','Verify','Pause')][string]$Stage='Resume')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$python=Join-Path $repo '.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
if ($Stage -eq 'Pause') {
    & $python -B -u -m stage_j_execution.live pause
    exit $LASTEXITCODE
}
if ($Stage -in @('Check','Verify')) {
    & $python -B -u -m stage_j_final.run ($Stage.ToLowerInvariant())
    exit $LASTEXITCODE
}
& $python -B -u -m stage_j_final.run check
if ($LASTEXITCODE -ne 0) { throw 'Final-only offline preflight failed.' }
$identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if ($identity.User.Value -ne (Get-Content -Raw 'C:\LOBPCG-Pilot\.lobpcg-pilot-researcher-sid').Trim() -or
    !([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Open elevated Windows PowerShell as the registered researcher.'
}
foreach($folder in 'phase3-stage-j-holdout-v1') {
    $acl=(Get-Acl -LiteralPath "C:\LOBPCG-Pilot\private\$folder").Access
    foreach($account in 'LobAgentA','LobAgentB','LobWorker') {
        if (!($acl | Where-Object {
            $_.IdentityReference.Value -ieq "$env:COMPUTERNAME\$account" -and $_.AccessControlType -eq 'Deny' -and
            ($_.FileSystemRights -band [Security.AccessControl.FileSystemRights]::FullControl) -eq
                [Security.AccessControl.FileSystemRights]::FullControl
        })) { throw 'Registered holdout denial missing.' }
    }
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
$source=Join-Path $repo 'ai_lobpcg\Start-ResearchSession.ps1'
if ((Get-FileHash -LiteralPath $source).Hash -ne 'EDA77B01D5406BCEAD1835DBE4F0EBA623BFE7394127A005CFB2C47439AF0118') {
    throw 'Registered worker transport changed.'
}
$tokens=$null
$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($source,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw 'Registered worker transport parse failed.' }
foreach ($name in 'Start-Worker','Invoke-Broker') {
    $node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name},$false)
    $binding=$node.Extent.Text
    if ($name -eq 'Start-Worker') { $binding=$binding.Replace('function Start-Worker','function Start-ProtectedWorker') }
    . ([scriptblock]::Create($binding))
}
function Start-Worker($Request) {
    if ($Request.kind -eq 'proposal' -or $Request.entry -ne 'local') { throw 'Final-only worker transport.' }
    $code=Start-ProtectedWorker $Request
    if ($code -isnot [int]) { throw 'Protected worker exit code unavailable.' }
    $path=Join-Path ([IO.Path]::GetFullPath($Request.root)) 'trusted-process.json'
    $pending=$path+'.pending'
    $file=[IO.File]::Open($pending,[IO.FileMode]::CreateNew)
    try {
        $bytes=[Text.Encoding]::UTF8.GetBytes((@{exit_code=$code} | ConvertTo-Json -Compress))
        $file.Write($bytes,0,$bytes.Length)
        $file.Flush($true)
    } finally { $file.Dispose() }
    [IO.File]::Move($pending,$path)
    return $code
}
$credentials=@{}
try {
    foreach($account in 'LobAgentA','LobAgentB','LobWorker') {
        $user="$env:COMPUTERNAME\$account"
        $cred=Get-Credential -UserName $user -Message "Stage J session credential for $account"
        if (!$cred -or $cred.UserName -ine $user) { throw 'Wrong credential identity.' }
        $credentials[$account]=$cred
    }
    $command=@"
`$env:LOBPCG_WORKER_ACCOUNT='$worker'
`$env:LOBPCG_WORKER_PYTHON='$workerPython'
`$env:LOBPCG_RUNTIME_SHA256='80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e'
& '.\.venv\Scripts\python.exe' -B -u -m stage_j_final.run resume
exit `$LASTEXITCODE
"@
    Invoke-Broker @('-NoProfile','-EncodedCommand',[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command)))
} finally {
    foreach($credential in $credentials.Values){$credential.Password.Dispose()}
    $credentials.Clear()
}
