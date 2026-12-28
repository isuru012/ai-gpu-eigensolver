[CmdletBinding()]
param([ValidateSet('Plan','Start','Recover','Resume','Verify','Pause')][string]$Stage='Plan')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$action=$Stage.ToLowerInvariant()
$python=Join-Path $repo '.venv\Scripts\python.exe'
if ($action -in @('plan','verify','pause')) {
    & $python -B -u -m stage_j_execution.live $action
    exit $LASTEXITCODE
}
& $python -B -u -m stage_j_execution.live plan
if ($LASTEXITCODE -ne 0) { throw 'Registration failed' }
$identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if ($identity.User.Value -ne (Get-Content -Raw 'C:\LOBPCG-Pilot\.lobpcg-pilot-researcher-sid').Trim() -or
    !([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Open an elevated Windows PowerShell as the registered researcher.'
}
$holdout='C:\LOBPCG-Pilot\private\phase3-stage-j-holdout-v1'
$holdoutAccess=(Get-Acl -LiteralPath $holdout).Access
foreach($account in 'LobAgentA','LobAgentB','LobWorker') {
    if (!($holdoutAccess | Where-Object {
        $_.IdentityReference.Value -ieq "$env:COMPUTERNAME\$account" -and
        $_.AccessControlType -eq 'Deny' -and
        ($_.FileSystemRights -band [Security.AccessControl.FileSystemRights]::FullControl) -eq
            [Security.AccessControl.FileSystemRights]::FullControl
    })) { throw 'Registered holdout access denial was not found' }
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
# Reuse only the pinned launcher functions.
$source=Join-Path $repo 'ai_lobpcg\Start-ResearchSession.ps1'
if ((Get-FileHash $source).Hash -ne 'EDA77B01D5406BCEAD1835DBE4F0EBA623BFE7394127A005CFB2C47439AF0118') {throw 'Phase 1 worker transport changed'}
$tokens=$null
$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($source,[ref]$tokens,[ref]$errors)
if ($errors.Count) {throw 'Worker transport parse failed'}
foreach ($name in 'Start-Worker','Invoke-Broker','New-AgentProcess') {
    $node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name},$false)
    $binding=$node.Extent.Text
    if ($name -eq 'Start-Worker') { $binding=$binding.Replace('function Start-Worker','function Start-ProtectedWorker') }
    . ([scriptblock]::Create($binding))
}
function Invoke-StageJProposal($Request) {
    if ($Request.account -notin @('LobAgentA','LobAgentB') -or $Request.request_id -cnotmatch '^[0-9a-f]{32}$') {
        throw 'Invalid Stage J proposal account or request identifier'
    }
    $inbox=[IO.Path]::GetFullPath($Request.inbox)
    $stageRoot='C:\LOBPCG-Pilot\private\phase3-stage-j-v3'
    $parent=Split-Path -Parent $inbox
    $leaf=Split-Path -Leaf $inbox
    if ((Split-Path -Parent $parent) -ne $stageRoot -or
        (Split-Path -Leaf $parent) -notin @('proposals','canaries') -or
        $leaf -notmatch '^(canary-(runtime_only|correctness_aware)(-\d{3})?|t[12]-r[1-4]-(runtime_only|correctness_aware))$' -or
        (($leaf -match 'runtime_only(-\d{3})?$') -ne ($Request.account -eq 'LobAgentA'))) { throw 'Invalid proposal reservation' }
    foreach ($path in @($inbox,$parent,$stageRoot)) {
        if ((Get-Item -LiteralPath $path).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Invalid proposal staging path'
        }
    }
    $agent="C:\LOBPCG-Pilot\$($Request.account)"
    $workspace=Join-Path $agent ('stage-j-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $workspace | Out-Null
    Copy-Item -LiteralPath (Join-Path $inbox 'request.json') -Destination (Join-Path $workspace 'request.json')
    $adapter=Join-Path $workspace 'trusted_proposal.py'
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'proposal.py') -Destination $adapter
    $launch=@{Account=$Request.account; Home=$workspace; Executable=(Join-Path $agent 'python3106\python.exe')
              Arguments=@('-I','-B',('"' + $adapter + '"'),('"' + $workspace + '"'))}
    $process=New-AgentProcess $launch
    try {
        # Bind a handle while the alternate-account process is still running.
        # WaitForExit alone can leave ExitCode null after the process is gone.
        $null=$process.Handle
        if (!$process.WaitForExit(960000)) {
            & (Join-Path $system 'taskkill.exe') /PID $process.Id /T /F | Out-Null
            $process.WaitForExit()
            throw 'Stage J proposal process exceeded its transport bound'
        }
        $process.WaitForExit()
        $exit=$process.ExitCode
    } finally {
        if (!$process.HasExited) {
            & (Join-Path $system 'taskkill.exe') /PID $process.Id /T /F | Out-Null
            $process.WaitForExit()
        }
        $process.Dispose()
    }
    foreach ($name in 'response.json','events.jsonl','stderr.txt','agent-status.json') {
        $file=Join-Path $workspace $name
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            $item=Get-Item -LiteralPath $file
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint -or $item.Length -gt 8000000) {
                throw 'Unexpected proposal receipt file'
            }
            if (Select-String -LiteralPath $file -Pattern 'sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}|Authorization:\s*Bearer\s+\S+' -Quiet) {
                throw 'Credential-like text retained in isolated workspace'
            }
            Copy-Item -LiteralPath $file -Destination $inbox
        }
    }
    if ($null -eq $exit) { throw 'Stage J agent process exit code unavailable' }
    if (!(Test-Path -LiteralPath (Join-Path $inbox 'response.json') -PathType Leaf) -and $exit -eq 0) {
        throw 'Stage J agent response missing after successful process exit'
    }
    return [int]$exit
}
function Start-Worker($Request) {
    if ($Request.kind -ne 'proposal') {
        $code=Start-ProtectedWorker $Request
        if ($null -eq $code -or $code -isnot [int]) { throw 'Worker exit code unavailable' }
        # The pinned handler has validated the scratch path and waited for exit.
        # Save the observed code from the researcher side before returning it.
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
    # The inherited broker writes exactly one line. Give proposals a distinct,
    # identity-bound protocol while keeping integer replies for GPU workers.
    $receipt=[ordered]@{protocol='stage-j-proposal-v2';request_id=[string]$Request.request_id;
                        account=[string]$Request.account;status='launch_error';exit_code=$null;detail=$null}
    try {
        $code=Invoke-StageJProposal $Request
        if ($null -eq $code -or $code -isnot [int]) { throw 'Invalid agent exit code from proposal handler' }
        $receipt.status='process_exited'
        $receipt.exit_code=$code
    } catch {
        $inner=$_.Exception
        while ($inner) {
            if ($inner -is [ComponentModel.Win32Exception]) {
                [Console]::Error.WriteLine("Stage J $($Request.account) launch failed with Win32 code $($inner.NativeErrorCode).")
                break
            }
            $inner=$inner.InnerException
        }
        $category=[string]$_.Exception.Message
        if ($category -match 'exit code unavailable|exit code from') { $receipt.status='exit_code_unavailable' }
        elseif ($category -match 'response missing|receipt file|Credential-like') { $receipt.status='receipt_error' }
        elseif ($category -match 'transport bound') { $receipt.status='launch_timeout' }
        elseif ($category -match 'Invalid.*(reservation|staging|account)') { $receipt.status='request_rejected' }
        $receipt.detail=$_.Exception.GetType().Name
    }
    return ($receipt | ConvertTo-Json -Compress)
}
$credentials=@{}
try {
    foreach($account in 'LobAgentA','LobAgentB','LobWorker') {
        $user="$env:COMPUTERNAME\$account"
        $cred=Get-Credential -UserName $user -Message "Stage J credential for $account"
        if (!$cred -or $cred.UserName -ine $user) { throw 'Wrong credential identity' }
        $credentials[$account]=$cred
    }
    $command=@"
`$env:LOBPCG_WORKER_ACCOUNT='$worker'
`$env:LOBPCG_WORKER_PYTHON='$workerPython'
`$env:LOBPCG_RUNTIME_SHA256='80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e'
& '.\.venv\Scripts\python.exe' -B -u -m stage_j_execution.live $action
exit `$LASTEXITCODE
"@
    Invoke-Broker @('-NoProfile','-EncodedCommand',[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command)))
} finally { foreach($credential in $credentials.Values){$credential.Password.Dispose()}; $credentials.Clear() }
