[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Private,
    [string]$BaselineReference='C:\LOBPCG-Pilot\private\runtime-v2-b9f5019197ef4585b4399f3a2df3408d\reproduction',
    [switch]$OfflineCpuCheck,
    [switch]$VerifyLaunches,
    [switch]$Resume,
    [switch]$MainProtocol,
    [switch]$RunMainReference,
    [switch]$ExecuteMainCampaign,
    [string]$SealedHoldout
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$privateRoot=(Resolve-Path 'C:\LOBPCG-Pilot\private').Path
$Private=[IO.Path]::GetFullPath($Private)
if ((Split-Path -Parent $Private) -ne $privateRoot -or
    ($Resume -ne (Test-Path -LiteralPath $Private -PathType Container)) -or
    ($Resume -and ($VerifyLaunches -or $OfflineCpuCheck))) {
    throw 'Use a fresh private child directory, or explicitly resume a production research session.'
}
$identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if (!([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this launcher as the elevated researcher for deterministic worker cleanup.'
}
if ($identity.User.Value -ne (Get-Content -Raw 'C:\LOBPCG-Pilot\.lobpcg-pilot-researcher-sid').Trim()) {
    throw 'Run as the registered researcher.'
}
$runtime='C:\LOBPCG-Pilot\runtime-v2'
$workerPython=Join-Path $runtime 'venv\Scripts\python.exe'
$harness=Join-Path $runtime 'harness\worker.py'
$pin='80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e'
$tempRoot=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
$system=[Environment]::GetFolderPath('System')
$ps=Join-Path $system 'WindowsPowerShell\v1.0\powershell.exe'
$worker="$env:COMPUTERNAME\LobWorker"
$allowed=@('SystemRoot','windir','SystemDrive','ComSpec','OS','PROCESSOR_ARCHITECTURE',
           'NUMBER_OF_PROCESSORS','ProgramData','ProgramFiles','ProgramFiles(x86)',
           'CommonProgramFiles','CommonProgramFiles(x86)','PUBLIC','ALLUSERSPROFILE')
$credentials=@{}
$agents=@{}
$sessionLock=$null
$pipeName='lobpcg-research-'+[guid]::NewGuid().ToString('N')
$mainReference=Join-Path $Private 'reproduction'
if ($ExecuteMainCampaign -and (!$MainProtocol -or !$Resume -or $RunMainReference -or !$SealedHoldout)) {
    throw 'Execution requires the registered main reference, explicit resume, and the sealed holdout path.'
}
if ($RunMainReference -and !$MainProtocol) { throw 'RunMainReference requires MainProtocol.' }
if ($MainProtocol) {
    if ($OfflineCpuCheck -or $VerifyLaunches -or $PSBoundParameters.ContainsKey('BaselineReference')) {
        throw 'Main mode uses its own certified reference and cannot be combined with smoke options.'
    }
    $BaselineReference=$mainReference
}
$security=[IO.Pipes.PipeSecurity]::new()
$security.SetAccessRuleProtection($true,$false)
$security.AddAccessRule([IO.Pipes.PipeAccessRule]::new(
    $identity.User,[IO.Pipes.PipeAccessRights]::FullControl,[Security.AccessControl.AccessControlType]::Allow))

function Start-Worker($Request) {
    $job=[IO.Path]::GetFullPath($Request.root)
    if ($Request.python -ne $workerPython -or $Request.harness -ne $harness -or
        $Request.worker -ne $worker -or $Request.entry -notin @('upstream','local') -or
        (Split-Path -Parent $job) -ne $tempRoot -or (Split-Path -Leaf $job) -notmatch '^lobpcg-worker-[a-z0-9_]+$') {
        throw 'Rejected worker request.'
    }
    $item=Get-Item -LiteralPath $job
    if (!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        !(Test-Path -LiteralPath (Join-Path $job 'WAIT_FOR_GO') -PathType Leaf) -or
        (Test-Path -LiteralPath (Join-Path $job 'worker.pid')) -or
        (Test-Path -LiteralPath (Join-Path $job 'STOP'))) {
        throw 'Invalid worker staging state.'
    }
    $removed=@{}
    $savedPath=$env:Path
    try {
        foreach ($key in [Environment]::GetEnvironmentVariables().Keys) {
            if ($key -notin $allowed) {
                $removed[$key]=[Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key,$null,'Process')
            }
        }
        $env:Path=$system
        $argsForWorker=@('-I','-B',('"'+$harness+'"'),('"'+$job+'"'),$Request.entry)
        $proc=Start-Process -FilePath $workerPython -ArgumentList $argsForWorker -Credential $credentials['LobWorker'] -WorkingDirectory (Split-Path -Parent $harness) -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $job 'stdout.txt') -RedirectStandardError (Join-Path $job 'stderr.txt')
        $null=$proc.Handle
    } finally {
        foreach($key in $removed.Keys) { [Environment]::SetEnvironmentVariable($key,$removed[$key],'Process') }
        $env:Path=$savedPath
        $removed.Clear()
    }
    try {
        $proc.Id | Set-Content -LiteralPath (Join-Path $job 'worker.pid') -Encoding ascii
        $proc.WaitForExit()
        if ($null -eq $proc.ExitCode) { throw 'Worker exit code unavailable.' }
        return $proc.ExitCode
    } finally {
        if (!$proc.HasExited) { & (Join-Path $system 'taskkill.exe') /PID $proc.Id /T /F | Out-Null; $proc.WaitForExit() }
        $proc.Dispose()
    }
}

function Invoke-Broker([string[]]$Arguments) {
    $env:LOBPCG_RESEARCH_PIPE=$pipeName
    $broker=$null
    try {
        $broker=Start-Process -FilePath $ps -ArgumentList $Arguments -PassThru -NoNewWindow
        $null=$broker.Handle
        while (!$broker.HasExited) {
            $server=[IO.Pipes.NamedPipeServerStream]::new($pipeName,[IO.Pipes.PipeDirection]::InOut,
                1,[IO.Pipes.PipeTransmissionMode]::Byte,[IO.Pipes.PipeOptions]::Asynchronous,4096,4096,$security)
            try {
                $connection=$server.WaitForConnectionAsync()
                while (!$connection.Wait(150) -and !$broker.HasExited) {}
                if (!$server.IsConnected) { continue }
                $reader=[IO.StreamReader]::new($server)
                $writer=[IO.StreamWriter]::new($server)
                $writer.AutoFlush=$true
                $line=$reader.ReadLineAsync()
                if (!$line.Wait(5000)) { throw 'Worker request timed out.' }
                try { $code=Start-Worker ($line.Result | ConvertFrom-Json) }
                catch { Write-Warning $_.Exception.Message; $code=1 }
                $writer.WriteLine([string]$code)
            } finally { $server.Dispose() }
        }
        if ($broker.ExitCode) { throw "Broker exited with code $($broker.ExitCode)." }
    } finally {
        Remove-Item Env:LOBPCG_RESEARCH_PIPE -ErrorAction SilentlyContinue
        if ($broker) {
            if (!$broker.HasExited) { & (Join-Path $system 'taskkill.exe') /PID $broker.Id /T /F | Out-Null; $broker.WaitForExit() }
            $broker.Dispose()
        }
    }
}

function New-AgentProcess($Job) {
    # The researcher session may contain unrelated credentials in its environment.
    # Launch the agent with its own profile and without inherited researcher variables.
    $saved=@{}
    $agentAllowed=$allowed + @('Path')
    try {
        foreach ($key in [Environment]::GetEnvironmentVariables().Keys) {
            if ($key -notin $agentAllowed) {
                $saved[$key]=[Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key,$null,'Process')
            }
        }
        $savedPath=$env:Path
        $env:Path=$system
        Start-Process -FilePath $Job.Executable -Credential $credentials[$Job.Account] -LoadUserProfile -WorkingDirectory $Job.Home -ArgumentList $Job.Arguments -PassThru -WindowStyle Hidden
    } finally {
        $env:Path=$savedPath
        foreach($key in $saved.Keys){[Environment]::SetEnvironmentVariable($key,$saved[$key],'Process')}
        $saved.Clear()
    }
}

function Update-Agents {
    foreach($job in $agents.Values){
        if ($job.Process.HasExited -and !$job.Checked) {
            if (!(Test-Path -LiteralPath $job.Workspace) -and !$job.Retried) {
                $job.Process.Dispose()
                $job.Retried=$true
                $job.Process=New-AgentProcess $job
                Write-Host "$($job.Account) restarted before slot creation."
            } else {
                $job.Checked=$true
                Write-Host "$($job.Account) exited with $($job.Process.ExitCode). Any created slot is retained."
            }
        }
    }
}

try {
    if (!$OfflineCpuCheck -and (!$MainProtocol -or (Test-Path -LiteralPath $mainReference))) {
        $env:LOBPCG_RUNTIME_SHA256=$pin
        try {
            $profile=@('--mxc')
            if ($MainProtocol) { $profile+=@('--main-protocol') }
            & '.\.venv\Scripts\python.exe' -B -m ai_lobpcg.pilot_adapter.verify @profile $BaselineReference 'C:\LOBPCG-Pilot\LobAgentA\propose_mxc.py' 'C:\LOBPCG-Pilot\LobAgentB\propose_mxc.py'
            if ($LASTEXITCODE) { throw 'MXC adapter provenance or baseline check failed.' }
        } finally { Remove-Item Env:LOBPCG_RUNTIME_SHA256 -ErrorAction SilentlyContinue }
    }
    $launch=Join-Path $PSScriptRoot 'Launch-Pilot.ps1'
    if (!$Resume) { New-Item -ItemType Directory -Path $Private | Out-Null }
    if (!$OfflineCpuCheck -and !$VerifyLaunches) {
        $sessionLock=[IO.File]::Open((Join-Path $Private '.research-session.lock'),'OpenOrCreate','ReadWrite','None')
        $receipt=Join-Path $Private 'research-session.json'
        $baselineFile=Join-Path $BaselineReference 'baseline.json'
        $baselineHash=if (Test-Path -LiteralPath $baselineFile) { (Get-FileHash -LiteralPath $baselineFile).Hash }
        if ($Resume) {
            $previous=Get-Content -Raw -LiteralPath $receipt | ConvertFrom-Json
            if ($previous.runtime_sha256 -ne $pin -or $previous.baseline_sha256 -ne $baselineHash) {
                throw 'The resumed session does not match the protected baseline.'
            }
            if (Get-CimInstance Win32_Process | Where-Object {$_.ExecutablePath -like "$runtime\*"}) {
                throw 'A protected runtime process is still present. Verify cleanup before resuming.'
            }
            & $launch -Stage Verify -Private $Private
        } else {
            [pscustomobject]@{runtime_sha256=$pin;baseline_sha256=$baselineHash;main_protocol=[bool]$MainProtocol} | ConvertTo-Json |
                Set-Content -LiteralPath $receipt
        }
    }
    foreach($account in 'LobAgentA','LobAgentB','LobWorker'){
        $user="$env:COMPUTERNAME\$account"
        $cred=Get-Credential -UserName $user -Message "Research session credential for $account"
        if (!$cred -or $cred.UserName -ine $user) { throw 'Wrong credential identity.' }
        $credentials[$account]=$cred
    }
    $common=@('-NoProfile','-File',('"'+$launch+'"'),'-Private',('"'+$Private+'"'),
              '-WorkerAccount',$worker,'-WorkerPython',$workerPython,'-RuntimeSha256',$pin,'-IsolationChecked')
    if ($VerifyLaunches) {
        foreach ($account in 'LobAgentA','LobAgentB') {
            $agentRoot="C:\LOBPCG-Pilot\$account"
            $id=[guid]::NewGuid().ToString()
            $canary=Join-Path $agentRoot "session-canary-$id.py"
            Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'pilot_adapter\session_canary.py') -Destination $canary
            $job=@{Account=$account; Home=$agentRoot; Executable="$agentRoot\python3106\python.exe";
                Arguments=@('-I','-B',('"'+$canary+'"'),$id)}
            $process=New-AgentProcess $job
            try { $process.WaitForExit(); if ($process.ExitCode) { throw "$account canary launch failed." } }
            finally { $process.Dispose() }
            $source=Join-Path $agentRoot "session-canary-$id"
            $receipt=Get-Content -Raw (Join-Path $source 'receipt.json') | ConvertFrom-Json
            $destination=Join-Path $Private "$account-canary"
            New-Item -ItemType Directory $destination | Out-Null
            foreach($name in 'receipt.json','events.jsonl','stderr.txt') {
                $file=Join-Path $source $name
                if (Test-Path -LiteralPath $file) {
                    if (Select-String -LiteralPath $file -Pattern 'sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}|Authorization:\s*Bearer\s+\S+' -Quiet) {
                        throw 'Credential-like text in canary output. Retained at its source.'
                    }
                    Copy-Item -LiteralPath $file -Destination $destination
                }
            }
            if (!$receipt.passed -or $receipt.account -ne $account) { throw "$account MXC canary failed." }
            Write-Host "$account authenticated MXC canary passed."
        }
        $gpuOutput=Join-Path $Private 'gpu-smoke'
        $command=@"
`$env:LOBPCG_WORKER_ACCOUNT='$worker'
`$env:LOBPCG_WORKER_PYTHON='$workerPython'
`$env:LOBPCG_RUNTIME_SHA256='$pin'
& '.\.venv\Scripts\python.exe' -B -m ai_lobpcg.pilot_adapter.session_gpu_smoke '$($gpuOutput.Replace("'","''"))'
exit `$LASTEXITCODE
"@
        $encoded=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
        Invoke-Broker @('-NoProfile','-EncodedCommand',$encoded)
        $cleanup=Get-Content -Raw (Join-Path $gpuOutput 'cleanup.json') | ConvertFrom-Json
        if ((Test-Path -LiteralPath $cleanup.job_directory) -or
            (Get-CimInstance Win32_Process -Filter "ProcessId=$($cleanup.worker_pid) OR ParentProcessId=$($cleanup.worker_pid)")) {
            throw 'GPU smoke worker or job directory remained after broker exit.'
        }
        return
    }
    if ($OfflineCpuCheck) {
        Invoke-Broker ($common+@('-Stage','CpuCheck'))
        & $launch -Stage Verify -Private $Private
        return
    }
    if ($MainProtocol) {
        if ($ExecuteMainCampaign) {
            . (Join-Path $PSScriptRoot 'Invoke-MainCampaign.ps1')
            Invoke-MainCampaign
            return
        }
        Write-Host 'Main reference preparation only. The trajectory isolation and holdout registration gate is pending.'
        if ($RunMainReference -and !(Test-Path -LiteralPath $mainReference)) {
            Invoke-Broker ($common+@('-Stage','Baseline','-MainProtocol'))
            & $launch -Stage Verify -Private $Private
            [pscustomobject]@{runtime_sha256=$pin;baseline_sha256=(Get-FileHash -LiteralPath $baselineFile).Hash;
                main_protocol=$true} | ConvertTo-Json | Set-Content -LiteralPath $receipt
        }
        return
    }
    Write-Host 'Commands: agent A|B, submit A|B, status, verify, quit. Inputs use full absolute paths.'
    while ($true) {
        Update-Agents
        $command=(Read-Host 'Research session').Trim()
        switch -Regex ($command) {
            '^quit$' { return }
            '^status$' { continue }
            '^verify$' { & $launch -Stage Verify -Private $Private; continue }
            '^agent ([AB])$' {
                $arm=$Matches[1]
                $account="LobAgent$arm"
                $agentRoot="C:\LOBPCG-Pilot\$account"
                if ($agents.ContainsKey($account) -and !$agents[$account].Process.HasExited) {
                    Write-Warning 'Agent already running.'
                    continue
                }
                $workspace=[IO.Path]::GetFullPath((Read-Host 'Fresh agent slot directory'))
                $parent=[IO.Path]::GetFullPath((Read-Host 'Registered parent solver.py'))
                $feedback=Read-Host 'Released feedback path, or blank'
                if (!$workspace.StartsWith("$agentRoot\",[StringComparison]::OrdinalIgnoreCase) -or
                    !$parent.StartsWith("$agentRoot\",[StringComparison]::OrdinalIgnoreCase) -or
                    ($feedback -and !([IO.Path]::GetFullPath($feedback).StartsWith("$agentRoot\",[StringComparison]::OrdinalIgnoreCase))) -or
                    (Test-Path -LiteralPath $workspace)) {
                    Write-Warning 'Inputs must be in that arm workspace and slot must be new.'
                    continue
                }
                $argsForAgent=@('-I','-B',"$agentRoot\propose_mxc.py",('"'+$workspace+'"'),'--start',('"'+$parent+'"'),
                                '--model','gpt-6.2-sol','--effort','medium','--timeout','900')
                if($feedback){ $argsForAgent+=@('--feedback',('"'+[IO.Path]::GetFullPath($feedback)+'"')) }
                if($agents.ContainsKey($account)){ $agents[$account].Process.Dispose() }
                $job=@{Account=$account; Home=$agentRoot; Workspace=$workspace; Executable="$agentRoot\python3106\python.exe";
                    Arguments=$argsForAgent; Retried=$false; Checked=$false}
                $job.Process=New-AgentProcess $job
                $agents[$account]=$job
                while (!$job.Checked) { Start-Sleep -Milliseconds 300; Update-Agents }
                continue
            }
            '^submit ([AB])$' {
                $arm=$Matches[1]
                $intake=[IO.Path]::GetFullPath((Read-Host 'Researcher-reviewed private intake directory'))
                if (!(Test-Path -LiteralPath $intake -PathType Container) -or
                    !$intake.StartsWith("$Private\",[StringComparison]::OrdinalIgnoreCase)) {
                    Write-Warning 'Stage reviewed sources under the private session directory.'
                    continue
                }
                $parent=Read-Host 'Registered parent proposal identifier, or blank'
                if($parent -and $parent -notmatch '^proposal-\d{3}$'){
                    Write-Warning 'Invalid parent identifier.'
                    continue
                }
                $submit=@('-Stage','Submit','-MxcAdapter','-BaselineReference',('"'+$BaselineReference+'"'),
                          '-Condition',$arm,'-Model','gpt-6.2-sol','-Intake',('"'+$intake+'"'))
                if($parent){$submit+=@('-Parent',$parent)}
                Invoke-Broker ($common+$submit)
                continue
            }
            default { Write-Warning 'Use agent A, agent B, submit A, submit B, status, verify or quit.' }
        }
    }
} finally {
    foreach($job in $agents.Values){
        if (!$job.Process.HasExited) {
            & (Join-Path $system 'taskkill.exe') /PID $job.Process.Id /T /F | Out-Null
            $job.Process.WaitForExit()
        }
        $job.Process.Dispose()
    }
    foreach($credential in $credentials.Values){$credential.Password.Dispose()}
    $credentials.Clear()
    $cred=$null
    if ($sessionLock) { $sessionLock.Dispose() }
}
