# Dot-sourced inside the single credential-owning researcher process.
function Invoke-MainStep([string[]]$StepArguments) {
    $result=& '.\.venv\Scripts\python.exe' -B -m ai_lobpcg.pilot_adapter.main_controller @StepArguments
    if($LASTEXITCODE){throw 'Main campaign state check failed.'}
    $result
}

function Invoke-MainBroker([string[]]$BrokerArguments) {
    $quoted=@($BrokerArguments | ForEach-Object {"'"+$_.Replace("'","''")+"'"})
    $command=@"
`$env:LOBPCG_WORKER_ACCOUNT='$worker'
`$env:LOBPCG_WORKER_PYTHON='$workerPython'
`$env:LOBPCG_RUNTIME_SHA256='$pin'
& '.\.venv\Scripts\python.exe' -B -m ai_lobpcg.pilot_adapter.main_broker $($quoted -join ' ')
exit `$LASTEXITCODE
"@
    $encoded=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
    Invoke-Broker @('-NoProfile','-EncodedCommand',$encoded)
}

function Invoke-MainCampaign {
    $registration=Invoke-MainStep @('check',$Private,$BaselineReference,$SealedHoldout,$pin) | ConvertFrom-Json
    $readiness=Get-Content -Raw -LiteralPath (Join-Path $Private 'main-readiness.json') | ConvertFrom-Json
    $adapterHash=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'pilot_adapter/propose_main.py')).Hash
    if ($readiness.adapter_sha256 -ne $adapterHash -or
        $readiness.accounts.LobAgentA -ne 'PASS' -or $readiness.accounts.LobAgentB -ne 'PASS') {
        throw 'Both live MXC canaries must pass on the exact main adapter.'
    }
    if ((Split-Path -Parent ([IO.Path]::GetFullPath($SealedHoldout))) -ne $privateRoot) {
        throw 'The sealed holdout must live under the researcher-private directory.'
    }
    $stateHash=[ordered]@{}
    foreach($name in 'Invoke-MainCampaign.ps1','Start-ResearchSession.ps1','pilot_adapter/propose_main.py','pilot_adapter/main_controller.py','pilot_adapter/main_registration.py','pilot_adapter/main_broker.py'){
        $stateHash[$name]=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $name)).Hash
    }
    $stateHash['registration']=(Get-FileHash -LiteralPath (Join-Path $Private 'registration.json')).Hash
    $stateHash['holdout']=$registration.holdout_sha256
    $stateHash['baseline']=(Get-FileHash -LiteralPath (Join-Path $BaselineReference 'baseline.json')).Hash
    $seal=Join-Path $Private 'campaign-launch-identity.json'
    $serialized=$stateHash | ConvertTo-Json -Compress
    if(Test-Path -LiteralPath $seal){
        if((Get-Content -Raw -LiteralPath $seal) -cne $serialized){throw 'Campaign code or registration changed since launch.'}
    } else { [IO.File]::WriteAllText($seal,$serialized) }
    $campaign=Split-Path -Leaf $Private
    if (Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and $_.CommandLine -like "*$campaign-main-adapter.py*"
    }) { throw 'A previous agent process is still active. Confirm cleanup before resuming.' }
    while($true){
        $step=Invoke-MainStep @('next',$Private) | ConvertFrom-Json
        if($step.action -eq 'complete'){Write-Host 'Main campaign ledgers verified.';return}
        if($step.action -eq 'nominate'){
            $armRoot=Join-Path $Private $step.key
            if(Test-Path "$armRoot\session.json"){
                Invoke-MainBroker @('nominate',$armRoot,'--baseline',$BaselineReference)
            } else {
                $solver=Join-Path $repo 'ai_lobpcg\vendor\solver.py'
                [pscustomobject]@{slot='baseline';solver=$solver;sha256=(Get-FileHash $solver).Hash.ToLowerInvariant()} |
                    ConvertTo-Json | Set-Content "$armRoot\nomination.json"
            }
            continue
        }
        if($step.action -eq 'final'){
            Invoke-MainBroker @('final',$step.output,'--candidate',$step.source,'--device','cuda','--approve-gpu',
                                '--heldout',$SealedHoldout,'--seal-sha256',$registration.holdout_sha256)
            continue
        }
        $arm=$step.arm
        $slot=[int]$step.slot
        $slotId='{0:d3}' -f $slot
        $account="LobAgent$arm"
        $agentRoot="C:\LOBPCG-Pilot\$account"
        $workspace=Join-Path $agentRoot "$campaign-$($step.pair)-$slotId"
        $armRoot=Join-Path $Private "$($step.pair)\$arm"
        $intake=Join-Path $armRoot "intake-$slotId"
        $parent=Join-Path $repo 'ai_lobpcg\vendor\solver.py'
        $priorId='{0:d3}' -f ($slot-1)
        $registeredParent=$null
        if ($slot -gt 1) {
            # Parent choice depends only on a captured source file, never numerical acceptance.
            $previous=Join-Path $armRoot "intake-$priorId\solver.py"
            if (Test-Path -LiteralPath $previous) {
                $priorBrokerSource=Join-Path $armRoot "proposal-$priorId\solver.py"
                if (Test-Path -LiteralPath $priorBrokerSource) {
                    if ((Get-FileHash $priorBrokerSource).Hash -ne (Get-FileHash $previous).Hash) {throw 'Parent custody mismatch.'}
                    $parent=$priorBrokerSource
                    $registeredParent="proposal-$priorId"
                }
            }
        }
        if($step.action -eq 'generate'){
            $adapter=Join-Path $PSScriptRoot 'pilot_adapter\propose_main.py'
            $localAdapter=Join-Path $agentRoot "$campaign-main-adapter.py"
            if(Test-Path -LiteralPath $localAdapter){
                if((Get-FileHash $adapter).Hash -ne (Get-FileHash $localAdapter).Hash){throw 'Main adapter changed.'}
            } else {Copy-Item -LiteralPath $adapter -Destination $localAdapter}
            $start=Join-Path $agentRoot "$campaign-$($step.pair)-$slotId-parent.py"
            Copy-Item -LiteralPath $parent -Destination $start
            $argsForAgent=@('-I','-B',('"'+$localAdapter+'"'),('"'+$workspace+'"'),'--start',('"'+$start+'"'),
                            '--model','gpt-6.2-sol','--effort','medium','--timeout','900')
            if($slot -gt 1){
                $packets=Get-Content -Raw "$Private\$($step.pair)\release-$priorId.json" | ConvertFrom-Json
                $packet=Join-Path $agentRoot "$campaign-$($step.pair)-$slotId-feedback.json"
                [IO.File]::WriteAllText($packet,($packets.$arm | ConvertTo-Json -Depth 100))
                $argsForAgent+=@('--feedback',('"'+$packet+'"'))
            }
            Invoke-MainStep @('reserve',$Private,$step.pair,[string]$slot,$arm)
            $job=@{Account=$account; Home=$agentRoot; Workspace=$workspace; Executable="$agentRoot\python3106\python.exe";
                   Arguments=$argsForAgent; Retried=$true; Checked=$false}
            $job.Process=New-AgentProcess $job
            $agents[$account]=$job
            while (!$job.Checked){Start-Sleep -Milliseconds 300; Update-Agents}
            $job.Process.Dispose()
            $agents.Remove($account)
            continue
        }
        $intent=Join-Path $armRoot "evaluation-intent-$slotId"
        if (!(Test-Path -LiteralPath $intake) -and (Test-Path -LiteralPath $workspace)) {
            $files=@(Get-Item -LiteralPath $workspace -Force) + @(Get-ChildItem -LiteralPath $workspace -Recurse -Force)
            if ($files | Where-Object {$_.Attributes -band [IO.FileAttributes]::ReparsePoint}) {
                throw 'Candidate workspace contains a reparse point. Retained for private review.'
            }
            $files | Where-Object {!$_.PSIsContainer -and $_.Extension -in @('.json','.jsonl','.txt','.py')} | ForEach-Object {
                if(Select-String -LiteralPath $_.FullName -Pattern 'sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}|Authorization:\s*Bearer\s+\S+' -Quiet){throw 'Credential-like transcript output requires private review.'}
            }
            Copy-Item -LiteralPath $workspace -Destination $intake -Recurse
        }
        $ledger=Join-Path $armRoot "proposal-$slotId"
        if((Test-Path $intent) -or (Test-Path $ledger) -or !(Test-Path "$intake\transcript\model.json") -or !(Test-Path "$intake\solver.py")){
            Invoke-MainStep @('skip',$Private,$step.pair,[string]$slot,$arm,$intake,$BaselineReference,'GENERATION_INTERRUPTED')
            continue
        }
        $spent=0
        Get-ChildItem -LiteralPath $armRoot -Directory -Filter 'proposal-*' | ForEach-Object {
            $spent+=(Get-Content -LiteralPath (Join-Path $_.FullName 'summary.json') -Raw | ConvertFrom-Json).elapsed_seconds
        }
        if($spent -ge $registration.protocol.gpu_seconds){
            Invoke-MainStep @('skip',$Private,$step.pair,[string]$slot,$arm,$intake,$BaselineReference,'BUDGET_EXHAUSTED')
            continue
        }
        $decision=Read-Host "Review private candidate $intake\solver.py against $parent. Enter RUN, SKIP or EXIT"
        if($decision -cne 'RUN'){
            if($decision -cne 'SKIP'){return}
            Invoke-MainStep @('skip',$Private,$step.pair,[string]$slot,$arm,$intake,$BaselineReference,'REVIEW_REJECTED')
            continue
        }
        $arguments=@('submit',$armRoot,'--device','cuda','--approve-gpu','--condition',$arm,'--model','gpt-6.2-sol',
                     '--baseline',$BaselineReference,'--candidate',"$intake\solver.py",'--transcript',"$intake\transcript")
        if($registeredParent){$arguments+=@('--parent',$registeredParent)}
        New-Item -ItemType File -Path $intent | Out-Null
        Invoke-MainBroker $arguments
    }
}
