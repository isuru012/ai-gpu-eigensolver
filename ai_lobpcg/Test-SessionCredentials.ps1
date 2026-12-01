[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
# Run in a dedicated researcher PowerShell process. The credential objects never leave it.
$credentials=@{}
try {
    foreach ($name in 'LobAgentA','LobAgentB','LobWorker') {
        $account="$env:COMPUTERNAME\$name"
        $credential=Get-Credential -UserName $account -Message "Offline session credential verification for $name"
        if (!$credential -or $credential.UserName -ine $account) { throw "Unexpected identity for $name" }
        $credentials[$name]=$credential
    }
    $system=[Environment]::GetFolderPath('System')
    $allowed=@('SystemRoot','windir','SystemDrive','ComSpec','OS','PROCESSOR_ARCHITECTURE',
               'NUMBER_OF_PROCESSORS','ProgramData','ProgramFiles','ProgramFiles(x86)',
               'CommonProgramFiles','CommonProgramFiles(x86)','PUBLIC','ALLUSERSPROFILE')
    foreach ($key in [Environment]::GetEnvironmentVariables().Keys) {
        if ($key -notin $allowed) { [Environment]::SetEnvironmentVariable($key,$null,'Process') }
    }
    $env:Path=$system
    foreach ($name in 'LobAgentA','LobAgentB','LobWorker') {
        $account=$credentials[$name].UserName
        # Reuse the same credential object twice. Only the exit code crosses the process boundary.
        $powershell=Join-Path ([Environment]::GetFolderPath('System')) 'WindowsPowerShell\v1.0\powershell.exe'
        $probe="if ((whoami.exe) -ine '$account') { exit 11 }; exit 0"
        $encoded=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($probe))
        foreach ($attempt in 1,2) {
            $process=Start-Process -FilePath $powershell -Credential $credentials[$name] -ArgumentList '-NoProfile','-EncodedCommand',$encoded -WorkingDirectory $system -WindowStyle Hidden -Wait -PassThru
            if ($process.ExitCode -ne 0) { throw "Offline identity probe failed for $name on call $attempt (exit $($process.ExitCode))" }
            Write-Output "$name call $attempt PASS"
        }
    }
} finally {
    foreach ($entry in $credentials.Values) {$entry.Password.Dispose()}
    $credentials.Clear()
    $credential=$null
}
