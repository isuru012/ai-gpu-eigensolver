param([Parameter(Mandatory)][string]$Python,[Parameter(Mandatory)][string]$Root,
      [Parameter(Mandatory)][string]$Harness,
      [Parameter(Mandatory)][string]$Entry,[Parameter(Mandatory)][string]$Worker)
$ErrorActionPreference='Stop'
if ($env:LOBPCG_RESEARCH_PIPE) {
    $pipe=[IO.Pipes.NamedPipeClientStream]::new('.', $env:LOBPCG_RESEARCH_PIPE, [IO.Pipes.PipeDirection]::InOut)
    try {
        $pipe.Connect(10000)
        $send=[IO.StreamWriter]::new($pipe)
        $send.AutoFlush=$true
        $receive=[IO.StreamReader]::new($pipe)
        $send.WriteLine((@{python=$Python;root=$Root;harness=$Harness;entry=$Entry;worker=$Worker} | ConvertTo-Json -Compress))
        $response=$receive.ReadLine()
        if ($response -notmatch '^-?\d+$') { throw 'Trusted researcher worker launch failed.' }
        exit ([int]$response)
    } finally { $pipe.Dispose() }
}
$credential=Get-Credential -UserName $Worker -Message 'Local restricted GPU worker account'
if ($credential.UserName -ne $Worker) { throw 'Worker identity differs' }
$argsForWorker = @('-I','-B',('"'+$Harness+'"'),('"'+$Root+'"'),$Entry)
# This PowerShell process is dedicated to one launch. Retain only system variables
# before using alternate credentials. Machine-only startup failed Python's Windows RNG.
$systemDirectory=[Environment]::GetFolderPath('System')
$allowed=@('SystemRoot','windir','SystemDrive','ComSpec','OS','PROCESSOR_ARCHITECTURE',
           'NUMBER_OF_PROCESSORS','ProgramData','ProgramFiles','ProgramFiles(x86)',
           'CommonProgramFiles','CommonProgramFiles(x86)','PUBLIC','ALLUSERSPROFILE')
foreach ($name in [Environment]::GetEnvironmentVariables().Keys) {
    if ($name -notin $allowed) { [Environment]::SetEnvironmentVariable($name,$null,'Process') }
}
$env:Path=$systemDirectory
$p=Start-Process -FilePath $Python -ArgumentList $argsForWorker -Credential $credential -WorkingDirectory (Split-Path -Parent $Harness) -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $Root 'stdout.txt') -RedirectStandardError (Join-Path $Root 'stderr.txt')
$null=$p.Handle
$p.Id | Set-Content -LiteralPath (Join-Path $Root 'worker.pid') -Encoding ascii
$p.WaitForExit()
if ($null -eq $p.ExitCode) { throw 'Worker exit code unavailable' }
exit $p.ExitCode
