param([Parameter(Mandatory)][string]$Python,[Parameter(Mandatory)][string]$Root,
      [Parameter(Mandatory)][string]$Entry,[Parameter(Mandatory)][string]$Worker)
$ErrorActionPreference='Stop'
$credential=Get-Credential -UserName $Worker -Message 'Local restricted GPU worker account'
if ($credential.UserName -ne $Worker) { throw 'Worker identity differs' }
$argsForWorker = @('-I',('"'+(Join-Path $Root 'worker.py')+'"'),('"'+$Root+'"'),$Entry)
$p=Start-Process -FilePath $Python -ArgumentList $argsForWorker -Credential $credential -UseNewEnvironment -WorkingDirectory $Root -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $Root 'stdout.txt') -RedirectStandardError (Join-Path $Root 'stderr.txt')
$p.Id | Set-Content -LiteralPath (Join-Path $Root 'worker.pid') -Encoding ascii
$p.WaitForExit()
exit $p.ExitCode
