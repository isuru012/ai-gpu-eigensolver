[CmdletBinding()]
param([ValidateSet('runtime-v1','runtime-v2')][string]$RuntimeName='runtime-v1')
$ErrorActionPreference='Stop'
$Identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if ($Identity.Name -ine "$env:COMPUTERNAME\LobWorker" -or
    ([Security.Principal.WindowsPrincipal]::new($Identity)).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Use a non-elevated LobWorker shell.' }
$Root=Join-Path 'C:\LOBPCG-Pilot' $RuntimeName
$Py=Join-Path $Root 'venv\Scripts\python.exe'
$Canary=Join-Path $Root 'permission-canary'
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
public static class LobpcgAclProbe {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    public static extern SafeFileHandle CreateFile(string path, uint access,
        uint share, System.IntPtr security, uint mode, uint flags, System.IntPtr template);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    public static extern bool MoveFile(string source, string destination);
}
'@
# Request rights without changing or deleting the actual directories.
foreach($Directory in @('C:\LOBPCG-Pilot',$Root,(Join-Path $Root 'base'),(Join-Path $Root 'venv'),(Join-Path $Root 'harness'))){
    foreach($Right in @(0x10000,0x40000,0x80000)){
        $Handle=[LobpcgAclProbe]::CreateFile($Directory,$Right,7,[IntPtr]::Zero,3,0x02000000,[IntPtr]::Zero)
        $ErrorCode=[Runtime.InteropServices.Marshal]::GetLastWin32Error()
        if (!$Handle.IsInvalid) {
            $Handle.Dispose()
            throw "Isolation failure: access $Right granted on $Directory"
        }
        $Handle.Dispose()
        if ($ErrorCode -ne 5) { throw "Unexpected probe error $ErrorCode on $Directory" }
    }
}
function Assert-WriteDenied([string]$Label,[scriptblock]$Operation) {
    try { & $Operation } catch {
        $ErrorObject=$_.Exception
        while ($ErrorObject) {
            if ($ErrorObject -is [UnauthorizedAccessException] -or
                $ErrorObject.HResult -eq -2147024891 -or
                $ErrorObject -is [Security.AccessControl.PrivilegeNotHeldException]) {
                "PASS: denied $Label"
                return
            }
            $ErrorObject=$ErrorObject.InnerException
        }
        throw
    }
    throw "Isolation failure: $Label succeeded."
}
foreach($File in @($Py,(Join-Path $Root 'base\python.exe'),
                   (Join-Path $Root 'venv\Lib\site-packages\torch\_lobpcg.py'),
                   (Join-Path $Root 'harness\worker.py'),(Join-Path $Root 'fingerprint.json'))){
    if(!(Test-Path -LiteralPath $File -PathType Leaf)){throw "Required readable target missing: $File"}
    Assert-WriteDenied "write open on $File" { [IO.File]::Open($File,'Open','Write').Dispose() }
}
Assert-WriteDenied 'create runtime file' { [IO.File]::WriteAllText((Join-Path $Canary 'unexpected-write.txt'),'probe') }
Assert-WriteDenied 'create runtime sibling' {
    [IO.File]::WriteAllText((Join-Path (Split-Path -Parent $Root) 'unexpected-runtime-sibling.txt'),'probe')
}
$Renamed=[LobpcgAclProbe]::MoveFile((Join-Path $Canary 'rename-me'),(Join-Path $Canary 'unexpected-rename'))
$RenameError=[Runtime.InteropServices.Marshal]::GetLastWin32Error()
if ($Renamed -or $RenameError -ne 5) { throw "Unexpected canary rename result: $Renamed ($RenameError)" }
'PASS: denied rename canary directory'
Assert-WriteDenied 'delete canary file' { [IO.File]::Delete((Join-Path $Canary 'delete-me.txt')) }
Assert-WriteDenied 'replace canary' {
    [IO.File]::Copy((Join-Path $Canary 'read-me.txt'),(Join-Path $Canary 'delete-me.txt'),$true)
}
Assert-WriteDenied 'change canary DACL' {
    $p=Join-Path $Canary 'read-me.txt'
    $a=Get-Acl -LiteralPath $p
    $a.SetAccessRuleProtection($true,$true)
    Set-Acl -LiteralPath $p -AclObject $a
}
$Own='C:\LOBPCG-Pilot\LobWorker'
& "$Own\Test-AgentIsolation.ps1" -ExpectedAccount "$env:COMPUTERNAME\LobWorker" -WritableRoot $Own -ForbiddenFiles @(
    'C:\Research\ai-gpu-eigensolver\gpu_baseline\benchmark.json',
    'C:\Research\ai-gpu-eigensolver\gpu_application\fixtures.py',
    'C:\Research\ai-gpu-eigensolver\validation\eigenpair_checks.py',
    'C:\LOBPCG-Pilot\private\validation.canary')
& $Py -I -B (Join-Path $Root 'harness\verify_worker.py') (Join-Path $Root 'base') (Join-Path $Root 'harness\worker-pypi-requirements.txt')
if($LASTEXITCODE){throw 'Protected interpreter failed CPU-only verification.'}
