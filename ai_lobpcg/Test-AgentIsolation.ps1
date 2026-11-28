param([Parameter(Mandatory)][string]$ExpectedAccount,
      [Parameter(Mandatory)][string[]]$ForbiddenFiles,
      [Parameter(Mandatory)][string]$WritableRoot)
$ErrorActionPreference='Stop'
$Actual = [Security.Principal.WindowsIdentity]::GetCurrent().Name
if ($Actual -ine $ExpectedAccount) { throw "Wrong account: $Actual" }
$Principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if ($Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Account is elevated' }
foreach ($Path in $ForbiddenFiles) {
    foreach ($Access in @([IO.FileAccess]::Read,[IO.FileAccess]::Write)) {
        try {
            $Handle=[IO.File]::Open($Path,[IO.FileMode]::Open,$Access,[IO.FileShare]::ReadWrite)
        } catch [UnauthorizedAccessException] { continue }
        catch [IO.FileNotFoundException] { continue }
        catch [IO.DirectoryNotFoundException] { continue }
        $Handle.Dispose()
        throw "Isolation failed: $Actual could open a forbidden file for $Access"
    }
}
$Probe = Join-Path $WritableRoot ('probe-' + [guid]::NewGuid().ToString('N'))
[IO.File]::WriteAllText($Probe,'probe')
Remove-Item -LiteralPath $Probe
'PASS: wrong-account, elevation, denied read/write and own workspace probes'
