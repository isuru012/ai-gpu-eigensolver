[CmdletBinding()]
param([string]$Name='new-archives')
$ErrorActionPreference='Stop'
if ($Name -cnotmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$') {throw 'Use a single safe folder name'}
$root='E:\Research\LOBPCG-archive-v1'
$acl=Get-Acl -LiteralPath $root
$researcher=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$rules=@($acl.Access | ForEach-Object {$_.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value})
if (!$acl.AreAccessRulesProtected -or $rules.Count -ne 2 -or $researcher -notin $rules -or 'S-1-5-18' -notin $rules) {
    throw 'Archive ACL does not match the researcher-only store'
}
$target=Join-Path $root $Name
if (!(Test-Path -LiteralPath $target)) { New-Item -ItemType Directory -Path $target | Out-Null }
if ((Get-Item -LiteralPath $target).Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Reparse point rejected'}
$target
