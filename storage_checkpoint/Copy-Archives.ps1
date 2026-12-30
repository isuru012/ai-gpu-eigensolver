[CmdletBinding()]
param([switch]$Copy)
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
$dest='E:\Research\LOBPCG-archive-v1'
$items=@(
 'stage-k-cloud3090/stage-k-80calls.tar','stage-k-cloud3090/stage-k-80calls.tar.sha256',
 'stage-k-cloud3090/stage-k-midpoint.tar','stage-k-cloud3090/stage-k-midpoint.tar.sha256',
 'artifacts/stage-k-deployment/stage-k-cuda-v1.tar.gz','artifacts/stage-k-deployment/stage-k-cuda-v1.tar.gz.sha256',
 'artifacts/stage-l-deployment/stage-l-source-v1.tar.gz','artifacts/stage-l-deployment/stage-l-source-v1.tar.gz.sha256'
)
$rows=foreach($relative in $items) {
 $file=Get-Item -LiteralPath (Join-Path $repo $relative)
 if ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Unexpected source link'}
 [pscustomobject]@{path=$relative;bytes=$file.Length;sha256=(Get-FileHash -LiteralPath $file.FullName).Hash.ToLowerInvariant()}
}
if (!$Copy) {$rows;return}
if ([IO.DriveInfo]::new('E').DriveFormat -ne 'NTFS' -or (Test-Path -LiteralPath $dest)) {throw 'Require unused NTFS archive directory'}
if ([IO.DriveInfo]::new('E').AvailableFreeSpace -lt (($rows.bytes | Measure-Object -Sum).Sum + 1GB)) {throw 'Insufficient destination space'}
$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User
$acl=[Security.AccessControl.DirectorySecurity]::new()
$acl.SetAccessRuleProtection($true,$false)
$acl.SetOwner($sid)
foreach($id in @($sid,[Security.Principal.SecurityIdentifier]::new('S-1-5-18'))) {
 $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($id,'FullControl','ContainerInherit,ObjectInherit','None','Allow'))
}
New-Item -ItemType Directory -Path $dest | Out-Null
Set-Acl -LiteralPath $dest -AclObject $acl
$actual=Get-Acl -LiteralPath $dest
if (!$actual.AreAccessRulesProtected -or @($actual.Access).Count -ne 2) {throw 'Private archive ACL verification failed'}
foreach($row in $rows){
 $target=Join-Path $dest $row.path
 [IO.Directory]::CreateDirectory((Split-Path -Parent $target)) | Out-Null
 Copy-Item -LiteralPath (Join-Path $repo $row.path) -Destination $target
 if ((Get-FileHash -LiteralPath $target).Hash -ine $row.sha256 -or
     (Get-FileHash -LiteralPath (Join-Path $repo $row.path)).Hash -ine $row.sha256) {throw 'Verification failed; preserve both copies'}
}
$rows | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $dest 'COPY_MANIFEST.json') -Encoding utf8
$rows
