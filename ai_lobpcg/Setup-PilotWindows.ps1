[CmdletBinding()]
param([ValidateSet('Inspect','Plan','Apply','RollbackRepoAcl')][string]$Stage='Inspect')
$ErrorActionPreference='Stop'
$Repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Root='C:\LOBPCG-Pilot'
$Marker=Join-Path $Root '.lobpcg-pilot-researcher-sid'
$Names=@('LobAgentA','LobAgentB','LobWorker')
$Identity=[Security.Principal.WindowsIdentity]::GetCurrent()
$Admin=([Security.Principal.WindowsPrincipal]::new($Identity)).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
$Accounts=@{}
$QuerySucceeded=$false
try {
    foreach ($Account in Get-LocalUser -ErrorAction Stop) { $Accounts[$Account.Name]=$Account }
    $QuerySucceeded=$true
} catch {
    Write-Warning ('Local account enumeration unavailable: '+$_.FullyQualifiedErrorId)
}

if ($Stage -in @('Inspect','Plan')) {
    [pscustomobject]@{
        Researcher=$Identity.Name
        Elevated=$Admin
        PilotRoot=$Root
        RootVisible=(Test-Path -LiteralPath $Root -PathType Container)
        DiskFreeGiB=[math]::Round([IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB,2)
    } | Format-List
    foreach ($Name in $Names) {
        $State=if (!$QuerySucceeded) { 'UNKNOWN' } elseif (!$Accounts.ContainsKey($Name)) { 'Absent' } elseif ($Accounts[$Name].Enabled) { 'Exists, enabled' } else { 'Exists, disabled' }
        "$Name : $State"
    }
    Get-Command python,codex -ErrorAction SilentlyContinue | Select-Object Name,Source | Format-Table -AutoSize
    if ($Stage -eq 'Plan') {
        'Apply would create missing standard accounts, protect the pilot root, grant each account its own workspace, deny all three accounts access to the research checkout, and copy only approved public bootstrap files.'
        'Existing roots without the researcher marker are refused. No installer, GPU execution, or authentication is started.'
    }
    return
}

if (!$Admin -or !$QuerySucceeded) { throw 'Use an elevated native Windows PowerShell session with local account enumeration.' }
if (Test-Path -LiteralPath $Root) {
    $Item=Get-Item -LiteralPath $Root -Force
    if (!$Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        !(Test-Path -LiteralPath $Marker -PathType Leaf) -or
        (Get-Content -LiteralPath $Marker -Raw).Trim() -ne $Identity.User.Value) {
        throw 'Existing pilot root was not initialized by this researcher. Inspect it manually.'
    }
}
$AclBackup=Join-Path $Root 'repository-acl-before.json'
if ($Stage -eq 'RollbackRepoAcl') {
    $Saved=Get-Content -LiteralPath $AclBackup -Raw | ConvertFrom-Json
    if ($Saved.Repository -ne $Repo -or $Saved.ResearcherSid -ne $Identity.User.Value) {
        throw 'ACL snapshot does not match the researcher and checkout.'
    }
    foreach ($SidValue in $Saved.PilotSids) {
        & icacls.exe $Repo /remove:d "*$SidValue" | Out-Null
        if ($LASTEXITCODE) { throw "Failed removing pilot deny for $SidValue" }
    }
    $Actual=(Get-Acl -LiteralPath $Repo).GetSecurityDescriptorSddlForm(
        [Security.AccessControl.AccessControlSections]::Access)
    if ($Actual -ne $Saved.AccessSddl) {
        throw 'The repository DACL still differs from its snapshot. Review any intervening ACL edits.'
    }
    'Verified repository DACL matches the pre-provisioning snapshot.'
    return
}
$admins=@(Get-LocalGroupMember -SID 'S-1-5-32-544' -ErrorAction Stop | ForEach-Object {$_.SID.Value})
foreach ($Name in $Names) {
    if ($Accounts.ContainsKey($Name)) {
        $Account=$Accounts[$Name]
        if (!$Account.Enabled -or $Account.SID.Value -in $admins -or $Account.SID -eq $Identity.User) {
            throw "Refusing to use $Name. It must be an enabled distinct standard account."
        }
    } else {
        $Password=Read-Host "Password for new local account $Name" -AsSecureString
        try { New-LocalUser -Name $Name -Password $Password | Out-Null }
        finally { $Password.Dispose() }
    }
}
function Set-PilotAcl {
    & icacls.exe @args | Out-Null
    if ($LASTEXITCODE) { throw "ACL command failed for $($args[0])" }
}
if (!(Test-Path -LiteralPath $Root)) {
    New-Item -ItemType Directory -Path $Root | Out-Null
    Set-PilotAcl $Root /inheritance:r /grant:r "*$($Identity.User.Value):(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F'
    Set-Content -LiteralPath $Marker -Value $Identity.User.Value -Encoding ascii
}
function New-SafeDirectory([string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) { New-Item -ItemType Directory -Path $Path | Out-Null }
    $Item=Get-Item -LiteralPath $Path -Force
    if (!$Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Unexpected directory: $Path"
    }
}
function Copy-Bootstrap([string]$Source,[string]$Destination) {
    if (Test-Path -LiteralPath $Destination) {
        $Item=Get-Item -LiteralPath $Destination -Force
        if ($Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            (Get-FileHash -LiteralPath $Source).Hash -ne (Get-FileHash -LiteralPath $Destination).Hash) {
            throw "Bootstrap target differs. Review it before continuing: $Destination"
        }
    } else { Copy-Item -LiteralPath $Source -Destination $Destination }
}
$PilotSids=@($Names | ForEach-Object { (Get-LocalUser -Name $_).SID.Value })
if (!(Test-Path -LiteralPath $AclBackup)) {
    $RepoAcl=Get-Acl -LiteralPath $Repo
    $Prior=$RepoAcl.GetAccessRules($true,$false,[Security.Principal.SecurityIdentifier])
    if ($Prior | Where-Object { $_.IdentityReference.Value -in $PilotSids -and
                                $_.AccessControlType -eq 'Deny' }) {
        throw 'Pre-existing pilot-account deny found. Refusing to take ownership of this ACL.'
    }
    $Snapshot=[ordered]@{
        Repository=$Repo; ResearcherSid=$Identity.User.Value; Owner=$RepoAcl.Owner
        PilotSids=$PilotSids
        AccessSddl=$RepoAcl.GetSecurityDescriptorSddlForm([Security.AccessControl.AccessControlSections]::Access)
    }
    $Snapshot | ConvertTo-Json | Set-Content -LiteralPath $AclBackup -Encoding utf8
} else {
    $Saved=Get-Content -LiteralPath $AclBackup -Raw | ConvertFrom-Json
    if ($Saved.Repository -ne $Repo -or $Saved.ResearcherSid -ne $Identity.User.Value -or
        (Compare-Object $Saved.PilotSids $PilotSids)) {
        throw 'Existing snapshot does not match the researcher, checkout and accounts.'
    }
}
$Private=Join-Path $Root 'private'
New-SafeDirectory $Private
foreach ($Name in $Names) {
    $Account=Get-LocalUser -Name $Name
    $Sid='*'+$Account.SID.Value
    $Work=Join-Path $Root $Name
    New-SafeDirectory $Work
    # A named deny for the dedicated identity leaves researcher ACEs untouched.
    Set-PilotAcl $Repo /deny "${Sid}:(OI)(CI)F"
    Set-PilotAcl $Private /deny "${Sid}:(OI)(CI)F"
    Set-PilotAcl $Work /grant:r "${Sid}:(OI)(CI)M"
    foreach ($Peer in $Names) {
        if ($Peer -eq $Name) { continue }
        $PeerSid='*'+(Get-LocalUser -Name $Peer).SID.Value
        Set-PilotAcl $Work /deny "${PeerSid}:(OI)(CI)F"
    }
    Copy-Bootstrap (Join-Path $PSScriptRoot 'Test-AgentIsolation.ps1') (Join-Path $Work 'Test-AgentIsolation.ps1')
    if ($Name -ne 'LobWorker') {
        Copy-Bootstrap (Join-Path $PSScriptRoot 'propose.py') (Join-Path $Work 'propose.py')
        Copy-Bootstrap (Join-Path $PSScriptRoot 'vendor/solver.py') (Join-Path $Work 'solver.py')
    }
    $Canary=Join-Path $Work 'isolation-canary.txt'
    if (!(Test-Path -LiteralPath $Canary)) { Set-Content -LiteralPath $Canary -Value 'isolation probe only' }
}
foreach ($Name in 'validation','logs','holdout') {
    $Canary=Join-Path $Private "$Name.canary"
    if (!(Test-Path -LiteralPath $Canary)) { Set-Content -LiteralPath $Canary -Value 'isolation probe only' }
}
$RepoAcl=Get-Acl -LiteralPath $Repo
$Explicit=$RepoAcl.GetAccessRules($true,$false,[Security.Principal.SecurityIdentifier])
foreach ($SidValue in $PilotSids) {
    if (!($Explicit | Where-Object { $_.IdentityReference.Value -eq $SidValue -and
                                    $_.AccessControlType -eq 'Deny' -and
                                    ($_.FileSystemRights -band [Security.AccessControl.FileSystemRights]::FullControl) -eq
                                        [Security.AccessControl.FileSystemRights]::FullControl })) {
        throw "Missing checkout deny for $SidValue"
    }
}
foreach ($Name in $Names) {
    Get-LocalUser -Name $Name | Select-Object Name,Enabled
    Get-Item -LiteralPath (Join-Path $Root $Name) | Select-Object FullName
}
Get-Item -LiteralPath $Private | Select-Object FullName
Get-Item -LiteralPath (Join-Path $Repo 'RESEARCH_PROGRESS.md') | Select-Object FullName
"Provisioned. Pre-change DACL snapshot: $AclBackup"
'Live forbidden-read/write checks and tool probes must pass before the pilot.'
