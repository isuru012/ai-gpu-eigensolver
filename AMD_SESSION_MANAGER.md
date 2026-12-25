# Managed AMD Developer Cloud sessions

Run the controller from the AMD worktree. It provisions one full MI300X at a time and keeps a 50 GPU-hour ledger. The first session is qualification-only and capped at two hours. Keep the state directory on a backed-up disk outside every Git checkout. It contains the immutable source package, the ledger, setup logs, and checkpoint archives. Keep the SSH private key and the `doctl` token elsewhere outside Git. The operator supplies explicit approval for each creation or deletion.

## Audit and provider setup

The existing AMD runner already pins payloads, fixtures and numerical validation. Its Linux batch reservations, reconciliation and replay prevent completed calls from being resubmitted. The controller gives those records a fixed server path across instances, exports them to verified local checkpoints and retains all recorded attempts. It runs qualification, H and I only. It never loads NVIDIA Stage J nominations, policies or holdout material. The existing Stage J release rules remain in [AMD_CAMPAIGN_RUNBOOK.md](AMD_CAMPAIGN_RUNBOOK.md).

DigitalOcean documents AMD-specific `doctl` token validation at `https://devcloud.amd.com` and API requests at `https://api.devcloud.amd.com`. The manager uses the latter, an explicit named context and zero HTTP retries for lifecycle requests. The published on-demand size is `gpu-mi300x1-192gb`. Region, capacity, image ID and account permissions must be confirmed through read-only discovery. The automated setup requires a provider image with Ubuntu 24.04 x86-64, the compatible AMD kernel driver and `rocminfo` available in `PATH` or `/opt/rocm/bin`. Use a fixed image ID with a ROCm 7.2-compatible driver and full 192 GB HBM. The controller installs the Python userspace in a venv and never replaces the provider driver. [AMD authentication in doctl](https://docs.digitalocean.com/reference/doctl/reference/auth/init/), [GPU create API](https://docs.digitalocean.com/products/droplets/how-to/gpu/create/), [MI300X sizes](https://docs.digitalocean.com/products/droplets/details/features/), [ROCm driver compatibility](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/reference/user-kernel-space-compat-matrix.html)

## 1. Test locally and discover the image

```powershell
Set-Location C:\Research\ai-gpu-eigensolver-rocm
$Py = 'C:\Research\ai-gpu-eigensolver\.venv\Scripts\python.exe'
& $Py -B -m unittest amd_rocm.test_cloud amd_rocm.test_portable -v
if ($LASTEXITCODE -ne 0) { throw 'CPU tests failed' }
doctl version
doctl auth init --context amd-lobpcg --token-validation-server https://devcloud.amd.com
$Adc = @('--context', 'amd-lobpcg', '--api-url', 'https://api.devcloud.amd.com')
doctl @Adc compute droplet list
doctl @Adc compute size list
doctl @Adc compute region list
doctl @Adc compute image list --public
doctl @Adc compute ssh-key list
```

Enter the AMD token only at the `doctl` prompt. Upload the existing Windows **public** key in the portal if it is absent, then rerun `ssh-key list`. Load the corresponding private key into the Windows OpenSSH agent for BatchMode. If the agent is disabled, enable and start its service from an elevated PowerShell before running `ssh-add`. [Install doctl](https://docs.digitalocean.com/reference/doctl/how-to/install/), [SSH keys in doctl](https://docs.digitalocean.com/reference/doctl/reference/compute/ssh-key/)

```powershell
$Identity = Read-Host 'Full path to your existing SSH private key'
ssh-add $Identity
$State = Join-Path $env:LOCALAPPDATA 'LOBPCG\AMDDevCloud'
$Cloud = @('-B', '-m', 'amd_rocm.cloud', '--state', $State)
$Region = Read-Host 'Region slug with MI300X capacity'
$Image = Read-Host 'Numeric ID of the compatible Ubuntu 24.04 ROCm image'
$KeyId = Read-Host 'Numeric AMD SSH key ID'
& $Py @Cloud init --context amd-lobpcg --region $Region --image $Image --ssh-key-id $KeyId --identity $Identity
& $Py @Cloud status
```

Initialize once per research workspace. Retain the same state directory and source archive across sessions. The first environment installation resolves wheels for PyTorch 2.11.0 on ROCm 7.2, NumPy 2.2.6 and SciPy 1.15.3, saves the resolver reports, then installs every wheel by exact URL and SHA-256. A restored session installs from that same lock. The runner checks that the effective runtime and package inventory match the original run before resuming. An image or environment drift stops execution for review. [PyTorch ROCm wheel index](https://download.pytorch.org/whl/rocm7.2/torch/)

## 2. Manually approve creation and establish SSH

Only execute the first command when ready to start the billable clock. The manager records the creation intent before contacting AMD. Set an independent alarm for the total allocation and leave time for backup and deletion. AMD can charge for powered-off allocations. [AMD billing FAQ](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html)

```powershell
& $Py @Cloud create --minutes 120 --approve 'CREATE MI300X'
& $Py @Cloud sync
```

Repeat `sync` until the record reports `active` and a public IP. In the Droplet web console, run `cat /etc/ssh/ssh_host_ed25519_key.pub` and `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`. Add the console-provided public key to the controller's external known-hosts file. This binds subsequent SSH commands to that server.

```powershell
$Ip = Read-Host 'Public IP from sync'
$ServerKey = Read-Host 'Console public host key line beginning with ssh-ed25519'
if ($ServerKey -notmatch '^ssh-ed25519 [A-Za-z0-9+/=]+(?: .*)?$') { throw 'Invalid Ed25519 host key line' }
Add-Content -LiteralPath (Join-Path $State 'known_hosts') -Encoding ascii -Value "$Ip $ServerKey"
& $Py @Cloud setup
& $Py @Cloud start qualification
& $Py @Cloud progress
```

If a later Droplet receives a reused IP, remove its stale entry before appending the newly verified key with `ssh-keygen -R $Ip -f (Join-Path $State 'known_hosts')`. A failed creation with an uncertain response is reconciled by exact session name. Run `sync` and inspect the portal. If the provider confirms it never allocated that name, use `& $Py @Cloud close-empty --approve "CLOSE $SessionId"` with the pending local session ID.

## 3. Monitor, verify backup, then approve deletion

```powershell
& $Py @Cloud progress
& $Py @Cloud status
& $Py @Cloud backup
& $Py @Cloud status
$DropletId = Read-Host 'Provider Droplet ID from status'
& $Py @Cloud destroy --approve "DESTROY $DropletId"
& $Py @Cloud status
```

Wait for execution to finish or use `& $Py @Cloud pause qualification` and let the current batch close. The run is detached in tmux and survives an SSH disconnect. `progress` shows the latest server log and attempt files. The runner accounts for sealed batches and uses explicit reconciliation for an interrupted reservation. Restart a paused stage with the same `start` command. A failed qualification can be archived with `retry-qualification` before explicitly starting a fresh qualification attempt. Existing failed runs and their logs survive the retry.

Backup acquires the server lifecycle lock and freezes managed writes. It downloads the archive and verifies the complete member inventory and hashes. Destruction requires the local archive to verify again, the provider ID to match and the frozen server inventory to still match the checkpoint. `thaw` invalidates deletion authorization until another backup passes. If a download is interrupted, rerun `backup`. The earlier archives are retained. After a deletion with an uncertain response, run `sync` to confirm release. If deletion was already confirmed, `status` shows the closed session and there is no active session to sync.

The ledger accounts from provider creation to confirmed disappearance, including boot, idle, paused and backup time. An unresolved creation is provisionally counted from its request time. Use the AMD portal as the billing authority. The controller stops scheduling before the configured cutoff and does not delete an instance automatically. Check actual release in the portal.

## 4. Restore and proceed with H or I in a later allocation

Use the checkpoint ID in the previous session's `backup.name` field. The first pass must be present in a verified checkpoint before H or I is enabled. If a later session is started without restoring, it cannot run H or I.

```powershell
& $Py @Cloud status
$Checkpoint = Read-Host 'Verified backup name from the released session'
& $Py @Cloud create --minutes 120 --approve 'CREATE MI300X'
& $Py @Cloud sync
```

Repeat the host-key enrollment with the new IP and the newly verified host key. Then:

```powershell
& $Py @Cloud setup --restore $Checkpoint
& $Py @Cloud start h
& $Py @Cloud progress
```

Use `& $Py @Cloud start i` to run I independently after qualification, and `pause h` or `pause i` to pause at a batch boundary. The controller serializes workloads on the one GPU. Repeat the verified backup and approval-gated release procedure. Recovery preserves the stable fixture path, registration, original payload hashes, sealed results, partial batches, execution logs, install reports and OS identity. Keep copies of the external controller directory and all prior checkpoint archives on a separate backup destination.
