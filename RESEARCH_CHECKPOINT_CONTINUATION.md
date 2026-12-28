# GitHub checkpoint and archive retention

This supplement overrides archive locations in the earlier runbooks for future operations. It leaves the historical manifests, runtime, fixtures, worktrees and original deployment packages in place.

## Exact proposed C: deletion list

| Original under the NVIDIA checkout | Bytes |
| --- | ---: |
| stage-k-cloud3090/stage-k-80calls.tar | 3,860,654,080 |
| stage-k-cloud3090/stage-k-80calls.tar.sha256 | 86 |
| stage-k-cloud3090/stage-k-midpoint.tar | 1,639,956,480 |
| stage-k-cloud3090/stage-k-midpoint.tar.sha256 | 87 |
| **Total** | **5,500,610,733** |

Do not delete without separate approval. The E: copies have the same names under E:\Research\LOBPCG-archive-v1\stage-k-cloud3090. The midpoint is an archival checkpoint and not a runtime input. Keep its sidecar with it. The final backup is an explicit input to the cloud audit and to Stage L historical-model extraction. Neither tool requires its previous absolute path; pass the E: path below. The Stage K result report, Stage L runbook and storage copy script refer to the original location. This supplement supplies the replacement path without altering historical files. Stage L already has archived historical profiles and does not need to extract them again for the 3090 transfer. Keep the two tiny C: deployment packages because earlier runbooks and package verification workflows still use them. Keep all originals pending approval and retain a second independent backup before removing the last copy on C:.

~~~powershell
$Archive='E:\Research\LOBPCG-archive-v1\stage-k-cloud3090\stage-k-80calls.tar'
Get-FileHash $Archive
# Optional independent CPU replay, with a fresh output path. The audit places temporary extraction beside the TAR.
& .\.venv\Scripts\python.exe -B -m stage_k_cloud_analysis.audit $Archive stage-k-local stage_k_cloud_analysis/replay-from-E
~~~

New immutable archives can use the researcher-only E: store. For future exports write the archive directly to that path, create its SHA-256 sidecar and verify it before releasing a compute host. Active campaign roots and their absolute paths stay on their registered drive.

~~~powershell
$LargeArchiveRoot = & .\storage_checkpoint\Get-ArchiveRoot.ps1 -Name new-archives
~~~

## Stage L 3090 transfer

Use the archived source package and the prepared shared input archive. The input archive includes all fixture manifests and exact fixture bytes, the two completed local calibration receipts and both frozen Stage K models. It excludes worker environments, credentials and historical raw evidence. Keep the original local 3060 Ti run archives at their registered location.

~~~powershell
$Root='E:\Research\LOBPCG-archive-v1'
$Source="$Root\artifacts\stage-l-deployment\stage-l-source-v1.tar.gz"
$Inputs="$Root\stage-l-transfer\stage-l-inputs-v1.tar"
Get-FileHash $Source,$Inputs
$HostName='REPLACE_POD_SSH_HOST'
$Port='REPLACE_POD_SSH_PORT'
scp -P $Port $Source $Inputs "$("root@"+$HostName):/workspace/"
~~~

On the manually provisioned RTX 3090 Pod check both SHA-256 values before extraction. The archived names are stage-l-source-v1.tar.gz and stage-l-inputs-v1.tar. Use these names in the Stage L runbook extraction commands, then run only the 3090 calibration at 2048 and 8192. Return the two 3090 fit receipts before registering crossed evaluation. Do not repeat local calibration.

## Publication boundary

The eight NVIDIA commits contain publication-safe source, tests and compact results. The exact public/local review ledger is retained researcher-side. Private recovery records, raw and per-eigenpair holdout data, operational registrations containing protected paths and private profile paths remain local. Reproducing the original registered run needs those evidence files at their original paths. Publishing the source alone does not recreate the protected run. The AMD unit-test token alert was manually inspected and is a dummy environment override inside a mocked test.

## Verified transfer receipt

- CUDA source TAR.GZ: 108,206 bytes, SHA-256 822c769228b52292eeec5603edfba18d8cf8aea45f87b7cfaaccde72f52e0bba.
- Stage L input TAR: 1,719,430,144 bytes, SHA-256 ae0aa077229de5c29c84440dcf815e7d32431829b760bd41ee636b0b59b68001. All 45 payload members independently matched the C: fixture/model file hashes.
- The local Stage K audit reproduced 36 valid calls. Both Stage L calibration fits were independently reproduced from their closed batches. Seven NVIDIA and 14 AMD offline tests passed.
