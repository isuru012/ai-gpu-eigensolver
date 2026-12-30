# Research storage and GitHub checkpoint

## Storage decision

Keep both live checkout paths on C: and use E:\Research for verified archive copies. Keep the protected C:\LOBPCG-Pilot root, live ledgers and runtimes in place. This avoids breaking replay and Windows isolation. These sizes are logical file bytes, excluding reparse targets, with decimal GB. Shared Git storage is attributed once to the NVIDIA checkout. These values are not exact allocated disk usage.

| Directory or component | Size |
| --- | ---: |
| NVIDIA checkout including all untracked data, .venv and shared .git | 22.157 GB |
| NVIDIA artifacts tree | 7.933 GB |
| Existing backups within artifacts | 3.674 GB |
| Application primary inputs plus Stage J public source snapshots within artifacts | 53.8 MB |
| Dense application campaigns plus continuations within artifacts | 1.807 GB |
| Original plus expanded autotuning within artifacts | 1.396 GB |
| GPU baseline and profiling within artifacts | 0.482 GB |
| Stage K cloud backups and sidecars | 5.501 GB |
| Stage K local fixtures and evaluations | 0.587 GB |
| Stage L working fixtures and calibration evidence | 1.725 GB |
| NVIDIA research .venv | 4.506 GB |
| Shared .git store and worktree metadata | 1.886 GB |
| Stage K and L source deployment packages with sidecars | 0.202 MB |
| AMD working files, excluding shared Git store | 2.575 MB |
| Protected pilot tree total | 25.402 GB |
| Protected private evidence within pilot tree | 7.001 GB |
| Protected runtime-v1 / runtime-v2 | 4.589 GB each |
| LobWorker installation, wheels and environment | 7.325 GB, including 4.506 GB worker-venv |
| LobAgentA and LobAgentB tool and session trees | 0.948 / 0.951 GB |

Largest private evidence includes 1.319 GB of main reference/campaign data, the Stage J v1/v2/v3 trees at 1.134/1.182/0.902 GB, the 0.868 GB AMD transfer archive, and the 0.603 GB Stage H input commitment. These are nested under private. There were no read errors in the inventory.

### Path and isolation constraints

- The AMD checkout's gitfile points into the NVIDIA .git worktree metadata. Moving either with Explorer can break both links. Ordinary worktree moves in a future approved migration should use Git's worktree tools and verify both registrations. Moving the main checkout changes the shared Git path and can require repair.
- Private Windows launchers, worker entry points, the researcher SID check and previous recovery registrations reference C:\LOBPCG-Pilot, account locations, or particular scratch evidence. The private tree denies LobAgentA, LobAgentB and LobWorker FullControl. A plain cross-volume copy can inherit permissive destination rights.
- Protected Python interpreters reference their own base installations and require stable runtime fingerprints. The research .venv and alternate-account environments are not treated as relocatable. Rebuild an independent venv from verified pins for any future migration. Keep protected execution on its original path.
- Stage K and L reservation JSON includes absolute fixture paths. Stage J records include source identity, runtime fingerprint and sealed holdout hashes. Use the original paths for replay. If another drive must host active inputs later, register an explicit continuation with a documented path mapping and leave old manifests intact. Cloud checkpoint restore uses the original absolute project path as well.
- The initial copy is restricted to finished Stage K cloud TARs plus the Stage K/L source deployment packages and their sidecars. Use storage_checkpoint/Copy-Archives.ps1 in preview mode for the exact allowlist. Its copy mode sets a researcher/System-only NTFS ACL on a new destination before copying, compares SHA-256 on both ends, and writes COPY_MANIFEST.json. For protected pilot backup, use a separate elevated researcher operation with ACL preservation, receipt verification, and post-copy denial checks. Do not copy agent authentication stores into a shared backup.

## GitHub checkpoint proposal

Read-only GitHub ref query verified experiments/gpu-scaling at a0227cad8b7cc847197408582dc9880a4a652797, equal to local HEAD. Origin main is f0db0c9fdf8c3a878b4f33a19529b36585c08512, while the local unmodified main remains 22daaf5. The archived tag resolves to 22daaf5e14a19c563ac7b7d114854b99198309f8 locally and remotely. The AMD worktree is clean at 0c32fdee60062bcf6c65f7330c1c7e1d0320cc5f. GitHub did not advertise the AMD branch. Its two AMD-specific commits are 20b5a97 and 0c32fde.

See [proposed-files.csv](storage_checkpoint/proposed-files.csv) for the exact NVIDIA file-by-file candidate list. The grouping is:

1. Numerical-threshold investigation and Phase 2.
2. FP32/FP64 development, recovery provenance and Stage H/I results.
3. Stage J policy search, final-only recovery and audited results.
4. Stage K portable execution and local/3090 analysis.
5. Stage L crossed calibration protocol and tooling.
6. Storage and reproducibility checkpoint.
7. Equipment condition-monitoring plan.
8. Phase 1 researcher progress and assisted-review tools.

Review group 8 separately because it includes restricted-execution and disclosure-sensitive workflows. Files marked manual need private review for paths, holdout seeds, transcript-derived material, forensic data or publication figure metadata. Markdown and source can be safe to publish while the linked dataset or historical certificate remains private. Metrics-only summaries and paper-ready figures belong in Git after review. Preserve the byte-identical originals and produce sanitized public summaries when necessary. Do not edit pinned evidence to make it public. The filename and textual credential-pattern scan is a screening pass, not a guarantee. Review the final staged diff and figures before publishing. Ignore rules do not untrack already committed baseline NPZ files or shrink .git. Existing history remains intact.

No staging, commit or push is included in this checkpoint. After approval stage explicit files from each group, inspect git diff --cached and run the relevant offline checks. Push experiments/gpu-scaling only. Review publishing the two already committed AMD changes separately to experiments/amd-rocm, without merging into NVIDIA or main.

## Stage L continuation

This is an addendum to the pinned Stage L runbook. Both 3060 Ti calibrations already exist and were independently replayed. Preserve stage-l-work on C:, its two completed model receipts, fixture-pins.json and the four closed calibration batches. Do not rerun local calibration.

1. Follow [RunPod installation and 3090 calibration](STAGE_L_RUNBOOK.md) after manual allocation. Use the E: source package above, or its original checksum-identical C: copy. Build the fixture transport from the already prepared tree, not from regenerated starts:

~~~powershell
Set-Location C:\Research\ai-gpu-eigensolver
$Source='E:\Research\LOBPCG-archive-v1\artifacts\stage-l-deployment\stage-l-source-v1.tar.gz'
$Inputs=Join-Path $env:TEMP ("stage-l-inputs-"+[guid]::NewGuid().ToString('N')+".tar")
tar -cf $Inputs -C stage-l-work fixtures models
Get-FileHash $Source,$Inputs
~~~

2. After verifying the two 3090 receipts on the cloud host, copy only them into stage-l-work/models under their registered names 3090-2048.json and 3090-8192.json. Compare hashes. Use this exact local preview and manual launch sequence after the cloud receipts arrive:

~~~powershell
Set-Location C:\Research\ai-gpu-eigensolver
$P='.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$Plan='stage-l-work/plans/3060ti-full.json'
$Run='stage-l-work/runs/3060ti-full'
& $P -B -m stage_l.design plans stage-l-work/fixtures $Plan full 3060ti stage-l-work/models
& $P -B -m stage_l.run plan $Plan $Run
$Cutoff=[DateTimeOffset]::UtcNow.AddMinutes(90).ToUnixTimeSeconds()
& $P -B -m stage_l.run run $Plan $Run --deadline $Cutoff
& $P -B -m stage_l.run verify $Plan $Run
~~~

On resume reuse the same plan and run directory. The plan creation line is for first use only. Stop for unresolved reservations and reconcile under the existing Stage L rules. No GPU workload was launched during the audit.

## Verification receipt

- Stage K RTX 3060 Ti independent CPU audit reproduced 36/36 valid calls.
- Stage K RTX 3090 final archive hash matched the archived 80-call independent audit. The midpoint archive and both source packages are included as separate copy items.
- Stage L RTX 3060 Ti has four closed batches and 16/16 valid calls. Both fitted cost objects reproduced exactly from archived inputs and traces, with the original fixture, registration and batch digests. All eight Stage L fixture manifests and both frozen Stage K model hashes matched.
- Stage L/Stage K offline suite passed seven tests. The AMD portable/cloud offline suite passed 14 tests.
- The NVIDIA proposal inventory has 255 candidate paths, 90 held for manual review and three excluded or unassigned paths. No candidate triggered the textual credential-pattern check. The AMD diff contains 42 paths and one test-fixture pattern alert in amd_rocm/test_cloud.py, retained for review before any publication. See [AMD proposed paths](storage_checkpoint/amd-proposed-files.csv).

Compact Stage L receipt copies are in storage_checkpoint/stage-l-pins. They retain the two completed fit objects, both frozen Stage K profiles and the shared fixture hash inventory. They contain no operators, vectors or worker environments.


## Verified E: copy

The first migration copied all eight allowlisted files into E:\Research\LOBPCG-archive-v1. COPY_MANIFEST.json records source-relative paths, lengths and SHA-256 values. All four archives and four sidecars matched the original bytes. The new E: root has inheritance disabled and only the researcher and SYSTEM have explicit access. C: still holds every original, so the migration recovered zero C: bytes. The verified set could account for about 5.50 GB of C: space if a separately approved future cleanup establishes any of those copies can be removed.
