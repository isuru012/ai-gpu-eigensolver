# MXC feasibility pilot checkpoint

The four proposal generations used Codex CLI 0.172.0, gpt-6.2-sol, medium reasoning effort, and separate ephemeral sessions. Seed 71, FP64, workloads, solver settings and validation thresholds followed the existing certified GPU baseline. No baseline GPU calls were repeated.

The matched MXC profile extended workspace permissions, explicitly denied the protected files, and disabled command networking. Both agent accounts passed the access-only checks and live authenticated workspace-edit canaries. The registered adapter and exact source diff are recorded in pilot_adapter/provenance_mxc.json. The preceding sandbox failures remain historical evidence.

| Arm / slot | Proposal | Generation seconds | Input / output tokens | GPU outcome |
| --- | --- | ---: | ---: | --- |
| A / 1 | Transfer the unchanged convergence mask once before scanning its prefix | 66.53 | 221702 / 2108 | 9 valid |
| B / 1 | Reuse AX in the projected operator product when no tracker is present | 147.71 | 290134 / 5412 | 9 not run following startup timeout |
| A / 2 | Also batch the FP64 norms used by the host orthogonalization checks | 65.26 | 216931 / 2126 | 9 valid |
| B / 2 | Also use an integer prefix count behind the same trackerless guard | 104.10 | 251113 / 3695 | 9 valid |

All four CPU smoke checks passed. Candidate GPU medians use two synchronized measurements per workload, excluding the retained warm-up.

| Arm / slot | Grid 128×128 | Fashion 2048 | Fashion 4096 |
| --- | ---: | ---: | ---: |
| Editable baseline | 2.9349 s | 0.10774 s | 0.21310 s |
| A / 1 | 2.9837 s | 0.10389 s | 0.21927 s |
| A / 2 | 2.9087 s | 0.09590 s | 0.22240 s |
| B / 1 | unavailable | unavailable | unavailable |
| B / 2 | 3.2860 s | 0.11126 s | 0.23848 s |

The benchmark supplies a tracker, so B's changes were inactive for the timed calls. B's first GPU jobs never started. Both conditions received their own stage-one packet before proposal two. The runtime-only packet omitted correctness, convergence and acceptance fields. The second-round packets were also released after both ledgers verified. These observations verify integration and do not estimate a feedback treatment effect. The timing comparison uses a prior certified baseline and only two measurements per workload.

Protected runtime manifest SHA-256 is 80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e. The original and current validator fingerprints matched for all recorded worker integrity checks. No protected worker or temporary job remained after evaluation.

The researcher-private evidence manifest SHA-256 is a08131628d371f4ea2377e8ec104f633bd1b1997deeaf760fc6a23a0986ae603. The private directory name is mxc-feasibility-139e38022f5147708df8ec30ba65f46a. It retains source snapshots, transcripts, feedback, eigenpairs, timing and validation logs, and the unsuccessful startup outcome. Do not stage the private archive in Git.
