# Local experimental results

The provenance manifest identifies the original local output paths and hashes. Raw outputs and source data remain local.

## 20261124-112834-dc7b0bd621b3407f85f436b6c79fa175

Recorded source commit `f89b819e7640ba5124b7b9d75050c0720a57793c`. The run also records source file digests.

| Stage | Phase | Status | Count |
|---|---|---|---:|
| confirm | measurement | INVALID | 12 |
| confirm | measurement | VALID | 54 |
| confirm | warmup | INVALID | 2 |
| confirm | warmup | VALID | 9 |
| holdout | measurement | INVALID | 9 |
| holdout | measurement | VALID | 9 |
| holdout | warmup | INVALID | 2 |
| holdout | warmup | VALID | 1 |
| screen | measurement | INVALID | 12 |
| screen | measurement | VALID | 10 |
| screen | warmup | INVALID | 12 |
| screen | warmup | VALID | 10 |

Frozen holdout winners: `{"gaussian": null, "grid": "padded-scaled"}`.

| Held-out workload | Candidate | Valid / attempts | Median valid seconds |
|---|---|---:|---:|
| gaussian-4096 | control | 0 / 6 | — |
| grid-128x128 | control | 3 / 6 | 4.262363 |
| grid-128x128 | padded-scaled | 6 / 6 | 2.626224 |

## 20261124-121810-8334809ecb294c62981f4f1daad46719

Recorded source commit `f89b819e7640ba5124b7b9d75050c0720a57793c`. The run also records source file digests.

| Stage | Phase | Status | Count |
|---|---|---|---:|
| confirm | measurement | INVALID | 15 |
| confirm | measurement | VALID | 129 |
| confirm | warmup | INVALID | 1 |
| confirm | warmup | VALID | 15 |
| holdout | measurement | INVALID | 18 |
| holdout | measurement | VALID | 18 |
| holdout | warmup | INVALID | 2 |
| holdout | warmup | VALID | 2 |
| screen | measurement | INVALID | 8 |
| screen | measurement | VALID | 52 |
| screen | warmup | INVALID | 3 |
| screen | warmup | VALID | 27 |

Frozen holdout winners: `{"gaussian": null, "grid": "padded-scaled"}`.

| Held-out workload | Candidate | Valid / attempts | Median valid seconds |
|---|---|---:|---:|
| grid-160x200 | control | 0 / 9 | — |
| grid-160x200 | padded-scaled | 9 / 9 | 7.555942 |
| grid-256x256 | control | 0 / 9 | — |
| grid-256x256 | padded-scaled | 9 / 9 | 22.068087 |
