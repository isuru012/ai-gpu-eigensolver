from amd_rocm.common import read, require
from amd_rocm.fixtures import CASES, FORMATS, LARGE
from amd_rocm.policy import payload, profile
from amd_rocm.staging import MODES, staged


def schedule(stage, policy_bundle=None, recalibration=None):
    if stage == "qualification":
        return [
            dict(case="qual-dense", mode="M0", stop_after_warmup=True),
            dict(case="qual-dense", mode="M0"),
            dict(case="qual-coo", policy=dict(family="fixed", step=17), synthetic_fit=True),
            dict(case="qual-dense", mode="F25", diagnostic=True),
        ]
    if stage == "h":
        return [dict(case=case, mode=mode) for i, case in enumerate(CASES)
                for mode in MODES[i%4:] + MODES[:i%4]]
    if stage == "i":
        return [dict(case=case, mode=mode, diagnostic=True) for i, case in enumerate(list(CASES)[:4])
                for mode in (("M0","F25") if i%2 == 0 else ("F25","M0"))]
    if stage == "large":
        return [dict(case=case, mode=mode) for i, case in enumerate(LARGE)
                for mode in (("M0","F25") if i%2 == 0 else ("F25","M0"))]
    from amd_rocm.transfer import check_bundle
    data = read(policy_bundle)
    check_bundle(data)
    costs = data["costs"]
    if stage == "recalibrate":
        calibrated = read(recalibration)
        from amd_rocm.common import digest
        require(calibrated["stage"] == "amd-i-calibration" and
                calibrated["transfer_bundle_sha256"] == digest(policy_bundle),
                "AMD calibration receipt for this Stage J bundle required")
        costs = calibrated["costs"]
    from amd_rocm.transfer import CASES as DEVELOPMENT
    labels = ["control"] + sorted(data["nominations"])
    jobs = []
    for j, seed in enumerate((9921, 9922)):
        for i, case in enumerate(DEVELOPMENT):
            offset = (i+j) % len(labels)
            for label in labels[offset:] + labels[:offset]:
                entry = data["nominations"].get(label, {"policy":{"family":"fp64"}})
                jobs.append(dict(case=case, label=label, seed=seed, policy=entry["policy"],
                                 calibration=costs[case]))
    return jobs


def source(job):
    if "policy" not in job:
        return job["mode"], staged(job["mode"], job.get("diagnostic", False))
    n, _, is_sparse = FORMATS[job["case"]]
    if job.get("synthetic_fit"):
        # Reproduce the Windows dispatch failure's NumPy scalar inputs using
        # invented costs and priors. The launched worker must import the payload.
        from numpy import float64
        calibration = dict(
            costs=dict(fp64_step=float64(1), mixed_step=float64(.25), cast=float64(.1),
                       repair=float64(.1), monitor=float64(.1)),
            baseline_steps=float64(210), finish17=float64(25),
            finish25=float64(20), rho64=float64(.95),
        )
    else:
        calibration = job["calibration"]
    return payload(job["policy"], dict(n=n, sparse=is_sparse), profile(calibration))
