"""Read-only CPU audit of the selective RTX 3090 checkpoint."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path, PurePosixPath
import tempfile

import numpy as np
from scipy.linalg import subspace_angles
from scipy.sparse import coo_matrix
from stage_k.common import digest, inventory, read, require, save
from stage_l.package import pins
from stage_l.run import LIMITS, estimate, fixtures, operator, source
from stage_l_ablation.cloud_session import DIAG, MANIFEST, PLAN, unpack, verify
from stage_l_ablation.cloud_checkpoint import INVENTORY

ROOT = PurePosixPath("/root/stage-l")
BUNDLE = "cadcec6aea650349a96fb805dd3d7db9c35baf36eec3562349efbbeaaffc0780"
CHECKPOINT = "c752f61dd67533645deef281bb810b09c21c4e4b0a7406d800cc7e2ff746a6ff"
REVISION = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(folder, meta, a, export):
    with np.load(export, allow_pickle=False) as data, np.load(folder / "reference.npz", allow_pickle=False) as ref:
        ev, v = data["values"], data["vectors"]
        target, basis = ref["values"], ref["vectors"]
    require(ev.shape == target.shape and v.shape == basis.shape and
            ev.dtype == v.dtype == np.float64 and np.isfinite(ev).all() and np.isfinite(v).all(),
            "Invalid FP64 export")
    order = np.argsort(ev)[::-1] if meta["largest"] else np.argsort(ev)
    ev, v = ev[order], v[:, order]
    residual = np.linalg.norm(a @ v - v * ev, axis=0)
    return dict(maximum_absolute_residual=float(max(residual)),
                maximum_absolute_eigenvalue_error=float(max(abs(ev - target))),
                orthogonality_error_frobenius=float(np.linalg.norm(v.T @ v - np.eye(len(ev)), "fro")),
                backward_errors=residual / ((meta["norm"] + abs(ev)) * np.linalg.norm(v, axis=0)),
                subspace_sine=float(max(np.sin(subspace_angles(v, basis))))
                if np.linalg.matrix_rank(v) == len(ev) else None)


def audit_run(project, archived, name, plan):
    run = archived / "runs" / name
    jobs = read(project / plan)
    batches = sorted(run.glob("batch-*"))
    require([b.name for b in batches] == [f"batch-{i:03}" for i in range(len(jobs))], "Schedule coverage")
    inputs = {str(ROOT / j["fixture"]): inventory(project / j["fixture"]) for j in jobs}
    require(read(run / "registration.json") == dict(plan=digest(project / plan), sources=pins(), inputs=inputs),
            "Original Linux registration identity")
    calls, forecasts, norms = [], [], []
    last = None
    for j, batch in zip(jobs, batches):
        folder = project / j["fixture"]
        archived_fixture = str(ROOT / j["fixture"])
        require(read(batch / "reservation.json") == {**j, "fixture": archived_fixture,
                "inputs": inputs[archived_fixture]}, "Reservation changed")
        require(read(batch / "manifest.json") == inventory(batch, ("manifest.json",)), "Manifest mismatch")
        require(read(batch / "exit.json") == {"state": "RETURNED", "code": 0}, "Unexpected exit")
        if folder != last:
            meta = fixtures(folder)
            a = operator(folder, meta)
            if meta["sparse"]:
                a = coo_matrix((a[1], a[0]), shape=(meta["n"], meta["n"])).tocsr()
            last = folder
        env = read(batch / "environment.json")
        fit = env["free"] >= estimate(meta, True)
        mode, code = source(j["method"], meta, None, fit, j["cost"])
        require(env["mixed_memory_eligible"] == fit and env["mode"] == mode
                and env["gpu"] == "NVIDIA GeForce RTX 3090" and env["revision"] == REVISION
                and env["torch"] == "2.11.0+cu126" and digest(batch / "solver.py") == env["solver_sha256"]
                and (batch / "solver.py").read_bytes() == code, "GPU payload identity")
        results = read(batch / "results.json")
        traces = [json.loads(t) for t in (batch / "screen.jsonl").read_text().splitlines()]
        require(len(results) == len(traces) == 4, "Missing calls")
        for i, (row, trace) in enumerate(zip(results, traces)):
            raw = read(batch / f"call-{i}.json")
            require(row["call"] == i and raw["warmup"] == (i == 0) and
                    all(row[k] == v for k,v in raw.items()) and
                    0 < raw["solver_seconds"] <= raw["total_seconds"] and row["validation_seconds"] >= 0,
                    "Original timing receipt")
            actual = metrics(folder, meta, a, batch / f"call-{i}.npz")
            for key, val in actual.items():
                if val is None:
                    require(row["metrics"][key] is None, "Reference rank mismatch")
                else:
                    np.testing.assert_allclose(val, row["metrics"][key], rtol=1e-7, atol=2e-14)
            limits_ok = all(actual[key] <= maximum for key, maximum in LIMITS.items())
            status = ("NONCONVERGED" if raw["native"] < meta["k"] else "VALID"
                      if limits_ok and actual["subspace_sine"] is not None else "INVALID")
            require(row["status"] == status and row["valid_seconds"] ==
                    (raw["total_seconds"] + row["validation_seconds"] if status == "VALID" else None),
                    "Validation or valid-time receipt")
            switch = trace.get("switch") or 0
            finish = trace.get("steps64", row["iterations"])
            require(trace["index"] == i + 1 and trace["mode"] == mode and trace["backend"] == "ieee"
                    and switch + finish == raw["iterations"], "Precision trace identity")
            ident = dict(gpu="3090", fixture=folder.name, label=j["label"], call=i, warmup=i == 0)
            calls.append(dict(**ident, **{k: v for k, v in raw.items() if k != "warmup"},
                         status=status, mode=mode, switch=switch, finish=finish, trigger=trace.get("reason"),
                         valid_seconds=row["valid_seconds"], validation_seconds=row["validation_seconds"],
                         checks=len(trace.get("history", [])), mixed_s=trace.get("mixed_s"),
                         repair_s=trace.get("repair_s"), high_s=trace.get("high_s"),
                         max_backward=max(actual.pop("backward_errors")), **actual))
            for point in trace.get("forecasts", []):
                observed = finish if point["step"] == switch else None
                forecasts.append(dict(**ident, **point, observed=observed,
                    signed_error=point["fp64_now"] - observed if observed is not None else None))
            if "sparse" in name:
                for index, values in enumerate(trace["working_norms"], 1):
                    norms.append(dict(**ident, tracker_sample=index,
                        **{f"r{k+1}": val for k, val in enumerate(values)}, max_norm=max(values)))
    return calls, forecasts, norms


def main(bundle, archive, out):
    from stage_k.common import ROOT as repo
    require(archive.with_suffix(".tar.sha256").read_text().split() == [CHECKPOINT, archive.name],
            "Checkpoint sidecar identity")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)
        project, evidence = root / "source", root / "evidence"
        unpack(bundle, project, BUNDLE)
        unpack(archive, evidence, CHECKPOINT)
        require(read(evidence / INVENTORY) == inventory(evidence, (INVENTORY,)), "Checkpoint inventory")
        env = evidence / "environment"
        attestation, = env.glob("operational-files-*.sha256")
        operational = {}
        for line in attestation.read_text().splitlines():
            pin, name = line.split()
            require(name in {"stage_l_ablation/Run-CloudLocal.sh", "stage_l_ablation/cloud_checkpoint.py"}
                    and digest(repo / name) == pin, "Operational provenance")
            operational[name] = pin
        require(len(operational) == 2, "Operational receipt coverage")
        torch, = env.glob("stage-l-install.*/torch.json")
        require(read(torch)["environment"]["python_full_version"] == "3.12.3", "Python provenance")
        require({"numpy==2.2.6", "scipy==1.15.3", "torch==2.11.0+cu126"} <=
                set((torch.parent / "freeze.txt").read_text().splitlines()), "Installed pins")
        here = Path.cwd()
        try:
            os.chdir(project)
            verify(Path("."))
        finally:
            os.chdir(here)
        cost, forecasts, _ = audit_run(project, evidence, "3090-cost-only", PLAN)
        sparse, _, norms = audit_run(project, evidence, "3090-fresh-sparse", DIAG / "3090.json")
        out.mkdir()
        for name, rows in (("cloud-cost", cost), ("cloud-adaptive-forecasts", forecasts),
                           ("cloud-sparse", sparse), ("cloud-sparse-working-residuals", norms)):
            write_csv(out / f"{name}.csv", rows)
        save(out / "provenance.json", dict(bundle_sha256=BUNDLE, checkpoint_sha256=CHECKPOINT,
            checkpoint_files=len(read(evidence / INVENTORY)), operations=operational,
            fixture_index_sha256=digest(project / "fixtures/fixture-pins.json"),
            source_manifest_sha256=digest(project / MANIFEST),
            sparse_registration=read(project / DIAG / "registration.json"),
            cost_registration=read(project / "stage_l_ablation/3090-registration.json"),
            environment={p.relative_to(env).as_posix().split("/")[-1]: digest(p)
                         for p in sorted(env.rglob("*")) if p.is_file()},
            python="3.12.3", torch="2.11.0+cu126", cuda="12.6", revision=REVISION,
            cost_counts=Counter(r["status"] for r in cost), sparse_counts=Counter(r["status"] for r in sparse)))
        print(len(cost), len(sparse), Counter(r["status"] for r in cost + sparse))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("bundle", "archive", "out"):
        parser.add_argument(field, type=lambda x: Path(x).resolve())
    main(**vars(parser.parse_args()))
