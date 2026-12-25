"""Compact timing tables and an AMD-only replacement for frozen hardware costs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from amd_rocm.common import digest, inventory, read, require, save
from amd_rocm.transfer import CASES, check_bundle


def batches(root):
    terminal = read(root / "terminal.json")
    require(terminal["registration"] == digest(root / "registration.json"), "Registration drift")
    for name, pin in terminal["batches"].items():
        folder = root / name
        seal = folder / "manifest.json"
        require(digest(seal) == pin and read(seal)==inventory(folder,("manifest.json",)),
                f"Batch integrity: {name}")
        yield folder, read(folder / "reservation.json"), read(folder / "results.json")


def trace(folder):
    return [json.loads(line) for line in (folder / "screen.jsonl").read_text().splitlines()]


def report(root, output):
    output.mkdir(parents=True)
    cols = ("batch","case","label","mode","seed","call","warmup","outcome","iterations",
            "native_count","solver_seconds","total_seconds","validation_seconds","valid_seconds",
            "free_bytes","peak_allocated_bytes","peak_reserved_bytes","maximum_absolute_residual",
            "maximum_absolute_eigenvalue_error","orthogonality_error_frobenius","subspace_sine",
            "maximum_backward_error","mixed_steps","fp64_steps","batch_process_state")
    with (output / "calls.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,cols)
        writer.writeheader()
        for folder, job, rows in batches(root):
            traces = trace(folder) if (folder / "screen.jsonl").is_file() else []
            for i, row in enumerate(rows):
                result = {**{key:row.get(key) for key in cols}, **{key:job.get(key) for key in
                          ("case","label","mode","seed")}, "batch":folder.name,
                          "batch_process_state":read(folder/"exit.json")["state"]}
                validation = row.get("validation", {})
                for metric in cols[17:21]:
                    result[metric] = validation.get(metric)
                result["maximum_backward_error"] = max((x for x in validation.get("backward_errors", [])
                                                        if x is not None), default=None)
                if i < len(traces) and row.get("status")=="RETURNED":
                    result["mixed_steps"] = traces[i].get("switch",0)
                    result["fp64_steps"] = row["iterations"]-result["mixed_steps"]
                writer.writerow(result)
    with (output / "operations.csv").open("x", newline="", encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(("batch","case","operation","width","sample","wall_seconds","stream_seconds"))
        for folder, job, _ in batches(root):
            if (folder / "calibration.json").is_file():
                probes = read(folder / "calibration.json")["microbench"]
                for operation in probes["rows"] if probes else []:
                    for i, item in enumerate(operation["samples"]):
                        writer.writerow((folder.name, job["case"],operation["operation"],operation["width"],
                                         i,item["wall_seconds"],item["stream_seconds"]))


def calibrate(root, bundle, output):
    data = read(bundle)
    check_bundle(data)
    require(read(root / "registration.json")["stage"]=="i", "AMD Stage I inputs only")
    calibrated = {}
    controls = {}
    for folder, job, rows in batches(root):
        if job["case"] not in CASES:
            continue
        require(all(row["outcome"]=="VALID" for row in rows[1:]), "Calibration requires three valid measured calls")
        measured = trace(folder)[1:]
        require(len(measured)==3, "Missing measured traces")
        if job["mode"]=="M0":
            controls[job["case"]] = median(item["stages"][0]["seconds"]/item["stages"][0]["steps"]
                                           for item in measured)
        else:
            probe = read(folder/"calibration.json")["microbench"]
            def op(name):
                row, = [row for row in probe["rows"] if row["operation"]==name]
                return median(s["wall_seconds"] for s in row["samples"])
            cast = op("matrix_cast")
            mixed = median((item["mixed_s"]-cast)/item["switch"] for item in measured)
            require(mixed > 0, "No defensible positive AMD mixed-step cost")
            calibrated[job["case"]] = dict(mixed_step=mixed, cast=cast, repair=op("qr_rank"),
                                           monitor=op("monitor_host"), margin=0.)
    require(set(calibrated)==set(controls)==set(CASES),"Missing AMD Stage I calibration")
    profiles = {case:{**data["costs"][case], "costs":{**calibrated[case],"fp64_step":controls[case]}}
                for case in CASES}
    save(output, dict(stage="amd-i-calibration", source=digest(root/"terminal.json"),
                      transfer_bundle_sha256=digest(bundle), costs=profiles))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--calibrate-from-bundle",type=Path)
    args=cli.parse_args()
    if args.calibrate_from_bundle:
        calibrate(args.root,args.calibrate_from_bundle,args.output)
    else:
        report(args.root,args.output)
