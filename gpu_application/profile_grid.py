"""Capture a tuned sparse grid solve using its verified archived input."""
import argparse
from pathlib import Path
import shutil
import subprocess

from gpu_application.dataset import export_dataset
from gpu_application.fixtures import digest
from gpu_autotune.plan import jobs
from gpu_autotune.run import atomic, records, solve, telemetry
from gpu_baseline.common import read_json
from gpu_baseline.run import environment
from gpu_performance.run import BASELINE_CONFIG
from gpu_valid_baseline.trace import export_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    cfg = read_json(args.source/"run.json")["identity"]["config"]
    limits = read_json(BASELINE_CONFIG)["independent_validation"]
    saved = read_json(args.source/"manifest.json")
    source = next(r for r in records(args.source) if r["stage"]=="holdout" and
                  r["workload"]["id"]=="grid-128x128" and r["candidate"]["id"]=="padded-scaled"
                  and r["initial_seed"]==45 and r["phase"]=="measurement" and r["status"]=="VALID")
    for name in ("run.json",source["attempt_id"]+".json",source["input_file"],
                 source["eigenpairs_file"]):
        if digest(args.source/name)!=saved[name]["sha256"]:
            raise ValueError(f"Archived checksum mismatch: {name}")
    if read_json(args.source/"run.json")["identity"]["limits"]!=limits:
        raise ValueError("Acceptance gates differ")
    job = next(j for j in jobs(cfg,"holdout") if j["id"]==source["id"])
    args.output.mkdir(parents=True,exist_ok=False)
    root = args.output
    shutil.copyfile(args.source/source["input_file"],root/source["input_file"])
    atomic((root/source["input_file"]).with_suffix(".json"),{"sha256":source["input_sha256"]})
    atomic(root/"run.json",dict(source=args.source.resolve().as_posix(),source_attempt=source["attempt_id"],
           source_manifest_sha256=digest(args.source/"manifest.json"),job=job,limits=limits,
           git=subprocess.check_output(["git","--git-dir=.git","--work-tree=.","rev-parse","HEAD"],
                                       text=True).strip()))
    try:
        import torch
        device = torch.device("cuda:0")
        if str(torch.__version__)!=cfg["torch"] or not torch.cuda.is_available():
            raise RuntimeError("Pinned CUDA wheel required")
        env = environment(torch,device)
        if env["gpu_name"]!="NVIDIA GeForce RTX 3060 Ti":
            raise RuntimeError("Expected RTX 3060 Ti")
        atomic(root/"environment.json",env)
        for i in range(3):
            phase = "warmup" if i<2 else "profile"
            row = dict(job,attempt_id=f"attempt-{phase}-{i+1}",phase=phase,status="RUNNING")
            checkpoint = root/(row["attempt_id"]+".json")
            atomic(checkpoint,row)
            try:
                if phase=="profile":
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],profile_memory=True) as profiler:
                        solve(torch,device,row,root,limits,lambda:False)
                    row["profile_status"] = export_profile(profiler,root,True)
                else:
                    solve(torch,device,row,root,limits,lambda:False)
            except KeyboardInterrupt:
                row.update(status="INTERRUPTED",reason="Interrupted by user")
                raise
            except Exception as error:
                row.update(status="ERROR",reason=str(error))
                raise
            finally:
                row["telemetry_after"] = telemetry()
                atomic(checkpoint,row)
            if row["status"]!="VALID":
                raise RuntimeError(f"{phase} did not pass validation")
            if phase=="profile" and row["profile_status"]!="CUDA_CAPTURED":
                raise RuntimeError("CUDA kernel events absent")
    finally:
        export_dataset(root)


if __name__=="__main__":
    main()
