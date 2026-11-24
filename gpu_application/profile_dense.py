"""Profile a previously qualified dense candidate against an archived fixture."""
import argparse
from pathlib import Path
import subprocess
import warnings

from gpu_application.dataset import export_dataset
from gpu_application.fixtures import digest
from gpu_application.run import attempt, atomic, estimate, load_fixture, verify
from gpu_baseline.common import read_json
from gpu_baseline.run import environment
from gpu_performance.run import BASELINE_CONFIG, free_host_bytes
from gpu_valid_baseline.trace import export_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--candidate",default="dense-reference-padded")
    args = parser.parse_args()
    archived = read_json(args.source/"run.json")
    spec = archived["spec"]
    if spec["family"]!="kernel" or spec.get("heldout") or spec.get("optional"):
        parser.error("Profile only a development kernel")
    verify(args.source,spec)
    score = next((r for r in read_json(args.source/"selection.json")["scores"]
                  if r["candidate"]==args.candidate),None)
    if score is None or score["valid"]!=6 or score["attempts"]!=6:
        parser.error("Candidate needs six valid archived confirmation measurements")
    config, limits = archived["config"], archived["limits"]
    if limits!=read_json(BASELINE_CONFIG)["independent_validation"]:
        raise ValueError("Historical acceptance gates differ")
    candidate = next(c for c in config["candidates"] if c["id"]==args.candidate)
    meta = read_json(args.source/"fixture.json")
    args.output.mkdir(parents=True,exist_ok=False)
    root = args.output
    atomic(root/"run.json",dict(spec=spec,candidate=candidate,limits=limits,
           fixture_sha256=meta["sha256"],source=args.source.resolve().as_posix(),
           source_manifest_sha256=digest(args.source/"manifest.json"),
           git=subprocess.check_output(["git","--git-dir=.git","--work-tree=.","rev-parse","HEAD"],
                                       text=True).strip(),
           source_sha256={str(p):digest(p) for folder in ("gpu_application","gpu_autotune","gpu_baseline",
                          "gpu_convergence","gpu_performance","gpu_valid_baseline","validation")
                          for p in Path(folder).glob("*.py")}))
    try:
        import torch
        device = torch.device("cuda:0")
        if str(torch.__version__)!=config["torch"] or not torch.cuda.is_available():
            raise RuntimeError("Pinned CUDA wheel required")
        env = environment(torch,device)
        if env["gpu_name"]!="NVIDIA GeForce RTX 3060 Ti":
            raise RuntimeError("Expected RTX 3060 Ti")
        atomic(root/"environment.json",env)
        ratio = candidate["ratio"]
        budget = estimate(spec,ratio)
        free = free_host_bytes()
        if free is not None and free<budget["host_bytes"]:
            raise MemoryError("Host preflight")
        fixture = load_fixture(args.source,spec)
        for index in range(3):
            phase = "warmup" if index<2 else "profile"
            aid = f"attempt-{phase}-{index+1}"
            row = dict(attempt_id=aid,phase=phase,stage="profile",workload=spec,candidate=candidate,
                       seed=config["seeds"]["confirm"][0],status="RUNNING",
                       time_to_valid_solution_seconds=None)
            checkpoint = root/(aid+".json")
            atomic(checkpoint,row)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                try:
                    if phase=="warmup":
                        attempt(torch,device,root,fixture,meta,row,limits,ratio)
                    else:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                    torch.profiler.ProfilerActivity.CUDA],profile_memory=True) as profiler:
                            attempt(torch,device,root,fixture,meta,row,limits,ratio,mark=torch.profiler.record_function)
                        row["profile_status"] = export_profile(profiler,root,True)
                except KeyboardInterrupt:
                    row.update(status="INTERRUPTED",reason="Interrupted by user")
                    raise
                except Exception as error:
                    row.update(status="ERROR",reason=str(error))
                    raise
                finally:
                    row["warnings"] = [str(w.message) for w in captured]
                    atomic(checkpoint,row)
            if row["status"]!="VALID":
                raise RuntimeError(f"{phase} did not pass validation: {row['status']}")
            if phase=="profile" and row["profile_status"]!="CUDA_CAPTURED":
                raise RuntimeError("CUDA kernel events absent; inspect profiler summary")
    finally:
        export_dataset(root)


if __name__=="__main__":
    main()
