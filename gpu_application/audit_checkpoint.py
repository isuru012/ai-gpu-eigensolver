"""Audit saved research artifacts and CPU-revalidate the four checkpoint captures."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from gpu_application.fixtures import digest, validate as validate_dense
from gpu_application.run import load_fixture
from gpu_autotune.run import assess, fixture
from gpu_baseline.common import read_json, write_json
from gpu_convergence.run import load_problem
from gpu_performance.cases import validate
from gpu_valid_baseline.run import configuration, cpu_reference
from gpu_valid_baseline.trace import summarize_trace

TAG = "20261124-185352-7088422fb5ff431b8b33c17d84481e73"
ART = Path("artifacts")


def check(path, expected, size=None):
    if (size is not None and path.stat().st_size!=size) or digest(path)!=expected:
        raise ValueError(f"Archive mismatch: {path}")


def verify_manifests():
    counts = Counter()
    for path in sorted(ART.rglob("manifest.json")):
        backup = "research-backups" in path.parts
        counts["backup_manifests" if backup else "original_manifests"] += 1
        for name, entry in read_json(path).items():
            check(path.parent/name,entry["sha256"],entry["bytes"])
            counts["backup_entries" if backup else "original_entries"] += 1
    baseline = read_json(Path("gpu_valid_baseline/benchmark_provenance.json"))
    for name, entry in baseline["generated_outputs_and_inputs"].items():
        check(Path(name),entry["sha256"],entry["size_bytes"])
        counts["other_entries"] += 1
    for index in sorted(ART.glob("dense-campaign-analysis-v*/provenance.json")):
        for name, sha in read_json(index)["outputs"].items():
            check(index.parent/name,sha)
            counts["other_entries"] += 1
    for index in sorted(ART.glob("gpu-application-dense/*/dataset-index.json")):
        entries = json.loads(index.read_text(encoding="utf-8-sig"))
        for entry in entries:
            check(index.parent/entry["manifest"],entry["sha256"])
            counts["other_entries"] += 1
    backup_root = ART/"research-backups"
    # Match every existing backup file to its original, including files outside manifests.
    for path in sorted(backup_root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(backup_root)
        if relative.parts[0] in ("dense-campaigns-v1","profiling-checkpoint"):
            relative = Path(*relative.parts[1:])
        original = ART/relative
        if original.exists():
            check(path,digest(original),original.stat().st_size)
            counts["backup_matches"] += 1
        else:
            counts["backup_only_files"] += 1
    return dict(counts)


def audit_capture(path, label):
    rows = [json.loads(line) for line in (path/"attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    captures = [r for r in rows if r["phase"] in ("capture","profile")]
    if len(captures)!=1 or len(rows)!=3 or any(r["status"]!="VALID" for r in rows):
        raise ValueError(f"Incomplete or invalid capture: {path}")
    row = captures[0]
    run = read_json(path/"run.json")
    file = path/row.get("eigenpairs_file","capture-01.npz")
    check(file,row["eigenpairs_sha256"])
    with np.load(file,allow_pickle=False) as data:
        if label=="grid-48x60-k8":
            cfg,evidence = configuration()
            a,_,_,_ = load_problem(evidence)
            metrics = validate(a,data["eigenvalues"],data["eigenvectors"],
                               cpu_reference(cfg["grid"]),cfg["requested"],evidence["acceptance_limits"])
        elif label=="grid-128x128-k17":
            a,_,s,ref,*_ = fixture(row,path)
            metrics = assess(row,a,s,ref,data["eigenvalues"],data["eigenvectors"],run["limits"])
        else:
            source = Path(run["source"])
            check(source/"manifest.json",run["source_manifest_sha256"])
            check(source/"fixture.npz",run["fixture_sha256"])
            a,ref,basis = load_fixture(source,run["spec"])
            metrics = validate_dense(a,data["values"],data["vectors"],ref,basis,
                                    read_json(source/"fixture.json")["norm"],run["limits"],True)
    if metrics["validation_status"]!="PASS" or not row["native_converged"]:
        raise ValueError(f"CPU revalidation failed: {path}")
    trace = summarize_trace(read_json(path/"trace.json")["traceEvents"])
    summary = read_json(path/"profile_summary.json")
    for key,value in trace.items():
        if summary[key]!=value:
            raise ValueError(f"Trace summary mismatch: {path}: {key}")
    if summary["status"]!="CUDA_CAPTURED" or not trace["kernel_events"]:
        raise ValueError(f"CUDA events absent: {path}")
    device_table = (path/"operators_device.txt").read_text(encoding="utf-8").splitlines()
    selected = {}
    for line in device_table:
        fields = line.split()
        if fields and fields[0] in ("aten::mm","aten::_linalg_eigh","aten::copy_","aten::addmm"):
            selected[fields[0]] = {"time":fields[6],"share":fields[7]}
    cpu_table = (path/"operators_cpu.txt").read_text(encoding="utf-8").splitlines()
    launch = next((line.split()[2] for line in cpu_table if line.split() and
                   line.split()[0]=="cudaLaunchKernel"),None)
    return dict(path=path.as_posix(),iterations=row["iterations"],
                validation=metrics,warnings=[r.get("warnings") for r in rows],
                peak_allocated_bytes=row["peak_allocated_bytes"],peak_reserved_bytes=row["peak_reserved_bytes"],
                kernel_events=trace["kernel_events"],gpu_memory_events=trace["gpu_memory_events"],
                synchronization=trace["cuda_synchronization_calls"],self_cuda=selected,
                cuda_launch_self_cpu=launch,top_kernels=trace["kernels"][:4],files={
                    p.name:{"sha256":digest(p),"bytes":p.stat().st_size}
                    for p in sorted(path.iterdir()) if p.is_file()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--backup-captures",action="store_true")
    args=parser.parse_args()
    results={}
    for label in ("grid-48x60-k8","grid-128x128-k17","fashion2048","fashion4096"):
        path = (ART/"gpu-valid-baseline"/"profile"/TAG if label=="grid-48x60-k8"
                else ART/"gpu-implementation-profile"/TAG/label)
        results[label]=audit_capture(path,label)
        if args.backup_captures:
            backup=ART/"research-backups"/"profiling-checkpoint"/path.relative_to(ART)
            if not backup.exists():
                shutil.copytree(path,backup)
            for name,entry in results[label]["files"].items():
                check(backup/name,entry["sha256"],entry["bytes"])
            results[label]["backup"]=backup.as_posix()
    counts=verify_manifests()
    storage={p.as_posix():sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
             for p in [*sorted(ART.iterdir()),Path("performance_runs"),Path("results")] if p.is_dir()}
    write_json(args.output,dict(captures=results,manifest_audit=counts,storage_bytes=storage))


if __name__=="__main__":
    main()
