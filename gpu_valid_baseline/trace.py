"""Export profiler data without treating profiler durations as benchmark samples."""

from collections import defaultdict
import json

from gpu_baseline.common import write_json


def summarize_trace(events):
    kernels = defaultdict(lambda: {"calls": 0, "sum_us": 0.0})
    synchronizations = defaultdict(lambda: {"calls": 0, "sum_us": 0.0})
    memory_events = 0
    gpu_memory_events = 0
    for event in events:
        category = event.get("cat", "")
        name = event.get("name", "")
        if name == "[memory]":
            memory_events += 1
            gpu_memory_events += event.get("args", {}).get("Device Type") == 1
        if event.get("ph") != "X":
            continue
        if category == "kernel":
            row = kernels[name]
        elif category in ("cuda_runtime", "cuda_driver") and "synchronize" in name.lower():
            row = synchronizations[name]
        else:
            continue
        row["calls"] += 1
        row["sum_us"] += event.get("dur", 0)
    return {
        "kernel_events": sum(row["calls"] for row in kernels.values()),
        "kernels": sorted(({"name": name, **row} for name, row in kernels.items()),
                          key=lambda row: row["sum_us"], reverse=True),
        "cuda_synchronization_calls": dict(synchronizations),
        "memory_events": memory_events,
        "gpu_memory_events": gpu_memory_events,
    }


def export_profile(profiler, output, require_cuda):
    trace_path = output / "trace.json"
    profiler.export_chrome_trace(str(trace_path))
    averages = profiler.key_averages()
    (output / "operators_cpu.txt").write_text(
        averages.table(sort_by="self_cpu_time_total", row_limit=50), encoding="utf-8"
    )
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    report = summarize_trace(trace["traceEvents"])
    if report["kernel_events"]:
        (output / "operators_device.txt").write_text(
            averages.table(sort_by="self_device_time_total", row_limit=50), encoding="utf-8"
        )
    report["cuda_requested"] = require_cuda
    report["status"] = ("CUDA_CAPTURED" if report["kernel_events"] else
                        "CUDA_EVENTS_MISSING" if require_cuda else "CPU_ONLY")
    write_json(output / "profile_summary.json", report)
    return report["status"]
