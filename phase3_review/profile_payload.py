"""Profile only the second call in a dedicated two-call batch."""
import json
from pathlib import Path
import torch


def adapter(fn, policy, profile):
    index=0
    folder=Path(__file__).parent

    def run(a,**kw):
        nonlocal index
        index+=1
        def call():
            if policy=="M0":
                return solve(fn,policy,a,**kw)
            return prototype(fn,policy,a,**kw)
        if profile and index==2:
            if not a.is_cuda:
                raise ValueError("CUDA profile requested on CPU")
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
                e,v,row=call()
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(folder/"operations.json"))
            with (folder/"shapes.jsonl").open("x") as f:
                for event in prof.key_averages(group_by_input_shape=True):
                    f.write(json.dumps(dict(op=event.key,shapes=event.input_shapes,count=event.count,
                        cpu_us=event.self_cpu_time_total,device_us=event.self_device_time_total,
                        memory=event.self_device_memory_usage))+"\n")
        else:
            e,v,row=call()
        with (folder/"development.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        return e,v
    return run
