"""CPU-only local plan and NVML/nvidia-smi memory check."""
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from stage_k.common import GIB,digest,inventory,read,require
from stage_k.run import estimate
from stage_l.design import plans

def available_host():
    class Memory(ctypes.Structure):
        _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[(f"v{i}",ctypes.c_uint64) for i in range(7)]
    info=Memory()
    info.length=ctypes.sizeof(info)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)),"Windows memory query")
    return info.v1

def main():
    root=Path("stage-l-work")
    fixtures=root/"fixtures"
    registered_pin=read(Path("stage_l_analysis/data/local-readiness.json"))
    require(digest(root/"plans/3060ti-full.json")==registered_pin["plan"] and
            {f.name:digest(f) for f in (root/"models").glob("*.json")}==registered_pin["profiles"],
            "Registered local plan or model identity drift")
    record=read(Path("stage_l_analysis/data/cloud-verification.json"))
    for n,pin in record["models"].items():
        require(digest(root/"models"/f"3090-{n}.json")==pin,"Cloud model changed")
    pin=read(fixtures/"fixture-pins.json")
    with TemporaryDirectory() as t:
        check=Path(t)/"plan.json"
        plans(fixtures,check,"full","3060ti",root/"models")
        registered=read(root/"plans/3060ti-full.json")
        require(registered==read(check) and len(registered)==60,"Local plan drift")
    needed=[]
    for name in dict.fromkeys(r["fixture"] for r in registered):
        f=Path(name)
        require(digest(f/"manifest.json")==pin[f.name] and read(f/"manifest.json")==inventory(f,("manifest.json",)),
                "Local fixture drift")
        size=estimate(read(f/"meta.json"),True)
        needed.append(size)
        print(f.name, f"{size/GIB:.3f} GiB mixed preflight")
    gpu=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=name,memory.free",
                                "--format=csv,noheader,nounits"],text=True).strip()
    name,free=(x.strip() for x in gpu.split(","))
    require(name.endswith("RTX 3060 Ti"),"Unexpected GPU")
    free=int(free)*2**20
    host=available_host()
    high=max(needed)
    print(f"GPU free {free/GIB:.3f} GiB; host available {host/GIB:.3f} GiB; "
          f"maximum gates {high/GIB:.3f} GPU and {2*high/GIB:.3f} host")
    require(free>=high and host>=2*high,"Insufficient live memory")
    print("60 batches, 240 calls; live memory passed. No solver launched.")

if __name__=="__main__":main()
