"""Appended to the reviewed Stage P source by broker.py."""
from torch.utils._python_dispatch import TorchDispatchMode
from torch.profiler import record_function
import os


class Observe(TorchDispatchMode):
    def __init__(self,n):
        super().__init__()
        self.n=n
        self.ops=[]

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kw=kwargs or {}
        if func not in (torch.ops.aten.mm.default,torch.ops.aten._to_copy.default):
            return func(*args,**kw)
        operands=[x for x in args if isinstance(x,torch.Tensor)]
        entry=dict(name=str(func),shapes=[list(x.shape) for x in operands],
                   strides=[list(x.stride()) for x in operands],
                   inputs=[str(x.dtype) for x in operands])
        if func==torch.ops.aten.mm.default:
            entry["kind"]="operator" if entry["shapes"][0]==[self.n,self.n] else "block"
        else:
            entry["kind"]="copy"
        with record_function("P.op."+str(len(self.ops))):
            result=func(*args,**kw)
        entry["output"]=str(result.dtype)
        self.ops.append(entry)
        return result


def labelled(name,fn,*args,**kw):
    with record_function("P."+name):
        return fn(*args,**kw)


def watch_method(fn):
    def wrapped(*args,**kwargs):
        return labelled("ortho",fn,*args,**kwargs)
    return wrapped


def capture(fn,mode):
    folder=Path(__file__).parent
    profiler=None
    index=0

    def run(a,**kw):
        nonlocal profiler,index
        index+=1
        if index>2 or torch.is_autocast_enabled(a.device.type):
            raise RuntimeError("Unexpected job or autocast")
        if os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")=="1":
            raise RuntimeError("TF32 override")
        if a.is_cuda:
            torch.backends.cuda.matmul.fp32_precision="ieee"
        def solve_once():
            if mode=="M0":
                return solve(fn,mode,a,**kw)
            return prototype(fn,mode,a,**kw)
        if index==1:
            e,v,row=solve_once()
        else:
            obs=Observe(len(a))
            with record_function("P.solve"),obs:
                e,v,row=solve_once()
                sync(a)
            profiler.stop()
            profiler.export_chrome_trace(str(folder/"operations.json"))
            with (folder/"shapes.jsonl").open("x") as f:
                for ev in profiler.key_averages(group_by_input_shape=True):
                    f.write(json.dumps(dict(op=ev.key,shapes=ev.input_shapes,count=ev.count,
                        cpu_us=ev.self_cpu_time_total,device_us=ev.self_device_time_total,
                        memory=ev.self_device_memory_usage))+"\n")
            (folder/"operands.json").write_text(json.dumps(obs.ops))
        row.update(call=index,mode=mode,backend=torch.backends.cuda.matmul.fp32_precision if a.is_cuda else "cpu",
                   autocast=torch.is_autocast_enabled(a.device.type),
                   tf32_override=os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
                   matmul_precision=torch.get_float32_matmul_precision())
        with (folder/"development.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if index==1:
            activities=[torch.profiler.ProfilerActivity.CPU]
            if a.is_cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            profiler=torch.profiler.profile(activities=activities,record_shapes=True,profile_memory=True)
            profiler.start()
        return e,v
    return run


LOBPCG._get_ortho=watch_method(LOBPCG._get_ortho)
