"""Appended to isolated reviewed sources. No tracing, no profiler."""
def screen(fn,mode):
    folder=Path(__file__).parent
    index=0

    def call(a,**kw):
        nonlocal index
        index+=1
        samples=[]
        tracker=kw["tracker"]

        def track(w):
            tracker(w)
            # Retain only eight norms on device until the solve completes.
            samples.append(torch.linalg.vector_norm(w.R[:,:8],dim=0))

        kw["tracker"]=track
        if mode=="M0":
            e,v,info=solve(fn,mode,a,**kw)
        else:
            e,v,info=prototype(fn,mode,a,**kw)
        info.update(mode=mode,index=index,working_norms=torch.stack(samples).cpu().tolist(),
                    backend=torch.backends.cuda.matmul.fp32_precision if a.is_cuda else "cpu")
        with (folder/"screen.jsonl").open("a") as f:
            f.write(json.dumps(info,allow_nan=False)+"\n")
        return e,v
    return call
