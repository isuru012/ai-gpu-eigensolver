"""Attribute device intervals to their launching thread. All units microseconds."""
from collections import Counter,defaultdict
import json
import math


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def partition(spans):
    edges=[]
    for start,end,label in spans:
        edges.extend([(start,1,label),(end,-1,label)])
    active=Counter()
    totals=Counter()
    last=0
    for t,delta,label in sorted(edges):
        if active and t>last:
            totals[next(iter(active)) if len(active)==1 else "overlap"]+=t-last
        active[label]+=delta
        if not active[label]:
            del active[label]
        last=t
    return dict(totals)


def summarize(folder,ops,cuda=True):
    shapes=lines(folder/"shapes.jsonl")
    require(any(x["op"]=="aten::mm" and x["shapes"] for x in shapes),"No shaped mm")
    for x in shapes:
        require(x["count"]>0 and all(math.isfinite(x[k]) for k in ("cpu_us","device_us","memory")),"Profiler row")
    doc=json.loads((folder/"operations.json").read_text(encoding="utf8"))
    events=[x for x in doc["traceEvents"] if x.get("ph")=="X" and x.get("dur",0)>=0]
    scopes=defaultdict(list)
    markers={}
    gpu=[]
    api=[]
    for x in events:
        name=x["name"]
        cat=x.get("cat","")
        if cat=="cpu_op" and name=="aten::_linalg_eigh":
            scopes["P.eigh"].append(x)
        if cat=="user_annotation" and name.startswith("P."):
            scopes[name].append(x)
            if name.startswith("P.op."):
                markers[int(name[5:])]=x
        if cat in ("kernel","gpu_memcpy","gpu_memset"):
            gpu.append(x)
        if cat in ("cuda_runtime","cuda_driver"):
            api.append(x)
    require(len(scopes["P.solve"])==1 and set(markers)==set(range(len(ops))),"Missing scopes")
    solve=scopes["P.solve"][0]
    def inside(x,s):
        return x["tid"]==s["tid"] and s["ts"]<=x["ts"]<=s["ts"]+s["dur"]
    def tagged(x,name):
        return any(inside(x,s) for s in scopes["P."+name])
    launches={}
    host=Counter()
    calls=Counter()
    for x in api:
        name=x["name"].lower()
        label=("sync" if "synchronize" in name else "launch" if "launch" in name
               else "copy" if "memcpy" in name else "other")
        host[label]+=x["dur"]
        calls[label]+=1
        corr=x.get("args",{}).get("correlation")
        if corr is not None:
            launches[corr]=x
    allocated=Counter()
    op_time=Counter()
    spans=[]
    copies=Counter()
    kernels=0
    transfers=[]
    names=defaultdict(set)
    for x in gpu:
        launch=launches.get(x.get("args",{}).get("correlation"))
        label="other"
        if x["cat"]=="gpu_memcpy":
            copies[x["name"]]+=x["dur"]
            transfers.append(dict(direction=x["name"],size=x["args"].get("bytes"),
                                  us=x["dur"],inside=bool(launch and inside(launch,solve))))
        if x["cat"]=="kernel":
            kernels+=1
        if launch is not None:
            if not inside(launch,solve):
                label="outside"
            else:
                idx=next((i for i,m in markers.items() if inside(launch,m)),None)
                if idx is not None:
                    op=ops[idx]
                    op_time[idx]+=x["dur"]
                    names[idx].add(x["name"])
                    if op["kind"]=="operator":
                        label="product32" if op["output"]=="torch.float32" else "product64"
                    if op["kind"]=="copy" and op["inputs"][0]!=op["output"]:
                        label="conversion"
                for tag in ("finish","ortho","eigh","monitor","repair","qr","rank"):
                    if tagged(launch,tag):
                        label=tag
        left=max(x["ts"],solve["ts"])
        right=min(x["ts"]+x["dur"],solve["ts"]+solve["dur"])
        if right>left:
            spans.append((left,right,label))
        allocated[label]+=x["dur"]
    product_rows=[dict(op,us=op_time[i],kernels=sorted(names[i]),monitor=tagged(markers[i],"monitor"),
                       finish=tagged(markers[i],"finish")) for i,op in enumerate(ops) if op["kind"]=="operator"]
    if cuda:
        require(kernels and api and calls["launch"] and calls["sync"],"Missing CUDA kernels/runtime/sync")
        require(all(p["us"]>0 for p in product_rows),"Incomplete operator CUDA attribution")
        for direction in ("htod","dtoh"):
            require(any(direction in name.lower() for name in copies),"Missing "+direction+" trace")
    exclusive=partition(spans)
    exclusive["uncovered"]=solve["dur"]-sum(exclusive.values())
    return dict(operator_rows=product_rows,device_exclusive_us=exclusive,transfers=transfers,
                device_summed_us=dict(allocated),transfer_us=dict(copies),kernel_count=kernels,
                host_api_us=dict(host),host_calls=dict(calls),solve_span_us=solve["dur"],
                inclusive_host_us={k:sum(x["dur"] for x in v) for k,v in scopes.items() if not k.startswith("P.op.")})
