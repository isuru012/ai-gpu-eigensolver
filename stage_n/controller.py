"""Immutable reservations, controlled release, and holdout gating for Stage N."""
from pathlib import Path
from time import monotonic

from stage_k.common import digest, inventory, read, require, save
from stage_n import design as d


def batch(ctx, identifier, split, fixture, policy, fit, verify):
    path=ctx.root/"batches"/identifier
    source=ctx.root/split/fixture
    meta=read(source/"meta.json")
    pin=ctx.spec[split][fixture]
    require(digest(source/"manifest.json")==pin and
            read(source/"manifest.json")==inventory(source,("manifest.json",)), "Input fixture drift")
    mode,code=d.render(policy,meta,ctx.cost,fit)
    from hashlib import sha256
    job=dict(id=identifier,split=split,fixture=fixture,fixture_pin=pin,policy=policy,
             solver=sha256(code).hexdigest(),mode=mode,fit=fit)
    if path.exists():
        require(read(path/"reservation.json")==job,"Changed batch reservation")
        if (path/"manifest.json").exists():
            require(read(path/"manifest.json")==inventory(path,("manifest.json",)),"Changed batch")
            result=read(path/"result.json")
            if verify and result["state"]!="UNSCORED_INTERRUPTED":
                require(ctx.validate(path,source,policy,fit,result["rows"])==result["rows"],
                        "Independent batch replay differs")
            ctx.batches.add(identifier)
            return result["rows"]
        require(not verify and (path/"exit.json").exists(),
                "Open GPU reservation. Preserve it and run supervised Recovery.")
    else:
        if paused(ctx):
            raise InterruptedError("Pause at batch boundary")
        require(not verify,"Missing GPU reservation")
        path.mkdir()
        save(path/"reservation.json",job)
        print(f"  dispatch {identifier}; {len(ctx.batches)*3}/{d.CALL_LIMIT} call slots closed",flush=True)
        try:
            ctx.collect(path,source,policy,fit)
        except Exception as exc:
            save(path/"failure.json",dict(category=type(exc).__name__))
            raise
    if (path/"result.json").exists():
        old=read(path/"result.json")
        require(ctx.validate(path,source,policy,fit,old["rows"])==old["rows"],"Interrupted batch result drift")
    else:
        save(path/"result.json",dict(state=read(path/"exit.json")["state"],
            rows=ctx.validate(path,source,policy,fit)))
    save(path/"manifest.json",inventory(path,("manifest.json",)))
    ctx.batches.add(identifier)
    return read(path/"result.json")["rows"]


def fit_controls(controls):
    pools={}
    for name,cell in controls.items():
        family=cell["family"]
        existing=pools.setdefault(family,dict(enter_mixed=True,finish17=0,baseline=0))
        m,f=cell["M0"],cell["F17"]
        mt,ft=d.valid_time(m),d.valid_time(f)
        entered=(mt is not None and ft is not None and ft<mt and
                 all(r.get("steps_mixed")==17 for r in f if r["call"]>0))
        existing["enter_mixed"] &= entered
        existing["finish17"]=max(existing["finish17"],*(r.get("steps64",0) for r in f))
        existing["baseline"]=max(existing["baseline"],*(r.get("iterations",0) for r in m))
    return pools


def paused(ctx):
    return not ctx.verifying and (ctx.root/"PAUSE").exists()


def slot(ctx,job,history,fit,verify):
    identifier=f"b{job['block']}-r{job['round']}-{job['arm']}"
    path=ctx.root/"slots"/identifier
    request=dict(job=job,history=history,
        initial=ctx.initial[job["block"]],menu=list(d.MENU))
    if path.exists():
        require(read(path/"reservation.json")==request,"Changed proposal reservation")
    else:
        if paused(ctx):
            raise InterruptedError("Pause at slot boundary")
        require(not verify,"Missing proposal slot")
        path.mkdir()
        save(path/"reservation.json",request)
        if job["arm"]=="deterministic":
            raw=ctx.spec["deterministic"][job["round"]-1]
            answer=dict(raw='{"id":"'+raw+'"}',status="RECEIVED",seconds=0,usage=None)
        else:
            answer=ctx.propose(path,job,request)
        save(path/"proposal.json",answer)
    if not (path/"proposal.json").exists():
        require(not verify,"Interrupted unsealed proposal")
        save(path/"proposal.json",dict(raw=None,status="INTERRUPTED_PROPOSAL",seconds=None,usage=None))
    answer=read(path/"proposal.json")
    if answer.get("evidence") is not None:
        inbox=ctx.root/"proposals"/path.name
        require(digest(inbox/"manifest.json")==answer["evidence"] and
                read(inbox/"manifest.json")==inventory(inbox,("manifest.json",)),"Proposal evidence changed")
    label=None
    status=answer["status"]
    rows={}
    if status=="RECEIVED":
        try:
            label=d.parse(answer["raw"])
        except (ValueError,TypeError) as error:
            status="INVALID_CONFIGURATION" if str(error)=="invalid_configuration" else "MALFORMED_RESPONSE"
        else:
            if label in ctx.seen[job["block"],job["arm"]]:
                status="DUPLICATE"
            else:
                for r in d.DEV[job["block"]-1]:
                    name=r[0]
                    rows[name]=batch(ctx,identifier+"-"+name,"development",name,label,fit,verify)
                status="ATTEMPTED"
    result=dict(**job,status=status,policy=label,evaluations=rows,inference=answer)
    if (path/"manifest.json").exists():
        require(read(path/"manifest.json")==inventory(path,("manifest.json",)),"Changed slot")
    if (path/"result.json").exists():
        require(read(path/"result.json")==result,"Stage N replay drift")
    else:
        require(not verify,"Missing slot result")
        save(path/"result.json",result)
    if not (path/"manifest.json").exists():
        require(not verify,"Unsealed slot")
        save(path/"manifest.json",inventory(path,("manifest.json",)))
    if label is not None:
        ctx.seen[job["block"],job["arm"]].add(label)
    return result


def execute(ctx,verify=False):
    from stage_k.lock import lock
    from collections import defaultdict
    ctx.verifying=verify
    started=monotonic()
    root=ctx.root
    with lock(root/".lock"):
        reg=dict(design=digest(root/"design.json"),path=str(root))
        if not (root/"registration.json").exists():
            require(not verify,"Missing execution registration")
            save(root/"registration.json",reg)
        require(read(root/"registration.json")==reg,"Execution registration changed")
        require(not (root/"holdout").exists() or (root/"nominations.json").is_file(),
                "Holdout already materialized before nominations")
        for name in ("batches","slots"):
            (root/name).mkdir(exist_ok=True)
        ctx.batches=set()
        ctx.initial={}
        ctx.seen=defaultdict(set)
        histories=defaultdict(list)
        candidates=defaultdict(list)
        references={}
        block_fit={}
        global_controls={}
        completed=0
        timed_slots=0
        for block,recipes in enumerate(d.DEV,1):
            controls={}
            for recipe in recipes:
                name,family=recipe[:2]
                controls[name]={"family":family}
                for method in d.CONTROLS[:-1]:
                    controls[name][method]=batch(ctx,f"dev{block}-{name}-{method}","development",name,method,{},verify)
            fitted=fit_controls(controls)
            block_fit[block]=fitted
            for recipe in recipes:
                name=recipe[0]
                controls[name]["R"]=batch(ctx,f"dev{block}-{name}-R","development",name,"R",fitted,verify)
            global_controls.update(controls)
            references[block]={name:d.valid_time(rows["M0"]) for name,rows in controls.items()}
            # Initial clocks and execution states only, identical in both AI arms.
            ctx.initial[block]=[d.packet("runtime_only",dict(policy=method,status="ATTEMPTED",
                evaluations={k:v[method] for k,v in controls.items()})) for method in d.CONTROLS]
            for round_id in range(1,9):
                round_records=[]
                for job in (j for j in d.schedule() if j["block"]==block and j["round"]==round_id):
                    key=(block,job["arm"])
                    reserved=(root/"slots"/f"b{block}-r{round_id}-{job['arm']}"/"manifest.json").exists()
                    estimate=(monotonic()-started)/timed_slots*(72-completed) if timed_slots else None
                    eta=f" | search ETA ~{estimate/60:.1f}m" if estimate is not None else ""
                    print(f"[Stage N] block {block}/3 round {round_id}/8 {job['arm']} slots {completed}/72 "
                          f"| elapsed {monotonic()-started:.0f}s{eta}",flush=True)
                    r=slot(ctx,job,histories[key],fitted,verify)
                    round_records.append((key,r))
                    candidates[key].append(r)
                    completed+=1
                    timed_slots+=not reserved
                for key,r in round_records:
                    histories[key].append(dict(round=round_id,**d.packet(key[1],r)))
        expected={f"b{j['block']}-r{j['round']}-{j['arm']}" for j in d.schedule()}
        require({f.name for f in (root/"slots").iterdir()}==expected,"Slot coverage")
        nominations={f"b{b}-{a}":d.nominate(candidates[b,a],references[b]) for b in range(1,4) for a in d.ARMS}
        freeze=dict(design=reg["design"],nominees=nominations,
            slots={name:digest(root/"slots"/name/"manifest.json") for name in sorted(expected)},
            block_fit=block_fit, pooled_fit=fit_controls(global_controls))
        # JSON controls store integer keys as strings.
        import json
        freeze=json.loads(json.dumps(freeze))
        path=root/"nominations.json"
        if not path.exists():
            require(not verify,"Missing nomination freeze")
            save(path,freeze)
        require(read(path)==freeze,"Independent nomination replay differs")
        ctx.open_holdout(freeze)
        finals={}
        for i, recipe in enumerate(d.HOLDOUT):
            name=recipe[0]
            entries=[(f"control-{method}",method,freeze["pooled_fit"] if method=="R" else {}) for method in d.CONTROLS]
            entries.extend((k,v["policy"],freeze["block_fit"][k[1]]) for k,v in nominations.items())
            rotated=entries[i:]+entries[:i]
            for identity,method,fitted in rotated:
                finals[f"{name}:{identity}"]=batch(ctx,f"final-{name}-{identity}","holdout",name,method,fitted,verify)
        require({p.name for p in (root/"batches").iterdir()}==ctx.batches,"Unregistered batch directories")
        summary=dict(closed_slots=completed,closed_batches=len(ctx.batches),reserved_gpu_slots=3*len(ctx.batches),
                     nominations=nominations,final=finals)
        if (root/"summary.json").exists():
            require(read(root/"summary.json")==summary,"Final summary differs")
        else:
            require(not verify,"Missing final summary")
            save(root/"summary.json",summary)
        return summary



