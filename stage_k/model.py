"""Forecast only from past/current residuals and frozen development costs."""
import math

def forecast(old,new,stride,target,rho,cap):
    if not 0<rho<1 or not all(math.isfinite(x) and x>0 for x in (*old,*new,target)):
        return cap
    return min(cap,max(0,max(math.ceil(math.log(c/target)/(-.5*math.log(rho)-.5*min(0,math.log(c/p)/stride)))
                             for p,c in zip(old,new))))

def extend(cost,old,new,step,target,records=None):
    if step+5>450 or any(min(a,b)<=0 for a,b in zip(old,new)):
        return False
    projected=[c*min(1,c/p) for p,c in zip(old,new)]
    # Use the same cap for both forecasts so clipping cannot create fictitious savings.
    left=900-step-5
    now=forecast(old,new,5,target,cost["rho"],left)
    later=forecast(new,projected,5,target,cost["rho"],left)
    decision=(now-later)*cost["fp64"]>5*cost["mixed"]+cost["monitor"]
    if records is not None:
        records.append(dict(step=step,fp64_now=now,fp64_after_next= later,continue_mixed=decision))
    return decision
