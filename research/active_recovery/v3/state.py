"""Bounded V3 carry; V2 invariants preserved."""
from . import config as c
from ..v2.state import carry_valid as v2_valid
from ..state import select,exact,sample_pack,unpack
def initial(xp,shape=()):
    z={k:xp.zeros(shape,c.dtype(xp,k)) for k in c.INTS+c.FLOATS}
    z.update({k:xp.zeros(shape+tail,xp.float32) for k,tail in c.VECTORS.items()})
    return z
def fields_init(xp):
    z=initial(xp)
    z.update({k:xp.zeros(c.tail(k),c.dtype(xp,k)) for k in (*c.WITNESS,*c.OUTPUT)})
    return {c.PREFIX+k:v for k,v in z.items()}
def carry_valid(xp,s):
    ok=v2_valid(xp,s)
    pending=(s['stage']>0)|(s['sole']>0)
    prev=s['prev_valid']==1
    for k,n in (('prev_valid',1),('prev_clock',499),('pred_high',2),('shadow_pred_high',2),('cycle_unsafe',1)):
        ok=ok&(s[k]>=0)&(s[k]<=n)
    for k in ('cycle_c0','cycle_q0'):
        v=s[k];ok=ok&xp.isfinite(v)&(v>=0)&(v<=1)&(pending|(v==0))
    for k in ('cycle_shift','cycle_probe','cycle_target'):
        v=s[k];ok=ok&xp.all(xp.isfinite(v),axis=-1)&(pending|xp.all(v==0,axis=-1))
    for k in ('prev_pre_xi','prev_cmd'):
        v=s[k];ok=ok&xp.all(xp.isfinite(v),axis=-1)&(prev|xp.all(v==0,axis=-1))
    elapsed=s['age']-s['step_start']+1
    return ok&(prev|(s['prev_clock']==0))&(pending|(s['cycle_unsafe']==0))&(~pending|((elapsed>=1)&(elapsed<30)))
