"""Versioned carry. No runtime imports."""
from . import config as c
from ..state import select,exact,sample_pack,unpack

def initial(xp,shape=()):
    out={k:xp.zeros(shape,c.dtype(xp,k)) for k in c.INTS+c.FLOATS}
    out['anchor']=xp.zeros(shape+(8,),xp.float32)
    return out

def fields_init(xp):
    z=initial(xp)
    z.update({k:xp.zeros(c.tail(k),c.dtype(xp,k)) for k in (*c.WITNESS,*c.OUTPUT)})
    return {c.PREFIX+k:v for k,v in z.items()}

def carry_valid(xp,s):
    f=xp.float32
    limits=dict(active=1,age=149,armed=1,low=10,high=2,opens=2,m1=1,m2=1,
                s1=4,s2=4,sf=9,maxf=9,paid1=1,paid2=1,paidf=1,used=2,
                stage=3,role=1,sole=3,touch=3,transfer_n=2,unsafe=1,
                event_kind=2,event_motion=5,event_side=6,event_age=100,shadow_high=2,step_start=149)
    ok=xp.ones_like(s['active'],dtype=xp.bool_)
    for k,n in limits.items():
        ok=ok&(s[k]>=0)&(s[k]<=n)
    for k,lo,hi in (('positive_used',0,.05),('reserve_used',0,.03),('trend',-.25,.25),('shadow_trend',-.25,.25)):
        q=s[k];ok=ok&xp.isfinite(q)&(q>=f(lo))&(q<=f(hi))
    active=s['active']==1;stage=s['stage'];event=s['event_kind']>0
    ok=ok&xp.all(xp.isfinite(s['anchor']),axis=-1)&(s['m2']<=s['m1'])&(s['paid2']<=s['paid1'])
    ok=ok&xp.where(active,(s['opens']>0)&(s['armed']==0)&(s['low']==0),
                   (s['age']==0)&(s['stage']==0)&(s['sole']==0)&(s['s1']==0)&(s['s2']==0)&(s['sf']==0)&(s['maxf']==0)&(s['m1']==0)&(s['m2']==0)&(s['step_start']==0))
    ok=ok&xp.where(event,s['event_side']>0,(s['event_side']==0)&(s['event_motion']==0)&(s['event_age']==0))
    ok=ok&xp.where(stage==0,(s['touch']==0)&(s['transfer_n']==0)&(s['unsafe']==0),
                   xp.where(stage==1,(s['sole']==3)&(s['touch']==0)&(s['transfer_n']==0)&(s['unsafe']==0),
                   xp.where(stage==2,(s['touch']>=1)&(s['touch']<3)&(s['transfer_n']==0)&(s['unsafe']==0),
                            s['touch']==3)))
    ok=ok&((s['m1']==0)|(s['s1']==0))&((s['m2']==0)|(s['s2']==0))&(s['sf']<=s['maxf'])
    pending=(stage>0)|(s['sole']>0)
    ok=ok&((s['step_start']>0)==pending)&(s['step_start']<=s['age'])&((s['m1']==0)|(s['paid1']==1))&((s['m2']==0)|(s['paid2']==1))
    ok=ok&((s['s2']==0)|(s['m1']==1))
    return ok
