"""Causal support qualification and one-shot credit; no hardcoded gait."""
from . import config as c
from .state import unpack,select
from .stability import distance

def leg(xp,values,role):
    return select(xp,role==0,values[...,0,:],values[...,1,:])

def step(xp,s,pre,post,xi,risk,eligible,safe):
    f=xp.float32;i=xp.int32
    _,pr,_=unpack(pre);loads,rects,_=unpack(post)
    stage=s['stage'];role=s['role'];other=i(1)-role
    old=xp.where(role==0,loads[...,0],loads[...,1])
    new=xp.where(role==0,loads[...,1],loads[...,0])
    sole0=(loads[...,0]>=f(c.LOAD))&(loads[...,1]<f(c.LOAD))
    sole1=(loads[...,1]>=f(c.LOAD))&(loads[...,0]<f(c.LOAD))
    sole=sole0|sole1; sr=xp.where(sole0,i(0),i(1))
    available=eligible&(s['used']<c.CREDIT_CAP)
    seek=available&(stage==0)
    nsole=xp.where(seek&sole,xp.where((s['sole']>0)&(sr==role),s['sole']+i(1),i(1)),i(0))
    arm=seek&(nsole>=c.CONFIRM)
    waiting=available&(stage==1)
    onset=waiting&(old>=f(c.LOAD))&(new>=f(c.LOAD))
    wait=waiting&(old>=f(c.LOAD))&(new<f(c.LOAD))
    touching=available&(stage==2)&(new>=f(c.LOAD))
    tn=xp.where(onset,i(1),xp.where(touching,s['touch']+i(1),i(0)))
    touched=touching&(tn==c.CONFIRM)
    transfer=available&(stage==3)&(new>=f(c.LOAD))
    frac=new/xp.maximum(old+new,f(1e-6))
    move=leg(xp,rects,other)[...,:2]-leg(xp,pr,other)[...,:2]
    qualify=transfer&(new>=f(c.ACCEPT_LOAD))&(frac>=f(c.ACCEPT_SHARE))&(xp.sqrt(xp.sum(move*move,axis=-1))<=f(c.SLIP))
    # A physical confirmation consumes the slot even if safety failed in its
    # three-row load-acceptance run; positive reward requires all three safe.
    fn=xp.where(qualify,s['transfer_n']+i(1),i(0))
    unsafe=qualify&((s['unsafe']>0)|~safe)
    confirm=qualify&(fn==c.CONFIRM)
    anchor=select(xp,onset,leg(xp,rects,role),s['anchor'])
    q=xp.clip((distance(xp,xi,anchor)-distance(xp,xi,leg(xp,rects,other)))/f(.10),f(0),f(1))*(f(1)-risk)
    quality=xp.where(confirm&~unsafe&safe,q,f(0)).astype(f)
    nextstage=xp.where(arm|wait,i(1),xp.where(onset|(touching&~touched),i(2),
                  xp.where(touched|(transfer&~confirm),i(3),i(0))))
    nr=xp.where(seek&sole,sr,role)
    nextsole=xp.where(nextstage==1,i(3),xp.where(seek&sole&~arm,nsole,i(0)))
    nt=xp.where(nextstage==2,tn,xp.where(nextstage==3,i(3),i(0)))
    nf=xp.where(nextstage==3,fn,i(0))
    # Lost load aborts pending step; poor load share/slip breaks run, not
    # touchdown. A fresh swing is required after confirmation/cancellation.
    return dict(stage=nextstage.astype(i),role=xp.where((nextstage>0)|(nextsole>0),nr,i(0)).astype(i),
        sole=nextsole.astype(i),touch=nt.astype(i),transfer_n=nf.astype(i),
        unsafe=(unsafe&(nextstage==3)).astype(i),
        anchor=select(xp,nextstage>=2,anchor,xp.zeros_like(anchor)),
        used=(s['used']+confirm.astype(i)).astype(i)),confirm,quality,f(c.STEP_WEIGHT)*quality,f(c.TRANSFER_WEIGHT)*quality*xp.clip(frac,f(0),f(1))
