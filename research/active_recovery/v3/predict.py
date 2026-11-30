"""Causal adjacent-pre prediction, no new physics."""
from . import config as c
from ..state import exact,unpack
from ..v2.reserve import hull_three
from ..stability import distance
def prediction(xp,s,w,source,shift,shadow_allow):
    f=xp.float32
    raw=unpack(w['pre_sample'])[2]
    same=xp.all(exact(xp,source['command'],s['prev_cmd']),axis=-1)
    available=(s['prev_valid']==1)&shadow_allow&~source['event']&(source['clock']==s['prev_clock']+1)&same
    delta=f(c.PRED_TICKS)*(raw-s['prev_pre_xi'])
    norm=xp.sqrt(xp.sum(delta*delta,axis=-1))
    clipped=delta*xp.minimum(f(1),f(c.PRED_CAP)/xp.maximum(norm,f(1e-6)))[...,None]
    clipped=xp.where(available[...,None],clipped,f(0))
    target=(raw-shift+clipped).astype(f)
    valid=xp.all(xp.isfinite(target),axis=-1)&(~available|xp.isfinite(norm))
    reason=xp.where(available,xp.int32(0),xp.where(~shadow_allow,xp.int32(1),
        xp.where(source['event'],xp.int32(2),xp.where(s['prev_valid']==0,xp.int32(3),
        xp.where(source['clock']!=s['prev_clock']+1,xp.int32(4),xp.int32(5))))))
    return available,target,valid,available&(norm>f(c.PRED_CAP)),reason

def pre_risks(xp,packed,shift,probe,target,valid):
    f=xp.float32;i=xp.int32
    loads,rects,xi=unpack(packed);xi=xi-shift
    pts=xp.stack((xi,xi+probe,xi-probe,target),axis=-2)
    loaded=loads>=f(.05);mode=(loaded[...,0].astype(i)+i(2)*loaded[...,1].astype(i)).astype(i)
    h,hgood=hull_three(xp,pts,rects)
    dl,dr=(distance(xp,pts,rects[...,j,None,:]) for j in (0,1))
    md=mode[...,None]
    d=xp.where(md==3,h,xp.where(md==1,dl,xp.where(md==2,dr,f(0))))
    scale=xp.maximum(d,f(.10));a=d/scale;b=f(.10)/scale
    values=xp.where(md==0,f(1),a*a/(a*a+b*b)).astype(f)
    axes=rects[...,2:6].reshape(rects.shape[:-1]+(2,2))
    good=(valid==1)&xp.all(xp.isfinite(packed),axis=-1)&xp.all(loads>=0,axis=-1)&xp.all(rects[...,6:]>0,axis=(-2,-1))
    good=good&xp.all(xp.abs(axes@xp.swapaxes(axes,-1,-2)-xp.eye(2,dtype=f))<f(1e-4),axis=(-3,-2,-1))
    good=good&((mode!=3)|hgood)&xp.all(xp.isfinite(values)&(values>=0)&(values<=1),axis=-1)
    return values[...,0],xp.max(values[...,:3],axis=-1),values[...,3],mode,good
