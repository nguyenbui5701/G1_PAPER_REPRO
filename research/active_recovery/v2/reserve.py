"""Three-point support sensitivity; one hull construction per sample.
Uses the V1 support-line and distance arithmetic; no native calls."""
from . import config as c
from ..state import unpack
from ..stability import relative,distance

def reference(xp,quat,command):
    f=xp.float32
    shift,good=relative(xp,quat,command)
    w,x,y,z=(quat[...,j] for j in range(4))
    psi=xp.arctan2(f(2)*(w*z+x*y),f(1)-f(2)*(y*y+z*z))
    probe=xp.stack((-xp.sin(psi),xp.cos(psi)),axis=-1)*(f(c.RESERVE_DV)/xp.sqrt(f(c.OMEGA2)))
    return shift,probe.astype(f),good&xp.all(xp.isfinite(probe),axis=-1)

def hull_three(xp,points,rects):
    f=xp.float32
    signs=xp.asarray([[-1,-1],[-1,1],[1,-1],[1,1]],f)
    axes=rects[...,2:6].reshape(rects.shape[:-1]+(2,2))
    corners=(rects[...,None,:2]+(signs*rects[...,None,6:])@axes).reshape(points.shape[:-2]+(8,2))
    inside=xp.ones(points.shape[:-1],xp.bool_)
    count=xp.zeros(points.shape[:-2],xp.int32)
    dmin=xp.full(points.shape[:-1],xp.inf,f)
    for i in range(8):
        for j in range(i+1,8):
            a,b=corners[...,i,:],corners[...,j,:]
            e=b-a;length=xp.sum(e*e,axis=-1);nd=length>f(1e-12)
            diff=corners-a[...,None,:]
            cross=e[...,0,None]*diff[...,1]-e[...,1,None]*diff[...,0]
            pos=xp.all(cross>=f(-1e-6),axis=-1);neg=xp.all(cross<=f(1e-6),axis=-1)
            support=nd&(pos^neg);q=points-a[...,None,:]
            side=e[...,0,None]*q[...,1]-e[...,1,None]*q[...,0]
            inside=inside&(~support[...,None]|xp.where(pos[...,None],side>=f(-1e-6),side<=f(1e-6)))
            t=xp.clip(xp.sum(q*e[...,None,:],axis=-1)/xp.where(nd,length,f(1))[...,None],f(0),f(1))
            d=q-t[...,None]*e[...,None,:]
            dmin=xp.minimum(dmin,xp.where(support[...,None],xp.sqrt(xp.sum(d*d,axis=-1)),f(xp.inf)))
            count=count+support.astype(xp.int32)
    good=(count>=3)&xp.all(xp.isfinite(dmin),axis=-1)&xp.all(xp.isfinite(corners),axis=(-2,-1))
    return xp.where(inside,f(0),dmin),good

def risks(xp,packed,shift,probe,valid):
    f=xp.float32;i=xp.int32
    loads,rects,xi=unpack(packed);xi=xi-shift
    pts=xp.stack((xi,xi+probe,xi-probe),axis=-2)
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
    return values[...,0],xp.max(values,axis=-1),mode,xi,good
