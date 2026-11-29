"""Vectorized form of the existing R12 projected support proxy.
No simulation, no claim of capture viability. Last axis is geometry."""
from . import config as c
from .state import unpack

def distance(xp,xi,rect):
    q=xi-rect[...,:2]
    axes=rect[...,2:6].reshape(rect.shape[:-1]+(2,2))
    d=xp.maximum(xp.abs(xp.sum(axes*q[...,None,:],axis=-1))-rect[...,6:],xp.float32(0))
    return xp.sqrt(xp.sum(d*d,axis=-1)).astype(xp.float32)

def relative(xp,quat,command):
    w,x,y,z=(quat[...,i] for i in range(4))
    psi=xp.arctan2(xp.float32(2)*(w*z+x*y),xp.float32(1)-xp.float32(2)*(y*y+z*z))
    a,b=xp.cos(psi),xp.sin(psi)
    u,v=command[...,0],command[...,1]
    shift=xp.stack((a*u-b*v,b*u+a*v),axis=-1)/xp.sqrt(xp.float32(c.OMEGA2))
    good=xp.all(xp.isfinite(quat),axis=-1)&(xp.abs(xp.sum(quat*quat,axis=-1)-1)<=xp.float32(.001))
    return shift.astype(xp.float32),good&xp.all(xp.isfinite(command),axis=-1)&xp.all(xp.isfinite(shift),axis=-1)

def hull_distance(xp,xi,rects):
    f=xp.float32
    signs=xp.asarray([[-1,-1],[-1,1],[1,-1],[1,1]],f)
    axes=rects[...,2:6].reshape(rects.shape[:-1]+(2,2))
    corners=(rects[...,None,:2]+(signs*rects[...,None,6:])@axes).reshape(xi.shape[:-1]+(8,2))
    inside=xp.ones(xi.shape[:-1],xp.bool_)
    count=xp.zeros(xi.shape[:-1],xp.int32)
    dmin=xp.full(xi.shape[:-1],xp.inf,f)
    # Same 28 unordered pairs and R12 support-line semantics; bounded work.
    for i in range(8):
        for j in range(i+1,8):
            a,b=corners[...,i,:],corners[...,j,:]
            e=b-a; length=xp.sum(e*e,axis=-1); nd=length>f(1e-12)
            diff=corners-a[...,None,:]
            cross=e[...,0,None]*diff[...,1]-e[...,1,None]*diff[...,0]
            pos=xp.all(cross>=f(-1e-6),axis=-1)
            neg=xp.all(cross<=f(1e-6),axis=-1)
            support=nd&(pos^neg)
            q=xi-a
            side=e[...,0]*q[...,1]-e[...,1]*q[...,0]
            inside=inside&(~support|xp.where(pos,side>=f(-1e-6),side<=f(1e-6)))
            t=xp.clip(xp.sum(q*e,axis=-1)/xp.where(nd,length,f(1)),f(0),f(1))
            d=q-t[...,None]*e
            dmin=xp.minimum(dmin,xp.where(support,xp.sqrt(xp.sum(d*d,axis=-1)),f(xp.inf)))
            count=count+support.astype(xp.int32)
    good=(count>=3)&xp.isfinite(dmin)&xp.all(xp.isfinite(corners),axis=(-2,-1))
    return xp.where(inside,f(0),dmin),good

def risk(xp,packed,shift,valid):
    f=xp.float32
    loads,rects,xi=unpack(packed);xi=xi-shift
    loaded=loads>=f(c.LOAD)
    mode=(loaded[...,0].astype(xp.int32)+xp.int32(2)*loaded[...,1].astype(xp.int32)).astype(xp.int32)
    h,hgood=hull_distance(xp,xi,rects)
    dl,dr=(distance(xp,xi,rects[...,i,:]) for i in (0,1))
    d=xp.where(mode==3,h,xp.where(mode==1,dl,xp.where(mode==2,dr,f(0))))
    scale=xp.maximum(d,f(.10));a=d/scale;b=f(.10)/scale
    value=xp.where(mode==0,f(1),a*a/(a*a+b*b)).astype(f)
    good=(valid==1)&xp.all(xp.isfinite(packed),axis=-1)&xp.all(loads>=0,axis=-1)&xp.all(rects[...,6:]>0,axis=(-2,-1))
    axes=rects[...,2:6].reshape(rects.shape[:-1]+(2,2))
    good=good&xp.all(xp.abs(axes@xp.swapaxes(axes,-1,-2)-xp.eye(2,dtype=f))<f(1e-4),axis=(-3,-2,-1))
    good=good&((mode!=3)|hgood)&xp.isfinite(value)&(value>=0)&(value<=1)
    return value,mode,xi,good
