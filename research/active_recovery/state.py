"""Pure shape-stable carry and actual geometry witness handling."""
from . import config as c

def initial(xp, shape=()):
    z={k:xp.zeros(shape,xp.int32) for k in c.INTS}
    z.update(positive_used=xp.zeros(shape,xp.float32),
             anchor=xp.zeros(shape+(8,),xp.float32))
    return z

def fields_init(xp):
    z=initial(xp)
    for key,shape in {**c.WITNESS,**c.OUTPUT}.items():
        dtype=xp.int32 if key in c.INT_WITNESS+c.INT_OUTPUT else xp.float32
        z[key]=xp.zeros(shape,dtype)
    return {c.PREFIX+k:v for k,v in z.items()}

def sample_pack(xp,sample):
    loads,rects,xi,_,safe,valid=sample
    return xp.concatenate((loads,rects.reshape((16,)),xi)).astype(xp.float32),safe,valid

def unpack(x):
    return x[...,:2],x[...,2:18].reshape(x.shape[:-1]+(2,8)),x[...,18:20]

def select(xp,mask,a,b):
    while mask.ndim<a.ndim: mask=mask[...,None]
    return xp.where(mask,a,b)

def carry_valid(xp,s):
    ok=xp.ones_like(s['active'],dtype=xp.bool_)
    limits=dict(active=1,age=c.WINDOW-1,chain=c.CHAIN-1,kind=2,motion=5,side=6,
                used=c.CREDIT_CAP,completed=1,stage=3,role=1,sole=3,touch=3,
                transfer_n=2,unsafe=1,stable=c.STABLE-1)
    for k,n in limits.items(): ok=ok&(s[k]>=0)&(s[k]<=n)
    p=s['positive_used']
    ok=ok&xp.isfinite(p)&(p>=0)&(p<=xp.asarray(c.POS_CAP,xp.float32))
    ok=ok&xp.all(xp.isfinite(s['anchor']),axis=-1)
    active=s['active']==1
    ok=ok&xp.where(active,(s['kind']>0)&(s['side']>0)&(s['chain']>=s['age']),
                   (s['age']==0)&(s['chain']==0)&(s['kind']==0)&(s['side']==0)&(s['motion']==0)&(s['stage']==0)&(s['stable']==0))
    stage=s['stage']
    ok=ok&xp.where(stage==0,(s['touch']==0)&(s['transfer_n']==0)&(s['unsafe']==0),
                   xp.where(stage==1,(s['sole']==3)&(s['touch']==0)&(s['transfer_n']==0)&(s['unsafe']==0),
                   xp.where(stage==2,(s['touch']>=1)&(s['touch']<3)&(s['transfer_n']==0)&(s['unsafe']==0),
                            (s['touch']==3))))
    return ok

def exact(xp,a,b):
    z=(a==b)
    if a.dtype.kind=='f': z=z&(xp.signbit(a)==xp.signbit(b))
    return z
