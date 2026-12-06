"""Integrated IARL reward, usable for scalar native rows and vector replay."""
from . import config as c
from .state import initial,carry_valid,select
from .stability import relative,risk
from .stepping import step

def transition(xp,old,w,source):
    f=xp.float32;i=xp.int32
    base=source['base'];shape=base.shape
    fresh=initial(xp,shape)
    boundary=source['boundary'];event=source['event']
    s={k:select(xp,boundary,fresh[k],old[k]) for k in c.CARRY}
    shift,yok=relative(xp,w['quat'],source['command'])
    cp,_,_,g0=risk(xp,w['pre_sample'],shift,w['pre_valid'])
    cn,mode,xi,g1=risk(xp,w['post_sample'],shift,w['post_valid'])
    l,a=w['track_l'],w['track_a'];safe=w['safe']==1
    valid=carry_valid(xp,old)&yok&g0&g1&xp.isfinite(base)&xp.isfinite(l)&xp.isfinite(a)&(l>=0)&(l<=1)&(a>=0)&(a<=f(.75))
    valid=valid&((w['safe']==0)|(w['safe']==1))&xp.isfinite(source['tilt'])&(source['tilt']>=0)&(source['tilt']<=180)
    valid=valid&(~source['repeat']|event)&(~event|((source['direction']>=0)&(source['direction']<6)&~source['nominal']))
    allow=valid&source['coherent']&source['live']&~boundary&~source['terminal']&~source['timeout']&~source['nominal']
    was=s['active']==1
    chain=s['chain']+i(1);age=s['age']+i(1)
    same=source['motion']==s['motion']
    E=allow&was&~event&same&(age<=c.WINDOW)&(chain<=c.CHAIN)
    # Repeat cannot extend an already active chain beyond its cap.
    opened=allow&event&(~was|((chain<c.CHAIN)&same))
    s0=f(c.STABILITY_WEIGHT)*xp.clip(cp-cn,f(-.25),f(.25))
    remaining=xp.maximum(f(0),f(c.POS_CAP)-s['positive_used'])
    S=xp.where(E,xp.where(s0>0,xp.where(safe,xp.minimum(s0,remaining),f(0)),s0),f(0)).astype(f)
    stepcarry,confirm,Q,P,T=step(xp,s,w['pre_sample'],w['post_sample'],xi,cn,E,safe)
    rho=xp.clip((cp-f(.20))/f(.60),f(0),f(1))
    factor=f(1)-f(c.TRACK_REDUCTION)*rho
    U=xp.where(E,f(c.DT)*(factor-f(1))*(l+a),f(0)).astype(f)
    good=E&safe&(mode!=0)&(cn<=f(.20))&(source['tilt']<=f(15))&(l>=xp.exp(f(-.20**2/.25)))&(a>=f(.75)*xp.exp(f(-.30**2/.25)))
    stable=xp.where(good,s['stable']+i(1),i(0))
    done=good&(age>=c.STABLE)&(stable>=c.STABLE)
    H=xp.where(done&(s['completed']==0),f(c.COMPLETE),f(0))
    keep=E&~done&(age<c.WINDOW)&(chain<c.CHAIN)
    nxt=dict(fresh)
    nxt.update(active=(opened|keep).astype(i),age=xp.where(keep,age,i(0)).astype(i),
        chain=xp.where(keep|(opened&was),chain,i(0)).astype(i),
        kind=xp.where(opened,xp.where(source['repeat'],i(2),i(1)),xp.where(keep,s['kind'],i(0))).astype(i),
        side=xp.where(opened,source['direction']+i(1),xp.where(keep,s['side'],i(0))).astype(i),
        motion=xp.where(opened,source['motion'],xp.where(keep,s['motion'],i(0))).astype(i),
        used=stepcarry['used'],completed=((s['completed']>0)|done).astype(i),
        positive_used=xp.minimum(f(c.POS_CAP),s['positive_used']+xp.maximum(S,f(0))).astype(f),
        stable=xp.where(keep,stable,i(0)).astype(i))
    for k in ('stage','role','sole','touch','transfer_n','unsafe','anchor'):
        nxt[k]=select(xp,keep,stepcarry[k],fresh[k])
    values=(S,P.astype(f),T.astype(f),U,H.astype(f))
    # Marginals are B+successive prefix sums, not five independent additions.
    acc=xp.zeros_like(base);prev=base;out={}
    for k,v in zip(c.COMPONENTS,values):
        acc=(acc+v).astype(f)
        current=xp.where(E&(acc!=0),base+acc,base).astype(f)
        out[k]=v;out['marginal_'+k]=(current-prev).astype(f);prev=current
    delivered=prev
    valid=valid&carry_valid(xp,nxt)&xp.isfinite(delivered)&xp.isfinite(acc)&(acc>=f(-.002751))&(acc<=f(.071001))
    bad=~valid
    delivered=xp.where(bad,base,delivered).astype(f)
    out.update(eligible=E.astype(i),bad=bad.astype(i),opened=(opened&~was).astype(i),restarted=(opened&was).astype(i),before_active=old['active'],
        closed=((old['active']==1)&~keep&~(opened&was)).astype(i),confirmed=confirm.astype(i),complete_event=done.astype(i),
        origin_motion=xp.where(E,s['motion'],i(0)).astype(i),origin_kind=xp.where(E,s['kind'],i(0)).astype(i),origin_side=xp.where(E,s['side'],i(0)).astype(i),latest_age=xp.where(E,age,i(0)).astype(i),chain_age=xp.where(E,chain,i(0)).astype(i),risk_pre=cp,risk_post=cn,mode=mode,quality=Q,base=base,delivered=delivered,delta=(delivered-base).astype(f))
    return nxt,out

# Held V1-H-budget candidate; no runtime authorization is implied.
UHP_FIELDS=('uhp_watermark','uhp_credit','uhp_delivered','uhp_valid')

def uhp_fields(xp):
    return dict(uhp_watermark=xp.asarray(0,xp.int32),uhp_credit=xp.asarray(0,xp.float32),
                uhp_delivered=xp.asarray(0,xp.float32),uhp_valid=xp.asarray(False,xp.bool_))

def uhp_row(xp,x,watermark,prev,paid,*,advance=.01):
    """Native scalar or vector row: only replace H, preserve all V1 witnesses.
    Invalid rows preserve V1 reward and are rejected before optimizer update.
    """
    f,i=xp.float32,xp.int32
    v=lambda k:x['iarl_'+k]
    E=v('eligible')==1;safe=v('safe')==1;done=v('complete_event')==1
    boundary=x['h4_boundary']==1;n=v('stable');base=v('base')
    prev=xp.where(boundary,i(0),prev);paid=xp.where(boundary,False,paid)
    valid=(watermark>=0)&(watermark<=10)&(boundary|(((watermark==10)==paid)&(watermark>=prev)))
    valid=valid&(n>=0)&(n<10)&(v('bad')==0)&(~boundary|(~E&~done&(n==0)))
    valid=valid&((n==0)|(E&safe&~done))&(~done|(E&safe&(n==0)))
    m=xp.where(boundary,i(0),watermark);active=E&safe&~paid&~boundary
    novel=xp.where(active&~done,xp.maximum(n-m,i(0)),i(0))
    early=novel.astype(f)*f(advance/10)
    finish=xp.where(active&done,f(.04)-m.astype(f)*f(advance/10),f(0))
    valid=valid&(~(active&done)|(m==9))
    h=(early+finish).astype(f);nxt=xp.where(active&done,i(10),m+novel).astype(i)
    acc=xp.zeros_like(base)
    for k in ('stability','placement','transfer','priority'):
        acc=(acc+v(k)).astype(f)
    acc=(acc+h).astype(f)
    delivered=xp.where(E&(acc!=0),base+acc,base).astype(f)
    valid=valid&xp.isfinite(delivered)&xp.isfinite(h)&((h==0)|(E&safe&~boundary))
    return dict(uhp_watermark=xp.where(valid,nxt,watermark).astype(i),
                uhp_credit=xp.where(valid,h,f(0)).astype(f),
                uhp_delivered=xp.where(valid,delivered,v('delivered')).astype(f),uhp_valid=valid)
