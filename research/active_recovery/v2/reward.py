"""R2 state-risk activation and coupled reward. Pure NumPy/JAX-compatible rows."""
from . import config as c
from .state import initial,carry_valid,select
from .reserve import reference,risks
from ..stepping import step

def transition(xp,old,w,source):
    f=xp.float32;i=xp.int32
    base=source['base'];fresh=initial(xp,base.shape)
    boundary=source['boundary'];event=source['event']
    s={k:select(xp,boundary,fresh[k],old[k]) for k in c.CARRY}
    shift,probe,refgood=reference(xp,w['quat'],source['command'])
    cp,rp,_,_,g0=risks(xp,w['pre_sample'],shift,probe,w['pre_valid'])
    cn,rn,mode,xi,g1=risks(xp,w['post_sample'],shift,probe,w['post_valid'])
    l,a=w['track_l'],w['track_a'];safe=w['safe']==1;tilt=source['tilt']
    valid=carry_valid(xp,old)&refgood&g0&g1&xp.isfinite(base)&xp.isfinite(l)&xp.isfinite(a)&(l>=0)&(l<=1)&(a>=0)&(a<=f(.75))
    valid=valid&((w['safe']==0)|(w['safe']==1))&xp.isfinite(tilt)&(tilt>=0)&(tilt<=180)
    valid=valid&(source['motion']>=0)&(source['motion']<6)&(~source['repeat']|event)&(~event|((source['direction']>=0)&(source['direction']<6)&~source['nominal']))
    shadow_allow=valid&source['coherent']&source['live']&~boundary&~source['terminal']&~source['timeout']
    allow=shadow_allow&~source['nominal']
    active=s['active']==1;age=s['age']+i(1)
    high=xp.where(allow&(cp>=f(c.PERSIST)),xp.minimum(s['high']+i(1),i(2)),i(0))
    trend=xp.clip(cn-cp,f(-.25),f(.25)).astype(f)
    hazard=xp.where(cp>=f(c.HIGH),i(1),xp.where(high==2,i(2),xp.where((cp>=f(c.TREND_RISK))&(s['trend']>=f(c.TREND)),i(3),i(0))))
    shadow_high=xp.where(shadow_allow&(cp>=f(c.PERSIST)),xp.minimum(s['shadow_high']+i(1),i(2)),i(0))
    shadow_hazard=shadow_allow&((cp>=f(c.HIGH))|(shadow_high==2)|((cp>=f(c.TREND_RISK))&(s['shadow_trend']>=f(c.TREND))))
    opened=allow&~active&(s['armed']==1)&(s['opens']<c.MAX_OPEN)&(hazard>0)
    E=allow&active&~event&(age<=c.MAX_AGE)
    def progress(before,after,weight,cap,used):
        q=f(weight)*xp.clip(before-after,f(-.25),f(.25))
        remain=xp.maximum(f(0),f(cap)-used)
        return xp.where(E,xp.where(q>0,xp.where(safe,xp.minimum(q,remain),f(0)),q),f(0)).astype(f)
    S=progress(cp,cn,.004,.05,s['positive_used'])
    unsafe_cost=xp.where(E&~safe,f(-c.UNSAFE_COST),f(0))
    B=progress(rp,rn,c.RESERVE_WEIGHT,c.RESERVE_CAP,s['reserve_used'])
    sc,confirm,Q,P,T=step(xp,s,w['pre_sample'],w['post_sample'],xi,cn,E,safe)
    rho=xp.clip((cp-f(.20))/f(.60),f(0),f(1))
    tau=xp.clip((f(151)-age.astype(f))/f(50),f(0),f(1))
    factor=f(1)-f(c.TRACK_REDUCTION)*rho*tau
    U=xp.where(E,f(c.DT)*(factor-f(1))*(l+a),f(0)).astype(f)
    m1good=E&safe&(mode!=0)&(cn<=f(.35))&(tilt<=f(20))
    m2good=E&safe&(mode!=0)&(cn<=f(.25))&(rn<=f(.65))&(tilt<=f(15))
    n1=xp.where(m1good&(s['m1']==0),s['s1']+i(1),i(0))
    n2=xp.where(m2good&(s['m1']==1)&(s['m2']==0),s['s2']+i(1),i(0))
    hit1=n1==5;hit2=n2==5
    m1=(s['m1']==1)|hit1;m2=(s['m2']==1)|hit2
    pred=(safe,mode!=0,cn<=f(.20),tilt<=f(15),l>=xp.exp(f(-.20**2/.25)),a>=f(.75)*xp.exp(f(-.30**2/.25)))
    good=E;mask=xp.zeros_like(s['sf'])
    for j,p in enumerate(pred):
        good=good&p;mask=mask+i(1<<j)*p.astype(i)
    sf=xp.where(good,s['sf']+i(1),i(0));maxf=xp.maximum(sf,s['maxf'])
    done=good&(age>=10)&(sf>=10)
    H1=xp.where(hit1&(s['paid1']==0),f(c.MILESTONE),f(0))
    H2=xp.where(hit2&(s['paid2']==0),f(c.MILESTONE),f(0))
    Hf=xp.where(done&(s['paidf']==0),f(c.FINAL),f(0))
    keep=allow&active&~done&(age<c.MAX_AGE)
    closed=(old['active']==1)&~keep
    reason=xp.where(boundary,i(1),xp.where(~valid,i(2),xp.where(source['terminal'],i(3),
           xp.where(source['timeout'],i(4),xp.where(source['nominal'],i(5),xp.where(~allow,i(6),xp.where(done,i(7),i(8))))))))
    close_reason=xp.where(closed,reason,i(0))
    # Inactive low-risk arming counts only rows outside active chains.
    low=xp.where(allow&~active&~opened&(cp<=f(c.LOW)),xp.minimum(s['low']+i(1),i(c.ARM)),i(0))
    armed=allow&~active&~opened&((s['armed']==1)|(low>=c.ARM))
    # Passive last actual event association, independently of reward chain.
    shadow_event=allow&event
    event_next=s['event_age']+i(1)
    shadow_keep=allow&~event&(s['event_kind']>0)&(event_next<=100)
    nxt=dict(fresh)
    nxt.update(active=(opened|keep).astype(i),age=xp.where(keep,age,i(0)).astype(i),
        armed=armed.astype(i),low=low.astype(i),high=xp.where(allow&~closed,high,i(0)).astype(i),
        opens=(s['opens']+opened.astype(i)).astype(i),m1=(keep&m1).astype(i),m2=(keep&m2).astype(i),
        s1=xp.where(keep&~m1,n1,i(0)).astype(i),s2=xp.where(keep&~m2,n2,i(0)).astype(i),
        sf=xp.where(keep,sf,i(0)).astype(i),maxf=xp.where(keep,maxf,i(0)).astype(i),
        paid1=((s['paid1']==1)|hit1).astype(i),paid2=((s['paid2']==1)|hit2).astype(i),paidf=((s['paidf']==1)|done).astype(i),
        used=sc['used'],positive_used=xp.minimum(f(.05),s['positive_used']+xp.maximum(S,f(0))).astype(f),
        reserve_used=xp.minimum(f(c.RESERVE_CAP),s['reserve_used']+xp.maximum(B,f(0))).astype(f),
        trend=xp.where(allow&~event&~closed,trend,f(0)).astype(f),
        shadow_high=shadow_high.astype(i),shadow_trend=xp.where(shadow_allow&~event,trend,f(0)).astype(f),
        event_kind=xp.where(shadow_event,xp.where(source['repeat'],i(2),i(1)),xp.where(shadow_keep,s['event_kind'],i(0))).astype(i),
        event_motion=xp.where(shadow_event,source['motion'],xp.where(shadow_keep,s['event_motion'],i(0))).astype(i),
        event_side=xp.where(shadow_event,source['direction']+i(1),xp.where(shadow_keep,s['event_side'],i(0))).astype(i),
        event_age=xp.where(shadow_keep,event_next,i(0)).astype(i))
    for k in c.STEP:
        nxt[k]=select(xp,keep&~event,sc[k],fresh[k])
    pending=(s['stage']>0)|(s['sole']>0)
    new_pending=(sc['stage']>0)|(sc['sole']>0)
    start=xp.where(~pending&new_pending,age,s['step_start'])
    nxt['step_start']=xp.where(keep&~event&new_pending,start,i(0)).astype(i)
    # Step event precedence: confirm, chain/event cancellation, aborted load,
    # sole arm, touchdown, qualified touch. Elapsed from first sole observation.
    step_event=xp.zeros_like(s['stage'])
    for flag,code in (((s['stage']==3)&(s['transfer_n']>0)&(sc['transfer_n']==0),5),
                      ((s['stage']==3)&(sc['transfer_n']>s['transfer_n']),4),
                      ((s['stage']==2)&(sc['stage']==3),3),
                      ((s['stage']==1)&(sc['stage']==2),2),
                      ((s['stage']==0)&(sc['stage']==1),1),
                      (pending&~new_pending,8),
                      ((pending|((old['stage']>0)|(old['sole']>0)))&(event|closed),7),
                      (confirm,6)):
        step_event=xp.where(flag,i(code),step_event)
    trace_start=xp.where(boundary,old['step_start'],start)
    trace_age=xp.where(boundary,old['age']+i(1),age)
    step_elapsed=xp.where((step_event>0)&(trace_start>0),xp.maximum(i(0),trace_age-trace_start+i(1)),i(0))
    close_max=xp.where(boundary,old['maxf'],maxf)
    first_failed=i(0)
    for j,p in reversed(tuple(enumerate(pred))):
        first_failed=xp.where(~p,i(j+1),first_failed)
    interrupt=xp.where((old['sf']>0)&~good,
        xp.where(closed,i(9),xp.where(event,i(8),xp.where(~E,i(7),first_failed))),i(0))
    # Reset physical-episode carry even on boundary; preserve old active in closure witness.
    nxt={k:select(xp,boundary,fresh[k],v) for k,v in nxt.items()}
    values=(S,unsafe_cost,P,T,U,B,H1,H2,Hf)
    acc=xp.zeros_like(base);prev=base;out={}
    for k,v in zip(c.COMPONENTS,values):
        v=v.astype(f);acc=(acc+v).astype(f)
        current=xp.where(E&(acc!=0),base+acc,base).astype(f)
        out[k]=v;out['marginal_'+k]=(current-prev).astype(f);prev=current
    valid=valid&carry_valid(xp,nxt)&xp.isfinite(prev)&xp.isfinite(acc)&(acc>=f(-.010501))&(acc<=f(.081501))
    delivered=xp.where(valid,prev,base).astype(f)
    out.update(eligible=E.astype(i),bad=(~valid).astype(i),open_reason=xp.where(opened,hazard,i(0)).astype(i),
        close_reason=close_reason.astype(i),before_active=old['active'],row_age=xp.where(allow&active,age,i(0)).astype(i),
        hazard=xp.where(allow,hazard,i(0)).astype(i),open_block=xp.where(allow&~active&(hazard>0),xp.where(s['armed']==0,i(1),xp.where(s['opens']>=c.MAX_OPEN,i(2),i(0))),i(0)).astype(i),
        shadow_hazard=shadow_hazard.astype(i),confirmed=confirm.astype(i),phase=(m1.astype(i)+i(2)*m2.astype(i)).astype(i),
        attain=(hit1.astype(i)+i(2)*hit2.astype(i)+i(4)*done.astype(i)).astype(i),mode=mode,
        completion_trace=(mask+i(64)*sf+i(1024)*xp.where(closed,close_max,i(0))+i(16384)*interrupt+i(262144)*m1good.astype(i)+i(524288)*m2good.astype(i)).astype(i),
        step_trace=(i(256)*step_event+step_elapsed).astype(i),risk_pre=cp,risk_post=cn,reserve_pre=rp,reserve_post=rn,
        quality=Q,delivered=delivered)
    return nxt,out
