"""M39-R2 held V3 transition. Detailed output is transient replay only."""
from . import config as c
from .state import initial,carry_valid,select
from ..v2.reserve import reference,risks
from ..stepping import step,leg
from ..state import unpack
from ..stability import distance
from .predict import prediction,pre_risks

def transition(xp,old,w,source):
    f=xp.float32;i=xp.int32
    base=source['base'];fresh=initial(xp,base.shape)
    boundary=source['boundary'];event=source['event']
    s={k:select(xp,boundary,fresh[k],old[k]) for k in c.CARRY}
    shift,probe,refgood=reference(xp,w['quat'],source['command'])
    cn,rn,mode,xi,g1=risks(xp,w['post_sample'],shift,probe,w['post_valid'])
    l,a=w['track_l'],w['track_a'];safe=w['safe']==1;tilt=source['tilt']
    valid=carry_valid(xp,old)&refgood&g1&xp.isfinite(base)&xp.isfinite(l)&xp.isfinite(a)&(l>=0)&(l<=1)&(a>=0)&(a<=f(.75))
    valid=valid&((w['safe']==0)|(w['safe']==1))&xp.isfinite(tilt)&(tilt>=0)&(tilt<=180)
    valid=valid&(source['motion']>=0)&(source['motion']<6)&(~source['repeat']|event)&(~event|((source['direction']>=0)&(source['direction']<6)&~source['nominal']))
    shadow_allow=valid&source['coherent']&source['live']&~boundary&~source['terminal']&~source['timeout']
    for k in ('pre_foot_z','post_foot_z'):
        valid=valid&xp.all(xp.isfinite(w[k]),axis=-1)
    for k in ('pre_root_z','post_root_z','pre_root_ang_norm','post_root_ang_norm'):
        valid=valid&xp.isfinite(w[k])
    valid=valid&(w['pre_root_ang_norm']>=0)&(w['post_root_ang_norm']>=0)
    shadow_allow=shadow_allow&valid
    available,target,predgood,predclip,pred_reason=prediction(xp,s,w,source,shift,shadow_allow)
    cp,rp,ch,pre_mode,g0=pre_risks(xp,w['pre_sample'],shift,probe,target,w['pre_valid'])
    valid=valid&predgood&g0
    ch=xp.where(available,ch,cp).astype(f)
    shadow_allow=shadow_allow&valid
    allow=shadow_allow&~source['nominal']
    pc=available&(cp>=f(c.PRED_CURRENT))&(ch>=f(c.PRED_RISK))
    # A continuity gap cannot inherit a predictive streak.
    ph=xp.where(allow&pc,xp.minimum(s['pred_high']+i(1),i(2)),i(0))
    sph=xp.where(shadow_allow&pc,xp.minimum(s['shadow_pred_high']+i(1),i(2)),i(0))
    active=s['active']==1;age=s['age']+i(1)
    high=xp.where(allow&(cp>=f(c.PERSIST)),xp.minimum(s['high']+i(1),i(2)),i(0))
    trend=xp.clip(cn-cp,f(-.25),f(.25)).astype(f)
    hazard=xp.where(cp>=f(c.HIGH),i(1),xp.where(high==2,i(2),xp.where((cp>=f(c.TREND_RISK))&(s['trend']>=f(c.TREND)),i(3),i(0))))
    hazard=xp.where((hazard==0)&(ph==2),i(4),hazard)
    shadow_high=xp.where(shadow_allow&(cp>=f(c.PERSIST)),xp.minimum(s['shadow_high']+i(1),i(2)),i(0))
    shadow_hazard=shadow_allow&((cp>=f(c.HIGH))|(shadow_high==2)|((cp>=f(c.TREND_RISK))&(s['shadow_trend']>=f(c.TREND)))|(sph==2))
    opened=allow&~active&(s['armed']==1)&(s['opens']<c.MAX_OPEN)&(hazard>0)
    E=allow&active&~event&(age<=c.MAX_AGE)
    def progress(before,after,weight,cap,used):
        q=f(weight)*xp.clip(before-after,f(-.25),f(.25))
        remain=xp.maximum(f(0),f(cap)-used)
        return xp.where(E,xp.where(q>0,xp.where(safe,xp.minimum(q,remain),f(0)),q),f(0)).astype(f)
    ordinary_s=progress(cp,cn,.004,.05,s['positive_used'])
    ordinary_b=progress(rp,rn,c.RESERVE_WEIGHT,c.RESERVE_CAP,s['reserve_used'])
    unsafe_cost=xp.where(E&~safe,f(-c.UNSAFE_COST),f(0))
    sc,confirm,Q1,_,_=step(xp,s,w['pre_sample'],w['post_sample'],xi,cn,E,safe)
    pending=(s['stage']>0)|(s['sole']>0)
    proposed=(sc['stage']>0)|(sc['sole']>0)
    start=E&~pending&proposed
    elapsed=xp.where(pending,age-s['step_start']+i(1),xp.where(start,i(1),i(0)))
    roleflip=E&pending&~confirm&proposed&(sc['role']!=s['role'])
    lost=E&pending&~confirm&~proposed
    expired=E&pending&~confirm&~roleflip&~lost&(elapsed>=c.STEP_MAX)
    unsafe_all=(s['cycle_unsafe']==1)|~safe
    safe_confirm=confirm&~unsafe_all
    bad_confirm=confirm&unsafe_all
    abort=roleflip|lost|expired|bad_confirm
    X=xp.where(abort,f(-c.ABORT_COST),f(0)).astype(f)
    end_c,end_q,_,_,endgood=risks(xp,w['post_sample'],s['cycle_shift'],s['cycle_probe'],w['post_valid'])
    valid=valid&(~confirm|endgood)&(~confirm|pending)&(~confirm|(elapsed<=c.STEP_MAX))
    loads,rects,_=unpack(w['post_sample'])
    other=i(1)-s['role']
    new=leg(xp,rects,other)
    g=xp.clip(f(1)-distance(xp,s['cycle_target'],new)/f(c.TARGET_SCALE),f(0),f(1))
    Q=xp.where(safe_confirm,Q1*g,f(0)).astype(f)
    new_load=xp.where(other==0,loads[...,0],loads[...,1])
    share=xp.clip(new_load/xp.maximum(xp.sum(loads,axis=-1),f(1e-6)),f(0),f(1))
    P=f(.01)*Q;T=f(.02)*Q*share
    cycle_s=progress(s['cycle_c0'],end_c,.004,.05,s['positive_used'])
    cycle_b=progress(s['cycle_q0'],end_q,c.RESERVE_WEIGHT,c.RESERVE_CAP,s['reserve_used'])
    S=xp.where(safe_confirm,cycle_s,xp.where(pending|start,f(0),ordinary_s)).astype(f)
    B=xp.where(safe_confirm,cycle_b,xp.where(pending|start,f(0),ordinary_b)).astype(f)
    r=xp.where(pending&available,xp.maximum(cp,ch),cp)
    rho=xp.clip((r-f(.20))/f(.60),f(0),f(1))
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
    step_keep=keep&~event&~abort&proposed&~confirm
    for k in c.STEP:
        nxt[k]=select(xp,step_keep,sc[k],fresh[k])
    new_pending=step_keep
    start_age=xp.where(start,age,s['step_start'])
    nxt['step_start']=xp.where(step_keep,start_age,i(0)).astype(i)
    for k,val in (('cycle_shift',shift),('cycle_probe',probe),('cycle_target',target),('cycle_c0',cp),('cycle_q0',rp)):
        nxt[k]=select(xp,step_keep,select(xp,start,val,s[k]),fresh[k])
    nxt['cycle_unsafe']=(step_keep&unsafe_all).astype(i)
    prevkeep=shadow_allow&~event
    nxt.update(prev_valid=prevkeep.astype(i),prev_clock=xp.where(prevkeep,source['clock'],i(0)).astype(i),
        prev_pre_xi=select(xp,prevkeep,unpack(w['pre_sample'])[2],fresh['prev_pre_xi']),
        prev_cmd=select(xp,prevkeep,source['command'],fresh['prev_cmd']),
        pred_high=xp.where(allow&~closed,ph,i(0)).astype(i),shadow_pred_high=sph.astype(i))
    was_pending=(old['stage']>0)|(old['sole']>0)
    canceled=(was_pending|start)&~new_pending&~confirm&~abort
    cycle_code=xp.where(confirm,xp.where(safe_confirm,i(3),i(4)),
        xp.where(abort,xp.where(roleflip,i(5),xp.where(lost,i(6),i(7))),
        xp.where(canceled,xp.where(event,i(8),i(9)),xp.where(new_pending,xp.where(start,i(1),i(2)),i(0))))).astype(i)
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
    trace_start=xp.where(boundary,old['step_start'],start_age)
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
    values=(S,unsafe_cost,P,T,U,B,X,H1,H2,Hf)
    acc=xp.zeros_like(base);prev=base;out={}
    for k,v in zip(c.COMPONENTS,values):
        v=v.astype(f);acc=(acc+v).astype(f)
        current=xp.where(E&(acc!=0),base+acc,base).astype(f)
        out[k]=v;out['marginal_'+k]=(current-prev).astype(f);prev=current
    for k in c.COMPONENTS:
        v=out[k];m=out['marginal_'+k]
        valid=valid&xp.isfinite(v)&xp.isfinite(m)&((m==0)|((v!=0)&(xp.signbit(m)==xp.signbit(v))))&(~(m>0)|safe)
    valid=valid&carry_valid(xp,nxt)&xp.isfinite(prev)&xp.isfinite(acc)&(acc>=f(-.008001))&(acc<=f(.081501))
    delivered=xp.where(valid,prev,base).astype(f)
    out.update(eligible=E.astype(i),bad=(~valid).astype(i),open_reason=xp.where(opened,hazard,i(0)).astype(i),
        close_reason=close_reason.astype(i),before_active=old['active'],row_age=xp.where(allow&active,age,i(0)).astype(i),
        hazard=xp.where(allow,hazard,i(0)).astype(i),open_block=xp.where(allow&~active&(hazard>0),xp.where(s['armed']==0,i(1),xp.where(s['opens']>=c.MAX_OPEN,i(2),i(0))),i(0)).astype(i),
        shadow_hazard=shadow_hazard.astype(i),confirmed=confirm.astype(i),phase=(m1.astype(i)+i(2)*m2.astype(i)).astype(i),
        attain=(hit1.astype(i)+i(2)*hit2.astype(i)+i(4)*done.astype(i)).astype(i),mode=mode,
        completion_trace=(mask+i(64)*sf+i(1024)*xp.where(closed,close_max,i(0))+i(16384)*interrupt+i(262144)*m1good.astype(i)+i(524288)*m2good.astype(i)).astype(i),
        step_trace=(i(256)*step_event+step_elapsed).astype(i),risk_pre=cp,risk_post=cn,reserve_pre=rp,reserve_post=rn,
        quality=Q,delivered=delivered)
    # Persist only c.OUTPUT; all other quantities are replay-derived.
    pred_trace=(available.astype(i)+i(2)*pc.astype(i)+i(4)*(ph==2).astype(i)+
        i(8)*(sph==2).astype(i)+i(16)*shadow_hazard.astype(i)+i(32)*(allow&(hazard==4)).astype(i))
    _,pre_rect,_=unpack(w['pre_sample']);_,post_rect,_=unpack(w['post_sample'])
    def sep(rect,z):
        return xp.concatenate((rect[...,0,:2]-rect[...,1,:2],(z[...,0]-z[...,1])[...,None]),axis=-1)
    dv0=sep(pre_rect,w['pre_foot_z']);dv1=sep(post_rect,w['post_foot_z'])
    norm=lambda v:xp.sqrt(xp.sum(v*v,axis=-1))
    d0=norm(dv0);d1=norm(dv1);speed=norm(dv1-dv0)/f(c.DT)
    out.update(cycle_code=cycle_code,pred_trace=pred_trace,pred_available=available,pred_condition=pc,pred_clipped=predclip,
        pred_risk=ch,pred_reason=pred_reason,pre_mode=pre_mode,cycle_start=start,cycle_before=was_pending,cycle_after=new_pending&~boundary,
        cycle_confirm_safe=safe_confirm,cycle_confirm_unsafe=bad_confirm,cycle_abort=abort,cycle_cancel=canceled,
        cycle_elapsed=xp.where(boundary&was_pending,old['age']-old['step_start']+i(2),elapsed),cycle_c0=s['cycle_c0'],cycle_q0=s['cycle_q0'],cycle_cend=end_c,cycle_qend=end_q,
        q1=Q1,target_factor=g,load_share=share,new_load=new_load,
        step_phase=xp.where(pending,xp.where(s['stage']==0,i(1),s['stage']+i(1)),
            xp.where(start,i(1),xp.where(good,i(5),i(0)))).astype(i),
        ordinary_s=ordinary_s,ordinary_b=ordinary_b,foot_dist_pre=d0,foot_dist_post=d1,foot_rel_speed=speed)
    shadowgood=xp.isfinite(d0)&xp.isfinite(d1)&xp.isfinite(speed)
    valid=valid&shadowgood
    out['bad']=(~valid).astype(i);out['delivered']=xp.where(valid,out['delivered'],base).astype(f)
    return nxt,out
