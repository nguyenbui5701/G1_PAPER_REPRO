"""Held actual-transition guard and compact curriculum ledger; no dispatch."""
from functools import lru_cache
from pathlib import Path
try:
    from . import hard30_extended as e
except ImportError:
    import hard30_extended as e

PRE = tuple('ext_pre_'+k for k in e.CARRY)
POST = tuple('ext_post_'+k for k in e.CARRY)
ROWS = tuple('ext_row_'+k for k in e.WITNESS)
INT_FIELDS = PRE+POST+ROWS+('ext_gap','ext_draw_direction','ext_risk_valid_row')
FIELDS = INT_FIELDS+('ext_risk_row',)
CELLS = tuple((p,m) for p,ms in e.MOTIONS.items() for m in ms)
ORDINALS = ('assigned','executed','closed')
COUNTS = tuple(f'{k}_{i}' for k in ORDINALS for i in (1,2,3))+('success','failed','censored','censored_exposed','failed_final','censored_final')


def init_fields(xp):
    return {k:xp.asarray(-1 if k=='ext_row_actual_direction' else 0,xp.int32 if k in INT_FIELDS else xp.float32) for k in FIELDS}


def flatten(xp,pre,post,row,gap,direction,risk,risk_valid):
    return {**{'ext_pre_'+k:xp.asarray(pre[k],xp.int32) for k in e.CARRY},
            **{'ext_post_'+k:xp.asarray(post[k],xp.int32) for k in e.CARRY},
            **{'ext_row_'+k:xp.asarray(row[k],xp.int32) for k in e.WITNESS},
            'ext_gap':xp.asarray(gap,xp.int32),'ext_draw_direction':xp.asarray(direction,xp.int32),
            'ext_risk_row':xp.asarray(risk,xp.float32),'ext_risk_valid_row':xp.asarray(risk_valid,xp.int32)}


def _states(x):
    return tuple({k:x[prefix+k] for k in e.CARRY} for prefix in ('ext_pre_','ext_post_'))


def lifecycle_bad(xp,x,before,after,discount,actor,critic,*,risk_fn=None):
    """Replay native scheduling from actual Transition evidence, not producer flags."""
    sh=discount.shape;i=xp.int32;f=xp.float32
    e.require(len(sh)==2 and discount.dtype==f,'E2_DISCOUNT_SCHEMA')
    for k in FIELDS:
        e.require(x[k].shape==sh and x[k].dtype==(i if k in INT_FIELDS else f),'E2_ROW_SCHEMA '+k)
    for a in (actor,critic):
        e.require(a.shape[:2]==sh and a.ndim==3 and a.shape[-1]>=12 and a.dtype==f,'E2_OBS_SCHEMA')
    pre,post=_states(x);p=pre['profile'];m=pre['motion'];hard=p>=2
    boundary=x['h4_boundary']==1;event=x['m463_event']==1;repeat=x['m463_repeat']==1
    terminal=x['r12_terminal']==1;timeout=x['r12_timeout']==1;refresh=x['h4_refresh']==1
    bad=~e.selection_valid(xp,p,m,xp.zeros_like(p,dtype=f))
    bad=bad|((discount!=0)&(discount!=1))|(terminal!=(discount==0))
    for k in ('h4_boundary','m463_event','m463_repeat','r12_terminal','r12_timeout','h4_refresh','ptr_pre_live','ptr_coherent','ext_risk_valid_row'):
        bad=bad|((x[k]!=0)&(x[k]!=1))
    for k in e.CARRY:
        a,b=before['ext_carry'][k],after['ext_carry'][k]
        e.require(a.shape==b.shape==sh[:1] and a.dtype==b.dtype==i,'E2_CARRY_SCHEMA '+k)
        prev=xp.concatenate((a[:,None],post[k][:,:-1]),axis=1)
        bad=bad|(~boundary&(pre[k]!=prev))|(post[k][:,-1:]!=b[:,None])
        if k=='outcome':
            pp=xp.concatenate((before['ext_carry']['profile'][:,None],post['profile'][:,:-1]),axis=1)
            bad=bad|(boundary&(pp>=2)&(prev==e.LIVE))
    start=e.begin(xp,p,m,pre['due'],pre['direction'])
    for k in ('age','count','last','outcome'):
        bad=bad|(boundary&(pre[k]!=start[k]))
    bad=bad|(e.base_group(xp,p)!=x['hard30_stratum'])|((p==0)!=(x['m463_no_push']==1))
    bad=bad|(hard&(pre['age']!=x['h4_age']))
    bad=bad|(hard&boundary&((pre['due']<240)|(pre['due']>300)|((pre['direction']!=2)&(pre['direction']!=3))))
    native=xp.stack([x['ptr_pre_native_'+str(j)] for j in range(3)],axis=-1)
    command=e.command(xp,xp.clip(m,0,11));pre_coh=xp.all(native==actor[...,9:12],axis=-1)&xp.all(native==critic[...,9:12],axis=-1)&(x['ptr_pre_step']<500)
    bad=bad|(hard&((pre['outcome']==e.LIVE)|boundary)&(~xp.all(command==native,axis=-1)|(x['h4_motion']!=m)))
    phase=(x['m463_phase_target']==0)|(x['m463_phase_target']==x['m463_phase_actual'])
    direction=pre['direction'];side=xp.where(direction==2,1,xp.where(direction==3,2,0))
    matched=xp.where((pre['count']>0)&(side>0),x['m463_support_side']==side,phase)
    risk_fn=e.risk_pre if risk_fn is None else risk_fn
    risk,rv=risk_fn(xp,x['iarl_pre_sample'],x['iarl_quat'],native,x['iarl_pre_valid'])
    bad=bad|(hard&((x['ext_risk_valid_row']!=rv)|(rv&(~xp.isfinite(x['ext_risk_row'])|(xp.abs(x['ext_risk_row']-risk)>f(2e-6))))))
    plan=e.plan_row(xp,pre,matched=matched,live=x['ptr_pre_live']==1,coherent=pre_coh,risk=risk,risk_valid=rv)
    nxt,row=e.finish_row(xp,pre,plan,actual=event,gap=x['ext_gap'],terminal=terminal,timeout=timeout,coherent=pre_coh&(x['ptr_coherent']==1),refresh=refresh,actual_direction=x['m463_direction'],draw_direction=x['ext_draw_direction'])
    bad=bad|(hard&row['bad'])|(repeat&~event)
    for k in e.CARRY:
        bad=bad|(post[k]!=xp.where(hard,nxt[k],pre[k]))
    for k in e.WITNESS:
        bad=bad|(x['ext_row_'+k]!=xp.where(hard,row[k],-1 if k=='actual_direction' else 0))
    mag=x['m463_magnitude'];q=x['iarl_quat'];w,a,b,c=(q[...,j] for j in range(4))
    yaw=xp.arctan2(f(2)*(w*c+a*b),f(1)-f(2)*(b*b+c*c));co=xp.cos(yaw);si=xp.sin(yaw)
    unit=xp.asarray(((1.,0.),(-1.,0.),(0.,1.),(0.,-1.),(.7071067811865476,.7071067811865476),(.7071067811865476,-.7071067811865476)),f)[xp.clip(direction,0,5)]
    dx=(co*unit[...,0]-si*unit[...,1])*mag;dy=(si*unit[...,0]+co*unit[...,1])*mag
    bad=bad|(hard&event&((mag<xp.where(pre['count']==0,f(.45),f(.35)))|(mag>=f(.60))|~xp.isfinite(mag)|~xp.isfinite(dx)|~xp.isfinite(dy)|~xp.isfinite(x['h4_actual_dx'])|~xp.isfinite(x['h4_actual_dy'])|(xp.abs(dx-x['h4_actual_dx'])>f(3e-6))|(xp.abs(dy-x['h4_actual_dy'])>f(3e-6))|(repeat!=(pre['count']>0))))
    bad=bad|(hard&((x['h4_first_pending']==1)!=((post['due']>=0)&(post['count']==0))))
    bad=bad|(hard&((x['h4_repeat_pending']==1)!=((post['due']>=0)&(post['count']>0))))
    bad=bad|(hard&((x['h4_repeat_assigned']==1)!=(row['assigned']>0)))
    bad=bad|(hard&((x['h4_first_closed']==1)!=(row['closed']==1)))|(hard&((x['h4_repeat_closed']==1)!=(row['closed']>=2)))
    return bad


def cell_metrics(xp,x,valid):
    """Additive committed counters only. Host snapshots supply nonadditive edges."""
    pre,post=_states(x);p,m=pre['profile'],pre['motion'];boundary=x['h4_boundary']==1
    executed=x['ext_row_executed'];outcome=x['ext_row_outcome'];limit=e.push_limit(xp,p,2)
    assigned=xp.where(boundary&(p>=2),1,x['ext_row_assigned'])
    exposed=post['count']>0;final=post['count']==limit
    out={}
    for q,j in CELLS:
        cell=(p==q)&(m==j);prefix=f'ext_cell_{q}_{j}_'
        def count(mask):return xp.where(valid,xp.sum((cell&mask).astype(xp.int32)),xp.int32(0))
        for k,z in (('assigned',assigned),('executed',executed),('closed',x['ext_row_closed'])):
            for ordinal in (1,2,3):out[prefix+f'{k}_{ordinal}']=count(z==ordinal)
        for k,mask in (('success',outcome==e.SUCCESS),('failed',outcome==e.FAILED),('censored',outcome==e.CENSORED),('censored_exposed',(outcome==e.CENSORED)&exposed),('failed_final',(outcome==e.FAILED)&final),('censored_final',(outcome==e.CENSORED)&final)):
            out[prefix+k]=count(mask)
    return out


def snapshot(np,carry):
    """Independent host edge snapshot; lane shape is fixed by the caller."""
    e.require(set(carry)==set(e.CARRY),'E2_EDGE_KEYS')
    arrays={k:np.asarray(v) for k,v in carry.items()};shape=arrays['profile'].shape
    e.require(len(shape)==1 and 0<shape[0]<=8192 and all(a.shape==shape and a.dtype==np.int32 for a in arrays.values()),'E2_EDGE_SCHEMA')
    p=arrays['profile'];m=arrays['motion'];n=arrays['count'];due=arrays['due'];o=arrays['outcome'];limit=np.where(p==4,3,2)
    hard=p>=2;live=hard&(o==e.LIVE);pending=live&(due>=0)
    e.require(bool(np.all(e.selection_valid(np,p,m,np.zeros(shape,np.float32)))),'E2_EDGE_MOTION')
    e.require(bool(np.all(~hard|((n>=0)&(n<=limit)&(o>=0)&(o<=3)&((due>=0)==(live&(n<limit)))))),'E2_EDGE_STATE')
    out={}
    for q,j in CELLS:
        mask=(p==q)&(m==j);count=lambda z:int(np.count_nonzero(mask&z))
        out[f'{q}_{j}']=dict(pending=[count(pending&(n==k-1)) for k in (1,2,3)],live=count(live),exposed=count(live&(n>0)),final=count(live&(n==limit)))
    return out


def empty_edge():
    return {f'{p}_{m}':dict(pending=[0,0,0],live=0,exposed=0,final=0) for p,m in CELLS}


def read_chunk(metrics,before,after,cap):
    """Strict cell balances including final-event pending, not aggregate inference."""
    expected={f'ext_cell_{p}_{m}_{k}' for p,m in CELLS for k in COUNTS}
    e.require(set(metrics)==expected and set(before)==set(after)=={f'{p}_{m}' for p,m in CELLS},'E2_CHUNK_SCHEMA')
    e.require(all(type(v) is int and 0<=v<=cap for v in metrics.values()),'E2_CHUNK_COUNTS')
    totals={}
    for p,m in CELLS:
        a,b=before[f'{p}_{m}'],after[f'{p}_{m}'];prefix=f'ext_cell_{p}_{m}_';v=lambda k:metrics[prefix+k]
        for z in (a,b):
            e.require(set(z)=={'pending','live','exposed','final'} and all(type(z[k]) is int for k in ('live','exposed','final')) and 0<=z['final']<=z['exposed']<=z['live']<=8192,'E2_EDGE_COUNTS')
            e.require(len(z['pending'])==3 and all(type(k) is int and k>=0 for k in z['pending']) and sum(z['pending'])+z['final']==z['live'] and sum(z['pending'][1:])+z['final']==z['exposed'],'E2_EDGE_PENDING')
        o=dict(before=a['pending'],after=b['pending'],**{k:[v(f'{k}_{i}') for i in (1,2,3)] for k in ORDINALS})
        e.check_ordinal_chunk(o,cap)
        if p!=4:e.require(all(o[k][2]==0 for k in o),'E2_THIRD_PROFILE')
        s,f,c,ce,ff,cf=(v(k) for k in COUNTS[-6:]);last=3 if p==4 else 2
        e.require(ce<=c and ff<=f and cf<=ce,'E2_OUTCOME_SUBSET')
        e.require(a['live']+v('assigned_1')==b['live']+s+f+c,'E2_LIVE_BALANCE')
        e.require(a['exposed']+v('executed_1')==b['exposed']+s+f+ce,'E2_EXPOSED_BALANCE')
        e.require(a['final']+v(f'executed_{last}')==b['final']+s+ff+cf,'E2_FINAL_BALANCE')
        totals[p,m]=(s,f,c)
    for z in (before,after):e.require(sum(v['live'] for v in z.values())<=8192,'E2_GLOBAL_EDGE')
    e.require(sum(metrics[f'ext_cell_{p}_{m}_assigned_1'] for p,m in CELLS)<=cap,'E2_GLOBAL_ASSIGN')
    return totals


def read_epoch(rows,epoch):
    """Four committed TRAIN chunks; only resolved outcomes change next CDF."""
    e.require(type(epoch) is int and 1<=epoch<=6 and len(rows)==4,'E2_EPOCH')
    edge=empty_edge();resolved=dict.fromkeys(CELLS,0);failed=dict.fromkeys(CELLS,0)
    for j,row in enumerate(rows):
        e.require(set(row)=={'index','source','committed','metrics','before','after'} and row['index']==(epoch-1)*4+j+1 and row['source']=='TRAIN' and row['committed'] is True and row['before']==edge,'E2_EPOCH_PROVENANCE')
        totals=read_chunk(row['metrics'],edge,row['after'],(5,5,5,4)[j]*262144)
        for k,(s,f,c) in totals.items():resolved[k]+=s+f;failed[k]+=f
        edge=row['after']
    cdf=e.epoch_cdf(resolved,failed);e.validate_cdf(cdf)
    return dict(epoch=epoch,apply_epoch=epoch+1 if epoch<6 else None,cdf=cdf,host_reset_censored=edge)


@lru_cache(maxsize=1)
def _reward_replay():
    from .hard30_e2_binding import held_reward_replay
    return held_reward_replay(Path(__file__).resolve().parents[2])


def actual_batch(xp,data,before,after,before_done,after_done):
    guard,_=_reward_replay();x=data.extras['state_extras']
    return guard(xp,data,before,after,before_done,after_done)|lifecycle_bad(xp,x,before,after,data.discount,data.observation['state'],data.observation['privileged_state'])


def reduce(xp,reward,x,bad,valid):
    _,base=_reward_replay();out=base(xp,reward,x,bad,valid)
    out.update(cell_metrics(xp,x,valid));return out


def apply_epoch_cdf(jax,xp,state,cdf):
    """Dynamic CDF at already-budgeted reset edge; no extra native reset."""
    from .hard30_e2_binding import prepare_batch
    e.validate_cdf(cdf)
    # Reset initially prepares with the neutral CDF. Restore cached baseline
    # observations before preparing again, including hard->ordinary changes.
    state=state.replace(obs=state.info['first_obs'])
    return jax.vmap(lambda s:prepare_batch(jax,xp,s,xp.ones_like(s.done,dtype=xp.bool_),cdf))(state)


def generator_projection(base,fields,carry):
    """Source-only projection of exact Hard30 held generator; never lift HOLD."""
    try: from .hard30_e2_binding import patch
    except ImportError: from hard30_e2_binding import patch
    fmt=lambda fs:"extra_fields=('truncation', "+', '.join(repr(k) for k in fs)+'),'
    cap=lambda keys:"    iarl_before={k:state.info[k] for k in "+repr(keys)+"}\n"
    sig='    h4x_audit_fn: Optional[Callable[..., None]] = None,\n'
    initial="  h4x_audit_fn('initial', training_state=training_state, env_state=env_state,\n"
    epoch="      h4x_audit_fn('epoch', keys=epoch_keys, local_key=local_key,\n"
    broad="    for j in range(6):\n        coverage[f'm463_h4_broad_motion_{j}_per_rollout']"
    direction="        coverage[f'm463_h4_broad_direction_{j}_per_rollout']"
    general="        coverage[f'm463_motion_{idx}_per_rollout']"
    result=patch(base,(
        ("raise RuntimeError('HARD30_GENERATED_EXECUTION_HOLD')","raise RuntimeError('HARD30_EXT_GENERATED_EXECUTION_HOLD')"),
        (fmt(fields),fmt(fields+FIELDS)),(cap(carry),cap(carry+('ext_carry',))),
        ("k.startswith(('r12_','ptr_','iarl_','hard30_'))","k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_'))"),
        ('from research.active_recovery.hard30_admission import actual_batch,reduce','from research.active_recovery.hard30_e2_ledger import actual_batch,reduce'),
        (broad,broad.replace('range(6)','range(12)')),(direction,'    for j in range(6):\n'+direction),
        (general,'    for idx in range(12):\n'+general),
        (sig,'    ext_epoch_fn=None,\n'+sig),
        (initial,'  ext_epoch_index = 0\n'+initial),
        (epoch,"      from research.active_recovery.hard30_e2_ledger import apply_epoch_cdf\n      ext_epoch_index += 1\n      if ext_epoch_fn is None: raise RuntimeError('HARD30_EXT_EPOCH_CALLBACK_REQUIRED')\n      env_state = apply_epoch_cdf(jax,jnp,env_state,ext_epoch_fn(ext_epoch_index))\n"+epoch),
    ))
    e.require(result.count("raise RuntimeError('HARD30_EXT_GENERATED_EXECUTION_HOLD')")==1 and result.count('jax.lax.cond(r12_valid,r12_update,r12_reject,None)')==1,'E2_GENERATOR_HOLD')
    return result


def generated_held_source(raw):
    from . import hard30_admission as a,hard30 as h,config as c
    import m463_instrument_brax as b
    base,original=a.generated_held_source(raw)
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS+c.FIELDS+(h.FIELD,)
    carry=tuple(c.PREFIX+k for k in c.CARRY)+(h.FIELD,)
    return generator_projection(base,fields,carry),original


def collect_committed(np,jax,index,env_state,metrics,previous):
    """Called after the existing pre-SGD and counter gates, never on DEV."""
    e.require(type(index) is int and 1<=index<=24,'E2_CALLBACK_INDEX')
    e.require(float(metrics['r12_chunk_failed'])==0,'E2_CALLBACK_REJECTED')
    n=(5,5,5,4)[(index-1)%4]
    e.require(float(metrics['iarl_committed'])==n and float(metrics['iarl_rejected'])==0,'E2_CALLBACK_COMMIT')
    raw={k:np.asarray(jax.device_get(v)) for k,v in metrics.items() if k.startswith('ext_cell_')}
    e.require(all(a.shape==() and np.isfinite(a) and float(a)==int(a) for a in raw.values()),'E2_CALLBACK_METRIC')
    counts={k:int(v) for k,v in raw.items()}
    carry={k:np.asarray(jax.device_get(v)) for k,v in env_state.info['ext_carry'].items()}
    e.require(all(a.shape==(1,8192) for a in carry.values()),'E2_CALLBACK_SHAPE')
    after=snapshot(np,{k:v[0] for k,v in carry.items()})
    before=empty_edge() if (index-1)%4==0 else previous
    read_chunk(counts,before,after,n*262144)
    return dict(index=index,source='TRAIN',committed=True,metrics=counts,before=before,after=after)


def cdf_for_epoch(rows,epoch):
    """Only preceding committed training epochs can influence future sampling."""
    e.require(type(epoch) is int and 1<=epoch<=6 and len(rows)==4*(epoch-1),'E2_CALLBACK_EPOCH')
    if epoch==1:
        from .hard30_e2_binding import initial_cdf
        return initial_cdf()
    for j in range(1,epoch):
        result=read_epoch(rows[(j-1)*4:j*4],j)
    return result['cdf']
