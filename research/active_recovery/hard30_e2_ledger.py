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
OUTCOMES = ('success','failed','censored','censored_exposed','failed_final','censored_final')
DIRECTIONS = tuple(f'dir_{i}_{d}' for i in (1,2,3) for d in range(6))
COUNTS = tuple(f'{k}_{i}' for k in ORDINALS for i in (1,2,3))+DIRECTIONS+('tail_second_100',)+OUTCOMES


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
    bad=bad|(hard&((x['ext_risk_valid_row']!=rv)|~xp.isfinite(x['ext_risk_row'])|xp.where(rv,xp.abs(x['ext_risk_row']-risk)>f(2e-6),x['ext_risk_row']!=0)))
    bad=bad|(hard&((x['ext_gap']<15)|(x['ext_gap']>30)|(x['ext_draw_direction']<0)|(x['ext_draw_direction']>=6)))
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
        for ordinal in (1,2,3):
            for d in range(6):out[prefix+f'dir_{ordinal}_{d}']=count((executed==ordinal)&(x['ext_row_actual_direction']==d))
        out[prefix+'tail_second_100']=count((pre['count']==2)&(x['h4_tick_kind']==2)&(x['h4_tick_age']==100)&(x['h4_tick_survived']==1))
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
        for ordinal in (1,2,3):
            e.require(sum(v(f'dir_{ordinal}_{d}') for d in range(6))==v(f'executed_{ordinal}'),'E2_DIRECTION_PARTITION')
            if ordinal==1 or p!=4:e.require(all(v(f'dir_{ordinal}_{d}')==0 for d in (0,1,4,5)),'E2_DIRECTION_PROFILE')
        s,f,c,ce,ff,cf=(v(k) for k in OUTCOMES);last=3 if p==4 else 2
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
    e.validate_cdf(cdf)
    # Only prepare the policy input and lane metadata. Do not vmap the
    # complete MJX state or replace the reset/physics/RNG witnesses.
    names=('ext_prepared','ext_baseline_command','command','rng')
    info={k:state.info[k] for k in names}
    active=xp.broadcast_to(xp.asarray(cdf,xp.float32),state.info['ext_cdf'].shape)
    boundary=xp.ones_like(state.done,dtype=xp.bool_)
    e.require(boundary.ndim==2 and active.shape==boundary.shape+(6,12),'E2_EPOCH_CDF_SHAPE')
    fn=lambda i,o,c,b:e.pre_policy(jax,xp,i,o,c,b)
    out,obs=jax.vmap(jax.vmap(fn))(info,state.info['first_obs'],active,boundary)
    return state.replace(info={**state.info,**out,'ext_cdf':active},obs=obs)


def epoch_application_receipt(np,jax,reset,prepared,cdf,lanes=8192):
    """Check actual applied CDF and unchanged reset witnesses before PPO."""
    import hashlib
    e.validate_cdf(cdf)
    e.require(reset is not prepared,'E2_EPOCH_PREPARED_IDENTITY')
    for k in ('data','reward','done','metrics'):
        e.require(getattr(reset,k) is getattr(prepared,k),'E2_EPOCH_UNCHANGED '+k)
    for k in ('ext_carry','first_obs','first_state','hard30_stratum'):
        e.require(reset.info[k] is prepared.info[k],'E2_EPOCH_INFO_UNCHANGED '+k)
    arr=lambda v:np.asarray(jax.device_get(v))
    for k in ('rng','ext_baseline_command'):
        a,b=arr(reset.info[k]),arr(prepared.info[k])
        e.require(a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b),'E2_EPOCH_VALUE '+k)
    want=np.asarray(cdf,np.float32);actual=arr(prepared.info['ext_cdf'])
    e.require(actual.shape==(1,lanes,6,12) and actual.dtype==np.float32 and np.all(actual==want),'E2_EPOCH_CDF_APPLIED')
    bad=arr(prepared.info['ext_prepare_bad'])
    e.require(bad.shape==(1,lanes) and bad.dtype==np.bool_ and not bad.any(),'E2_EPOCH_PREPARE_BAD')
    return dict(extended_applied_cdf=[list(v) for v in cdf],
                extended_applied_cdf_sha256=hashlib.sha256(actual[0,0].tobytes()).hexdigest())


def check_epoch_application(np,rows,operational):
    """Independent receipt replay; epoch 1 neutral, later epochs previous TRAIN only."""
    import hashlib
    epochs=[v for v in operational if v['event']=='epoch']
    e.require(len(epochs)==6,'E2_APPLIED_EPOCH_COUNT')
    for j,row in enumerate(epochs,1):
        expected=cdf_for_epoch(rows[:4*(j-1)],j)
        e.require(row['extended_applied_cdf']==[list(v) for v in expected] and
                  row['extended_applied_cdf_sha256']==hashlib.sha256(np.asarray(expected,np.float32).tobytes()).hexdigest(),
                  'E2_APPLIED_EPOCH_RECEIPT')


def check_partial_prefix(rows,check_iarl):
    """Replay the complete accepted prefix, not isolated forged chunk edges."""
    e.require(len(rows)<=24,'E2_PARTIAL_LENGTH')
    edge=empty_edge()
    for j,row in enumerate(rows,1):
        n=(5,5,5,4)[(j-1)%4]
        e.require(type(row['index']) is int and row['index']==j and row['rollouts']==n,'E2_PARTIAL_ORDER')
        if row['passed'] is not True:
            e.require(row['passed'] is False and j==len(rows),'E2_PARTIAL_UNCOMMITTED')
            break
        check_iarl(row)
        z=row['extended']
        e.require(set(z)=={'index','source','committed','metrics','before','after'} and
                  z['index']==j and z['source']=='TRAIN' and z['committed'] is True and
                  z['before']==edge,'E2_PARTIAL_PROVENANCE')
        read_chunk(z['metrics'],edge,z['after'],n*262144)
        edge=empty_edge() if j%4==0 else z['after']
    return True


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
        (epoch,"      from research.active_recovery.hard30_e2_ledger import apply_epoch_cdf\n      ext_epoch_index += 1\n      if ext_epoch_fn is None: raise RuntimeError('HARD30_EXT_EPOCH_CALLBACK_REQUIRED')\n      ext_reset_state = env_state\n      env_state = apply_epoch_cdf(jax,jnp,env_state,ext_epoch_fn(ext_epoch_index))\n"+epoch.replace("local_key=local_key,","local_key=local_key, ext_reset_state=ext_reset_state,")),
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


def hard_checks(rows,ext_rows):
    """Map old56 prospective hard gates; new cells are additional, not substitutes."""
    e.require(len(rows)==len(ext_rows)==24,'E2_FULL_ROWS')
    old={};new={}
    for half in (1,2):
        lo=(half-1)*12;rr=rows[lo:lo+12];ee=ext_rows[lo:lo+12]
        b=lambda k:sum(v['broad'][f'm463_h4_{k}_per_rollout'] for v in rr)
        c=lambda p,m,k:sum(v['metrics'][f'ext_cell_{p}_{m}_{k}'] for v in ee)
        hard=sum(c(p,m,'assigned_1') for p,m in CELLS)
        nominal=b('class_0_assign');total=nominal+b('class_1_assign')
        ordinary=total-nominal-hard
        e.require(ordinary>=0,'E2_ASSIGN_PARTITION')
        e.require(sum(c(p,m,'executed_1') for p,m in CELLS)<=b('first_events') and sum(c(p,m,f'executed_{k}') for p,m in CELLS for k in (2,3))<=b('repeat_events'),'E2_EVENT_PARTITION')
        for g,(n,target) in enumerate(zip((nominal,ordinary,hard),(.20,.48,.32))):old[f'half_{half}_assignment_{g}']=total>0 and abs(n/total-target)<=.03
        for m in range(6):
            for d in (2,3):
                for k in (1,2):old[f'half_{half}_hard_cell_{m}_{d}_{k}']=sum(c(p,m,f'dir_{k}_{d}') for p in (2,4,5))>0
        tails=sum(c(p,m,'tail_second_100') for p,m in CELLS)
        e.require(tails<=b('tail_2_100_survived'),'E2_TAIL_PARTITION')
        old[f'half_{half}_hard_repeat_tail100']=tails>0
        for p,m in CELLS:
            for k in range(1,4 if p==4 else 3):new[f'half_{half}_profile_{p}_motion_{m}_ordinal_{k}']=c(p,m,f'executed_{k}')>0
    e.require(len(old)==56,'E2_HARD56')
    return old,new


def exact_replace_all(source,old,new,count):
    e.require(source.count(old)==count and new not in source,'E2_DOMAIN_ANCHORS')
    result=source.replace(old,new)
    e.require(result.count(new)==count and result.replace(new,old)==source,'E2_DOMAIN_REVERSE')
    compile(result,'<E2 domain projection>','exec')
    return result


def extended_ptr_pending(state,jax,np):
    """Same legacy pending check with exactly twelve admitted motion IDs."""
    names=('active','age','side','kind','motion')
    arrays={k:np.asarray(jax.device_get(state.info['ptr_'+k])) for k in names}
    e.require(all(v.shape==(1,8192) and v.dtype==np.int32 for v in arrays.values()),'E2_PTR_PENDING_SCHEMA')
    a=arrays['active'];on=a==1
    e.require(np.isin(a,(0,1)).all(),'E2_PTR_PENDING_ACTIVE')
    for k,lo,hi in (('age',0,99),('side',1,6),('kind',1,2),('motion',0,11)):
        v=arrays[k]
        e.require(np.where(on,(v>=lo)&(v<=hi),v==0).all(),'E2_PTR_PENDING '+k)
    return int(np.count_nonzero(on))


def expanded_legacy_ledger(root):
    """Private host validators, twelve-ID partitions, original 64 gate inventory."""
    from . import hard30_admission as a
    from .hard30_e2_binding import project_guard_sources,patch
    import m463_instrument_brax as b
    old=a.ledger_projection(root);ln=old.__globals__;vn=ln['core_exposure'].__globals__;tn=vn['hard30_base_read'].__globals__
    tp='m463_push_ppo_train.py';vp='research/active_recovery/train.py';lp='research/active_recovery/ledger.py'
    t,v,l=(a.source(root,p,a.LEGACY[p]) for p in (tp,vp,lp))
    def bind(ns,source,name,edits=(),domain_count=None):
        z=patch(a.definition(source,name),edits)
        if domain_count is not None:z=exact_replace_all(z,'range(6)','range(12)',domain_count)
        exec(compile(z,'<E2 '+name+'>','exec'),ns)
    tn.update(R12_SUMS=b.R12_SUMS,PTR_SUMS=b.PTR_SUMS,PTR_COUNTS=b.PTR_COUNTS+tuple(f'{p}_motion_{m}_kind_{k}' for p in ('consumed','scored') for m in range(6,12) for k in (1,2)))
    bind(tn,t,'ptr_clear_check_rows',(('    from m463_instrument_brax import R12_SUMS, PTR_COUNTS, PTR_SUMS\n','    # Private twelve-motion metric inventory.\n'),),3)
    bind(tn,t,'h4_epoch_audit',(("sum(c(f'broad_{k}_{j}') for j in range(6))","sum(c(f'broad_{k}_{j}') for j in range(12 if k=='motion' else 6))"),))
    bind(tn,t,'ptr_clear_epoch_audit')
    bind(tn,t,'audit_coverage',(("sum(counters.get(PREFIX+f'motion_{i}_per_rollout',0) for i in range(6))","sum(counters.get(PREFIX+f'motion_{i}_per_rollout',0) for i in range(12))"),))
    bind(vn,v,'exposure',(('from m463_push_ppo_train import ptr_clear_read_ledgers','ptr_clear_read_ledgers=hard30_base_read'),('ledgers[:4]','ledgers[:12]'),('ledgers[4:]','ledgers[12:]'),('>=1977625','>=5932875'),("total['iarl_eligible']>=10000","total['iarl_eligible']>=30000"),("h['iarl_eligible']>=1000","h['iarl_eligible']>=3000")),2)
    # exec replaced vn['exposure'], not the function captured by the wrapper.
    ln['core_exposure']=vn['exposure']
    e.require(ln['core_exposure'].__globals__ is vn,'E2_CORE_EXPOSURE_BIND')
    exec(compile(project_guard_sources(root)['ledger_names'],'<E2 ledger names>','exec'),ln)
    bind(ln,l,'check_chunk',(('    import m463_push_ppo_train as t\n','    # Private extended chunk contract.\n'),('t.ptr_clear_chunk_size(j)','hard30_chunk_size(j)')),4)
    return ln,tn


def full_exposure(root,rows,epochs):
    e.require(len(rows)==24 and len(epochs)==6,'E2_FULL_LENGTH')
    ln,tn=expanded_legacy_ledger(root);report=ln['exposure'](rows,epochs)
    e.require(len(report['checks'])==64,'E2_V1_64')
    ext=[row['extended'] for row in rows]
    for j,ep in enumerate(epochs,1):
        read=read_epoch(ext[(j-1)*4:j*4],j)
        e.require(ep['extended_reset_pending']==read['host_reset_censored'] and ep['extended_next_cdf']==[list(r) for r in read['cdf']],'E2_EPOCH_READER_BIND')
    old,new=hard_checks(rows,ext)
    report.update(hard30_checks=old,extended_checks=new,hard30_exposure_status='PROSPECTIVE_PASS' if all(old.values()) else 'PROSPECTIVE_INCONCLUSIVE',extended_exposure_status='PROSPECTIVE_PASS' if all(new.values()) else 'PROSPECTIVE_INCONCLUSIVE',promotion_authorized=False)
    return report


def project_state(state,jax,np,*,reset=False):
    from . import hard30_admission as a
    from .hard30_e2_binding import initial_cdf
    info=dict(state.info);extra=set(FIELDS)|{'ext_prepared','ext_carry','ext_baseline_command','ext_cdf','ext_prepare_bad','ext_risk','ext_risk_valid'}
    e.require({k for k in info if k.startswith('ext_')}==extra,'E2_STATE_KEYS')
    arrays=lambda v:np.asarray(jax.device_get(v))
    for key in ('ext_prepared','ext_carry'):
        s={k:arrays(v) for k,v in info.pop(key).items()}
        e.require(set(s)==set(e.CARRY) and all(v.shape==(1,8192) and v.dtype==np.int32 for v in s.values()),'E2_STATE_CARRY')
        if key=='ext_carry':
            edge=snapshot(np,{k:v[0] for k,v in s.items()})
            if reset:e.require(edge==empty_edge(),'E2_RESET_CARRY')
    for k in FIELDS:
        v=info.pop(k);e.require(v.shape==(1,8192) and v.dtype==(np.int32 if k in INT_FIELDS else np.float32),'E2_STATE_ROW')
    for k,tail,dtype in (('ext_baseline_command',(3,),np.float32),('ext_cdf',(6,12),np.float32),('ext_prepare_bad',(),np.bool_),('ext_risk',(),np.float32),('ext_risk_valid',(),np.bool_)):
        v=info.pop(k);e.require(v.shape==(1,8192)+tail and v.dtype==dtype,'E2_STATE_FIELD '+k)
    return a.project_state(state.replace(info=info),jax,np,reset=reset)


def extended_wrap(train_env,module,jax,xp):
    """Apply only to candidate training env, never the diagnostic evaluator."""
    import inspect
    from .hard30_e2_binding import wrapper_type
    raw=Path(inspect.getfile(module)).read_text()
    cls=wrapper_type(jax,xp,module.BraxAutoResetWrapper,raw)
    def wrap(env,*args,**kwargs):
        original=module.wrap_for_brax_training(env,*args,**kwargs)
        if env is not train_env:return original
        e.require(type(original) is module.BraxAutoResetWrapper,'E2_WRAPPER_TYPE')
        return cls(original.env)
    return wrap


def durable_checkpoint_write(path,raw):
    """Exclusive, durable, byte-verified checkpoint write; never grants authority."""
    import hashlib,os
    e.require(type(raw) is bytes and len(raw)>0,'E2_CHECKPOINT_BYTES')
    path=Path(path)
    with path.open('xb') as stream:
        e.require(stream.write(raw)==len(raw),'E2_CHECKPOINT_SHORT_WRITE')
        stream.flush()
        os.fsync(stream.fileno())
    expected=hashlib.sha256(raw).hexdigest()
    with path.open('rb') as stream:
        got=hashlib.sha256()
        for block in iter(lambda:stream.read(1024*1024),b''):got.update(block)
    e.require(got.hexdigest()==expected,'E2_CHECKPOINT_WRITE_VERIFY')
    fd=os.open(str(path.parent),os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return expected


def adjudicate_saved_final(out,r,budget,names,read_ledgers,file_pin):
    """Host-only adjudication after final checkpoint and finish; preserve on STOP."""
    e.require(r['status']=='RUNNING' and r['promotion_authorized'] is False
              and budget.complete and budget.snapshot()==r['budget'],'E2_FINAL_SAVED_BUDGET')
    checkpoints=[v for v in r['operational_rows'] if v['event']=='checkpoint']
    e.require([v['saved'] for v in checkpoints]==[False]*5+[True]
              and checkpoints[-1]['step']==65536000,'E2_FINAL_SAVED_EDGE')
    e.require(set(r['artifacts'])==set(names) and len(names)==3,'E2_FINAL_SAVED_FILES')
    for name in names:file_pin(Path(out)/name,r['artifacts'][name])
    report=read_ledgers(r['clear_chunks'],r['clear_epochs'])
    r['clear_exposure']=report


def held_worker_sources(root):
    """Project exact held source for qualification and later admission."""
    from . import hard30_admission as a
    from .hard30_e2_binding import patch
    src=a.held_worker_sources(root)
    # Keep the historical normalizer helper's 40-unroll contract intact.
    # Replay the approved cumulative Hard30 schedule in bounded segments.
    counter=patch(src['ptr_clear_lat_counters'],(
        ('    n=sum(PTR_CLEAR_ROLLOUTS[:completed_chunks])\n',
         '    n=sum(PTR_CLEAR_ROLLOUTS[:completed_chunks])\n'
         '    normalizer=np.asarray(PTR_CLEAR_LAT_START[2],dtype=np.float32)\n'
         '    for start in range(0,n,40):\n'
         '        normalizer=h4x_normalizer_expected(np,normalizer,"float32",min(40,n-start))\n'
         '    if normalizer.item()!=expected["normalizer"]:raise RuntimeError("E2_NORMALIZER_CONTRACT")\n'),
        ("h4x_normalizer_expected(np,PTR_CLEAR_LAT_START[2],'float32',n).item()",
         "float(normalizer)"),
    ))
    callback=patch(src['ptr_clear_lat_chunk_callback'],(
        ('iarl_check_chunk(row);check_exposure(row)',"iarl_check_chunk(row)\n        row['extended']=collect_committed(np,jax,j,env_state,metrics,rows[-2]['extended']['after'] if j%4!=1 else None)"),
        ('hard30_pending=hard_pending(env_state.info,jax,np)',"extended_reset_pending=row['extended']['after']"),
        ("            check_epoch_lifecycle({k:sum(r['hard30'][k] for r in rows[-4:]) for k in hard30},ep)","            ext=read_epoch([r['extended'] for r in rows[-4:]],j//4)\n            ep['extended_next_cdf']=[list(v) for v in ext['cdf']]"),
    ))
    worker=patch(src['ptr_clear_lat_worker'],(
        ("    cfg['r12_abort_fn']=ptr_abort\n","    cfg['r12_abort_fn']=ptr_abort\n    cfg['ext_epoch_fn']=lambda epoch:cdf_for_epoch([z['extended'] for z in r['clear_chunks']],epoch)\n"),
        ("wrap_env_fn=api['wrapper'].wrap_for_brax_training,","wrap_env_fn=extended_wrap(env,api['wrapper'],jax,api['jax'].numpy),"),
        ("h4m12_require(v['env_state'] is last_reset,'EPOCH_CARRY')",
         "h4m12_require(v['ext_reset_state'] is last_reset,'EPOCH_CARRY')"),
        ("row=dict(**counters(v['training_state'],n),key=keylist(epoch_keys))",
         "row=dict(**counters(v['training_state'],n),key=keylist(epoch_keys))\n            row.update(epoch_application_receipt(np,jax,last_reset,v['env_state'],cdf_for_epoch([z['extended'] for z in r['clear_chunks']],n//4+1)))"),
        ("row['iarl_host_reset_closed']=r['clear_epochs'][-1]['iarl_closed']",
         "row['iarl_host_reset_closed']=r['clear_epochs'][-1]['iarl_closed']\n                row['extended_host_reset_closed']=r['clear_epochs'][-1]['extended_reset_pending']"),
        ("row.update(r12_host_reset_closed=0,ptr_host_reset_closed=0,iarl_host_reset_closed=0)",
         "row.update(r12_host_reset_closed=0,ptr_host_reset_closed=0,iarl_host_reset_closed=0,extended_host_reset_closed=empty_edge())"),
    ))
    worker=patch(worker,(
        ("        if step==epoch_steps()[-1]:\n            r['clear_exposure']=ptr_clear_lat_read_ledgers(r['clear_chunks'],r['clear_epochs'])\n","        # E2-R2: adjudicate exposure only after final checkpoint and finish.\n"),
        ("            with (out/name).open('xb') as stream: stream.write(raw)\n            r['artifacts'][name]=digest(out/name)",
         "            r['artifacts'][name]=durable_checkpoint_write(out/name,raw)"),
        ("        h4x_write_json(out/name,ptr_clear_lat_checkpoint_meta(auth,r['artifacts'][PTR_CLEAR_LAT_FULL],r['artifacts'][PTR_CLEAR_LAT_POLICY]),exclusive=True)\n        r['artifacts'][name]=digest(out/name)",
         "        meta=ptr_clear_lat_checkpoint_meta(auth,r['artifacts'][PTR_CLEAR_LAT_FULL],r['artifacts'][PTR_CLEAR_LAT_POLICY])\n        raw=(json.dumps(meta,indent=2,allow_nan=False)+'\\n').encode()\n        h4x_storage(out,len(raw))\n        r['artifacts'][name]=durable_checkpoint_write(out/name,raw)"),
        ("        r.update(status='TECHNICAL_PASS',returned_policy_exact=True)",
         "        adjudicate_saved_final(out,r,budget,(PTR_CLEAR_LAT_POLICY,PTR_CLEAR_LAT_FULL,PTR_CLEAR_LAT_MANIFEST),ptr_clear_lat_read_ledgers,h4x_file_pin)\n        r.update(status='TECHNICAL_PASS',returned_policy_exact=True)"),
    ))
    reader=patch(src['ptr_clear_lat_read_partial'],(
        ("    for row in r.get('clear_chunks',[]):\n        if row.get('passed') is True:iarl_check_chunk(row);check_exposure(row)",
         "    check_partial_prefix(r.get('clear_chunks',[]),iarl_check_chunk)"),))
    final=patch(src['ptr_clear_lat_read_complete'],(
        ("    expected_steps=epoch_steps()",
         "    if [v['extended_host_reset_closed'] for v in reset_after]!=[empty_edge(),empty_edge()]+[z['extended_reset_pending'] for z in r['clear_epochs']]:raise RuntimeError('E2_READER_RESET_CARRY')\n    import numpy as np\n    check_epoch_application(np,[z['extended'] for z in r['clear_chunks']],r['operational_rows'])\n    expected_steps=epoch_steps()"),))
    src.update(ptr_clear_lat_counters=counter,ptr_clear_lat_chunk_callback=callback,ptr_clear_lat_worker=worker,
               ptr_clear_lat_read_partial=reader,ptr_clear_lat_read_complete=final)
    e.require("HARD30_WORKER_EXECUTION_HELD" in worker,'E2_WORKER_HOLD')
    return src


def held_worker_namespace(root):
    """Integrate callback and generator with the held Hard30 worker. No dispatch."""
    from functools import partial
    from . import hard30_admission as a
    ns=a.held_worker_namespace(root);ln,tn=expanded_legacy_ledger(root)
    src=held_worker_sources(root)
    ns.update(ptr_pending=extended_ptr_pending,ptr_clear_check_rows=tn['ptr_clear_check_rows'],ptr_clear_epoch_audit=tn['ptr_clear_epoch_audit'],audit_coverage=tn['audit_coverage'],iarl_check_chunk=ln['check_chunk'],ptr_clear_lat_read_ledgers=partial(full_exposure,root),ptr_clear_lat_project_state=project_state,ptr_clear_lat_guarded_generated_source=generated_held_source,collect_committed=collect_committed,read_epoch=read_epoch,read_chunk=read_chunk,cdf_for_epoch=cdf_for_epoch,extended_wrap=extended_wrap,epoch_application_receipt=epoch_application_receipt,check_epoch_application=check_epoch_application,empty_edge=empty_edge,check_partial_prefix=check_partial_prefix,durable_checkpoint_write=durable_checkpoint_write,adjudicate_saved_final=adjudicate_saved_final)
    for name,code in src.items():
        exec(compile(code,'<E2 held '+name+'>','exec'),ns)
    e.require(all(ns[name].__globals__ is ns for name in src),'E2_WORKER_NAMESPACE')
    return ns


def exact_target_sources(root,search_path):
    """Read the real pinned Playground bytes without importing native modules."""
    from importlib.machinery import PathFinder
    from . import hard30_e2_binding as b
    spec=PathFinder.find_spec('mujoco_playground',search_path)
    e.require(spec is not None and spec.origin is not None,'E2_PLAYGROUND_ORIGIN')
    package=Path(spec.origin).resolve().parent
    js=package/'_src/locomotion/g1/joystick.py';wr=package/'_src/wrapper.py'
    e.require(js.is_file() and wr.is_file(),'E2_PLAYGROUND_PATHS')
    joystick,wrapper=(p.read_bytes().decode('utf8') for p in (js,wr))
    e.require(b.blob(joystick)==b.JOYSTICK_BLOB and b.blob(wrapper)==b.WRAPPER_BLOB,'E2_PLAYGROUND_PINS')
    compile(wrapper,'<E2 exact wrapper source>','exec')
    projected=b.project_sources(root,joystick)
    projected.update(b.project_guard_sources(root))
    projected['wrapper']=wrapper
    return projected


E2_TEST_COUNT=45
E2_FILES=('hard30_extended.py','hard30_e2_binding.py','hard30_e2_ledger.py',
          'test_hard30_extended.py','test_hard30_e2_ledger.py')


def admission_contract():
    """Held numerical and evidence contract. Not an authorization."""
    from . import hard30 as h,hard30_admission as a,config as c
    return dict(id='H4-IARL-V1-HARD30M-E2',arm='cand',parent=h.PARENT,
                parent_sha256=h.PINS[h.FULL],output=h.OUT,
                planned_caps=dict(a.CAP),rollouts=list(h.ROLLOUTS),
                initial=dict(h.INITIAL),final=h.counters(24),
                profiles=list(e.PROFILES),fractions=list(e.FRACTIONS),
                commands=[list(v) for v in e.COMMANDS],
                first_ticks=[240,300],first_magnitude=[.45,.60],
                subsequent_magnitude=[.35,.60],gap_ticks=[15,30],
                fallback_ticks=8,multi_max=3,other_hard_max=2,
                adaptive_risk=.6,min_resolved=e.MIN_RESOLVED,
                reward='ORIGINAL_V1',credit_cap=c.CREDIT_CAP,
                stability_positive_cap=c.POS_CAP,chain_cap=c.CHAIN,
                window=c.WINDOW,tests=E2_TEST_COUNT,scientific_gates=14,
                original_exposure=64,prospective_hard=56,prospective_extended=108,
                remaining=['native_constructor_reset_step_and_autoreset',
                           'actual_third_event_reward_and_credit_chain',
                           'typed_M37_restore_policy_optimizer_normalizer_rng',
                           'native_actual_guard_cdf_and_legacy_reader_parity',
                           'scenario_regeneration_and_resource_limits',
                           'owner_exact_production_authorization'],
                native_authorized=False,optimizer_authorized=False,
                production_authorized=False,promotion_authorized=False)


def validate_host_report(report,head,source_blobs,steps,generated,brax,workers,bootstrap):
    """Independent structural comparison. A host PASS can NEVER be a production GO."""
    from . import hard30 as h,hard30_admission as a
    required=dict(status='E2_EXACT_HOST_QUALIFICATION_PASS',head=head,
                  source_blobs={**h.SOURCE_BLOBS,**a.LEGACY},
                  extended_source_blobs=source_blobs,step_sha256=steps,
                  generated_sha256=generated,brax_sha256=brax,
                  worker_sha256=workers,bootstrap_sha256=bootstrap,
                  jax_version='0.4.35',fixture_backend='cpu',
                  untyped_fullstate_verified=True,parent_pins=h.PINS,
                  tests=E2_TEST_COUNT,physical_transitions=0,optimizer_updates=0,
                  typed_restore_verified=False,native_verified=False,
                  production_authorized=False,final_admission_authorized=False,
                  promotion_authorized=False,admission_contract=admission_contract())
    for k,v in required.items():
        e.require(k in report and type(report[k]) is type(v) and report[k]==v,'E2_HOST_REPORT '+k)
    budget=a.Budget()
    for event in a.schedule():budget.advance(event)
    e.require(report['planned_budget_fixture']==budget.snapshot(),'E2_HOST_BUDGET')
    return True


def independent_host_reader(log,head):
    """Fresh JAX-free reader; independently reconstruct exact source digests."""
    import hashlib,json,subprocess,sys
    from importlib.machinery import PathFinder
    from . import hard30_admission as a
    import m463_push_ppo_train as t
    root=Path(__file__).resolve().parents[2]
    git=lambda *args:subprocess.check_output(['git',*args],cwd=root,timeout=30).decode().strip()
    e.require(git('rev-parse','HEAD')==head and git('symbolic-ref','--short','HEAD')=='experiment/iarl-v1-recovery' and not git('status','--porcelain','--untracked-files=no'),'E2_READER_HEAD')
    e.require(t.ssrpc_static_no_native(),'E2_READER_PREIMPORT')
    log=Path(log)
    e.require(log.is_file() and not log.is_symlink() and 0<log.stat().st_size<=16*1024*1024,'E2_READER_LOG')
    matches=[]
    for line in log.read_bytes().splitlines():
        if line.startswith(b'{'):
            try: value=json.loads(line)
            except (ValueError,UnicodeError):continue
            if isinstance(value,dict) and value.get('status')=='E2_EXACT_HOST_QUALIFICATION_PASS':matches.append(value)
    e.require(len(matches)==1,'E2_READER_REPORT_COUNT')
    report=matches[0]
    boot=t.ssrpc_bootstrap_identity(root)
    e.require(boot==t.PTR_R8A_STATIC_BOOT,'E2_READER_BOOT')
    source_blobs={k:git('rev-parse','HEAD:research/active_recovery/'+k) for k in E2_FILES}
    for k,v in source_blobs.items():a.source(root,'research/active_recovery/'+k,v)
    steps=exact_target_sources(root,sys.path)
    workers=held_worker_sources(root)
    spec=PathFinder.find_spec('brax',sys.path)
    e.require(spec is not None and spec.origin is not None,'E2_READER_BRAX')
    generated,brax=generated_held_source((Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes())
    sha=lambda value:hashlib.sha256(value.encode()).hexdigest()
    validate_host_report(report,head,source_blobs,{k:sha(v) for k,v in steps.items()},
                         sha(generated),brax,{k:sha(v) for k,v in workers.items()},boot)
    e.require(report['nvcc_compat_sha256']==t.H4R_LOCAL_SHA['nvcc_compat'],'E2_READER_NVCC_PIN')
    e.require(t.ssrpc_static_no_native(),'E2_READER_POSTIMPORT')
    print(json.dumps(dict(status='E2_INDEPENDENT_HOST_READER_PASS',head=head,
          production_authorized=False,native_verified=False,typed_restore_verified=False,
          final_admission_authorized=False,admission_status='HOLD'),
          sort_keys=True,allow_nan=False),flush=True)


# Final candidate-only production projection. No root marker is issued here.
# The accepted 38-test host receipt is evidence for the OLD exact source;
# Final admission delta regressions include the full Hard30 counter schedule.
PRODUCTION_MARKER='H4IARL_V1_HARD30M_E2_R2_GO'
PRODUCTION_ID='H4-IARL-V1-HARD30M-E2-R2'
PRODUCTION_OUTPUT='m463_runs/m470_h4_iarl_v1_hard30m_e2_r2'
R1_OUTPUT='m463_runs/m470_h4_iarl_v1_hard30m_e2_r1'
R1_HEAD='cf71688356c478de9b7a18a02b60240f40565249'
R1_PINS={
    'attempt.json':'2e0c5aadc2cccfd4d8137be2e9cb2a1a4d51bd73da172695f8cdb6768233169f',
    'worker.log':'b28277d0b4be7c505ecd22d6356aa2b675dbfe6d82fb6db82b00a05eab02e31e',
    'worker.started.json':'8a4d5613099c1e1deb47bfb3173342dd79ef05e67e6490e25bd5a9e289399dd1',
    'm463_brax_ppo_instrumented.py':'cf29145f04013708912e26299aaf0020b3d140f2f8187dfc3c9e9acc246ba1e1',
    'supervisor.failed.json':'f2ead370e1c8d5fd55fea4c08f5e0cfad047559be8b032eccaab01d9a6ec39b5',
    'dispatch.started.json':'a099f33cb3d510ea7ae094a73475f28aa6c6cb955172ed34d8ca9190999ca60d',
    'report.json':'f96d233b4a387b16c67c38abe7a85efb61a2cbf5ec9dfdd75bf05dde2680e897',
    'attempt_result.json':'f2ead370e1c8d5fd55fea4c08f5e0cfad047559be8b032eccaab01d9a6ec39b5',
}
R1_OUTER={
    '_outer.log':'6109a40e7f47d0fe2d45c62376a68c0822858e4016679a1e3359a7856014a9e7',
    '_outer.receipt.json':'ca01bddac50d3683546b49ed2f02ebf8e9748a37590e0cd4203914a51dd6213d',
}
PRIOR_STOP_HEAD='42d63c40a48f965a4ccd9117164fea37016b1c9a'
PRIOR_STOP_PINS={
    'report.json':'9adf59f9dc45607fefd57c6216c46751df840fb4605fd0eb0b8a862c2aed3573',
    'supervisor.failed.json':'8f73bdf2fa6094d24f2a52f1d9352f9393603d46f1bfefb20f232bb1d9de1d1f',
    'attempt_result.json':'8f73bdf2fa6094d24f2a52f1d9352f9393603d46f1bfefb20f232bb1d9de1d1f',
    'attempt.json':'7f4c96776aeae8d34bc48afc949252abcc57ac90d5622c8e9ce4c593797cbf9a',
    'worker.started.json':'9d897043840dc94bba9e0d32a72df3be2e7bb403814b9c3d55d3e1a13b0bceab',
    'dispatch.started.json':'8328d64f20cf518cf818ab4fd7ad60b2078b00afbe4d3dfdff592c90b40d3b8d',
    'worker.log':'263e58b883a1196c01a662c209cfe8eaa46b6c234d06cda7c0342ab5790d93c7',
    'm463_brax_ppo_instrumented.py':'cf29145f04013708912e26299aaf0020b3d140f2f8187dfc3c9e9acc246ba1e1',
}
PRIOR_STOP_OUTER={
    '_outer.log':'428b454c5338ca85c86a0ea8309d4835a46bc0ba505c484f1e055246f26b9eb4',
    '_outer.receipt.json':'136a8f7c59f649d3c4a6d030dbc7180273b30502f095083fb03249cdb28005d5',
}
PRODUCTION_LAUNCHER='m463_iarl_v1_hard30m_e2_launcher.sh'
ACCEPTED_HOST_HEAD='446c1e2efd3f7c57ec8be7be89c0afe53f4cf6f0'
ACCEPTED_HOST_LOG='5036bab82ed05c82348e7453b6594198a406d67dc751cbd2db1c53f0ec0c68c7'
ACCEPTED_HOST_RECEIPT='d275c1b232556a75e71354a042f6ad5d6625d9788e2e238a3438514840a28755'
ACCEPTED_HELD_SHA='0bb16ae11d02455ba9ddfc9a1d7ddb869064b3c7667cbfec8e7f742671c00794'
_PRODUCTION_CONTEXT=None


def production_contract():
    from . import hard30_admission as a
    q=admission_contract()
    q.update(id=PRODUCTION_ID,output=PRODUCTION_OUTPUT,prior_stop_head=PRIOR_STOP_HEAD,
             prior_stop_pins=dict(PRIOR_STOP_PINS),prior_stop_outer=dict(PRIOR_STOP_OUTER),
             accepted_host_head=ACCEPTED_HOST_HEAD,accepted_host_tests=38,
             accepted_host_log_sha256=ACCEPTED_HOST_LOG,
             accepted_host_receipt_sha256=ACCEPTED_HOST_RECEIPT,
             held_generated_sha256=ACCEPTED_HELD_SHA,delta_tests=7,
             r1_stop_head=R1_HEAD,r1_stop_pins=dict(R1_PINS),r1_stop_outer=dict(R1_OUTER),
             final_checkpoint_before_exposure=True,checkpoint_fsync_and_readback=True,
             additional_native_diagnostic_transitions=0,
             watchdog_seconds=a.WATCHDOG_SECONDS_PROPOSED,
             gpu_total_mib=12288,gpu_peak_fraction_exclusive=.95,
             output_cap_bytes=512*1024**2,log_cap_bytes=16*1024**2,
             disk_reserve_bytes=2*1024**3)
    return q


def guarded_generated_projection(held):
    from .hard30_e2_binding import patch
    return patch(held,(
        ("  raise RuntimeError('HARD30_EXT_GENERATED_EXECUTION_HOLD')\n",
         "  from research.active_recovery.hard30_e2_ledger import production_generated_guard\n"
         "  production_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn, ext_epoch_fn)\n"),
    ))


def production_generated_source(raw):
    import hashlib
    held,original=generated_held_source(raw)
    e.require(hashlib.sha256(held.encode()).hexdigest()==ACCEPTED_HELD_SHA,'E2_ACCEPTED_HELD_SHA')
    source=guarded_generated_projection(held)
    e.require(source.count('jax.lax.cond(r12_valid,r12_update,r12_reject,None)')==1,'E2_PRODUCTION_PRE_SGD_GUARD')
    return source,original


def production_authorization(root):
    """Exact R2 root-only marker; rejects every earlier consumed marker."""
    import hashlib,json,re,subprocess
    from . import hard30 as h,acceptance as a
    root=Path(root).resolve();raw=(root/'G1_RESEARCH_RULES.md').read_bytes()
    markers=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prefix=(PRODUCTION_MARKER+': ').encode()
    e.require(len(markers)==1 and markers[0].startswith(prefix),'E2_PRODUCTION_AUTHORIZATION_HELD')
    auth=json.loads(markers[0][len(prefix):])
    keys={'id','arm','output','source_head','contract_sha256','generated_sha256','projection_sha256','launcher_sha256','parent_sha256'}
    e.require(set(auth)==keys and auth['id']==production_contract()['id'] and auth['arm']=='cand'
              and auth['output']==PRODUCTION_OUTPUT and auth['parent_sha256']==h.PINS[h.FULL]
              and type(auth['source_head']) is str and re.fullmatch('[0-9a-f]{40}',auth['source_head']) is not None
              and all(type(auth[k]) is str and re.fullmatch('[0-9a-f]{64}',auth[k]) is not None
                      for k in ('contract_sha256','generated_sha256','projection_sha256','launcher_sha256','parent_sha256')),'E2_PRODUCTION_AUTH_SCHEMA')
    git=lambda *args:subprocess.check_output(['git',*args],cwd=root,timeout=30)
    e.require(git('symbolic-ref','--short','HEAD').strip()==b'experiment/iarl-v1-recovery'
              and git('rev-parse','HEAD^').decode().strip()==auth['source_head']
              and git('diff','--name-only','HEAD^','HEAD').strip()==b'G1_RESEARCH_RULES.md'
              and not git('status','--porcelain','--untracked-files=no').strip(),'E2_PRODUCTION_AUTH_HEAD')
    old=git('show',auth['source_head']+':G1_RESEARCH_RULES.md')
    e.require(raw==old+(b'' if old.endswith(b'\n') else b'\n')+markers[0]+b'\n','E2_PRODUCTION_AUTH_APPEND')
    e.require(auth['contract_sha256']==hashlib.sha256(a.canon(production_contract()).encode()).hexdigest(),'E2_PRODUCTION_CONTRACT')
    a.pin(root/PRODUCTION_LAUNCHER,auth['launcher_sha256'])
    return auth


def validate_prior_stop(root):
    """Preserve the exact failed E2 attempt; never reuse its namespace."""
    from . import hard30 as h
    old=Path(root).resolve()/h.OUT
    e.require(old.is_dir() and not old.is_symlink() and not old.parent.is_symlink()
              and {p.name for p in old.iterdir()}==set(PRIOR_STOP_PINS),'E2_R1_PRIOR_INVENTORY')
    for name,sha in PRIOR_STOP_PINS.items():h.pin(old/name,sha)
    for suffix,sha in PRIOR_STOP_OUTER.items():h.pin(Path(str(old)+suffix),sha)
    r1=Path(root).resolve()/R1_OUTPUT
    e.require(r1.is_dir() and not r1.is_symlink() and not r1.parent.is_symlink()
              and {p.name for p in r1.iterdir()}==set(R1_PINS),'E2_R2_PRIOR_INVENTORY')
    for name,sha in R1_PINS.items():h.pin(r1/name,sha)
    for suffix,sha in R1_OUTER.items():h.pin(Path(str(r1)+suffix),sha)


def validate_production_inputs(root,auth):
    from . import hard30 as h
    root=Path(root).resolve()
    e.require(production_authorization(root)==auth,'E2_PRODUCTION_INPUT_AUTH')
    validate_prior_stop(root)
    path=root/'m463_runs/m470_h4_iarl_v1_hard30m_e2_host_446c1e2'
    h.pin(path/'_outer.log',ACCEPTED_HOST_LOG)
    h.pin(path/'_outer.receipt.json',ACCEPTED_HOST_RECEIPT)
    h.parent_evidence(root)


def production_worker_sources(root):
    """Exact held worker/supervisor projection; gated by distinct authorization."""
    from .hard30_e2_binding import patch
    src=held_worker_sources(root)
    src['ptr_clear_lat_worker']=patch(src['ptr_clear_lat_worker'],(
        ("    raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')\n","    production_worker_gate(root,out,auth)\n"),
        ("k.startswith(('r12_','ptr_','iarl_','hard30_')) or k=='h4x_finite'",
         "k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_')) or k=='h4x_finite'"),
        ("ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn)",
         "ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn,cfg['ext_epoch_fn'])"),
    ))
    src['ptr_clear_lat_runtime_main']=patch(src['ptr_clear_lat_runtime_main'],(
        ("    raise RuntimeError('HARD30_SUPERVISOR_EXECUTION_HELD')\n","    production_entry_gate()\n"),
        ("from research.active_recovery.hard30_admission import production_main;production_main(sys.argv[1:])",
         "from research.active_recovery.hard30_e2_ledger import production_main;production_main(sys.argv[1:])"),
    ))
    return src


def production_worker_namespace(root,auth):
    """Bind private exact legacy reservation and E2 constructor/worker routes."""
    import copy,os
    from . import hard30 as h,hard30_admission as a
    from .hard30_e2_binding import production_native_type
    root=Path(root).resolve()
    e.require(production_authorization(root)==auth,'E2_NAMESPACE_AUTH')
    ns=held_worker_namespace(root)
    ns['PTR_CLEAR_LAT_OUT']=Path(PRODUCTION_OUTPUT)
    legacy=a.source(root,'m463_push_ppo_train.py',a.LEGACY['m463_push_ppo_train.py'])
    # This reservation is generic after its globals are rebound to the
    # unique Hard30 output, role and bootstrap variables.
    exec(compile(a.definition(legacy,'ptr_clear_lat_reservation'),'<E2 production reservation>','exec'),ns)
    reservation=ns['ptr_clear_lat_reservation']
    def entry_gate():
        e.require(production_authorization(root)==auth,'E2_ENTRY_AUTH')
    def worker_gate(r,out,got):
        entry_gate()
        e.require(Path(r)==root and out==root/PRODUCTION_OUTPUT and got==auth
                  and os.environ.get(ns['PTR_CLEAR_LAT_ROLE'])=='producer','E2_WORKER_GATE')
    def prepare(r,out,got,config):
        global _PRODUCTION_CONTEXT
        worker_gate(r,out,got);reservation(r,out,got,require_worker=True)
        e.require(_PRODUCTION_CONTEXT is None and all(v is None for k,v in vars(ns['legacy_module']).items()
                  if k.startswith('_PTR') and k.endswith('_CONTEXT')),'E2_CONTEXT_REUSE')
        _PRODUCTION_CONTEXT=dict(root=root,out=out,auth=copy.deepcopy(got),config=config,
                                 environment=None,callbacks=None,typ=None,claim=claim,epoch_fn=None,dispatched=False)
    def claim(environment,config):
        ctx=_PRODUCTION_CONTEXT
        e.require(ctx is not None and ctx['environment'] is None and type(environment) is ctx['typ']
                  and config is ctx['config'] and getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl',
                  'E2_CONSTRUCTOR_CLAIM')
        entry_gate();reservation(root,ctx['out'],auth,require_worker=True)
        ctx['environment']=environment
    def make(config):
        ctx=_PRODUCTION_CONTEXT
        e.require(ctx is not None and ctx['environment'] is None and ctx['config'] is config and ctx['typ'] is None,'E2_MAKE_CONTEXT')
        ctx['typ']=production_native_type(root,claim)
        environment=ctx['typ'](config=config)
        e.require(ctx['environment'] is environment,'E2_ENV_ID')
        return environment
    def bind(environment,audit,abort,chunk,epoch_fn):
        ctx=_PRODUCTION_CONTEXT
        e.require(ctx is not None and ctx['environment'] is environment and ctx['callbacks'] is None
                  and ctx['epoch_fn'] is None and all(callable(v) for v in (audit,abort,chunk,epoch_fn)),'E2_CALLBACK_BIND')
        ctx['callbacks']=(audit,abort,chunk);ctx['epoch_fn']=epoch_fn
    def spec():
        q=production_contract()
        return dict(id=q['id'],arm='cand',output=PRODUCTION_OUTPUT,rollouts=list(h.ROLLOUTS),
                    budget=dict(a.CAP),parent_sha256=h.PINS[h.FULL],promotion_authorized=False)
    ns.update(ptr_clear_lat_authorization=production_authorization,
              ptr_clear_lat_validate_inputs=validate_production_inputs,
              ptr_clear_lat_prepare_environment=prepare,ptr_clear_lat_make_environment=make,
              ptr_clear_lat_bind_callbacks=bind,ptr_clear_lat_guarded_generated_source=production_generated_source,
              ptr_clear_lat_spec=spec,production_worker_gate=worker_gate,production_entry_gate=entry_gate)
    for name,code in production_worker_sources(root).items():
        exec(compile(code,'<E2 production '+name+'>','exec'),ns)
    return ns


def production_constructor_precheck(root,claim):
    """Fail closed before importing a native constructor, including direct calls."""
    import os
    import m463_push_ppo_train as t
    ctx=_PRODUCTION_CONTEXT
    e.require(ctx is not None and ctx['claim'] is claim and ctx['root']==Path(root).resolve()
              and ctx['environment'] is None and ctx['dispatched'] is False,'E2_NATIVE_CONSTRUCTOR_HELD')
    auth=production_authorization(root);out=ctx['out']
    e.require(auth==ctx['auth'] and os.environ.get('IARL_V1_HARD30M_CHILD_ROLE')=='producer'
              and os.environ.get('IARL_V1_HARD30M_BOOTSTRAP_SHA256')==t.ssrpc_bootstrap_identity(root),'E2_CONSTRUCTOR_ROLE')
    e.require(t.ssrpc_read_json(out/'attempt.json',65536)==dict(authorization=auth,authorization_head=t.ptr_head(root),parent_pid=os.getppid())
              and t.ssrpc_read_json(out/'worker.started.json',65536)==dict(authorization=auth,pid=os.getpid())
              and not (out/'dispatch.started.json').exists() and not (out/'dispatch.started.json').is_symlink(),'E2_CONSTRUCTOR_RESERVATION')


def production_generated_guard(audit,generated_file,environment,resume,abort_fn,chunk_fn,epoch_fn):
    """No dispatch unless a unique authorized producer owns all callbacks."""
    import os
    from . import hard30 as h,hard30_admission as a
    import m463_push_ppo_train as t
    ctx=_PRODUCTION_CONTEXT
    e.require(ctx is not None and callable(epoch_fn) and ctx['epoch_fn'] is epoch_fn
              and ctx['dispatched'] is False,'E2_GENERATED_CONTEXT')
    root,out,auth=(ctx[k] for k in ('root','out','auth'))
    e.require(production_authorization(root)==auth and os.environ.get('IARL_V1_HARD30M_CHILD_ROLE')=='producer'
              and os.environ.get('IARL_V1_HARD30M_BOOTSTRAP_SHA256')==t.ssrpc_bootstrap_identity(root),'E2_GENERATED_ROLE')
    att=t.ssrpc_read_json(out/'attempt.json',65536);w=t.ssrpc_read_json(out/'worker.started.json',65536)
    e.require(att==dict(authorization=auth,authorization_head=t.ptr_head(root),parent_pid=os.getppid())
              and w==dict(authorization=auth,pid=os.getpid())
              and not (out/'dispatch.started.json').exists() and not (out/'dispatch.started.json').is_symlink(),'E2_GENERATED_RESERVATION')
    e.require(ctx['environment'] is environment and type(environment) is ctx['typ'] and ctx['callbacks'] is not None
              and all(x is y for x,y in zip(ctx['callbacks'],(audit,abort_fn,chunk_fn))) and getattr(audit,'ptr_auth',None)==auth,'E2_GENERATED_CALLBACKS')
    e.require(getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl'
              and getattr(environment,'_r12_red_timing',False) is True and getattr(environment,'_r12',False) is True
              and getattr(environment,'_h4_arm',None)=='control','E2_GENERATED_FLAGS')
    e.require(Path(generated_file).resolve()==out/'m463_brax_ppo_instrumented.py'
              and Path(resume).resolve()==root/h.PARENT/h.FULL,'E2_GENERATED_PATH')
    h.pin(Path(generated_file),auth['generated_sha256']);h.pin(Path(resume),h.PINS[h.FULL])
    r=t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap'])
    e.require(r['status']=='RUNNING' and r['authorization']==auth and r['parent']==h.parent_evidence(root)
              and r['budget']==a.Budget().snapshot() and not r['operational_rows'] and not r['artifacts']
              and not r['clear_chunks'] and not r['clear_epochs'],'E2_GENERATED_REPORT')
    t.h4x_write_json(out/'dispatch.started.json',t.ptr_r4b_dispatch_receipt(att,w),exclusive=True)
    ctx['dispatched']=True


def production_main(argv):
    """Future one-use supervisor/producer/reader; no native import before GO."""
    import hashlib,os,sys,unittest
    from importlib.machinery import PathFinder
    import m463_push_ppo_train as t
    root=Path(__file__).resolve().parents[2]
    auth=production_authorization(root)
    e.require(t.ssrpc_static_no_native(),'E2_PRODUCTION_PREIMPORT')
    validate_production_inputs(root,auth)
    pins=production_describe()
    for k in ('contract_sha256','generated_sha256','projection_sha256','launcher_sha256'):
        e.require(pins[k]==auth[k],'E2_PRODUCTION_PIN '+k)
    from . import acceptance as acc
    import re
    allowed={'IARL_V1_HARD30M_CHILD_ROLE','IARL_V1_HARD30M_BOOTSTRAP_SHA256'}
    legacy={v for k,v in vars(t).items() if type(v) is str and re.fullmatch('[A-Z0-9_]+',v)
            and (k.endswith('_ROLE') or k.endswith('_BOOT') or v.endswith('_ROLE') or v.endswith('_BOOTSTRAP_SHA256'))}
    legacy.update(('IARL_V1_R2_CHILD_ROLE','IARL_V1_R2_BOOTSTRAP_SHA256',
                   'IARL_UHP_CAND_CHILD_ROLE','IARL_UHP_CAND_BOOTSTRAP_SHA256',
                   'IARL_UHP_CTRL_CHILD_ROLE','IARL_UHP_CTRL_BOOTSTRAP_SHA256',
                   'IARL_EXT_NQ1_CHILD_ROLE','IARL_EXT_NQ1_BOOTSTRAP_SHA256'))
    e.require(not (legacy-allowed).intersection(os.environ),'E2_PRODUCTION_ROLE_CONFLICT')
    # No replay of the accepted 38 tests. New tests are pure host delta checks.
    if os.environ.get('IARL_V1_HARD30M_CHILD_ROLE') is None:
        suite=unittest.defaultTestLoader.loadTestsFromName('research.active_recovery.test_hard30_e2_ledger.FinalAdmissionDeltaTest')
        e.require(suite.countTestCases()==7,'E2_DELTA_INVENTORY')
        result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
        e.require(result.wasSuccessful() and result.testsRun==7 and not result.skipped and not result.expectedFailures,'E2_DELTA_TESTS')
        print('E2_FINAL_DELTA_PASS 7/7',flush=True)
    ns=production_worker_namespace(root,auth)
    e.require(t.ssrpc_static_no_native(),'E2_PRODUCTION_PRE_DISPATCH')
    return ns['ptr_clear_lat_runtime_main'](argv)


def production_describe():
    """Read-only exact prospective source inventory; never authorizes execution."""
    import hashlib,sys
    from importlib.machinery import PathFinder
    from . import acceptance as a,runtime
    from .hard30_e2_binding import patch
    import m463_push_ppo_train as t
    root=Path(__file__).resolve().parents[2]
    e.require(t.ssrpc_static_no_native() and t.ssrpc_bootstrap_identity(root)==t.PTR_R8A_STATIC_BOOT,'E2_DESCRIBE_BOOT')
    validate_prior_stop(root)
    spec=PathFinder.find_spec('brax',sys.path)
    e.require(spec is not None and spec.origin is not None,'E2_DESCRIBE_BRAX')
    source,original=production_generated_source((Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes())
    steps=exact_target_sources(root,sys.path);workers=production_worker_sources(root)
    defs=runtime.constructor_definitions(runtime.constructor_source(root))
    constructors={
        'CoverageJoystick':patch(defs['CoverageJoystick'],(
            ("        from m463_push_ppo_train import ptr_r12_red_environment_claim\n        ptr_r12_red_environment_claim(self,config)",
             "        _iarl_constructor_claim(self,config)"),
            ("super().__init__(task=task, config=config)","super(CoverageJoystick,self).__init__(task=task, config=config)"))),
        'PTRRedHeldCoverageJoystick':patch(defs['PTRRedHeldCoverageJoystick'],(
            ("CoverageJoystick.__init__(self,stage=","_iarl_coverage_init(self,stage="),))}
    held_worker_namespace(root)
    e.require(t.ssrpc_static_no_native(),'E2_DESCRIBE_NO_NATIVE')
    sha=lambda v:hashlib.sha256(v.encode()).hexdigest()
    projection=dict(step_sha256={k:sha(v) for k,v in steps.items()},
                    worker_sha256={k:sha(v) for k,v in workers.items()},
                    constructor_sha256={k:sha(v) for k,v in constructors.items()})
    return dict(head=t.ptr_head(root),id=PRODUCTION_ID,output=PRODUCTION_OUTPUT,
                contract_sha256=sha(a.canon(production_contract())),
                generated_sha256=sha(source),brax_sha256=original,
                projection_sha256=sha(a.canon(projection)),**projection,
                launcher_sha256=hashlib.sha256((root/PRODUCTION_LAUNCHER).read_bytes()).hexdigest(),
                production_authorized=False)


def qualification_main(argv=None):
    """E2 exact target HOST only. Reuse the proven bootstrap, not old test receipt."""
    from . import hard30_admission as a
    from .hard30_e2_binding import patch
    root=Path(__file__).resolve().parents[2]
    name='research/active_recovery/hard30_admission.py'
    original=a.source(root,name,'aaeaf57555c077668cad088c05c66a0267d51b70')
    code=patch(a.definition(original,'qualification_main'),(
        ("    steps=h.projected_sources(root)","    steps=exact_target_sources(root,sys.path)"),
        ("'test_hard30.py','test_hard30_admission.py')",
         "'test_hard30.py','test_hard30_admission.py','hard30_extended.py','hard30_e2_binding.py','hard30_e2_ledger.py','test_hard30_extended.py','test_hard30_e2_ledger.py')"),
        ("        'research.active_recovery.test_hard30','research.active_recovery.test_hard30_admission'])",
         "        'research.active_recovery.test_hard30_extended','research.active_recovery.test_hard30_e2_ledger'])"),
        ("suite.countTestCases()==18","suite.countTestCases()==E2_TEST_COUNT"),
        ("result.testsRun==18","result.testsRun==E2_TEST_COUNT"),
        ("status='EXACT_HOST_QUALIFICATION_PASS'","status='E2_EXACT_HOST_QUALIFICATION_PASS'"),
        ("source_blobs=names,step_sha256=",
         "source_blobs=names,extended_source_blobs={k:git('rev-parse','HEAD:research/active_recovery/'+k) for k in ('hard30_extended.py','hard30_e2_binding.py','hard30_e2_ledger.py','test_hard30_extended.py','test_hard30_e2_ledger.py')},step_sha256="),
        ("production_authorized=False,promotion_authorized=False)","production_authorized=False,final_admission_authorized=False,promotion_authorized=False,admission_contract=admission_contract())"),
    ))
    ns=dict(vars(a),__name__=__name__,exact_target_sources=exact_target_sources,
            held_worker_namespace=held_worker_namespace,held_worker_sources=held_worker_sources,
            generated_held_source=generated_held_source,E2_TEST_COUNT=E2_TEST_COUNT,
            admission_contract=admission_contract)
    exec(compile(code,'<E2 exact host qualification>','exec'),ns)
    return ns['qualification_main'](argv)


if __name__=='__main__':
    qualification_main()
