"""Private SCPHC R3 integration components. Construction and dispatch HELD.
No JAX import, policy load, native step or optimizer invocation here.
Historical E2 source is never edited. Context and numeric contract are explicit.
"""
import hashlib
try:
    from . import scphc_r3_held as r
except ImportError:
    import scphc_r3_held as r

PENDING, SAFE, UNSAFE, OTHER, TERMINAL, INVALID, CENSORED, NONEXPOSED, INACTIVE = range(9)
CARRY = ('level','half','outcome','streak','unsafe','old_chain','cal_streak')
FIELDS = tuple('sc3_'+side+'_'+k for side in ('pre','post') for k in CARRY)+('sc3_draw','sc3_active','sc3_legacy_mag')
PINS = {'hard30.py':'7c6a37fa497ff42a30d489efaf06810c4c36aa90',
        'hard30_e2_binding.py':'5fdb47ea56f97de43dc58da69122ef39bc06e5e5',
        'hard30_e2_ledger.py':'2e479f56b2459b6c141e4c7f336056597c0a95ab'}

def blank(xp,shape=()):
    return {k:xp.full(shape,v,xp.int32) for k,v in zip(CARRY,(-1,0,INACTIVE,0,0,0,0))}

def init_info(xp,info):
    s=blank(xp)
    return dict(info,sc3_carry=s,sc3_active_table=xp.full((24,),-1,xp.int32),
                sc3_half_now=xp.asarray(0,xp.int32),
                **{'sc3_'+side+'_'+k:v for side in ('pre','post') for k,v in s.items()},
                sc3_draw=xp.asarray(0.,xp.float32),sc3_active=xp.asarray(-1,xp.int32),
                sc3_legacy_mag=xp.asarray(0.,xp.float32))

def context(xp,state,active,half):
    """Apply only at a budgeted chunk edge; no native reset or RNG consumption."""
    keys=tuple(sorted({(p,m) for p,m,_,_ in r.CELLS}))
    r.require(set(active)==set(keys) and all(type(v) is int and 0<=v<5 for v in active.values()) and type(half) is int and half in (1,2),'CONTEXT')
    info=state.info;table=xp.asarray([active[k] for k in keys],xp.int32)
    return state.replace(info={**info,'sc3_active_table':xp.broadcast_to(table,info['sc3_active_table'].shape),
                              'sc3_half_now':xp.full_like(info['sc3_half_now'],half)})

def cell_index(xp,p,m):
    return xp.clip((p-2)*6+(m%6),0,23)

def assignment(xp,old,boundary,p,m,active,half,draw):
    hard=p>=2; i=xp.int32
    table=xp.asarray([r.level_cdf(k) for k in range(5)],xp.float32)
    level=xp.sum(draw[...,None]>=table[xp.clip(active,0,4)],axis=-1).astype(i)
    start=dict(level=xp.where(hard,level,-1),half=xp.where(hard,half,0),
               outcome=xp.where(hard,PENDING,INACTIVE),streak=xp.zeros_like(p),unsafe=xp.zeros_like(p),old_chain=xp.where(hard,1,0),cal_streak=xp.zeros_like(p))
    return {k:xp.where(boundary,start[k],old[k]).astype(i) for k in CARRY}

def prepare(xp,info,boundary,ext_s,event,magnitude,draw):
    p,m=ext_s['profile'],ext_s['motion'];hard=p>=2
    active=xp.where(hard,info['sc3_active_table'][cell_index(xp,p,m)],-1).astype(xp.int32)
    pre=assignment(xp,info['sc3_carry'],boundary,p,m,active,info['sc3_half_now'],draw)
    selected=r.native_dose(xp,hard,event,pre['level'],ext_s['count']+xp.int32(1),magnitude)
    fields={'sc3_pre_'+k:v for k,v in pre.items()}
    fields.update(sc3_draw=draw,sc3_active=active,sc3_legacy_mag=xp.where(event,magnitude,xp.float32(0)))
    return selected,fields

def advance(xp,pre,x):
    """Vector recovery transition over retained actual rows, before AutoReset.
    E2 remains authoritative for scheduler count/age and original survival.
    """
    i=xp.int32;f=xp.float32
    p=x['ext_pre_profile'];hard=p>=2;event=x['m463_event']==1
    n=x['ext_post_count'];age=x['ext_pre_age'];last=x['ext_post_last'];limit=xp.where(p==4,3,2)
    live=hard&(pre['outcome']==PENDING);terminal=x['r12_terminal']==1
    refresh=x['h4_refresh']==1;timeout=x['r12_timeout']==1
    cens=refresh|timeout|(x['ext_row_outcome']==3)  # E2 CENSORED
    sync=x['ptr_coherent']==1; safe=x['iarl_safe']==1
    sample=x['iarl_post_sample'];tilt=x['ptr_tilt'];lin=x['iarl_track_l'];ang=x['iarl_track_a']
    valid=(x['iarl_post_valid']==1)&xp.all(xp.isfinite(sample),axis=-1)&xp.all(sample[...,:2]>=0,axis=-1)
    valid=valid&xp.isfinite(tilt)&(tilt>=0)&(tilt<=180)&xp.isfinite(lin)&(lin>=0)&(lin<=1)&xp.isfinite(ang)&(ang>=0)&(ang<=f(.75))
    valid=valid&((x['iarl_safe']==0)|(x['iarl_safe']==1))
    # Native command change is a recorded censor, not a proxy success.
    changed=x['h4_changed']==1
    bad=live&(~valid|(~sync&~refresh&~timeout&~changed))
    tick=live&~event&(n==limit);k=age-last
    tail=tick&(k>=91)&(k<=100)
    good=safe&(xp.max(sample[...,:2],axis=-1)>=f(r.LOAD))&(tilt<=15)&(lin>=f(r.TRACK_L))&(ang>=f(r.TRACK_A))
    streak=xp.where(event&live,0,xp.where(tail,xp.where(good,xp.minimum(pre['streak']+1,10),0),pre['streak']))
    unsafe=xp.where(event&live,0,xp.where(tail,((pre['unsafe']==1)|~safe).astype(i),pre['unsafe']))
    old,_,_=r.actual_dose_masks(xp,hard,event,pre['level'],x['ext_pre_count']+i(1),x['m463_magnitude'])
    chain=xp.where(live&event,((pre['old_chain']==1)&old).astype(i),pre['old_chain'])
    done=tick&(k==100)
    outcome=xp.where(bad,INVALID,xp.where(refresh|timeout|changed,xp.where(n>0,CENSORED,NONEXPOSED),
              xp.where(terminal,xp.where(n>0,TERMINAL,NONEXPOSED),xp.where(cens,xp.where(n>0,CENSORED,NONEXPOSED),
              xp.where(done,xp.where(unsafe==1,UNSAFE,xp.where(streak==10,SAFE,OTHER)),PENDING)))))
    outcome=xp.where(live,outcome,pre['outcome']).astype(i)
    bad=bad|(hard&event&~live)|(tick&((k<1)|(k>100)))
    cal_tick=live&~event&(n==0)&(age>=190)&(age<=199)
    cal_good=valid&sync&good&~terminal&~timeout&~refresh&~changed
    cal_streak=xp.where(cal_tick,xp.where(cal_good,xp.minimum(pre['cal_streak']+1,10),0),pre['cal_streak'])
    return dict(pre,outcome=outcome,streak=streak.astype(i),unsafe=unsafe.astype(i),old_chain=chain.astype(i),cal_streak=cal_streak.astype(i)),bad

def finish(xp,info):
    pre={k:info['sc3_pre_'+k] for k in CARRY};post,_=advance(xp,pre,info)
    return dict(info,sc3_carry=post,**{'sc3_post_'+k:v for k,v in post.items()})

def recovery_bad(xp,data,before,after):
    """Independent actual-row reconstruction. OR with unchanged V1 replay and
    dose-aware private E2 lifecycle, BEFORE optimizer/normalizer mutation.
    """
    x=data.extras['state_extras'];sh=data.discount.shape;i=xp.int32;f=xp.float32
    r.require(len(sh)==2,'BATCH_SHAPE')
    for k in FIELDS:
        r.require(x[k].shape==sh and x[k].dtype==(f if k in ('sc3_draw','sc3_legacy_mag') else i),'ROW_SCHEMA '+k)
    p,m=x['ext_pre_profile'],x['ext_pre_motion'];hard=p>=2;b=x['h4_boundary']==1;event=x['m463_event']==1
    table=before['sc3_active_table'];half=before['sc3_half_now']
    r.require(table.shape==sh[:1]+(24,) and table.dtype==i and half.shape==sh[:1] and half.dtype==i,'CONTEXT_SCHEMA')
    r.require(after['sc3_active_table'].shape==table.shape and after['sc3_half_now'].shape==half.shape,'CONTEXT_AFTER_SCHEMA')
    active=xp.take_along_axis(table,cell_index(xp,p,m),axis=1);active=xp.where(hard,active,-1).astype(i)
    bad=(x['sc3_active']!=active)|(hard&((active<0)|(active>4)))|((half[:,None]<1)|(half[:,None]>2))
    bad=bad|xp.any(table!=after['sc3_active_table'],axis=-1)[:,None]|(half[:,None]!=after['sc3_half_now'][:,None])
    draw=x['sc3_draw'];bad=bad|~xp.isfinite(draw)|(draw<0)|(draw>=1)
    pre={k:x['sc3_pre_'+k] for k in CARRY};post={k:x['sc3_post_'+k] for k in CARRY}
    previous={}
    for k in CARRY:
        a,z=before['sc3_carry'][k],after['sc3_carry'][k]
        r.require(a.shape==z.shape==sh[:1] and a.dtype==z.dtype==i,'CARRY_SCHEMA '+k)
        previous[k]=xp.concatenate((a[:,None],post[k][:,:-1]),axis=1)
        bad=bad|(post[k][:,-1:]!=z[:,None])
    want=assignment(xp,previous,b,p,m,active,half[:,None],draw)
    for k in CARRY:bad=bad|(pre[k]!=want[k])
    bad=bad|(b&(previous['outcome']==PENDING))
    bad=bad|(hard&((pre['half']<1)|(pre['half']>2)|(pre['outcome']<PENDING)|(pre['outcome']>NONEXPOSED)|(pre['streak']<0)|(pre['streak']>10)|(pre['unsafe']<0)|(pre['unsafe']>1)|(pre['old_chain']<0)|(pre['old_chain']>1)|(pre['cal_streak']<0)|(pre['cal_streak']>10)))
    bad=bad|(~hard&(pre['outcome']!=INACTIVE))
    bad=bad|r.actual_dose_bad(xp,hard,event,pre['level'],x['ext_pre_count']+i(1),x['sc3_legacy_mag'],x['m463_magnitude'])
    expected,invalid=advance(xp,pre,x);bad=bad|invalid|(expected['outcome']==INVALID)
    for k in CARRY:bad=bad|(post[k]!=expected[k])
    obs=data.next_observation['privileged_state'];r.require(obs.shape[:2]==sh and obs.shape[-1]>=115 and obs.dtype==f,'TRACK_OBS')
    u=xp.stack([x['ptr_pre_native_'+str(j)] for j in range(3)],axis=-1)
    lin=xp.exp(-xp.sum((u[...,:2]-obs[...,112:114])**2,axis=-1)/f(.25));ang=f(.75)*xp.exp(-(u[...,2]-obs[...,105])**2/f(.25))
    check=hard&(pre['outcome']==PENDING)&(x['r12_terminal']==0)&(x['ptr_coherent']==1)
    bad=bad|(check&(~xp.isfinite(lin)|~xp.isfinite(ang)|(xp.abs(lin-x['iarl_track_l'])>f(2e-6))|(xp.abs(ang-x['iarl_track_a'])>f(2e-6))))
    return bad

def blob(s):
    b=s.encode('utf8');return hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()

def patch(s,edits):
    out=s
    for a,b in edits:
        r.require(out.count(a)==1 and b not in out,'ANCHOR '+a[:60]);out=out.replace(a,b,1)
    back=out
    for a,b in reversed(edits):
        r.require(back.count(b)==1,'REVERSE_ANCHOR');back=back.replace(b,a,1)
    r.require(back==s,'REVERSE');compile(out,'<SCPHC R3 held>','exec');return out

def project_sources(root,joystick_source):
    """Actual coverage and V1 source projections; no native type construction."""
    from pathlib import Path
    from . import hard30_e2_binding as e2
    for name,pin in PINS.items():
        r.require(blob((Path(root)/'research/active_recovery'/name).read_bytes().decode('utf8'))==pin,'PIN '+name)
    code=e2.project_sources(root,joystick_source)
    code['coverage']=patch(code['coverage'],(
        ('    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n',
         '    sc3_draw = jax.random.uniform(jax.random.fold_in(k_start, 31001), (), dtype=jp.float32)\n    magnitude, sc3_fields = sc3.prepare(jp,info,boundary,ext_s,event,magnitude,sc3_draw)\n    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n'),
        ("    out['ext_carry'] = {k:jp.where(ext_hard,ext_nxt[k],ext_s[k]) for k in ext.CARRY}\n",
         "    out['ext_carry'] = {k:jp.where(ext_hard,ext_nxt[k],ext_s[k]) for k in ext.CARRY}\n    out.update(sc3_fields)\n")))
    code['v1']=patch(code['v1'],(('    return after.replace(info=info,reward=out[\'delivered\'])\n',
        '    info=sc3.finish(jp,info)\n    return after.replace(info=info,reward=out[\'delivered\'])\n'),))
    return code

def project_lifecycle(source):
    """Only replace legacy magnitude minimum in the private E2 function.
    Caller MUST also OR recovery_bad (including actual_dose_bad)."""
    r.require(blob(source)==PINS['hard30_e2_ledger.py'],'LEDGER_PIN')
    import ast
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='lifecycle_bad']
    r.require(len(nodes)==1,'LIFECYCLE_FUNCTION');n=nodes[0]
    s='\n'.join(source.splitlines()[n.lineno-1:n.end_lineno])+'\n'
    return patch(s,(('(mag<xp.where(pre[\'count\']==0,f(.45),f(.35)))','(mag<f(.07))'),))

def held_actual_batch(root,xp,data,before,after,before_done,after_done):
    """Explicit combined guard; never called by historical generated PPO."""
    from pathlib import Path
    from . import hard30_e2_ledger as e2
    source=(Path(root)/'research/active_recovery/hard30_e2_ledger.py').read_bytes().decode('utf8')
    ns=dict(vars(e2));exec(compile(project_lifecycle(source),'<R3 lifecycle>','exec'),ns)
    guard,_=e2._reward_replay();x=data.extras['state_extras']
    return guard(xp,data,before,after,before_done,after_done)|ns['lifecycle_bad'](xp,x,before,after,data.discount,data.observation['state'],data.observation['privileged_state'])|recovery_bad(xp,data,before,after)

COUNT_NAMES=('assigned','exposed','nonexposed','safe','live_unsafe','live_other','terminal','invalid','censored')

def histogram(xp,idx,mask,size):
    """Fixed-size integer scatter, no dense (lanes,ticks,cells) tensor."""
    v=xp.zeros((size,),xp.int32);idx=xp.clip(idx.reshape(-1),0,size-1);w=mask.reshape(-1).astype(xp.int32)
    if hasattr(v,'at'):return v.at[idx].add(w)
    xp.add.at(v,idx,w);return v

def compact_reduce(xp,x,valid):
    p,m=x['ext_pre_profile'],x['ext_pre_motion'];hard=p>=2;level=x['sc3_pre_level'];half=x['sc3_pre_half']
    cell=cell_index(xp,p,m);idx=(cell*6+level)*2+half-1
    event=x['m463_event']==1;ordinal=x['ext_pre_count']+1
    close=hard&(x['sc3_pre_outcome']==PENDING)&(x['sc3_post_outcome']!=PENDING)
    masks=[hard&(x['h4_boundary']==1),hard&event&(ordinal==1)]
    masks += [close&(x['sc3_post_outcome']==k) for k in (NONEXPOSED,SAFE,UNSAFE,OTHER,TERMINAL,INVALID,CENSORED)]
    counts=xp.stack([histogram(xp,idx,mask&valid,288) for mask in masks],axis=-1)
    old,sentinel,light=r.actual_dose_masks(xp,hard,event,level,ordinal,x['m463_magnitude'])
    dose_idx=(cell*6+x['m463_direction'])*3+ordinal-1
    dose=xp.stack([histogram(xp,dose_idx,z&valid,432) for z in (old,sentinel,light)],axis=-1)
    tail=hard&(x['ext_pre_count']==2)&(x['sc3_pre_old_chain']==1)&(x['h4_tick_kind']==2)&(x['h4_tick_age']==100)&(x['h4_tick_survived']==1)
    cal=hard&(x['sc3_pre_outcome']==PENDING)&(x['sc3_post_outcome']==PENDING)&(x['ext_pre_age']==199)&(x['ext_post_count']==0)&~event
    ci=cell*2+half-1
    cal_counts=xp.stack([histogram(xp,ci,z&valid,48) for z in (cal,cal&(x['sc3_post_cal_streak']==10))],axis=-1)
    upper=histogram(xp,dose_idx,sentinel&(x['m463_magnitude']>=xp.float32(.55))&valid,432)
    return dict(sc3_counts=counts,sc3_dose=dose,sc3_old_tail=histogram(xp,cell,tail&valid,24),sc3_cal=cal_counts,sc3_upper=upper)

def snapshot(np,info):
    """Host edge from committed state, not prepared next episode."""
    c=info['sc3_carry'];e=info['ext_carry'];p,m,n=(np.asarray(e[k]) for k in ('profile','motion','count'))
    shape=p.shape
    r.require(len(shape)==1 and 0<shape[0]<=8192 and all(np.asarray(v).shape==shape and np.asarray(v).dtype==np.int32 for v in (*c.values(),p,m,n)),'EDGE_SCHEMA')
    r.require(set(c)==set(CARRY),'EDGE_CARRY_KEYS')
    hard=p>=2;live=hard&(c['outcome']==PENDING)
    r.require(bool(np.all(np.where(hard,(c['outcome']>=PENDING)&(c['outcome']<=NONEXPOSED),c['outcome']==INACTIVE))),'EDGE_OUTCOME')
    r.require(bool(np.all(~hard|((c['level']>=0)&(c['level']<=5)&(c['half']>=1)&(c['half']<=2)))),'EDGE_KEY')
    r.require(bool(np.all(~hard|((p<=5)&(m>=0)&(m<12)&np.where(p==3,m>=6,m<6)&(n>=0)&(n<=np.where(p==4,3,2))))),'EDGE_PROFILE')
    idx=(cell_index(np,p,m)*6+c['level'])*2+c['half']-1
    return np.stack([histogram(np,idx,live&(n==0),288),histogram(np,idx,live&(n>0),288)],axis=-1)

def read_chunk(np,counts,dose,tail,before,after,old_metrics,cap,half):
    """Reconcile new committed histogram with independent E2 cell inventory.
    E2 read_chunk must independently validate old_metrics and E2 edges first.
    No trust in a new producer's asserted success or exposure status.
    """
    arrays=(counts,dose,tail,before,after);shapes=((288,9),(432,3),(24,),(288,2),(288,2))
    r.require(type(cap) is int and 0<cap<=5*262144 and half in (1,2),'CHUNK_CAP')
    for a,sh in zip(arrays,shapes):
        r.require(a.shape==sh and a.dtype.kind in 'iu' and bool(np.all((a>=0)&(a<=cap))),'HIST_SCHEMA')
    counts,dose,tail,before,after=(a.astype(np.int64) for a in arrays)
    r.require(int(before.sum())<=8192 and int(after.sum())<=8192,'EDGE_CAP')
    a,e,no,s,u,o,t,iv,c=counts.T
    r.require(not np.any(iv) and int(a.sum())<=cap,'COMMITTED_INVALID')
    r.require(np.array_equal(before[:,0]+a,e+no+after[:,0]),'UNEXPOSED_BALANCE')
    r.require(np.array_equal(before[:,1]+e,s+u+o+t+c+after[:,1]),'EXPOSED_BALANCE')
    r.require(not np.any(a.reshape(24,6,2)[:,:,2-half]),'ASSIGN_HALF')
    z=counts.reshape(24,12,9).sum(axis=1);d=dose.reshape(24,6,3,3)
    r.require(bool(np.all(d[...,1]<=d[...,0])) and int(d[...,0].sum()+d[...,2].sum())<=cap,'DOSE_PARTITION')
    keys=sorted({(p,m) for p,m,_,_ in r.CELLS})
    for j,(p,m) in enumerate(keys):
        v=lambda k:old_metrics[f'ext_cell_{p}_{m}_{k}']
        r.require(int(z[j,0])==v('assigned_1') and int(z[j,1])==v('executed_1'),'E2_ASSIGN_BIND')
        r.require(int(z[j,3:6].sum())==v('success') and int(z[j,6])==v('failed') and int(z[j,2]+z[j,8])==v('censored') and int(z[j,8])==v('censored_exposed'),'E2_OUTCOME_BIND')
        for direction in range(6):
            for ordinal in range(3):
                r.require(int(d[j,direction,ordinal,0]+d[j,direction,ordinal,2])==v(f'dir_{ordinal+1}_{direction}'),'E2_DOSE_BIND')
        r.require(int(tail[j])<=v('tail_second_100'),'E2_TAIL_BIND')
    return True

def epoch_counters(np,rows,epoch,active):
    """Rebuild R3 cohort counters from accepted E2-linked chunks. Caller must
    independently verify the actual E2 committed chunk and persist its identity.
    Pending lanes at final reset stay unresolved in progression denominator.
    """
    r.require(type(epoch) is int and 1<=epoch<=6 and len(rows)==4,'EPOCH')
    edge=np.zeros((288,2),np.int64);total=np.zeros((288,9),np.int64);chunks=[]
    for j,row in enumerate(rows):
        r.require(row['index']==4*(epoch-1)+j+1 and row['source']=='TRAIN' and row['committed'] is True and row['guarded'] is True,'CHUNK_PROVENANCE')
        counts,dose,tail,before,after=(np.asarray(row[k]) for k in ('counts','dose','tail','before','after'))
        r.require(np.array_equal(before,edge),'CHUNK_EDGE')
        read_chunk(np,counts,dose,tail,before,after,row['old_metrics'],(5,5,5,4)[j]*262144,1 if j<2 else 2)
        total+=counts;edge=after.copy();cells={}
        for k,key in enumerate(r.CELLS):
            x=dict(zip(COUNT_NAMES,map(int,total[k])));x.update(pending_unexposed=int(edge[k,0]),pending_exposed=int(edge[k,1]));cells[key]=x
        chunks.append(dict(epoch=epoch,index=row['index'],source='TRAIN',committed=True,guarded=True,cells=cells))
    calibration=calibration_from_rows(np,rows)
    return r.epoch_reference(chunks,epoch,active,calibration)

# Private native namespace; importing this module never imports JAX.
def held_native_type(root):
    import inspect
    import sys
    from pathlib import Path
    import jax.numpy as jp
    import m463_coverage_env as legacy
    from mujoco_playground._src.locomotion.g1 import joystick
    from . import env,hard30,state,reward,hard30_extended as e,hard30_e2_binding as e2,hard30_e2_ledger as el
    sc3=sys.modules[__name__]
    code=project_sources(root,Path(inspect.getfile(joystick)).read_text())
    n=dict(vars(joystick),ext=e);exec(compile(code['native'],'<R3 native>','exec'),n)
    sn=dict(vars(state));exec(compile(code['state'],'<R3 state>','exec'),sn)
    rn=dict(vars(reward),carry_valid=sn['carry_valid']);exec(compile(code['reward'],'<R3 reward>','exec'),rn)
    ln=dict(vars(legacy),hard30=hard30,ext=e,ext_ledger=el,sc3=sc3,COMMANDS=jp.asarray(e.COMMANDS,jp.float32),ext_native_step=n['ext_native_step'])
    for key in ('ptr_transition','coverage','ptr','clear'):exec(compile(code[key],'<R3 '+key+'>','exec'),ln)
    vn=dict(vars(env),ext=e,sc3=sc3,transition=rn['transition'],hard30_clear_step=ln['hard30_clear_step'])
    exec(compile(code['v1'],'<R3 V1>','exec'),vn)
    class HeldSCPHCJoystick(env.IARLHeldCoverageJoystick):
        def __init__(self,*,config):
            raise RuntimeError('SCPHC_R3_NATIVE_CONSTRUCTOR_HELD')
        def reset(self,rng):
            s=super().reset(rng)
            info=e2.init_info(jp,{**s.info,hard30.FIELD:jp.asarray(0,jp.int32)})
            return s.replace(info=init_info(jp,info))
        def step(self,state,action):
            return vn['hard30_v1_step'](self,state,action)
    return HeldSCPHCJoystick

def actual_batch(xp,data,before,after,before_done,after_done):
    from pathlib import Path
    return held_actual_batch(Path(__file__).resolve().parents[2],xp,data,before,after,before_done,after_done)

def reduce(xp,reward,x,bad,valid):
    from . import hard30_e2_ledger as e2
    out=e2.reduce(xp,reward,x,bad,valid);out.update(compact_reduce(xp,x,valid));return out

PACKED=('sc3_counts','sc3_dose','sc3_old_tail','sc3_cal','sc3_upper')
CONTEXT_KEYS=('sc3_carry','sc3_active_table','sc3_half_now')

def generator_projection(base,fields,carry):
    """Compile-only private projection from E2's exact held generator.
    Preserve unconditional HOLD and pre-SGD conditional. Pack vectors separately
    from the old scalar metric mean; old callback accepts its original schema.
    """
    fmt=lambda fs:"extra_fields=('truncation', "+', '.join(repr(k) for k in fs)+'),'
    cap=lambda ks:"    iarl_before={k:state.info[k] for k in "+repr(ks)+"}\n"
    old="      carry, metrics = h4_chunk(*carry,chunk_rollouts)\n      metrics = jax.tree_util.tree_map(jnp.mean, metrics)\n"
    new="      carry, metrics = h4_chunk(*carry,chunk_rollouts)\n      sc3_payload={k:metrics.pop(k)[0] for k in "+repr(PACKED)+"}\n      metrics = jax.tree_util.tree_map(jnp.mean, metrics)\n"
    before="      h4x_audit_fn('chunk_before', index=idx+1, carry=carry)\n"
    after="      h4x_audit_fn('chunk_ledger', index=idx+1)\n"
    s=patch(base,(
        ("raise RuntimeError('HARD30_EXT_GENERATED_EXECUTION_HOLD')","raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')"),
        (fmt(fields),fmt(fields+FIELDS)),(cap(carry),cap(carry+CONTEXT_KEYS)),
        ('from research.active_recovery.hard30_e2_ledger import actual_batch,reduce','from research.active_recovery.scphc_r3_binding import actual_batch,reduce'),
        ("k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_'))","k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_','sc3_'))"),
        ('    ext_epoch_fn=None,\n','    ext_epoch_fn=None,\n    sc3_controller=None,\n'),
        (before,before+"      if sc3_controller is None: raise RuntimeError('SCPHC_R3_CONTROLLER_HELD')\n      carry=(carry[0],sc3_controller.prepare(jnp,carry[1],ext_epoch_index,idx+1),carry[2])\n"),
        (old,new),
        (after,"      sc3_controller.commit(carry[1],ext_epoch_index,idx+1,metrics,sc3_payload)\n"+after)))
    r.require(s.count("raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')")==1 and s.count('jax.lax.cond(r12_valid,r12_update,r12_reject,None)')==1,'GENERATOR_HOLD')
    return s

def generated_held_source(raw):
    from . import hard30_e2_ledger as e2,hard30 as h,config as c
    import m463_instrument_brax as b
    base,original=e2.generated_held_source(raw)
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS+c.FIELDS+(h.FIELD,)+e2.FIELDS
    carry=tuple(c.PREFIX+k for k in c.CARRY)+(h.FIELD,'ext_carry')
    return generator_projection(base,fields,carry),original

def project_state(state,jax,np,*,reset=False):
    """Validate new fields, then reuse old E2 state checker without schema drift."""
    from . import hard30_e2_ledger as e2
    info=dict(state.info);expected=set(FIELDS)|set(CONTEXT_KEYS)
    r.require({k for k in info if k.startswith('sc3_')}==expected,'STATE_KEYS')
    for k in FIELDS:
        v=info.pop(k);r.require(v.shape==(1,8192) and v.dtype==(np.float32 if k in ('sc3_draw','sc3_legacy_mag') else np.int32),'STATE_ROW '+k)
    carry=info.pop('sc3_carry');r.require(set(carry)==set(CARRY) and all(v.shape==(1,8192) and v.dtype==np.int32 for v in carry.values()),'STATE_CARRY')
    table=info.pop('sc3_active_table');half=info.pop('sc3_half_now')
    r.require(table.shape==(1,8192,24) and table.dtype==np.int32 and half.shape==(1,8192) and half.dtype==np.int32,'STATE_CONTEXT')
    if reset:
        vals={k:np.asarray(jax.device_get(v)) for k,v in carry.items()}
        r.require(all(np.all(vals[k]==v) for k,v in zip(CARRY,(-1,0,INACTIVE,0,0,0,0))),'RESET_CARRY')
        r.require(np.all(np.asarray(jax.device_get(table))==-1) and np.all(np.asarray(jax.device_get(half))==0),'RESET_CONTEXT')
    return e2.project_state(state.replace(info=info),jax,np,reset=reset)

def legacy_dose_report(np,rows):
    """Conservative old-dose subset report, not the frozen exposure decision."""
    r.require(len(rows)==24,'LEGACY_FULL_LENGTH');checks={}
    for half in (1,2):
        part=rows[(half-1)*12:half*12];d=sum((np.asarray(x['dose']) for x in part),np.zeros((432,3),np.int64)).reshape(24,6,3,3)
        tail=sum((np.asarray(x['tail']) for x in part),np.zeros(24,np.int64))
        for m in range(6):
            for direction in (2,3):
                for ordinal in (1,2):
                    checks[f'half_{half}_old_dose_{m}_{direction}_{ordinal}']=bool(sum(d[(p-2)*6+m,direction,ordinal-1,0] for p in (2,4,5))>0)
        checks[f'half_{half}_old_dose_tail100']=bool(tail.sum()>0)
        for j,(p,m) in enumerate(_keys()):
            for ordinal in range(1,4 if p==4 else 3):
                checks[f'half_{half}_old_dose_profile_{p}_{m}_{ordinal}']=bool(d[j,:,ordinal-1,0].sum()>0)
        upper=sum((np.asarray(x['upper']) for x in part),np.zeros(432,np.int64)).reshape(24,6,3)
        for ordinal in (1,2,3):checks[f'half_{half}_upper_055_{ordinal}']=bool(upper[:,:,ordinal-1].sum()>0)
    r.require(len(checks)==164,'DOSE_FLOOR_INVENTORY')
    return dict(checks=checks,all_subset_covered=all(checks.values()),status='PROSPECTIVE_PASS' if all(checks.values()) else 'PROSPECTIVE_INCONCLUSIVE',full_exposure_authorized=False)

# Host-only callbacks. Numerical contract remains HELD until separate Owner GO.
def _json_sha(value):
    import json
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _keys():return tuple(sorted({(p,m) for p,m,_,_ in r.CELLS}))

def context_receipt(np,jax,state,active,half):
    a=np.asarray(jax.device_get(state.info['sc3_active_table']));h=np.asarray(jax.device_get(state.info['sc3_half_now']))
    want=np.asarray([active[k] for k in _keys()],np.int32)
    r.require(a.shape==(1,8192,24) and a.dtype==np.int32 and bool(np.all(a==want)) and h.shape==(1,8192) and h.dtype==np.int32 and bool(np.all(h==half)),'APPLIED_CONTEXT')
    return hashlib.sha256(want.astype('<i4').tobytes()).hexdigest()

def state_edge(np,jax,state):
    info={k:{n:np.asarray(jax.device_get(v))[0] for n,v in state.info[k].items()} for k in ('sc3_carry','ext_carry')}
    return snapshot(np,info)

def verified_old(np,old,index,reader):
    r.require(set(old)=={'index','source','committed','metrics','before','after'} and type(old['index']) is int and old['index']==index and old['source']=='TRAIN' and old['committed'] is True,'OLD_PROVENANCE')
    reader(old['metrics'],old['before'],old['after'],(5,5,5,4)[(index-1)%4]*262144)
    return _json_sha(old)

class HeldController:
    """Generated host hook implementation. No production admission or dispatch.
    Calibration is derived only from prior committed TRAIN pre-push windows.
    publish must durably persist records; no implicit file/marker mutations.
    """
    def __init__(self,np,jax,initial,old_provider,old_reader,publish):
        r.require(set(initial)==set(_keys()) and all(type(v) is int and 0<=v<5 for v in initial.values()) and all(callable(v) for v in (old_provider,old_reader,publish)),'CONTROLLER_INPUT')
        self.np=np;self.jax=jax;self.initial=dict(initial);self.active=dict(initial)
        self.old_provider=old_provider;self.old_reader=old_reader;self.publish=publish
        self.rows=[];self.pending=None
    def prepare(self,xp,state,epoch,chunk):
        np=self.np
        r.require(type(epoch) is int and 1<=epoch<=6 and type(chunk) is int and 1<=chunk<=4 and self.pending is None,'CHUNK_PREPARE')
        index=(epoch-1)*4+chunk;r.require(index==len(self.rows)+1,'CHUNK_ORDER')
        if chunk==1 and epoch>1:
            res=epoch_counters(np,self.rows[-4:],epoch-1,self.active)
            self.active={k:v['next'] for k,v in res.items()}
        half=1 if chunk<=2 else 2;edge=state_edge(np,self.jax,state)
        expected=np.zeros((288,2),np.int32) if chunk==1 else np.asarray(self.rows[-1]['after'])
        r.require(np.array_equal(edge,expected),'HOST_EDGE')
        prepared=context(xp,state,self.active,half)
        for key in ('data','obs','reward','done','metrics'):
            r.require(getattr(state,key) is getattr(prepared,key),'CONTEXT_CHANGED '+key)
        r.require(all(prepared.info[k] is v for k,v in state.info.items() if k not in ('sc3_active_table','sc3_half_now')),'CONTEXT_INFO')
        sha=context_receipt(np,self.jax,prepared,self.active,half)
        self.pending=dict(index=index,half=half,active=[self.active[k] for k in _keys()],context_sha=sha,before=edge.tolist())
        return prepared
    def commit(self,state,epoch,chunk,metrics,payload):
        np=self.np;index=(epoch-1)*4+chunk;q=self.pending
        r.require(q is not None and index==q['index'] and set(payload)==set(PACKED),'COMMIT_ORDER')
        n=(5,5,5,4)[chunk-1]
        r.require(float(metrics['r12_chunk_failed'])==0 and float(metrics['iarl_committed'])==n and float(metrics['iarl_rejected'])==0,'COMMIT_REJECTED')
        old=self.old_provider(index);sha=verified_old(np,old,index,self.old_reader)
        counts,dose,tail,cal,upper=(np.asarray(self.jax.device_get(payload[k])) for k in PACKED)
        after=state_edge(np,self.jax,state)
        r.require(context_receipt(np,self.jax,state,self.active,q['half'])==q['context_sha'],'COMMIT_CONTEXT')
        read_chunk(np,counts,dose,tail,np.asarray(q['before']),after,old['metrics'],n*262144,q['half'])
        bind_edges(np,np.asarray(q['before']),after,old)
        row=dict(q,source='TRAIN',committed=True,guarded=True,committed_rollouts=n,old_sha=sha,old_metrics=old['metrics'],counts=counts.tolist(),dose=dose.tolist(),tail=tail.tolist(),cal=cal.tolist(),upper=upper.tolist(),after=after.tolist())
        calibration_from_rows(np,self.rows[(index-1)//4*4:]+[row])
        # Publish only after old and new ledgers agree. Exceptions stop the path.
        self.publish(row);self.rows.append(row);self.pending=None

def read_training(np,rows,old_rows,initial,old_reader):
    """Independent complete host reader from durable receipts, not controller state.
    Does not authorize exposure, progression, checkpoint promotion, or production.
    """
    r.require(len(rows)==len(old_rows)==24 and set(initial)==set(_keys()) and all(type(v) is int and 0<=v<5 for v in initial.values()),'FULL_READER')
    active=dict(initial);epochs=[]
    for epoch in range(1,7):
        part=rows[4*(epoch-1):4*epoch];oldpart=old_rows[4*(epoch-1):4*epoch]
        for j,(row,old) in enumerate(zip(part,oldpart)):
            index=4*(epoch-1)+j+1
            r.require(row['old_sha']==verified_old(np,old,index,old_reader) and row['old_metrics']==old['metrics'],'OLD_BIND')
            if j: r.require(old['before']==oldpart[j-1]['after'],'OLD_EDGE_CHAIN')
            else: r.require(all(not any(v['pending']) and v['live']==v['exposed']==v['final']==0 for v in old['before'].values()),'OLD_RESET_EDGE')
            bind_edges(np,np.asarray(row['before']),np.asarray(row['after']),old)
            want=np.asarray([active[k] for k in _keys()],dtype='<i4')
            r.require(row['active']==want.tolist() and row['context_sha']==hashlib.sha256(want.tobytes()).hexdigest() and row['half']==(1 if j<2 else 2) and row['committed_rollouts']==(5,5,5,4)[j],'APPLIED_CONTEXT_BIND')
        result=epoch_counters(np,part,epoch,active)
        epochs.append(dict(epoch=epoch,host_reset_unresolved=part[-1]['after'],next_active=[result[k]['next'] for k in _keys()],reasons=[result[k]['reason'] for k in _keys()],calibration=[calibration_from_rows(np,part)[k] for k in _keys()]))
        if epoch<6:active={k:result[k]['next'] for k in _keys()}
    return dict(epochs=epochs,legacy_dose=legacy_dose_report(np,rows),calibration='TRAIN_PRE_PUSH_100_199',production_authorized=False,promotion_authorized=False)

def read_prefix(np,report,old_reader):
    """Validate persisted complete R3 prefix; a one-chunk old-only STOP is
    explicitly incomplete and never becomes a committed R3 observation."""
    data=report.get('scphc_r3');old_rows=[x['extended'] for x in report.get('clear_chunks',[]) if 'extended' in x]
    if data is None:
        r.require(not old_rows,'MISSING_R3_REPORT');return dict(committed=0,old_only=0)
    r.require(set(data)=={'initial','rows','summary','contract_sha256'} and len(data['initial'])==24,'REPORT_SCHEMA')
    r.require(data['contract_sha256']==_json_sha(numerical_contract()),'REPORT_CONTRACT')
    active=dict(zip(_keys(),data['initial']));r.require(active==initial_levels(),'INITIAL')
    rows=data['rows'];r.require(0<=len(rows)<=len(old_rows)<=24 and len(old_rows)-len(rows)<=1,'PREFIX_LENGTH')
    edge=np.zeros((288,2),np.int64)
    for j,(row,old) in enumerate(zip(rows,old_rows)):
        epoch=j//4+1;chunk=j%4+1;index=j+1
        if chunk==1:
            edge=np.zeros((288,2),np.int64)
            if epoch>1:
                res=epoch_counters(np,rows[j-4:j],epoch-1,active)
                active={k:v['next'] for k,v in res.items()}
        r.require(row['index']==index and row['source']=='TRAIN' and row['committed'] is True and row['guarded'] is True,'PREFIX_PROVENANCE')
        r.require(row['old_sha']==verified_old(np,old,index,old_reader) and row['old_metrics']==old['metrics'],'PREFIX_OLD_BIND')
        if chunk>1:r.require(old['before']==old_rows[j-1]['after'],'PREFIX_OLD_EDGE')
        else:r.require(all(not any(v['pending']) and v['live']==v['exposed']==v['final']==0 for v in old['before'].values()),'PREFIX_OLD_RESET')
        want=np.asarray([active[k] for k in _keys()],dtype='<i4');half=1 if chunk<=2 else 2;n=(5,5,5,4)[chunk-1]
        r.require(row['active']==want.tolist() and row['context_sha']==hashlib.sha256(want.tobytes()).hexdigest() and row['half']==half and row['committed_rollouts']==n,'PREFIX_CONTEXT')
        counts,dose,tail,before,after=(np.asarray(row[k]) for k in ('counts','dose','tail','before','after'))
        r.require(np.array_equal(before,edge),'PREFIX_EDGE')
        read_chunk(np,counts,dose,tail,before,after,old['metrics'],n*262144,half)
        bind_edges(np,before,after,old);calibration_from_rows(np,rows[(j//4)*4:j+1]);edge=after
    return dict(committed=len(rows),old_only=len(old_rows)-len(rows))

def report_summary(np,report,old_reader):
    data=report['scphc_r3'];initial=dict(zip(_keys(),data['initial']))
    r.require(len(data['initial'])==24 and initial==initial_levels(),'REPORT_INITIAL')
    r.require(data['contract_sha256']==_json_sha(numerical_contract()),'REPORT_CONTRACT')
    summary=read_training(np,data['rows'],[x['extended'] for x in report['clear_chunks']],initial,old_reader)
    summary['exposure']=combined_exposure(report['clear_exposure'],summary['legacy_dose'])
    return summary

def held_worker_sources(root,initial):
    """Project E2's held host worker and readers. No authorization or dispatch.
    Preserve E2 save-before-adjudication and the original independent reader.
    """
    from . import hard30_e2_ledger as e2
    r.require(initial==initial_levels(),'WORKER_INITIAL')
    src=e2.held_worker_sources(root)
    anchor="    cfg['ext_epoch_fn']=lambda epoch:cdf_for_epoch([z['extended'] for z in r['clear_chunks']],epoch)\n"
    extra=("    r['scphc_r3']=dict(initial="+repr([initial[k] for k in _keys()])+",rows=[],summary=None,contract_sha256="+repr(_json_sha(numerical_contract()))+")\n"
           "    def sc3_publish(row):\n        r['scphc_r3']['rows'].append(row);persist()\n"
           "    cfg['sc3_controller']=sc3_controller_type(np,jax,"+repr(dict(initial))+",lambda index:r['clear_chunks'][index-1]['extended'],read_chunk,sc3_publish)\n")
    save="        adjudicate_saved_final(out,r,budget,(PTR_CLEAR_LAT_POLICY,PTR_CLEAR_LAT_FULL,PTR_CLEAR_LAT_MANIFEST),ptr_clear_lat_read_ledgers,h4x_file_pin)\n"
    src['ptr_clear_lat_worker']=patch(src['ptr_clear_lat_worker'],((anchor,anchor+extra),(save,save+"        r['scphc_r3']['summary']=sc3_report_summary(np,r,read_chunk)\n")))
    src['ptr_clear_lat_read_complete']=patch(src['ptr_clear_lat_read_complete'],(('    return exposure\n',"    if sc3_report_summary(np,r,read_chunk)!=r['scphc_r3']['summary']:raise RuntimeError('SCPHC_R3_FINAL_READER')\n    return exposure\n"),))
    src['ptr_clear_lat_read_partial']=patch(src['ptr_clear_lat_read_partial'],(("    return dict(status='STOP_PARTIAL',budget=budget.snapshot(),promotion_authorized=False)\n","    import numpy as np\n    prefix=sc3_read_prefix(np,r,read_chunk)\n    return dict(status='STOP_PARTIAL',budget=budget.snapshot(),promotion_authorized=False,scphc_r3=prefix)\n"),))
    r.require(src['ptr_clear_lat_worker'].count("raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')")==1 and src['ptr_clear_lat_runtime_main'].count("raise RuntimeError('HARD30_SUPERVISOR_EXECUTION_HELD')")==1,'WORKER_HOLD')
    return src

def held_worker_namespace(root,initial):
    """No production constructor, marker, or worker authority is supplied."""
    from . import hard30_e2_ledger as e2
    ns=e2.held_worker_namespace(root);src=held_worker_sources(root,initial)
    from pathlib import Path
    q=numerical_contract()
    def spec():
        return dict(id=q['id'],arm='cand',output=q['output'],rollouts=q['rollouts'],budget=q['budget'],parent_sha256=q['parent_sha256'],promotion_authorized=False)
    ns.update(PTR_CLEAR_LAT_OUT=Path(q['output']),PTR_CLEAR_LAT_ROLE='IARL_V1_SCPHC_R3_CHILD_ROLE',
              PTR_CLEAR_LAT_BOOT='IARL_V1_SCPHC_R3_BOOTSTRAP_SHA256',ptr_clear_lat_spec=spec,
              ptr_clear_lat_project_state=project_state,ptr_clear_lat_guarded_generated_source=generated_held_source,
              sc3_controller_type=HeldController,sc3_report_summary=report_summary,sc3_read_prefix=read_prefix)
    for name,code in src.items():exec(compile(code,'<R3 held '+name+'>','exec'),ns)
    r.require(all(ns[name].__globals__ is ns for name in src),'WORKER_NAMESPACE')
    return ns


# Proposed exact numerical contract; no runtime authority or launch command.
def initial_levels():
    # L3 only for the two double-push motions investigated in A2. Other
    # cells L2 is a conservative design choice, not a diagnostic ranking.
    return {(p,m):2 if p==2 and m in (0,3) else 1 for p,m in _keys()}

def numerical_contract():
    return dict(id='H4-IARL-V1-SCPHC-R3',arm='cand',parent='m463_runs/m470_h4_m37_iarl_v1_r2',
        parent_sha256='e1d50ae82a1ace09ebc4c14767b51eae0adb7ff996e49050b23840d1fb54c7b7',
        output='m463_runs/m470_h4_iarl_v1_scphc_r3',training=29884416,optimizer=4560,
        rollouts=[5,5,5,4]*6,lanes=8192,unroll=32,seed=1,
        budget=dict(training=29884416,optimizer=4560,evaluation=12000,train_reset_lanes=65536,eval_reset_lanes=12),
        final=dict(steps=65536000,adam=10000,normalizer=466616320),
        resource=dict(watchdog_seconds=10800,gpu_total_mib=12288,gpu_peak_fraction_exclusive=.95,
                      output_cap_bytes=512*1024**2,log_cap_bytes=16*1024**2,disk_reserve_bytes=2*1024**3),
        fractions=[.20,.48,.16,.08,.04,.04],initial=[list(k)+[v] for k,v in initial_levels().items()],
        levels=[list(v) for v in r.LEVELS],cdf=[list(r.level_cdf(k)) for k in range(5)],
        legacy_reserve=.20,legacy_first=[.45,.60],legacy_repeat=[.35,.60],upper_floor=.55,
        calibration=dict(window=[100,199],last_ten=[190,199],resolved=24,half_resolved=8,
                         coverage=.80,safe=.70,half_safe=.50,source='TRAIN_COMMITTED_PRE_PUSH'),
        recovery=dict(ticks=100,consecutive=10,load=r.LOAD,tilt=15,track_l=r.TRACK_L,track_a=r.TRACK_A,
                      survival=.85,safe=.70,half_safe=.50,demote_safe_below=.30,demote_survival_below=.85,
                      resolved=24,half_resolved=8,exposure=.80,censor_max=.20),
        exposure_inventory=[64,56,108],additional_dose_floors=164,scientific_gates=14,
        native_authorized=False,optimizer_authorized=False,production_authorized=False,promotion_authorized=False)

def bind_edges(np,before,after,old):
    for z,edge in ((before,old['before']),(after,old['after'])):
        v=np.asarray(z).reshape(24,12,2).sum(axis=1)
        for j,(p,m) in enumerate(_keys()):
            q=edge[f'{p}_{m}']
            r.require(int(v[j,1])==q['exposed'] and int(v[j].sum())==q['live'],'E2_R3_EDGE_BIND')

def calibration_from_rows(np,rows):
    """Reconstruct calibration from committed chunk histograms; no A2/DEV counts.
    Each assignment contributes at most one complete pre-push window. Incomplete
    windows stay in the assignment denominator (including epoch-reset lanes).
    No claim of matched counterfactual OFF or phase causality.
    """
    r.require(1<=len(rows)<=4,'CAL_CHUNKS')
    a=np.zeros((24,2),np.int64);c=np.zeros((24,2,2),np.int64)
    for row in rows:
        r.require(row['source']=='TRAIN' and row['committed'] is True and row['guarded'] is True,'CAL_PROVENANCE')
        cap=(5,5,5,4)[(row['index']-1)%4]*262144
        counts=np.asarray(row['counts']);cal=np.asarray(row['cal']);upper=np.asarray(row['upper']);dose=np.asarray(row['dose'])
        for x,shape in ((counts,(288,9)),(cal,(48,2)),(upper,(432,)),(dose,(432,3))):
            r.require(x.shape==shape and x.dtype.kind in 'iu' and bool(np.all((x>=0)&(x<=cap))),'CAL_SCHEMA')
        r.require(bool(np.all(upper<=dose[:,1])),'UPPER_SENTINEL_BIND')
        r.require(bool(np.all(cal[:,1]<=cal[:,0])),'CAL_SAFE_SUBSET')
        a+=counts[:,0].reshape(24,6,2).sum(axis=1);c+=cal.reshape(24,2,2)
        r.require(bool(np.all(c[:,:,0]<=a)),'CAL_ASSIGN_BOUND')
    out={}
    for j,key in enumerate(_keys()):
        n,s=map(int,c[j].sum(axis=0));ns=c[j,:,0];ss=c[j,:,1];assigned=int(a[j].sum())
        if n<24 or min(ns)<8 or 5*n<4*assigned:out[key]='UNKNOWN'
        elif 10*s<7*n or np.any(2*ss<ns):out[key]='PROXY_LIMITED'
        else:out[key]='QUALIFIED'
    return out

def held_admission_manifest(root,search_path):
    """Exact read-only dependency/source projection and compile contract.
    No import of JAX/MJX, no reservation or execution. Target caller must
    use the pinned historical environment/bootstrap and verify parent archive.
    """
    import subprocess
    from pathlib import Path
    from importlib.machinery import PathFinder
    from . import hard30 as h,hard30_e2_binding as e2,hard30_e2_ledger as el
    import m463_push_ppo_train as trainer
    r.require(trainer.ssrpc_static_no_native(),'ADMISSION_PREIMPORT')
    root=Path(root).resolve()
    git=lambda *args:subprocess.check_output(['git',*args],cwd=root,timeout=30).decode().strip()
    r.require(root==Path(__file__).resolve().parents[2] and git('symbolic-ref','--short','HEAD')=='experiment/iarl-v1-recovery'
              and not git('status','--porcelain','--untracked-files=no'),'ADMISSION_HEAD')
    bootstrap=trainer.ssrpc_bootstrap_identity(root)
    r.require(bootstrap==trainer.PTR_R8A_STATIC_BOOT,'ADMISSION_BOOTSTRAP')
    sources={}
    for name in ('scphc_r3_held.py','scphc_r3_binding.py','test_scphc_r3_binding.py'):
        path='research/active_recovery/'+name
        value=(root/path).read_bytes().decode('utf8');pin=git('rev-parse','HEAD:'+path)
        r.require(blob(value)==pin,'ADMISSION_SOURCE '+path);compile(value,'<R3 '+name+'>','exec');sources[name]=pin
    paths={}
    for package,relative in (('mujoco_playground','_src/locomotion/g1/joystick.py'),('brax','training/agents/ppo/train.py')):
        spec=PathFinder.find_spec(package,search_path)
        r.require(spec is not None and spec.origin is not None,'ADMISSION_PACKAGE '+package)
        paths[package]=Path(spec.origin).resolve().parent/relative
    js=paths['mujoco_playground'].read_bytes().decode('utf8')
    wrapper=paths['mujoco_playground'].parents[2]/'wrapper.py'
    r.require(e2.blob(wrapper.read_bytes().decode('utf8'))==e2.WRAPPER_BLOB,'ADMISSION_WRAPPER')
    steps=project_sources(root,js);steps.update(e2.project_guard_sources(root))
    steps['dose_lifecycle']=project_lifecycle((root/'research/active_recovery/hard30_e2_ledger.py').read_bytes().decode('utf8'))
    generated,brax=generated_held_source(paths['brax'].read_bytes())
    workers=held_worker_sources(root,initial_levels())
    sha=lambda x:hashlib.sha256(x.encode('utf8')).hexdigest()
    r.require(trainer.ssrpc_static_no_native(),'ADMISSION_POSTIMPORT')
    return dict(status='SCPHC_R3_SOURCE_MANIFEST_HELD',head=git('rev-parse','HEAD'),bootstrap=bootstrap,source_blobs=sources,contract=numerical_contract(),contract_sha256=_json_sha(numerical_contract()),
                steps={k:sha(v) for k,v in steps.items()},workers={k:sha(v) for k,v in workers.items()},
                generated_sha256=sha(generated),brax_sha256=brax,parent=h.parent_evidence(root),
                typed_restore_verified=False,native_verified=False,resource_verified=False,production_authorized=False)


def combined_exposure(old,new):
    """Final scientific-material status, not technical success or promotion."""
    for key,n in (('checks',64),('hard30_checks',56),('extended_checks',108)):
        r.require(len(old[key])==n and all(type(v) is bool for v in old[key].values()),'EXPOSURE_INVENTORY '+key)
    r.require(len(new['checks'])==164 and all(type(v) is bool for v in new['checks'].values()),'EXPOSURE_DOSE_INVENTORY')
    passed=all(all(old[k].values()) for k in ('checks','hard30_checks','extended_checks')) and all(new['checks'].values())
    return dict(status='EXPOSURE_PASS' if passed else 'EXPOSURE_INCONCLUSIVE',
                frozen_v1=sum(old['checks'].values()),legacy_hard=sum(old['hard30_checks'].values()),
                extended=sum(old['extended_checks'].values()),actual_dose=sum(new['checks'].values()),
                promotion_authorized=False)
