"""Held matched-reference kernels. No runtime or marker authority."""
import hashlib
import json
import numpy as np

CAL=(18426001,18426003,18426007,18426009)
VAL=(18426011,18426013,18426017,18426019)
CAP=447
HORIZON=500
BRANCHES=('OFF','LEFT','RIGHT')
EXTRA=np.dtype([('action','<f4',(29,)),('pre_qpos','<f4',(36,)),
    ('post_qpos','<f4',(36,)),('pre_qvel','<f4',(35,)),('post_qvel','<f4',(35,)),
    ('injected','<f4',(35,)),('pre_rng','<u4',(2,)),('post_rng','<u4',(2,)),
    ('pre_actor','<f4',(103,)),('post_actor','<f4',(103,)),
    ('pre_critic','<f4',(216,)),('post_critic','<f4',(216,))],align=False)


def req(ok,why):
    if not bool(ok):raise ValueError('SCPHC_MTR_'+why)


def plan(excluded):
    req(type(excluded) in (list,tuple) and len(excluded)>=151 and all(type(x) is int and 0<=x<2**32 for x in excluded),'REGISTRY')
    req(len(set(excluded))==len(excluded) and {18425001,18425003}<=set(excluded),'REGISTRY_DOMAIN')
    req(not set(CAL+VAL)&set(excluded),'SEED_COLLISION')
    keys=tuple((split,seed,m,branch) for split,seeds in (('CAL',CAL),('VAL',VAL))
               for seed in seeds for m in range(12) for branch in BRANCHES)
    req(len(keys)==len(set(keys))==288,'PLAN')
    return dict(keys=keys,groups=288,resets=288,schedule_cap=288*CAP,physical_cap=288*HORIZON,
                registry_sha256=hashlib.sha256(json.dumps(sorted(excluded),separators=(',',':')).encode()).hexdigest(),
                registry_verified=False,calibration_authorized=False,native_authorized=False,
                numerical_approved=False,fit=0,ppo_sgd=0,normalizer_updates=0)


def descriptor(key):
    split,seed,m,branch=key
    req(split in ('CAL','VAL') and seed in (CAL if split=='CAL' else VAL) and type(m) is int and 0<=m<12 and branch in BRANCHES,'KEY')
    return dict(key=tuple(key),profile=2 if m<6 else 3,motion=m,side=3 if branch=='RIGHT' else 2,
                off=branch=='OFF',due=300,cap=CAP)


def suppress_plan(xp,plan,off):
    """OFF has no assigned event or expiry. Keep valid source due unchanged."""
    off=xp.asarray(off,dtype=xp.bool_)
    return dict(plan,event=plan['event']&~off,expire=plan['expire']&~off,
                pending=plan['pending']&~off,ordinal=xp.where(off,0,plan['ordinal']).astype(xp.int32))


def project_coverage(source):
    """One reversible anchor on B5 projected source. Never dispatch here."""
    anchor="    event = jp.where(ext_hard,ext_plan['event'],event)\n"
    replacement="    ext_plan = mtr_suppress_plan(jp,ext_plan,info['mtr_off'])\n"+anchor
    req(source.count(anchor)==1,'ANCHOR')
    out=source.replace(anchor,replacement,1)
    req(out.count(replacement)==1 and out.replace(replacement,anchor,1)==source,'REVERSE')
    compile(out,'<MTR held coverage>','exec')
    return out


def project_tick(source):
    """Preserve single policy evaluation and wrapper step; retain extra witnesses."""
    edits=(("def tick(","def mtr_tick("),
        ("    action,_=policy(state.obs,jax.random.PRNGKey(0))\n", "    pre_qpos=state.data.qpos\n    pre_actor=state.obs['state']\n    pre_critic=state.obs['privileged_state']\n    action,_=policy(state.obs,jax.random.PRNGKey(0))\n"),
        ("    return after,row,dict(bad=bad,", "    row.update(action=action,pre_qpos=pre_qpos,post_qpos=d.qpos,pre_qvel=pre_qvel,post_qvel=d.qvel,\n        injected=injected,pre_rng=pre_rng,post_rng=i['rng'],pre_actor=pre_actor,post_actor=after.obs['state'],\n        pre_critic=pre_critic,post_critic=after.obs['privileged_state'])\n    bad=bad|(state.info['mtr_off']&event)|(state.info['mtr_off']!=i['mtr_off'])\n    return after,row,dict(bad=bad,"))
    out=source
    for a,b in edits:
        req(out.count(a)==1,'TICK_ANCHOR');out=out.replace(a,b,1)
    back=out
    for a,b in reversed(edits):
        req(back.count(b)==1,'TICK_REVERSE');back=back.replace(b,a,1)
    req(back==source,'TICK_PARITY');compile(out,'<MTR held tick>','exec');return out


def bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def validate_extra(base,extra,default_pose,off):
    """Bind extra rows to B5 rows. Not full-state/source authentication."""
    req(type(extra) is np.ndarray and extra.dtype==EXTRA and extra.ndim==1 and len(extra)==len(base) and 0<len(extra)<=CAP,'EXTRA_SCHEMA')
    req(default_pose.shape==(29,) and default_pose.dtype==np.float32 and np.isfinite(default_pose).all(),'POSE')
    for k in EXTRA.names:
        if extra[k].dtype.kind=='f':req(np.isfinite(extra[k]).all(),'FINITE_'+k)
    req(np.array_equal(default_pose+np.float32(.5)*extra['action'],base['request']),'ACTION_TARGET')
    for k,v in (('pre_quat',extra['pre_qpos'][:,3:7]),('joint',extra['post_qpos'][:,7:]),
                ('pre_commands',np.stack((base['pre_commands'][:,0],extra['pre_actor'][:,9:12],extra['pre_critic'][:,9:12]),axis=1)),
                ('post_commands',np.stack((base['post_commands'][:,0],extra['post_actor'][:,9:12],extra['post_critic'][:,9:12]),axis=1))):
        req(bits(base[k],v),'BIND_'+k)
    for k in ('qpos','qvel','rng','actor','critic'):
        req(bits(extra['post_'+k][:-1],extra['pre_'+k][1:]),'CHAIN_'+k)
    ev=np.flatnonzero(base['ordinal']);noevent=base['ordinal']==0
    req(np.array_equal(extra['pre_qvel'][noevent],extra['injected'][noevent]),'UNSCHEDULED_INJECTION')
    req(bits(extra['pre_qvel'][:,2:],extra['injected'][:,2:]),'OTHER_DOF')
    req(not off or (len(ev)==0 and np.all(base['magnitude']==0) and np.all(base['direction']==-1)),'OFF_EXPOSURE')
    return [dict(age=int(base['age'][i]),ordinal=int(base['ordinal'][i]),before=extra['pre_qvel'][i].tolist(),injected=extra['injected'][i].tolist()) for i in ev]


def matched_prefix(off,push,event_age):
    """Exact equality of retained observables through pre-first-event; not full hidden state."""
    req(type(event_age) is int and 0<=event_age<CAP,'EVENT_AGE')
    if min(len(off),len(push))<=event_age:return False
    for k in ('pre_qpos','pre_qvel','pre_rng','pre_actor','pre_critic','action'):
        if not bits(off[k][:event_age+1],push[k][:event_age+1]):return False
    return True


def compare_tail(off,push,event_age,final_age,off_usable,push_usable,off_errors,push_errors):
    """Actual final-event +91..100, same clock in OFF; no relative mastery."""
    req(type(final_age) is int and event_age<=final_age<CAP,'FINAL_AGE')
    req(off_errors.shape==(len(off),3) and push_errors.shape==(len(push),3) and off_usable.shape==(len(off),) and push_usable.shape==(len(push),),'COMPARE_SCHEMA')
    ok=matched_prefix(off,push,event_age);a,b=final_age+91,final_age+101
    complete=ok and b<=min(len(off),len(push)) and bool(np.all(off_usable[a:b]) and np.all(push_usable[a:b]))
    result=dict(prefix_observables_match=ok,complete=complete,phase_verified=False,mastery=None,numerical_approved=False,delta=None)
    if complete:
        x,y=off_errors[a:b],push_errors[a:b]
        req(np.isfinite(x).all() and np.isfinite(y).all(),'ERROR_FINITE')
        mean=lambda q:[float(np.linalg.norm(q[:,:2],axis=1).mean()),float(np.abs(q[:,2]).mean())]
        o,p=mean(x),mean(y);result.update(off_mean=o,push_mean=p,delta=[j-i for i,j in zip(o,p)])
    return result


def prepare_off_flag(xp,state,key):
    """After common reset/assignment, before first actor call. Never change obs."""
    d=descriptor(key)
    return state.replace(info={**state.info,'mtr_off':xp.asarray(d['off'],dtype=xp.bool_)})


def project_sources(root,joystick_source):
    """Use frozen B5 projection; actual construct/claim is a later admission task."""
    import inspect
    from . import scphc_r4b5_native as native
    code=native.project_sources(root,joystick_source)
    code['coverage']=project_coverage(code['coverage'])
    code['mtr_tick']=project_tick(inspect.getsource(native.tick))
    return code


def review_branch(base,extra,key,model,default_pose):
    """Independent host reader over retained arrays; no provenance or master label."""
    from . import scphc_r4b5_journal as j, scphc_r4b5 as b5, scphc_r4b as b3, hard30_extended as ext
    d=descriptor(key);j.validate_rows(base,CAP)
    events=validate_extra(base,extra,default_pose,d['off']);j.verify_event_rows(base,events)
    if not d['off']:
        # Reuse exact L1 schedule arithmetic ONLY; legacy diagnostic key is never
        # returned as this run's identity or used for reset/seed authorization.
        schedule_key=(0,b5.SEEDS[0],d['profile'],d['motion'],0,d['side'])
        summary=j.replay_recovery(base,schedule_key,model,stable_reference=True)
        req(summary['outcome']!='pending','PUSH_PENDING')
        summary['key']=tuple(key)
    else:
        summary=dict(key=tuple(key),rows=len(base),push_count=0,outcome='OFF_PENDING',mastery=None)
    usable=[];errors=[];pre=[];masks=np.zeros(256,np.int64);request=0;demand=0
    cmd=np.asarray(ext.COMMANDS[d['motion']],np.float32)
    for i,x in enumerate(base):
        flags=dict(zip(j.FLAGS,map(bool,x['flags'])))
        arow={k:flags[k] for k in b3.FLAGS+b3.REASONS[:4]+('iarl_safe',)}
        arow.update(age=i,left_load=float(x['post_sample'][0]),right_load=float(x['post_sample'][1]),tilt=float(x['tilt']),track_l=float(x['track_l']),track_a=float(x['track_a']))
        a=b3.row_attribution(arow);usable.append(a['usable']);errors.append(x['velocity'].astype(np.float64)-cmd)
        if a['usable']:
            b3.motion_row(dict(row=arow,motion=d['motion'],command=cmd.tolist(),velocity=x['velocity'].tolist()),d['motion']);masks[a['mask']]+=1
        if d['off']:
            req(int(x['due'])==300 and int(x['pre_step'])==i and flags['pre_live'] and not flags['timeout'],'OFF_CLOCK')
            pre_sync=bool(np.all(x['pre_commands']==cmd));post_sync=bool(np.all(x['post_commands']==cmd))
            req(flags['pre_coherent']==pre_sync and flags['sync']==(pre_sync and post_sync) and not flags['refresh'],'OFF_SYNC')
            req(flags['changed']==bool(np.any(x['pre_commands'][0]!=x['post_commands'][0])),'OFF_CHANGED')
            req(int(x['post_step'])==(0 if flags['terminal'] else i+1),'OFF_POST_CLOCK')
            req(flags['ext_censored']==(flags['terminal'] or not flags['sync']),'OFF_CENSOR')
            for name,values,bounds,limited in (('control',x['ctrl'],model['actuator_ctrlrange'],model['actuator_ctrllimited']),('joint',x['joint'],model['jnt_range'][1:],model['jnt_limited'][1:]),('force',x['force'],model['actuator_forcerange'],model['actuator_forcelimited'])):
                req(flags[name]==bool(np.any(np.asarray(limited,bool)&((values<bounds[:,0])|(values>bounds[:,1])))),'OFF_RANGE_'+name)
            effort=b5.replay_bound_unit_effort(model,**{k:x[k] for k in ('request','ctrl','force','moment','gravcomp','applied')})
            request+=any(effort['request_excess']);demand+=any(effort['unit_demand_excess'])
            if 190<=i<=199:pre.append(arow)
            req(a['usable'] or i==len(base)-1,'OFF_AFTER_CLOSE')
            if not a['usable']:summary['outcome']='OFF_'+a['status'].upper()
    if d['off']:
        req(summary['outcome']!='OFF_PENDING' or len(base)==CAP,'OFF_SHORT')
        if summary['outcome']=='OFF_PENDING':summary['outcome']='OFF_COMPLETE'
        summary.update(baseline=b3.window_attribution(pre,'pre'),reason_hist=masks.tolist(),request_ticks=request,demand_ticks=demand)
    summary.update(native_provenance_verified=False,calibration_authorized=False,numerical_approved=False,phase_verified=False,mastery=None)
    return summary,np.asarray(usable,bool),np.asarray(errors,np.float64)


def review_block(key,branches,model,default_pose):
    """Require complete OFF/LEFT/RIGHT block, never select successful branches."""
    req(len(key)==3 and set(branches)==set(BRANCHES),'BLOCK')
    results={b:review_branch(*branches[b],tuple(key)+(b,),model,default_pose) for b in BRANCHES}
    off,ou,oe=results['OFF'];comparisons={}
    for b in BRANCHES[1:]:
        base,extra=branches[b];p,pu,pe=results[b];ev=np.flatnonzero(base['ordinal'])
        if len(ev)!=2:comparisons[b]=dict(complete=False,reason='INCOMPLETE_CHAIN',mastery=None,phase_verified=False,numerical_approved=False)
        else:comparisons[b]=compare_tail(branches['OFF'][1],extra,int(ev[0]),int(ev[-1]),ou,pu,oe,pe)
    return dict(key=tuple(key),branches={k:v[0] for k,v in results.items()},comparisons=comparisons,
                calibration_authorized=False,numerical_approved=False,promotion_authorized=False,mastery=None)
