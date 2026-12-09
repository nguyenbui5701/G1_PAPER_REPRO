"""Prospective nominal-only directional treatment. No execution authority.
Original motion IDs 5/7, zero extra transitions, no new RNG or hard credit.
"""
GROUPS = ('other', 'legacy_left', 'legacy_right', 'target_left', 'target_right')
FIELDS = ('observed', 'stable', 'left_ankle_excess', 'right_ankle_excess',
          'either_ankle_excess', 'any_control_excess', 'signed_half_progress',
          'lateral_error_le_half_target', 'terminal', 'timeout')
MOTION_IDS = (5, 7)
NOMINAL_KEY = 'm463_h4_class_0_steps_per_rollout'


def req(ok, label):
    if not ok: raise ValueError('R4_NOMINAL_'+label)


def target(xp, profile, age, epoch):
    """25% lane opportunity in first command block only, not a tick quota."""
    i=xp.int32
    req(profile.ndim in (1,2) and profile.dtype==i and 0<profile.shape[0]<=8192,'PROFILE')
    req(age.shape==profile.shape and age.dtype==i,'AGE_SCHEMA')
    ep=xp.asarray(epoch)
    req(ep.shape==() and ep.dtype==i,'EPOCH_SCHEMA')
    lane=xp.arange(profile.shape[0],dtype=i)
    if profile.ndim==2: lane=lane[:,None]
    residue=(lane+(ep-i(1))*i(4))%i(16)
    left=((residue<2)&((ep%2)==1))|((residue>=2)&(residue<4)&((ep%2)==0))
    selected=(profile==0)&(residue<4)&(age>=0)&(age<=500)
    ids=xp.where(selected,xp.where(left,i(5),i(7)),i(-1))
    bad=(ep<1)|(ep>6)|xp.any((profile<0)|(profile>5))|xp.any((age<0)|(age>1000))
    return ids,bad


def command(xp, ids):
    f=xp.float32; z=xp.zeros(ids.shape,f)
    return xp.stack((z,xp.where(ids==5,f(.35),f(-.35)),z),axis=-1)


def apply(xp, prepared, info, epoch):
    preview=prepared['original_preview'];p=preview['ext_pre_profile']
    boundary=preview['h4_boundary'];age=info['m463_age']
    req(boundary.shape==age.shape==p.shape and boundary.dtype==age.dtype==xp.int32,'PRE_AGE_SCHEMA')
    age=xp.where(boundary==1,xp.int32(0),age)
    ids,bad=target(xp,p,age,epoch)
    c=prepared['command']; obs=prepared['obs']; f=xp.float32
    req(c.shape==p.shape+(3,) and c.dtype==f and p.ndim==1,'PRE_COMMAND')
    req(all(obs[k].ndim==2 and obs[k].shape[0]==p.shape[0] and obs[k].shape[1]>=12 and obs[k].dtype==f for k in ('state','privileged_state')),'OBS')
    bad=bad|prepared['bad']|xp.any((boundary!=0)&(boundary!=1))
    mask=(ids>=0)&~bad
    u=xp.where(mask[:,None],command(xp,ids),c)
    out=dict(obs)
    for k in ('state','privileged_state'):
        v=obs[k];out[k]=xp.concatenate((v[:,:9],xp.where(mask[:,None],u,v[:,9:12]),v[:,12:]),axis=-1)
    return dict(prepared,command=u,obs=out,bad=bad,nominal_age=age,nominal_ids=ids)


def row_bad(xp, actual, actor, critic, epoch):
    p=actual['ext_pre_profile']; age=actual['h4_age'];ids,bad=target(xp,p,age,epoch); sh=p.shape
    native=xp.stack([actual['ptr_pre_native_'+str(j)] for j in range(3)],axis=-1)
    req(native.shape==sh+(3,) and native.dtype==xp.float32 and all(v.shape[:-1]==sh and v.shape[-1]>=12 and v.dtype==xp.float32 for v in (actor,critic)),'ROW_SCHEMA')
    fields=('r4_variant','m463_no_push','m463_event','h4_class','h4_motion','h4_actor_motion','h4_refresh','ptr_pre_step')
    req(all(actual[k].shape==sh and actual[k].dtype==xp.int32 for k in fields),'ROW_FIELDS')
    want=command(xp,ids); selected=ids>=0; nominal=p==0
    fail=(nominal!=(actual['h4_class']==0))|nominal&((actual['r4_variant']!=0)|(actual['m463_no_push']!=1)|(actual['m463_event']!=0))
    fail=fail|(selected&((actual['h4_motion']!=ids)|(actual['h4_actor_motion']!=ids)))
    fail=fail|(selected&((actual['ptr_pre_step']!=age)|(actual['h4_refresh']!=(age==500))))
    for v in (native,actor[...,9:12],critic[...,9:12]):fail=fail|(selected&xp.any(v!=want,axis=-1))
    return fail|bad


def prepared_row_bad(xp,prepared,actual,actor,critic,epoch):
    """Bind treatment membership to independent pre-policy age, not actual row alone."""
    p=actual['ext_pre_profile'];age=actual['h4_age'];ids,bad=target(xp,p,age,epoch)
    expected_age=prepared['nominal_age'];expected_ids=prepared['nominal_ids']
    req(expected_age.shape==expected_ids.shape==p.shape and expected_age.dtype==expected_ids.dtype==xp.int32,'PREPARED_WITNESS')
    pre_p=prepared['original_preview']['ext_pre_profile']
    nominal=(p==0)|(pre_p==0)
    return row_bad(xp,actual,actor,critic,epoch)|bad|(nominal&((pre_p!=p)|(expected_age!=age)|(expected_ids!=ids)))


def reduce(xp,x,actor,critic,epoch,ctrlrange,limited,*,accepted):
    """Lane-major actual rows; compact additive evidence before SGD guard."""
    p=x['ext_pre_profile'];ids,bad=target(xp,p,x['h4_age'],epoch);sh=p.shape; i=xp.int32; f=xp.float32
    req(p.ndim==2 and accepted.shape==() and accepted.dtype==xp.bool_,'REDUCE_SCHEMA')
    req(ctrlrange.shape==(29,2) and ctrlrange.dtype==f and limited.shape==(29,) and limited.dtype==xp.bool_,'MODEL')
    q=x['q4_request'];stored=x['q4_ctrl'];v=x['q4_velocity'];req(q.shape==stored.shape==sh+(29,) and v.shape==sh+(3,) and q.dtype==stored.dtype==v.dtype==f,'NATIVE')
    native_flag=x['r12_ctrl_excess'];req(native_flag.shape==sh and native_flag.dtype==i,'CTRL_FLAG_SCHEMA')
    nominal=p==0; motion=x['h4_motion']; selected=ids>=0
    bad=bad|xp.any(row_bad(xp,x,actor,critic,epoch))|~xp.all(xp.isfinite(q))|~xp.all(xp.isfinite(v))
    bad=bad|~xp.all(xp.isfinite(ctrlrange))|xp.any(ctrlrange[:,0]>ctrlrange[:,1])
    violation=limited&((q<ctrlrange[:,0])|(q>ctrlrange[:,1]))
    ctrl=xp.any(violation,axis=-1); a,b=violation[...,5],violation[...,11]
    bad=bad|xp.any(nominal&(~xp.all(xp.isfinite(stored),axis=-1)|xp.any(q!=stored,axis=-1)|((native_flag!=0)&(native_flag!=1))|(ctrl!=(native_flag==1))))
    stable=nominal&(x['h4_motion']==x['h4_actor_motion'])
    for k in ('r12_terminal','r12_timeout','h4_changed','h4_refresh'):
        req(x[k].shape==sh and x[k].dtype==i,'FLAG_SCHEMA_'+k)
        bad=bad|xp.any((x[k]!=0)&(x[k]!=1))
        stable=stable&(x[k]==0)
    progress=xp.where(motion==5,v[...,1],-v[...,1])>=f(.175)
    tracking=progress&(xp.abs(v[...,1]-xp.where(motion==5,f(.35),f(-.35)))<=f(.175))
    lateral=(motion==5)|(motion==7)
    masks=(nominal&~selected&~lateral,nominal&~selected&(motion==5),nominal&~selected&(motion==7),ids==5,ids==7)
    fields=(xp.ones_like(nominal),stable,stable&a,stable&b,stable&(a|b),stable&ctrl,
            stable&lateral&progress,stable&lateral&tracking,x['r12_terminal']==1,x['r12_timeout']==1)
    counts=xp.stack([xp.stack([xp.sum((g&k).astype(i),dtype=i) for k in fields]) for g in masks])
    return xp.where(accepted&~bad,counts,xp.zeros_like(counts)),bad


def read_counts(np,counts,cap,nominal_steps):
    z=np.asarray(counts);req(type(cap) is int and cap>0 and cap%8192==0,'CAP')
    req(type(nominal_steps) is int and 0<=nominal_steps<=cap,'NOMINAL_STEPS')
    req(z.shape==(len(GROUPS),len(FIELDS)) and z.dtype.kind in 'iu' and np.all((z>=0)&(z<=cap)),'COUNTS')
    z=z.astype(np.int64);n,s=z[:,0],z[:,1]
    req(int(n.sum())==nominal_steps and np.all(n[3:]<=cap//8),'CONSERVATION')
    req(np.all(s<=n) and np.all(z[:,2:8]<=s[:,None]) and np.all(z[:,8:]<=n[:,None]),'SUBSET')
    req(np.all(s+np.maximum(z[:,8],z[:,9])<=n),'STABLE_TERMINAL')
    req(np.all(np.maximum(z[:,2],z[:,3])<=z[:,4]) and np.all(z[:,4]<=z[:,2]+z[:,3]) and np.all(z[:,4]<=z[:,5]),'ANKLE_UNION')
    req(not z[0,6:8].any() and np.all(z[:,7]<=z[:,6]),'TRACKING')
    return z


def edit(source,a,b):
    req(source.count(a)==1 and b not in source,'SOURCE_ANCHOR')
    new=source.replace(a,b,1);req(new.replace(b,a,1)==source,'SOURCE_REVERSE');return new


def project(sources):
    """Exact reversible edits after six-module bridge projection, still HELD."""
    out=dict(sources)
    v=out['scphc_r4_variant.py'];l=out['scphc_r4_learning.py']
    for a,b in (
        ("    bad=q['bad']|invalid|", "    q=_r4_nominal.apply(xp,q,info,epoch)\n    bad=q['bad']|invalid|"),
        ('def approved_row_binding(xp,prepared,actual,actor,critic):','def approved_row_binding(xp,prepared,actual,actor,critic,*,epoch):'),
        ("    bad=q['bad']|(ids!=got)|prepared['bad']", "    bad=q['bad']|(ids!=got)|prepared['bad']|_r4_nominal.prepared_row_bad(xp,prepared,actual,actor,critic,epoch)"),
        ('bad=approved_row_binding(xp,prepared,actual,actor,critic)','bad=approved_row_binding(xp,prepared,actual,actor,critic,epoch=epoch)')):
        v=edit(v,a,b)
    for a,b in (
        ('physical=None, model=None, windows=None):','physical=None, model=None, windows=None, nominal=None):'),
        ("    row['sha256'] = receipt_sha(row)","    row['nominal_counts'] = _r4_nominal.read_counts(np, nominal, n*262144, host_row['broad'][_r4_nominal.NOMINAL_KEY]).tolist()\n    row['sha256'] = receipt_sha(row)"),
        ("windows=row.get('windows')), 'LEARNING_RECEIPT'", "windows=row.get('windows'), nominal=row.get('nominal_counts')), 'LEARNING_RECEIPT'"),
        ("        ticks, physical, windows = pending", "        ticks, physical, windows, nominal = pending"),
        ('physical=physical, model=model, windows=windows)','physical=physical, model=model, windows=windows, nominal=nominal)'),
        ('            pending = (ticks, physical, windows)',"            nominal = jax.device_get(p.pop('nominal_counts'))\n            pending = (ticks, physical, windows, nominal)"),
        ("        bad = bad | out['bad']\n        # The parent atomic PPO guard", "        require(model is not None, 'NOMINAL_NATIVE_MODEL')\n        nominal, nominal_bad = _r4_nominal.reduce(xp,x,out['data'].observation['state'],out['data'].observation['privileged_state'],context['epoch'],xp.asarray(model[0],xp.float32),xp.asarray(model[1],xp.bool_),accepted=~(bad|out['bad']))\n        payload['nominal_counts']=nominal\n        bad = bad | out['bad'] | nominal_bad\n        # The parent atomic PPO guard")):
        l=edit(l,a,b)
    compile(v,'<R4 nominal variant HELD>','exec');compile(l,'<R4 nominal learning HELD>','exec')
    out['scphc_r4_variant.py']=v;out['scphc_r4_learning.py']=l
    return out
