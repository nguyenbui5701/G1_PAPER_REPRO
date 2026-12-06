"""NQ1 read-only evidence contract; no native imports at module import."""
import hashlib,json,math,os
from pathlib import Path

LANES=64
TICKS=32
UNROLLS=6
ROWS=8192*32
ARTIFACT_CAP=64*1024**2
REPORT_CAP=256*1024
LOG_CAP=16*1024**2
WATCHDOG=3600
PREFIX=('template_reset_before','template_reset_after','restore_payload','restore_reset_before','restore_reset_after','initial','epoch')
LEGACY_PHYS={'nq1_contacts':((2,),'bool'),'nq1_group_hxy':((3,2),'float32'),
      'nq1_total_hxy':((2,),'float32'),'nq1_force_ratio':((29,),'float32'),
      'nq1_mass':((),'float32'),'nq1_velocity':((3,),'float32'),'nq1_valid':((),'bool')}
PHYS={**LEGACY_PHYS,'nq1_force_raw':((29,),'float32'),'nq1_force_limits':((29,2),'float32'),
      'nq1_force_limited':((29,),'int32'),'nq1_force_known':((29,),'bool'),
      'nq1_force_meta_valid':((),'bool'),'nq1_momentum_valid':((),'bool')}

def require(ok,tag):
    if not ok:raise RuntimeError('NQ1_'+tag)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()

def write_json(path,data,cap=REPORT_CAP):
    raw=(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(len(raw)<=cap,'JSON_CAP')
    with Path(path).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())

def read_json(path,cap=REPORT_CAP):
    p=Path(path);require(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=cap,'JSON_PATH')
    return json.loads(p.read_bytes())

def physical_schema(xp):
    # NumPy and JAX both accept canonical dtype strings; never resolve np.bool.
    return {k:xp.zeros(shape,dtype=dtype) for k,(shape,dtype) in PHYS.items()}

def force_witness(xp,force,limits,limited):
    """Exact native range flags; normalized reserve only on signed finite bounds."""
    force=xp.asarray(force);limits=xp.asarray(limits);limited=xp.asarray(limited)
    if force.shape[-1:]!=(29,) or limits.shape!=force.shape+(2,) or limited.shape!=force.shape:
        raise RuntimeError('NQ1_FORCE_SCHEMA')
    lo,hi=limits[...,0],limits[...,1];mask=limited==1
    metadata=xp.all(xp.isfinite(force)&xp.isfinite(lo)&xp.isfinite(hi)&
                    ((limited==0)|mask)&(~mask|(lo<=hi)),axis=-1)
    excess=xp.any((limited!=0)&((force<lo)|(force>hi)),axis=-1)
    signed=mask&(lo<0)&(hi>0)&xp.isfinite(force)&xp.isfinite(lo)&xp.isfinite(hi)
    den=xp.where(force>=0,hi,-lo)
    ratio=xp.abs(xp.where(signed,force,xp.float32(0)))/xp.where(signed,den,xp.float32(1))
    known=signed&xp.isfinite(ratio)&metadata[...,None]
    return xp.where(known,ratio,xp.float32(-1)).astype(xp.float32),known,metadata,excess

def physical_witness(xp,m,d,feet,floor,groups,velocity):
    """Native last-forward/solve epoch, same convention as r11_sample.
    Groups: left leg, right leg, remaining bodies. No reward dependence.
    """
    f=xp.float32;mass=xp.asarray(m.body_mass)[1:];p=d.xipos[1:]
    w=d.cvel[1:,:3];v=d.cvel[1:,3:]+xp.cross(w,p-d.subtree_com[1]);R=d.ximat[1:].reshape((30,3,3))
    inertia=xp.asarray(m.body_inertia)[1:];M=xp.sum(mass);com=xp.sum(mass[:,None]*p,axis=0)/xp.maximum(M,f(1e-6))
    mom=mass[:,None]*v;spin=(R@(inertia*(xp.swapaxes(R,-1,-2)@w[...,None])[...,0])[...,None])[...,0]
    h=spin+xp.cross(p-com,mom);group=xp.asarray(groups)
    total=xp.sum(h,axis=0)[:2];group_h=xp.stack([xp.sum(xp.where((group==k)[:,None],h,f(0)),axis=0)[:2] for k in range(3)])
    co=d.contact;g=co.geom;adr=co.efc_address
    contacts=xp.stack([xp.any((((g[:,0]==floor)&(g[:,1]==foot))|((g[:,1]==floor)&(g[:,0]==foot)))&(adr>=0)&(co.dist<=co.includemargin)) for foot in feet])
    force=d.actuator_force;limits=xp.asarray(m.actuator_forcerange);limited=xp.asarray(m.actuator_forcelimited)
    ratio,known,metadata,_=force_witness(xp,force,limits,limited)
    # Separate recovery geometry from momentum and actuator-reserve coverage.
    good=(M>0)&xp.all(mass>0)&xp.all(xp.isfinite(mass))&xp.all(xp.isfinite(p))&xp.all(xp.isfinite(velocity))
    pair=xp.any(xp.stack([((g[:,0]==floor)&(g[:,1]==foot))|((g[:,1]==floor)&(g[:,0]==foot)) for foot in feet]),axis=0)
    good=good&xp.all(~pair|(xp.isfinite(co.dist)&xp.isfinite(co.includemargin)))
    momentum=good&xp.all(inertia>0)&xp.all((group>=0)&(group<3))
    for arr in (w,v,R,inertia,group_h,total):momentum=momentum&xp.all(xp.isfinite(arr))
    return dict(nq1_contacts=contacts,nq1_group_hxy=group_h,nq1_total_hxy=total,nq1_force_ratio=ratio,
                nq1_mass=M,nq1_velocity=velocity,nq1_valid=good,nq1_force_raw=force.astype(f),
                nq1_force_limits=limits.astype(f),nq1_force_limited=limited.astype(xp.int32),
                nq1_force_known=known,nq1_force_meta_valid=metadata,nq1_momentum_valid=momentum)

def sample_schema(*,legacy=False):
    ints=('m463_event','m463_repeat','m463_direction','h4_motion','h4_boundary','h4_refresh','r12_terminal','r12_timeout',
          'r12_joint_excess','r12_ctrl_excess','r12_force_excess','r12_foot_foot','iarl_safe','iarl_pre_valid','iarl_post_valid','iarl_eligible','iarl_complete_event')
    floats=('m463_magnitude','iarl_risk_pre','iarl_risk_post','iarlex_rap','iarlex_rec','iarlex_desired','reward','v1_reward','discount')
    return {**{k:((),'int32') for k in ints},**{k:((),'float32') for k in floats},
            'iarl_pre_sample':((20,),'float32'),'iarl_post_sample':((20,),'float32'),
            'actor':((103,),'float32'),'action':((29,),'float32'),
            'pre_physical':((12,),'float32'),'post_physical':((12,),'float32'),**(LEGACY_PHYS if legacy else PHYS)}

def check_sample(np,z,*,legacy=False):
    spec=sample_schema(legacy=legacy);require(set(z)==set(spec),'SAMPLE_KEYS')
    for k,(tail,dtype) in spec.items():
        a=z[k];require(a.shape==(LANES,TICKS)+tail and a.dtype==np.dtype(dtype) and np.isfinite(a).all(),'SAMPLE_SCHEMA '+k)
    for k in ('m463_event','m463_repeat','h4_boundary','h4_refresh','r12_terminal','r12_timeout','r12_joint_excess','r12_ctrl_excess','r12_force_excess','r12_foot_foot','iarl_safe','iarl_pre_valid','iarl_post_valid','iarl_eligible','iarl_complete_event','discount'):
        require(np.isin(z[k],(0,1)).all(),'SAMPLE_FLAG '+k)
    require(np.array_equal(z['r12_terminal']==1,z['discount']==0),'SAMPLE_TERMINAL')
    require(np.all(z['reward']>=z['v1_reward']),'SAMPLE_REWARD_SIGN')
    d=z['reward']-z['v1_reward'];require(not np.any((d>0)&((z['iarl_safe']==0)|(z['iarl_eligible']==0)|(z['r12_terminal']==1))),'SAMPLE_UNSAFE_CREDIT')
    good=z['nq1_valid'];live=good&(z['r12_terminal']==0)
    velocity=z['post_physical'][...,[9,10,2]]
    require(np.array_equal(z['nq1_velocity'][live],velocity[live]),'SAMPLE_VELOCITY')
    require(np.all(z['nq1_mass'][good]>0),'SAMPLE_PHYSICAL_RANGE')
    if legacy:
        require(np.all(z['nq1_force_ratio'][good]>=0),'SAMPLE_PHYSICAL_RANGE')
        require(np.array_equal(np.any(z['nq1_force_ratio'][good]>1,axis=-1),z['r12_force_excess'][good]==1),'SAMPLE_FORCE_FLAG')
    require(not np.any(good[...,None]&(z['iarl_post_sample'][...,:2]>=.05)&~z['nq1_contacts']),'SAMPLE_CONTACT_LOAD')
    return True

def physical_qualification(np,z):
    """Independent sample qualification after durable first evidence."""
    check_sample(np,z)
    ratio,known,metadata,excess=force_witness(np,z['nq1_force_raw'],z['nq1_force_limits'],z['nq1_force_limited'])
    require(np.array_equal(metadata,z['nq1_force_meta_valid']) and np.all(metadata),'FORCE_METADATA')
    require(np.array_equal(known,z['nq1_force_known']),'FORCE_KNOWN')
    require(np.all(z['nq1_force_ratio'][~known]==-1) and
            np.allclose(z['nq1_force_ratio'][known],ratio[known],rtol=1e-6,atol=0),'FORCE_RATIO')
    require(np.array_equal(excess,z['r12_force_excess']==1),'FORCE_NATIVE_FLAG')
    good=z['nq1_valid']&(z['iarl_post_valid']==1)
    require(np.any(good),'PHYSICAL_ALL_INVALID')
    live=(z['iarl_post_valid']==1)&(z['r12_terminal']==0)
    require(np.array_equal(z['nq1_velocity'][live],z['post_physical'][...,[9,10,2]][live]),'PHYSICAL_LIVE_VELOCITY')
    require(not np.any((z['iarl_post_valid']==1)[...,None]&(z['iarl_post_sample'][...,:2]>=.05)&~z['nq1_contacts']),'PHYSICAL_CONTACT_LOAD')
    return dict(rows=int(good.size),geometry_valid=int(np.count_nonzero(good)),
                momentum_valid=int(np.count_nonzero(z['nq1_momentum_valid']&good)),
                force_metadata_valid=int(np.count_nonzero(metadata)),
                full_force_reserve=int(np.count_nonzero(np.all(known,axis=-1))),
                known_force_entries=int(np.count_nonzero(known)),
                force_excess=int(np.count_nonzero(excess)))

def check_evidence(np,e):
    require(set(e)=={'valid','bad_rows','gae','lanes','ledger','sample'},'EVIDENCE_KEYS')
    require(np.asarray(e['valid']).shape==() and np.asarray(e['valid']).dtype==np.bool_ and bool(e['valid']) and int(e['bad_rows'])==0,'ACTUAL_BATCH')
    require(np.array_equal(e['lanes'],np.arange(0,8192,128,dtype=np.int32)),'LANE_IDS')
    g=e['gae'];require(g.shape==(8,7) and g.dtype==np.float32 and np.isfinite(g).all() and np.all(g>=0) and np.all(g[:,6]==1),'GAE_SCHEMA')
    require(np.all(g[:,4:6]<=1024*32) and np.all(g[:,4:6]==np.floor(g[:,4:6])),'GAE_COUNTS')
    require(all(np.asarray(v).shape==() and np.isfinite(v) for v in e['ledger'].values()),'LEDGER_FINITE')
    check_sample(np,e['sample']);return True

def trace_summary(np,blocks,*,coordination=None):
    """Independent sampled outcome, not frozen recovery5 or efficacy.
    Use actual post-native velocity even on terminal, and censor incomplete chains.
    """
    require(0<len(blocks)<=UNROLLS,'TRACE_BLOCKS')
    physical=[physical_qualification(np,z) for z in blocks]
    for prev,cur in zip(blocks,blocks[1:]):
        live=(prev['r12_terminal'][:,-1]==0)&(cur['h4_boundary'][:,0]==0)
        for after,before in (('iarl_post_sample','iarl_pre_sample'),('post_physical','pre_physical')):
            p,q=prev[after][live,-1],cur[before][live,0]
            require(p.tobytes()==q.tobytes(),'TRACE_UNROLL_EDGE '+after)
    x={k:np.concatenate([z[k] for z in blocks],axis=1) for k in blocks[0]};n=x['reward'].shape[1]
    counts={k:0 for k in ('SAFE_RESUMPTION','NOT_RESUMED','TERMINATED','UNSAFE','CENSORED','INVALID')};credit={k:0. for k in counts};positive={k:0 for k in counts};aliases={};alias_conflicts=0;alias_pairs=0;invalid_chains=0;terminal_chains=0;wbc=dict(complete=0,invalid=0,unknown=0,no_step=0,one_step=0,multi_step=0)
    for lane in range(LANES):
        events=np.flatnonzero(x['m463_event'][lane]);
        for j,start in enumerate(events):
            # Repeat is a separate latest-event diagnostic, never duplicate credit.
            stop=min(start+101,n,int(events[j+1]) if j+1<len(events) else n)
            cmd=x['actor'][lane,start,9:12];tail=0;outcome=None;invalid=False;unsafe=False
            if x['h4_boundary'][lane,start] or x['h4_refresh'][lane,start]:
                counts['CENSORED']+=1;continue
            for t in range(start,stop):
                if t>start and not x['r12_terminal'][lane,t] and (x['h4_boundary'][lane,t] or x['h4_refresh'][lane,t] or not np.array_equal(x['actor'][lane,t,9:12],cmd)):
                    outcome='CENSORED';stop=t;break
                invalid=invalid or not (x['nq1_valid'][lane,t] and x['iarl_post_valid'][lane,t] and x['nq1_force_meta_valid'][lane,t])
                unsafe=unsafe or not x['iarl_safe'][lane,t] or bool(x['r12_force_excess'][lane,t])
                if x['r12_terminal'][lane,t]:outcome='TERMINATED';stop=t+1;break
                err=x['nq1_velocity'][lane,t]-cmd;support=np.any(x['nq1_contacts'][lane,t]&(x['iarl_post_sample'][lane,t,:2]>=.05))
                tail=tail+1 if t>start and support and np.linalg.norm(err[:2])<=.20 and abs(err[2])<=.30 else 0
            invalid_chains+=int(invalid);terminal_chains+=int(outcome=='TERMINATED')
            if outcome!='TERMINATED' and invalid:outcome='INVALID'
            elif outcome!='TERMINATED' and unsafe:outcome='UNSAFE'
            elif outcome is None:outcome=('SAFE_RESUMPTION' if tail>=10 else 'NOT_RESUMED') if stop==start+101 else 'CENSORED'
            delta=float(np.sum(x['reward'][lane,start:stop].astype(np.float64)-x['v1_reward'][lane,start:stop].astype(np.float64)))
            counts[outcome]+=1;credit[outcome]+=delta;positive[outcome]+=int(delta>0)
            if outcome not in ('INVALID','CENSORED'):
                key=tuple(x[k][lane,start].tobytes() for k in ('actor','action','m463_repeat','m463_direction','m463_magnitude','h4_motion'))
                previous=aliases.get(key,[])
                alias_pairs+=len(previous);alias_conflicts+=sum(o!=outcome for o in previous);aliases.setdefault(key,[]).append(outcome)
            if start>0 and stop==start+101 and not x['r12_terminal'][lane,start-1] and not x['h4_boundary'][lane,start]:
                sl=slice(start-1,stop);mass=x['nq1_mass'][lane,sl]
                if not np.all(mass==mass[0]) or not np.all(x['nq1_valid'][lane,sl]):wbc['invalid']+=1;continue
                # Independently reported outcome; WBC is diagnostic only.
                if not np.all(x['nq1_momentum_valid'][lane,sl]):wbc['invalid']+=1;continue
                if not np.all(x['nq1_force_known'][lane,sl]) or coordination is None:wbc['unknown']+=1;continue
                err=x['nq1_velocity'][lane,sl]-cmd;tracking=np.stack((np.exp(-np.sum(err[:,:2]**2,axis=-1)/np.float32(.25)),np.exp(-err[:,2]**2/np.float32(.25))),axis=-1)
                a=coordination(np,loads=x['iarl_post_sample'][lane,sl,:2],contacts=x['nq1_contacts'][lane,sl],group_hxy=x['nq1_group_hxy'][lane,sl],total_hxy=x['nq1_total_hxy'][lane,sl],mass=float(mass[0]),ref_height=.70,force_ratio=x['nq1_force_ratio'][lane,sl],tracking=tracking,safe=x['iarl_safe'][lane,sl]==1,valid=x['nq1_valid'][lane,sl],complete=True,resumed=outcome=='SAFE_RESUMPTION',load_threshold=.05,accept_load=.20,confirm_ticks=3)
                if not a['valid']:wbc['invalid']+=1
                else:wbc['complete']+=1;wbc[a['step_class'].lower()]+=1
    return dict(counts=counts,actual_credit=credit,positive_credit_events=positive,sampled_lanes=LANES,ticks=n,
                causal_efficacy='UNPROVEN',actor_sufficiency='UNPROVEN',exact_alias_pairs=alias_pairs,alias_outcome_disagreements=alias_conflicts,wbc=wbc,
                 invalid_chains=invalid_chains,terminal_chains=terminal_chains,
                 physical={k:sum(p[k] for p in physical) for k in physical[0]})

def save_unroll(np,out,index,e):
    require(type(index) is int and 1<=index<=UNROLLS,'INDEX')
    check_evidence(np,e)
    out=Path(out);p=out/f'unroll_{index:02d}.npz'
    z={**e['sample'],'gae':e['gae'],'lanes':e['lanes']}
    with p.open('xb') as f:
        np.savez(f,**z);f.flush();os.fsync(f.fileno())
    require(sum(x.stat().st_size for x in out.glob('unroll_*.npz'))<=ARTIFACT_CAP,'ARTIFACT_CAP')
    return dict(index=index,rows=index*ROWS,bytes=p.stat().st_size,sha256=sha(p),
                ledger={k:float(v) for k,v in e['ledger'].items()})

def replay_unrolls(np,out,records,*,coordination=None):
    from zipfile import ZipFile
    out=Path(out);require(0<len(records)<=UNROLLS,'REPLAY_COUNT');blocks=[];total=0;gae=[]
    for i,r in enumerate(records,1):
        p=out/f'unroll_{i:02d}.npz';require(r['index']==i and r['rows']==i*ROWS and p.is_file() and not p.is_symlink(),'REPLAY_ORDER')
        total+=p.stat().st_size;require(total<=ARTIFACT_CAP and r['bytes']==p.stat().st_size and r['sha256']==sha(p),'REPLAY_PIN')
        with ZipFile(p) as f:
            names={k+'.npy' for k in (*sample_schema(),'gae','lanes')}
            require(len(f.infolist())==len(names) and set(f.namelist())==names and sum(q.file_size for q in f.infolist())<=ARTIFACT_CAP,'REPLAY_ZIP')
        with np.load(p,allow_pickle=False) as z:
            e=dict(valid=np.bool_(True),bad_rows=np.int32(0),gae=z['gae'],lanes=z['lanes'],ledger=r['ledger'],sample={k:z[k] for k in sample_schema()})
            check_evidence(np,e);blocks.append(e['sample']);gae.append(e['gae'])
    require({p.name for p in out.glob('unroll_*.npz')}=={f'unroll_{i:02d}.npz' for i in range(1,len(records)+1)},'REPLAY_INVENTORY')
    g=np.stack(gae);return dict(outcomes=trace_summary(np,blocks,coordination=coordination),gae_max=g[:,:,:4].max(axis=(0,1)).tolist(),
        nonzero_advantage_rows=g[:,:,4:6].sum(axis=(0,1)).tolist(),native_rows=len(records)*ROWS,bytes=total)

def retained_physical_audit(np, blocks):
    """Read-only NQ1 forensic audit; never upgrades historical validity."""
    require(0 < len(blocks) <= UNROLLS, 'AUDIT_BLOCKS')
    result = dict(rows=0, valid_rows=0, v1_pre_valid_rows=0,
                  v1_post_valid_rows=0, force_excess_rows=0,
                  ratio_gt_one_rows=0, ratio_flag_disagreements=0,
                  live_velocity_mismatch_rows=0, contact_load_mismatch_entries=0,
                  credit_rows=0, invalid_credit_rows=0, unsafe_credit_rows=0,
                  completion_rows=0)
    for z in blocks:
        check_sample(np, z,legacy='nq1_force_raw' not in z)
        good = z['nq1_valid']
        live = z['r12_terminal'] == 0
        ratio = np.any(z['nq1_force_ratio'] > 1, axis=-1)
        force = z['r12_force_excess'] == 1
        credit = z['reward'] > z['v1_reward']
        fields = dict(rows=good.size, valid_rows=good,
                      v1_pre_valid_rows=z['iarl_pre_valid'],
                      v1_post_valid_rows=z['iarl_post_valid'],
                      force_excess_rows=force, ratio_gt_one_rows=ratio,
                      ratio_flag_disagreements=ratio != force,
                      live_velocity_mismatch_rows=live & np.any(
                          z['nq1_velocity'] != z['post_physical'][..., [9, 10, 2]], axis=-1),
                      contact_load_mismatch_entries=(z['iarl_post_sample'][..., :2] >= .05)
                          & ~z['nq1_contacts'],
                      credit_rows=credit, invalid_credit_rows=credit & ~good,
                      unsafe_credit_rows=credit & (z['iarl_safe'] == 0),
                      completion_rows=z['iarl_complete_event'])
        for k, v in fields.items():
            result[k] += int(v) if k == 'rows' else int(np.count_nonzero(v))
    result['all_invalid'] = result['valid_rows'] == 0
    return result


# Offline R03/R05 diagnostics only; historical NQ1 schema/replay unchanged.
def requested_control_audit(np, ctrl, limits, limited, native_excess):
    """Requested target feasibility, NOT measured effective torque/reserve."""
    ctrl, limits, limited, native_excess = map(np.asarray, (ctrl, limits, limited, native_excess))
    require(ctrl.shape[-1:] == (29,) and limits.shape == ctrl.shape+(2,)
            and limited.shape == ctrl.shape and native_excess.shape == ctrl.shape[:-1], 'CTRL_AUDIT_SCHEMA')
    lo, hi = limits[..., 0], limits[..., 1]
    mask = limited == 1
    require(np.isin(limited, (0,1)).all() and np.isin(native_excess,(0,1)).all()
            and np.isfinite(ctrl).all() and np.isfinite(limits).all()
            and np.all(~mask | (lo <= hi)), 'CTRL_AUDIT_METADATA')
    outside = mask & ((ctrl < lo) | (ctrl > hi))
    excess = np.any(outside, axis=-1)
    require(np.array_equal(excess, native_excess == 1), 'CTRL_AUDIT_NATIVE_FLAG')
    # Distance in requested-target units, not torque. Unlimited axes remain unknown.
    distance = np.where(mask, np.maximum(lo-ctrl, ctrl-hi), 0.)
    return dict(rows=int(excess.size), excess_rows=int(excess.sum()),
                limited_entries=int(mask.sum()), unknown_entries=int((~mask).sum()),
                excess_entries=int(outside.sum()), max_excess=float(np.maximum(distance,0).max()),
                effective_control='UNKNOWN', effective_force_reserve='UNKNOWN')


def retained_r03_r05_audit(np, blocks):
    """Separate exposure/chronology/credit without changing historical outcomes.

    Actual marginal credit only, no per-event actual GAE in retained NQ1 data.
    Short/changed-command windows stay censored even if unsafe was observed.
    """
    require(0 < len(blocks) <= UNROLLS, 'R35_BLOCKS')
    for z in blocks:
        physical_qualification(np,z)
    x = {k:np.concatenate([z[k] for z in blocks],axis=1) for k in blocks[0]}
    delta = x['reward'].astype(np.float64)-x['v1_reward'].astype(np.float64)
    ctrl = x['r12_ctrl_excess']==1
    other = (x['r12_joint_excess']==1)|(x['r12_force_excess']==1)|(x['r12_foot_foot']==1)|(x['r12_terminal']==1)
    safe = (x['iarl_safe']==1)&~ctrl&~other
    eligible = x['iarl_eligible']==1
    require(not np.any((delta>0)&~safe), 'R35_UNSAFE_CREDIT')
    physical = dict(rows=int(delta.size), ctrl_excess=int(ctrl.sum()),
                    ctrl_only=int((ctrl&~other).sum()), eligible=int(eligible.sum()),
                    eligible_ctrl=int((eligible&ctrl).sum()), eligible_safe=int((eligible&safe).sum()),
                    ineligible_ctrl=int((~eligible&ctrl).sum()),
                    known_force_entries=int(x['nq1_force_known'].sum()),
                    requested_control_raw='NOT_RETAINED', effective_force_reserve='UNKNOWN')
    credit = dict(total=float(delta.sum()), rows=int((delta>0).sum()),
                  rap_proposal_rows=int((x['iarlex_rap']>0).sum()), rec_proposal_rows=int((x['iarlex_rec']>0).sum()),
                  proposal_overlap_rows=int(((x['iarlex_rap']>0)&(x['iarlex_rec']>0)).sum()),
                  desired_zero_actual_rows=int(((x['iarlex_desired']>0)&(delta==0)).sum()),
                  rap_proposed=float(x['iarlex_rap'].astype(np.float64).sum()),
                  rec_proposed=float(x['iarlex_rec'].astype(np.float64).sum()),
                  desired=float(x['iarlex_desired'].astype(np.float64).sum()))
    events=[]; covered=np.zeros(delta.shape,bool); n=delta.shape[1]
    for lane in range(delta.shape[0]):
        starts=np.flatnonzero(x['m463_event'][lane])
        for j,start in enumerate(starts):
            start=int(start); end=min(start+101,n,int(starts[j+1]) if j+1<len(starts) else n)
            command=x['actor'][lane,start,9:12]; reason='FULL' if end==start+101 else ('REPEAT_OR_NEW_PUSH' if j+1<len(starts) and end==starts[j+1] else 'ARTIFACT_END')
            tail=0
            if x['h4_boundary'][lane,start] or x['h4_refresh'][lane,start]:
                end=start;reason='OPENING_BOUNDARY_OR_REFRESH'
            for t in range(start,end):
                if x['r12_terminal'][lane,t]:
                    end=t+1;reason='TERMINATED';tail=0;break
                if t>start and (x['h4_boundary'][lane,t] or x['h4_refresh'][lane,t] or not np.array_equal(x['actor'][lane,t,9:12],command)):
                    end=t;reason='BOUNDARY_REFRESH_OR_COMMAND';break
                err=x['nq1_velocity'][lane,t]-command
                supported=np.any(x['nq1_contacts'][lane,t]&(x['iarl_post_sample'][lane,t,:2]>=.05))
                valid=x['nq1_valid'][lane,t] and x['iarl_post_valid'][lane,t] and x['nq1_force_meta_valid'][lane,t]
                tail=tail+1 if t>start and valid and safe[lane,t] and supported and np.linalg.norm(err[:2])<=.20 and abs(err[2])<=.30 else 0
            sl=slice(start,end); covered[lane,sl]=True
            d=delta[lane,sl]; bad=np.flatnonzero(~safe[lane,sl]); first=int(bad[0]) if bad.size else None
            valid=bool(np.all(x['nq1_valid'][lane,sl]& (x['iarl_post_valid'][lane,sl]==1)&x['nq1_force_meta_valid'][lane,sl])) if end>start else False
            before=float(d[:first].sum()) if first is not None else float(d.sum())
            after=float(d[first+1:].sum()) if first is not None else 0.
            events.append(dict(lane=lane,start=start,ticks=end-start,horizon=reason,unsafe=bool(bad.size),
                               valid=valid,first_unsafe=first,tracking_safe_tail=tail,
                               actual_credit=float(d.sum()),credit_before_unsafe=before,credit_after_unsafe=after,
                               full_safe_resumption=bool(reason=='FULL' and valid and not bad.size and tail>=10)))
    credit['linked']=float(delta[covered].sum());credit['unlinked']=float(delta[~covered].sum())
    return dict(physical=physical,credit=credit,events=events,
                actual_event_aligned_gae='NOT_RETAINED',causal_efficacy='UNPROVEN')

# UH-02: held offline treatment references, never a runtime reward adapter.
def u_zero_shadow(np, base, components, delivered, eligible):
    """Exact V1 composition on a fixed trajectory; omit U only in the shadow."""
    require(len(components)==5, 'UH_U_COMPONENTS')
    arrays=(base,delivered,*components)
    require(all(a.shape==base.shape and a.dtype==np.float32 and np.isfinite(a).all() for a in arrays)
            and eligible.shape==base.shape and eligible.dtype==np.bool_, 'UH_U_SCHEMA')
    require(np.all(components[3]<=0) and all(np.all(a[~eligible]==0) for a in components), 'UH_U_GATE')
    def compose(skip):
        acc=np.zeros_like(base)
        for i,a in enumerate(components):
            if i!=skip:acc=(acc+a).astype(np.float32)
        return np.where(eligible&(acc!=0),base+acc,base).astype(np.float32)
    actual=compose(-1)
    require(np.array_equal(actual.view(np.uint32),delivered.view(np.uint32)), 'UH_U_V1_IDENTITY')
    shadow=compose(3)
    require(np.isfinite(shadow).all() and np.all(shadow>=delivered), 'UH_U_SHADOW')
    return shadow


def h_progress_shadow(np, before, after, eligible, safe, done, paid_before, *, scale):
    """Hypothesis only: discounted potential on the existing V1 stable streak.

    H completion remains unchanged. No new threshold, payout or relaxation.
    Negative cancellation on an ineligible close is reported, NOT masked:
    that conflicts with V1 nominal/ineligible identity and blocks admission.
    Inputs are actual pre/post V1 carry; scale must be explicitly selected.
    """
    require(np.isfinite(scale) and 0<scale<=.04, 'UH_H_SCALE')
    require(all(a.shape==before.shape and a.dtype==np.bool_ for a in (eligible,safe,done,paid_before))
            and before.dtype==after.dtype==np.int32 and before.shape==after.shape
            and np.all((before>=0)&(before<10)&(after>=0)&(after<10)), 'UH_H_SCHEMA')
    require(np.all((after==0)|((after==before+1)&eligible&safe&~done))
            and np.all(~done|((before==9)&(after==0)&eligible&safe)), 'UH_H_CHRONOLOGY')
    # Float64 analytical reference, not production float32 composition.
    p=before.astype(np.float64)*(float(scale)/10)
    q=after.astype(np.float64)*(float(scale)/10)
    delta=.98*q-p
    require(not np.any((delta>0)&(~eligible|~safe)), 'UH_H_UNSAFE_CREDIT')
    return dict(delta=delta, completion_paid=done&~paid_before,
                completion_suppressed=done&paid_before,
                identity_conflict=(~eligible)&(delta!=0))


def h_budget_shadow(np, highwater, after, eligible, safe, done, paid_before, boundary, *, advance):
    """Alternative held H redesign: allocate existing .04, never add a reward.

    Monotone episode watermark pays only novel safe streak progress. Genuine
    V1 completion pays the remainder. Partial unsuccessful episodes retain
    advance credit, so this is NOT policy-invariant; no production approval.
    """
    require(np.isfinite(advance) and 0<advance<.04, 'UH_H_ADVANCE')
    require(highwater.dtype==after.dtype==np.int32 and highwater.shape==after.shape
            and all(a.shape==after.shape and a.dtype==np.bool_ for a in (eligible,safe,done,paid_before,boundary))
            and np.all((highwater>=0)&(highwater<=10)&(after>=0)&(after<10)), 'UH_H_BUDGET_SCHEMA')
    require(np.all(boundary|((highwater==10)==paid_before))
            and not np.any(boundary&(eligible|done|(after!=0)))
            and not np.any(done&(~eligible|~safe|(after!=0)|(~paid_before&(highwater!=9))))
            and not np.any((after>0)&(~eligible|~safe|done)), 'UH_H_BUDGET_GATE')
    m=np.where(boundary,0,highwater);active=eligible&safe&~paid_before&~boundary
    novel=np.where(active&~done,np.maximum(m,after)-m,0)
    early=novel.astype(np.float64)*(float(advance)/10)
    finish=np.where(active&done,.04-m.astype(np.float64)*(float(advance)/10),0.)
    nxt=np.where(boundary,0,np.where(active&done,10,m+novel)).astype(np.int32)
    return dict(early=early,finish=finish,highwater=nxt,desired=early+finish)


# Read-only same-epoch control/joint witness for a future held V1-UH adapter.
def uh_control_witness(xp, model, data, targets, joint_excess, ctrl_excess):
    """Keep requested targets, retained ctrl and joint bounds distinct.

    No inference of effective applied torque or reserve from position targets.
    Capture before AutoReset; source/model actuator mapping remains an
    independent admission prerequisite.
    """
    f,i=xp.float32,xp.int32
    ctrl=data.ctrl; q=data.qpos[7:]
    cr=xp.asarray(model.actuator_ctrlrange); cm=xp.asarray(model.actuator_ctrllimited)
    qr=xp.asarray(model.jnt_range)[1:]; qm=xp.asarray(model.jnt_limited)[1:]
    if (any(a.shape!=(29,) for a in (targets,ctrl,q,cm,qm)) or
            cr.shape!=(29,2) or qr.shape!=(29,2)):
        raise ValueError('UH_CONTROL_SCHEMA')
    def audit(a,r,mask,flag):
        lo,hi=r[:,0],r[:,1]
        valid=xp.all(xp.isfinite(a)&xp.isfinite(lo)&xp.isfinite(hi)&
                     ((mask==0)|(mask==1))&((mask==0)|(lo<=hi)))
        excess=xp.any((mask!=0)&((a<lo)|(a>hi)))
        return valid&((flag==0)|(flag==1))&(excess==(flag==1))
    valid=audit(ctrl,cr,cm,ctrl_excess)&audit(q,qr,qm,joint_excess)&xp.all(xp.isfinite(targets))
    match=xp.all((targets==ctrl)&(xp.signbit(targets)==xp.signbit(ctrl)))
    return dict(targets=targets.astype(f),ctrl=ctrl.astype(f),ctrl_range=cr.astype(f),
                ctrl_limited=cm.astype(i),joint=q.astype(f),joint_range=qr.astype(f),
                joint_limited=qm.astype(i),target_ctrl_match=match,valid=valid)


# V1-UH native qualification uses a separate artifact schema; NQ1 is unchanged.
UH_ADVANCE=.01
UH_STRATA=('nominal','eligible_safe','eligible_unsafe','other')
UH_CONTROL={**{'uh_'+k:((29,),'float32') for k in ('targets','ctrl','joint')},
            **{'uh_'+k:((29,2),'float32') for k in ('ctrl_range','joint_range')},
            **{'uh_'+k:((29,),'int32') for k in ('ctrl_limited','joint_limited')},
            'uh_valid':((),'bool'),'uh_target_ctrl_match':((),'bool')}
UH_COMPONENTS=('stability','placement','transfer','priority','completion')
UH_EXTRA={**{k:((),'float32') for k in ('ptr_tilt','iarl_base','iarl_track_l','iarl_track_a','truncation')},
          **{'iarl_'+k:((),'float32') for k in (*UH_COMPONENTS,*('marginal_'+k for k in UH_COMPONENTS))},
          **{k:((),'int32') for k in ('m463_no_push','iarl_stable','iarl_completed','iarl_mode','iarl_latest_age','iarl_chain_age')}}
UH_DERIVED={**{k:((),'float32') for k in ('uh_u0','uh_h_budget','uh_combined','uh_h_credit')},
            'uh_blockers':((6,),'bool'),'uh_completion_suppressed':((),'bool'),
            'uh_stable_before':((),'int32'),'uh_paid_before':((),'bool'),'uh_signed':((11,),'float32'),
            'uh_values':((),'float32')}
UH_GAE_META=('gae_bootstrap','gae_batch_id','gae_stats')
# Actual Brax truncation is float32 in the pinned wrapper.
UH_X_FIELDS=tuple(k for k in sample_schema() if k not in
    ('actor','action','pre_physical','post_physical','reward','v1_reward','discount'))+tuple(UH_EXTRA)+tuple(UH_CONTROL)

def uh_sample_schema():
    return {**sample_schema(),**UH_EXTRA,**UH_CONTROL,**UH_DERIVED}

def uh_control_schema(xp):
    return {k:xp.zeros(shape,dtype=dtype) for k,(shape,dtype) in UH_CONTROL.items()}

def uh_strata_reconcile(np,z,ledger):
    """Bind full-batch counts to V1 and necessary sampled-subset bounds."""
    E=z['iarl_eligible']==1;safe=z['iarl_safe']==1;nominal=z['m463_no_push']==1
    masks=(nominal,~nominal&E&safe,~nominal&E&~safe,~nominal&~E)
    unsampled=ROWS-E.size
    counts=[ledger['uh_'+label+'_rows'] for label in UH_STRATA]
    require(all(0<=v<=ROWS and v==int(v) for v in counts) and sum(counts)==ROWS,'UH_STRATA_PARTITION')
    require(counts[1]+counts[2]==ledger['iarl_eligible'] and counts[2]==ledger['iarl_unsafe_eligible'],'UH_STRATA_V1_BIND')
    for label,mask,count in zip(UH_STRATA,masks,counts):
        observed=int(np.count_nonzero(mask))
        require(observed<=count<=observed+unsampled,'UH_STRATA_SAMPLE_COUNT '+label)
        for treatment,k,l,reward in (('u0',2,3,'uh_u0'),('h',4,5,'uh_h_budget'),('both',8,9,'uh_combined')):
            for metric,val in (('reward_delta',z[reward]-z['v1_reward']),('raw_delta',z['uh_signed'][...,k]),('norm_delta',z['uh_signed'][...,l])):
                q=ledger['uh_'+label+'_'+treatment+'_'+metric+'_positive']
                positive=int(np.count_nonzero(mask&(val>0)))
                require(q==int(q) and positive<=q<=positive+count-observed,'UH_STRATA_SAMPLE_POSITIVE '+label+' '+treatment+' '+metric)
    return True

def uh_check_evidence(np,e):
    require(set(e)=={'valid','bad_rows','lanes','ledger','sample','watermark','watermark_before',*UH_GAE_META},'UH_EVIDENCE_KEYS')
    require(np.asarray(e['valid']).shape==() and np.asarray(e['valid']).dtype==np.bool_
            and bool(e['valid']) and int(e['bad_rows'])==0,'UH_ACTUAL_BATCH')
    require(np.array_equal(e['lanes'],np.arange(0,8192,128,dtype=np.int32)),'UH_LANES')
    for k in ('watermark','watermark_before'):
        a=e[k];require(a.shape==(8192,) and a.dtype==np.int32 and np.all((a>=0)&(a<=10)),'UH_WATERMARK')
    z=e['sample'];spec=uh_sample_schema()
    require(set(z)==set(spec),'UH_SAMPLE_KEYS')
    for k,(tail,dtype) in spec.items():
        a=z[k];require(a.shape==(LANES,TICKS)+tail and a.dtype==np.dtype(dtype) and np.isfinite(a).all(),'UH_SAMPLE_SCHEMA '+k)
    original={k:z[k] for k in sample_schema()}
    physical_qualification(np,original)
    require(z['reward'].tobytes()==z['v1_reward'].tobytes() and all(np.all(z[k]==0) for k in
            ('iarlex_rap','iarlex_rec','iarlex_desired')),'UH_ACTUAL_V1_ONLY')
    require(np.all(z['uh_valid']&z['uh_target_ctrl_match']) and z['uh_targets'].tobytes()==z['uh_ctrl'].tobytes(),'UH_CTRL_BINDING')
    requested_control_audit(np,z['uh_ctrl'],z['uh_ctrl_range'],z['uh_ctrl_limited'],z['r12_ctrl_excess'])
    requested_control_audit(np,z['uh_joint'],z['uh_joint_range'],z['uh_joint_limited'],z['r12_joint_excess'])
    E=z['iarl_eligible']==1;safe=z['iarl_safe']==1;boundary=z['h4_boundary']==1;done=z['iarl_complete_event']==1
    require(all(np.isin(z[k],(0,1)).all() for k in ('m463_no_push','iarl_completed','truncation'))
            and np.all((z['iarl_stable']>=0)&(z['iarl_stable']<10)),'UH_CARRY_RANGE')
    require(np.all(~E|(z['m463_no_push']==0)) and not np.any((z['uh_h_credit']>0)&(~E|~safe|boundary)),'UH_H_GATE')
    base=z['iarl_base'];parts=tuple(z['iarl_'+k] for k in UH_COMPONENTS)
    u0=u_zero_shadow(np,base,parts,z['v1_reward'],E)
    require(u0.tobytes()==z['uh_u0'].tobytes(),'UH_U0_REPLAY')
    # Independent sampled H accounting, including exact reset and cross-unroll watermark.
    prev=z['uh_stable_before'];paid=z['uh_paid_before'];after=z['iarl_stable']
    require(np.array_equal(prev[:,1:],np.where(boundary[:,1:],0,after[:,:-1]))
            and np.array_equal(paid[:,1:],~boundary[:,1:]&(z['iarl_completed'][:,:-1]==1)),'UH_ROW_EDGE')
    f=np.float32
    gates=np.stack((safe,z['iarl_mode']!=0,z['iarl_risk_post']<=f(.20),z['ptr_tilt']<=f(15),
                    z['iarl_track_l']>=np.exp(f(-.20**2/.25)),
                    z['iarl_track_a']>=f(.75)*np.exp(f(-.30**2/.25))),axis=-1)
    require(np.array_equal(z['uh_blockers'],E[...,None]&~gates),'UH_H_BLOCKERS')
    streak=np.where(E&gates.all(axis=-1),prev+1,0)
    want_done=(streak>=10)&(z['iarl_latest_age']>=10)
    keep=E&~want_done&(z['iarl_latest_age']<100)&(z['iarl_chain_age']<150)
    require(np.array_equal(done,want_done) and np.array_equal(after,np.where(keep,streak,0))
            and np.array_equal(z['iarl_completed']==1,paid|done)
            and np.array_equal(z['uh_completion_suppressed'],paid&done),'UH_H_CHRONOLOGY')
    m=e['watermark_before'][e['lanes']].copy();h=np.zeros_like(base)
    for t in range(TICKS):
        require(np.all(boundary[:,t]|(m>=prev[:,t])),'UH_WATERMARK_LOST')
        q=h_budget_shadow(np,m,after[:,t],E[:,t],safe[:,t],done[:,t],paid[:,t],boundary[:,t],advance=UH_ADVANCE)
        # Repeat the explicitly float32 native arithmetic, independent of JAX.
        m0=np.where(boundary[:,t],0,m);novel=np.maximum(q['highwater']-m0,0)
        h[:,t]=np.where(done[:,t]&~paid[:,t],f(.04)-m0.astype(f)*f(UH_ADVANCE/10),
                         novel.astype(f)*f(UH_ADVANCE/10))
        m=q['highwater']
    require(np.array_equal(m,e['watermark'][e['lanes']]) and np.allclose(h,z['uh_h_credit'],rtol=0,atol=4e-9),'UH_H_REPLAY')
    def compose(parts):
        acc=np.zeros_like(base)
        for a in parts:acc=(acc+a).astype(f)
        return np.where(E&(acc!=0),base+acc,base).astype(f)
    for name,part in (('uh_h_budget',(*parts[:4],z['uh_h_credit'])),
                      ('uh_combined',(*parts[:3],np.zeros_like(base),z['uh_h_credit']))):
        require(compose(part).tobytes()==z[name].tobytes(),'UH_SHADOW_REPLAY '+name)
    uh_gae_replay(np,z,e['gae_bootstrap'],e['gae_batch_id'],e['gae_stats'])
    ledger=e['ledger']
    require(all(np.asarray(v).shape==() and np.isfinite(v) for v in ledger.values()),'UH_LEDGER_FINITE')
    return uh_strata_reconcile(np,z,ledger)

def uh_save_unroll(np,out,index,e):
    require(type(index) is int and 1<=index<=UNROLLS,'UH_INDEX')
    uh_check_evidence(np,e)
    p=Path(out)/f'unroll_{index:02d}.npz'
    z={**e['sample'],**{k:e[k] for k in ('lanes','watermark','watermark_before',*UH_GAE_META)}}
    with p.open('xb') as f:
        np.savez(f,**z);f.flush();os.fsync(f.fileno())
    require(sum(x.stat().st_size for x in Path(out).glob('*.npz'))<=ARTIFACT_CAP,'UH_ARTIFACT_CAP')
    return dict(index=index,rows=index*ROWS,bytes=p.stat().st_size,sha256=sha(p),
                ledger={k:float(v) for k,v in e['ledger'].items()})

def uh_replay_unrolls(np,out,records,*,coordination=None,model_snapshot):
    from zipfile import ZipFile
    out=Path(out);require(0<len(records)<=UNROLLS,'UH_REPLAY_COUNT')
    blocks=[];all_blocks=[];total=0;m=np.zeros(8192,np.int32);prev=None
    for i,r in enumerate(records,1):
        p=out/f'unroll_{i:02d}.npz';require(r['index']==i and r['rows']==i*ROWS and p.is_file() and not p.is_symlink(),'UH_REPLAY_ORDER')
        total+=p.stat().st_size;require(total<=ARTIFACT_CAP and r['bytes']==p.stat().st_size and r['sha256']==sha(p),'UH_REPLAY_PIN')
        keys=(*uh_sample_schema(),'lanes','watermark','watermark_before',*UH_GAE_META)
        with ZipFile(p) as f:
            require(len(f.infolist())==len(keys) and set(f.namelist())=={k+'.npy' for k in keys}
                    and sum(q.file_size for q in f.infolist())<=ARTIFACT_CAP,'UH_REPLAY_ZIP')
        with np.load(p,allow_pickle=False) as z:
            e=dict(valid=np.bool_(True),bad_rows=np.int32(0),ledger=r['ledger'],
                   sample={k:z[k] for k in uh_sample_schema()},**{k:z[k] for k in keys if k in ('lanes','watermark','watermark_before',*UH_GAE_META)})
        uh_check_evidence(np,e);require(np.array_equal(e['watermark_before'],m),'UH_UNROLL_WATERMARK')
        m=e['watermark'];x=e['sample'];b=x['h4_boundary'][:,0]==1
        old_stable=np.zeros(LANES,np.int32) if prev is None else prev['iarl_stable'][:,-1]
        old_paid=np.zeros(LANES,bool) if prev is None else prev['iarl_completed'][:,-1]==1
        require(np.array_equal(x['uh_stable_before'][:,0],np.where(b,0,old_stable))
                and np.array_equal(x['uh_paid_before'][:,0],~b&old_paid),'UH_UNROLL_H_CARRY')
        prev=x;all_blocks.append(x);blocks.append({k:x[k] for k in sample_schema()})
    require({p.name for p in out.glob('unroll_*.npz')}=={f'unroll_{i:02d}.npz' for i in range(1,len(records)+1)},'UH_REPLAY_INVENTORY')
    x={k:np.concatenate([b[k] for b in all_blocks],axis=1) for k in uh_sample_schema()}
    model=uh_model_replay(np,out,model_snapshot,all_blocks)
    require(total+model_snapshot['bytes']<=ARTIFACT_CAP,'UH_TOTAL_ARTIFACT_CAP')
    physical=retained_r03_r05_audit(np,blocks);events=physical['events']
    for event in events:
        lane=event['lane'];start=event['start'];sl=slice(start,start+event['ticks'])
        event['shadow_gae_sums']=x['uh_signed'][lane,sl].astype(np.float64).sum(axis=0).tolist()
        event['shadow_reward_sums']=[float((x[k][lane,sl].astype(np.float64)-x['v1_reward'][lane,sl]).sum())
                                     for k in ('uh_u0','uh_h_budget','uh_combined')]
    return dict(native_rows=len(records)*ROWS,bytes=total,model=model,
        outcomes=trace_summary(np,blocks,coordination=coordination),events=events,
        control=requested_control_audit(np,x['uh_ctrl'],x['uh_ctrl_range'],x['uh_ctrl_limited'],x['r12_ctrl_excess']),
        joint=requested_control_audit(np,x['uh_joint'],x['uh_joint_range'],x['uh_joint_limited'],x['r12_joint_excess']),
        h_blockers=x['uh_blockers'].sum(axis=(0,1)).tolist(),h_positive=int((x['uh_h_credit']>0).sum()),
        h_suppressed=int(x['uh_completion_suppressed'].sum()),h_credit=float(x['uh_h_credit'].astype(np.float64).sum()),
        signed_columns=['baseline_raw','baseline_norm','u0_raw_delta','u0_norm_delta','h_raw_delta','h_norm_delta',
                        'u0_value_delta','h_value_delta','both_raw_delta','both_norm_delta','both_value_delta'],
        full_batch_strata={k:sum(r['ledger'][k] for r in records) for k in records[0]['ledger'] if k.startswith('uh_')},
        actual_signed_native_gae='SAMPLED_FIXED_CRITIC',learning_efficacy='UNPROVEN')


# Bounded snapshot of the actual pinned randomized model used by the wrapper.
# Static fields and axis-0 randomized fields are distinguished explicitly.
UH_MODEL_FIELDS={
    'actuator_trnid':(29,2),'actuator_gear':(29,6),'actuator_gainprm':(29,10),'actuator_biasprm':(29,10),
    'actuator_trntype':(29,),'actuator_gaintype':(29,),'actuator_biastype':(29,),'actuator_dyntype':(29,),
    'actuator_ctrlrange':(29,2),'actuator_ctrllimited':(29,),
    'actuator_forcerange':(29,2),'actuator_forcelimited':(29,),
    'jnt_range':(30,2),'jnt_limited':(30,),'jnt_qposadr':(30,),'jnt_dofadr':(30,),'jnt_type':(30,)}
UH_MODEL_OPTIONAL={'jnt_actfrcrange':(30,2),'jnt_actfrclimited':(30,)}

def uh_model_snapshot(jax,np,model,axes,out):
    lanes=np.arange(0,8192,128,dtype=np.int32);z={'lanes':lanes};batched=[]
    for key,tail in {**UH_MODEL_FIELDS,**UH_MODEL_OPTIONAL}.items():
        if key in UH_MODEL_OPTIONAL and not hasattr(model,key):continue
        a=getattr(model,key)
        if tuple(a.shape)==tail:
            v=np.broadcast_to(np.asarray(jax.device_get(a)),(LANES,)+tail).copy()
        else:
            require(tuple(a.shape)==(8192,)+tail and getattr(axes,key,None)==0,'UH_MODEL_AXIS '+key)
            v=np.asarray(jax.device_get(a[lanes]));batched.append(key)
        require(v.dtype.kind in 'biuf' and np.isfinite(v).all(),'UH_MODEL_DTYPE '+key)
        z[key]=v
    path=Path(out)/'uh_model.npz'
    with path.open('xb') as f:np.savez(f,**z);f.flush();os.fsync(f.fileno())
    require(path.stat().st_size<=2*1024**2,'UH_MODEL_CAP')
    return dict(sha256=sha(path),bytes=path.stat().st_size,batched=batched,keys=sorted(z))

def uh_ordered_mapping(np,ids):
    require(np.all(ids==ids[:1]),'UH_MODEL_MAPPING_LANE_DRIFT')
    return ids[0].astype(np.int32).tolist()

def uh_model_replay(np,out,snapshot,blocks):
    path=Path(out)/'uh_model.npz'
    require(path.is_file() and not path.is_symlink() and path.stat().st_size==snapshot['bytes']
            and path.stat().st_size<=2*1024**2 and sha(path)==snapshot['sha256'],'UH_MODEL_PIN')
    with np.load(path,allow_pickle=False) as z:
        keys=set(z.files)-{'lanes'}
        require(set(UH_MODEL_FIELDS)<=keys<=set(UH_MODEL_FIELDS)|set(UH_MODEL_OPTIONAL)
                and sorted(z.files)==snapshot['keys'] and set(snapshot['batched'])<=keys
                and np.array_equal(z['lanes'],np.arange(0,8192,128,dtype=np.int32)),'UH_MODEL_KEYS')
        for key in keys:
            a=z[key];tail={**UH_MODEL_FIELDS,**UH_MODEL_OPTIONAL}[key]
            require(a.shape==(LANES,)+tail and a.dtype.kind in 'biuf' and np.isfinite(a).all(),'UH_MODEL_SCHEMA '+key)
            if key not in snapshot['batched']:
                require(np.all(a==a[:1]),'UH_MODEL_SHARED '+key)
        for x in blocks:
            for field,model_field,joint in (
                ('uh_ctrl_range','actuator_ctrlrange',False),('uh_ctrl_limited','actuator_ctrllimited',False),
                ('uh_joint_range','jnt_range',True),('uh_joint_limited','jnt_limited',True),
                ('nq1_force_limits','actuator_forcerange',False),('nq1_force_limited','actuator_forcelimited',False)):
                a=z[model_field][:,1:] if joint else z[model_field]
                require(np.all(x[field]==a[:,None,...]),'UH_MODEL_TRANSITION '+field)
        # Verify actual mapping, not just sizes. MuJoCo joint transmission enum=0.
        trn=z['actuator_trntype'];ids=z['actuator_trnid'][...,0]
        mapped=bool(np.all(trn==0) and np.all(np.sort(ids,axis=1)==np.arange(1,30)[None,:])
            and np.all(z['jnt_qposadr'][:,1:]==np.arange(7,36)[None,:])
            and np.all(z['jnt_dofadr'][:,1:]==np.arange(6,35)[None,:]))
        require(mapped,'UH_MODEL_JOINT_MAPPING')
        return dict(joint_transmission_mapping_verified=True,actuator_to_joint_ids=uh_ordered_mapping(np,ids),
                    model_metadata='RETAINED',
                    joint_force_limit_metadata=all(k in keys for k in UH_MODEL_OPTIONAL),
                    effective_force_reserve='UNKNOWN_UNLESS_PHYSICALLY_QUALIFIED')


def uh_gae_replay(np,z,bootstrap,batch_id,stats):
    """Sampled independent NumPy replay of pinned Brax losses.py 93d0b1e.

    Same float32 reward scaling and masks, frozen critic. Full minibatch
    moments are producer witnesses (not independently re-estimated on 64 lanes).
    Numerical tolerances cover float32 fusion/reduction roundoff, not evidence
    that arbitrarily tiny advantage changes have a reliable sign.
    """
    f=np.float32
    require(bootstrap.shape==(LANES,) and bootstrap.dtype==f and np.isfinite(bootstrap).all()
            and batch_id.shape==(LANES,) and batch_id.dtype==np.int32 and np.all((batch_id>=0)&(batch_id<8))
            and stats.shape==(8,4,2) and stats.dtype==f and np.isfinite(stats).all()
            and np.all(stats[...,1]>=0),'UH_GAE_META')
    v=z['uh_values'];mask=f(1)-z['truncation'];term=(f(1)-z['discount'])*mask
    nv=np.concatenate((v[:,1:],bootstrap[:,None]),axis=1)
    def gae(reward):
        r=reward*f(.1)
        delta=(r+f(.98)*(f(1)-term)*nv-v)*mask
        acc=np.zeros(LANES,f);vs=np.empty_like(v)
        for t in range(TICKS-1,-1,-1):
            acc=delta[:,t]+f(.98)*(f(1)-term[:,t])*mask[:,t]*f(.95)*acc
            vs[:,t]=acc+v[:,t]
        nxt=np.concatenate((vs[:,1:],bootstrap[:,None]),axis=1)
        return vs,(r+f(.98)*(f(1)-term)*nxt-v)*mask
    vs0,a0=gae(z['v1_reward']);s=z['uh_signed']
    scale=1+max(float(np.abs(v).max()),float(np.abs(vs0).max()),float(np.abs(bootstrap).max()))
    tolerance=8e-6*scale
    require(np.max(np.abs(a0-s[...,0]))<=tolerance,'UH_GAE_BASE_REPLAY')
    def normalize(a,j):
        mean=stats[batch_id,j,0][:,None];std=stats[batch_id,j,1][:,None]
        return (a-mean)/(std+f(1e-8))
    z0=normalize(s[...,0],0)
    require(np.allclose(z0,s[...,1],atol=8e-6,rtol=8e-6),'UH_GAE_NORM_BASE')
    for j,name,raw,norm,value in ((1,'uh_u0',2,3,6),(2,'uh_h_budget',4,5,7),(3,'uh_combined',8,9,10)):
        vs,a=gae(z[name])
        require(np.max(np.abs((a-a0)-s[...,raw]))<=2*tolerance and
                np.max(np.abs((vs-vs0)-s[...,value]))<=2*tolerance,'UH_GAE_DELTA_REPLAY '+name)
        # Use captured actual baseline and signed delta for normalization;
        # tolerance includes cancellation when reconstructing actual raw A.
        alt=s[...,0]+s[...,raw];q=normalize(alt,j)-z0
        norm_tol=8e-6*(1+np.abs(q)+np.abs(z0))
        require(np.all(np.abs(q-s[...,norm])<=norm_tol),'UH_GAE_NORM_REPLAY '+name)
    return True
