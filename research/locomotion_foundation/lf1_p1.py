"""LF1-P1 held pre-SGD evidence and continuation primitives.

No native loader, runtime dispatch, fitting or optimizer authority. All functions
are host readers or pure array helpers; actual training remains explicitly held.
"""
import math
import os
import re
from pathlib import Path
from .lf1_p0 import LANES,UNROLL,ROLLOUTS,ROWS,UPDATES,MAX_BLOCKS,budget,canonical,sha,need,digest

CAP=268435456
AXES=('ctrl_excess','joint_excess','requested_force_excess','applied_force_excess',
      'joint_applied_excess','transmission_force_excess')
CONTACTS=('foot_foot_ticks','other_contact_ticks','nonfoot_floor_ticks','self_contact_ticks')
META=('lf0_kind','lf0_slot','lf0_tick','lf0_episode','lf0_closed','lf0_terminal',
      'truncation','lf0_successor_episode','lf0_successor_tick','lf0_valid',
      'lf0_contact_state','lf0_load_bw','lf0_contact_active_count',
      'lf0_contact_proof_count','lf0_contact_approach_count','lf0_command',
      'lf0_next_command','lf0_successor_command','lf0_target')


def gait_diagnostics(rows):
    """Additional descriptive gait metrics. Do not modify scientific acceptance."""
    from .qualification_reader import gait_metrics
    result=gait_metrics(rows)
    single=[0,0];longest=run=0;last=None;alternating=0;repeated=0;simultaneous=0
    last_single=None;support_transfers=0;prev_target=None;peak=0.
    for l,r,ls,rs,targets in rows:
        loaded=(l>=.05,r>=.05)
        run=run+1 if not any(loaded) else 0
        longest=max(longest,run)
        if loaded[0]!=loaded[1]:
            i=0 if loaded[0] else 1
            single[i]+=1
            if last_single is not None and i!=last_single:support_transfers+=1
            last_single=i
        if last is not None:
            hits=[i for i in range(2) if loaded[i] and not last[i]]
            if len(hits)==2:
                simultaneous+=1
                # Do not invent an ordering for simultaneous contacts.
                prev_touch=None
            elif len(hits)==1:
                i=hits[0]
                if prev_touch is not None:
                    alternating+=int(i!=prev_touch)
                    repeated+=int(i==prev_touch)
                prev_touch=i
            peak=max(peak,max(abs(a-b)/.02 for a,b in zip(targets,prev_target)))
        else:prev_touch=None
        last=loaded;prev_target=targets
    return dict(result,single_support_by_foot=single,longest_unsupported_ticks=longest,
                alternating_touchdowns=alternating,repeated_touchdowns=repeated,
                simultaneous_touchdowns=simultaneous,single_support_transfers=support_transfers,
                peak_target_rate_rad_s=peak,thresholds_approved=False)



def scientific_round_inventory(block,snapshot,seed_plan,*,stage=None,tier=0):
    """Exact prospective LF1 screen inventory; no native or promotion authority."""
    from .foundation_contract import cells,transition_cases
    need(type(block) is int and 2<=block<=MAX_BLOCKS and digest(snapshot),
         'LF1 screen block/snapshot')
    seed_sha=sha(canonical(seed_plan))
    need(seed_sha=='b755389fe85d3ec4597ff46d1a3f798b5282b73dd535c981ba8117455e505f35',
         'LF1 frozen seed plan identity')
    seeds=seed_plan['evaluation_rounds'][str(block)]
    progressive=stage is not None
    from .lf1_p0 import progressive_curriculum
    actual='LF1' if stage is None else stage
    need(progressive or tier==0,'legacy scientific tier')
    scope=progressive_curriculum(actual,tier)
    curriculum_sha=sha(canonical(scope)) if progressive else None
    entries={}
    for kind,cases in (('steady',cells(actual,tier)),('transition',transition_cases(actual,tier))):
        for i,case in enumerate(cases):
            for j,seed in enumerate(seeds):
                name='%s_%02d_%02d.json'%(kind,i,j)
                entries[name]=dict(schema='LF1_P1_SCIENTIFIC_TRIAL_1',block=block,
                    snapshot=snapshot,seed_sha=seed_sha,kind=kind,case=case,seed=seed)
                if progressive:
                    entries[name].update(schema='LF1_PROGRESSIVE_SCIENTIFIC_TRIAL_1',
                        stage=actual,tier=tier,curriculum_sha256=curriculum_sha)
    expected=len(seeds)*(len(cells(actual,tier))+len(transition_cases(actual,tier)))
    need(len(entries)==expected and (progressive or expected==budget(block)['evaluation']['trials']==160),
         'LF1 trial inventory')
    return entries


def scientific_trial_rows(packet,identity):
    """Single tick packet binds tracking and measured gait inputs.

    This host contract does NOT prove native measurement origin. Slip is
    tangential speed in m/s, not the squared reward cost. No gait credit
    for incomplete/terminal trials and no synthetic samples after closure.
    """
    from .foundation_contract import steady_trial,transition_trial,HORIZON
    need(type(packet) is dict and set(packet)=={'identity','rows'}
         and canonical(packet['identity'])==canonical(identity),'LF1 trial identity')
    rows=packet['rows']
    need(type(rows) is list and 0<len(rows)<=HORIZON,'LF1 trial horizon')
    tracking=[];gait=[]
    for pair in rows:
        need(type(pair) is list and len(pair)==2,'LF1 paired tick schema')
        t,g=pair
        need(type(t) is list and len(t)==13 and type(t[1]) is list
             and type(g) is list and len(g)==5 and type(g[4]) is list
             and len(g[4])==29,'LF1 trial tick schema')
        l,r,ls,rs,targets=g
        need(all(type(x) in (int,float) and math.isfinite(x) for x in (l,r,ls,rs,*targets))
             and min(l,r,ls,rs)>=0,'LF1 gait row numeric domain')
        need(type(t[11]) is bool and t[11]==(l>=.05 or r>=.05),
             'LF1 tracking/gait loaded support mismatch')
        tracking.append(tuple([t[0],tuple(t[1]),*t[2:]]))
        gait.append(tuple(g))
    kind=identity['kind']
    if kind=='steady':
        case=tuple(identity['case'])
        status,hard,_=steady_trial(case,tracking)
    else:
        need(kind=='transition','LF1 trial kind')
        case=tuple(tuple(c) for c in identity['case'])
        result=transition_trial(identity.get('stage','LF1'),identity.get('tier',0),case,tracking)
        status,hard=result['status'],result['hard']
    return case,tracking,gait if status=='complete' else None,status,hard


def read_scientific_round(root,receipt,*,block,snapshot,seed_plan,stage=None,tier=0):
    """Bounded independent reader of one LF1 evaluation round.

    Snapshot digest must come from the external candidate/parent review.
    A producer cannot choose an alternate seed set, case, limit or trial.
    No native origin or committed parent claim follows from this reader.
    """
    import json
    from .lf1_p0 import scientific_candidate
    from .lf1_p1_chain import directory,manifest,read_packet,MANIFEST_CAP
    from .qualification_reader import scientific_stage_screen
    root=directory(root)
    identities=scientific_round_inventory(block,snapshot,seed_plan,stage=stage,tier=tier)
    m=manifest(root/'manifest.json',receipt,MANIFEST_CAP)
    fields={'schema','block','snapshot','seed_sha','artifacts'}
    schema='LF1_P1_SCIENTIFIC_ROUND_1'
    if stage is not None:
        from .lf1_p0 import progressive_curriculum
        fields|={'stage','tier','curriculum_sha256'}
        schema='LF1_PROGRESSIVE_SCIENTIFIC_ROUND_1'
        need(m.get('stage')==stage and m.get('tier')==tier and
             m.get('curriculum_sha256')==sha(canonical(progressive_curriculum(stage,tier))),
             'progressive scientific round curriculum')
    need(set(m)==fields and m['schema']==schema
         and type(m['block']) is int and m['block']==block and m['snapshot']==snapshot
         and m['seed_sha']==sha(canonical(seed_plan))
         and type(m['artifacts']) is dict and set(m['artifacts'])==set(identities),
         'LF1 round manifest identity')
    need({p.name for p in root.iterdir()}==set(identities)|{'manifest.json'},
         'LF1 round file inventory')
    steady={};transitions={};gait={};diagnostics={};controls=0
    for name,identity in identities.items():
        raw=read_packet(root/name,m['artifacts'][name],MANIFEST_CAP)
        packet=json.loads(raw)
        need(canonical(packet)==raw,'LF1 canonical trial packet')
        case,tracking,g,status,hard=scientific_trial_rows(packet,identity)
        key=(case,identity['seed'])
        controls+=len(tracking)
        table=steady if identity['kind']=='steady' else transitions
        need(key not in table,'LF1 duplicate trial')
        table[key]=tracking
        if g is not None:
            diagnostics[name]=gait_diagnostics(g)
            if identity['kind']=='steady':gait[key]=g
    cap=budget(block)['evaluation']['control_cap'] if stage is None else len(identities)*500
    need(controls<=cap,'LF1 screen control cap')
    screen=scientific_stage_screen(stage or 'LF1',tier,seed_plan['evaluation_rounds'][str(block)],
                                   steady,transitions,gait,scientific_candidate())
    return dict(block=block,snapshot=snapshot,trial_packets=len(identities),
                recorded_control_rows=controls,screen=screen,gait_diagnostics=diagnostics,
                native_measurement_origin_verified=False,committed_parent_verified=False,
                numerical_approved=False,runtime_authorized=False,actual_next=None)


def scientific_gait_from_raw(np,ex,model,limits):
    """Bridge R15 same-state raw contact witness to LF1 gait row.

    Replay the qualified load-weighted tangential speed (m/s), not scaled
    reward or squared velocity. No extra forward or native call. Caller
    must still prove endpoint provenance and training/evaluation identity.
    """
    from .qualification_reader import replay_slip
    need(all(type(limits[k]) is float and limits[k]==v for k,v in
             (('force_abs',.001),('contact_load_bw',.05),('contact_tangent',.01))),
         'LF1 frozen raw contact limits')
    result=replay_slip(np,ex,model,limits)
    target=ex['lf0_target']
    need(type(target) is list and len(target)==29 and
         all(type(x) in (int,float) and math.isfinite(x) for x in target)
         and target==ex['lf0_physical']['ctrl'],'LF1 raw target identity')
    return [*result['load_bw'],*result['slip_by_foot'],target]


def write_scientific_round(root,*,block,snapshot,seed_plan,trials,stage=None,tier=0):
    """Exclusive host packet writer for prospective scientific evidence.

    The iterable yields (exact filename, paired trial packet). No simulator,
    policy inference, reset, operation credit, or authorization. A failed
    write or partial inventory consumes the new namespace; no retry in place.
    """
    from .lf1_p1_chain import directory,write_packet,MANIFEST_CAP
    identities=scientific_round_inventory(block,snapshot,seed_plan,stage=stage,tier=tier)
    root=Path(root)
    directory(root.parent)
    root.mkdir(exist_ok=False)
    artifacts={}
    for name,packet in trials:
        need(type(name) is str and name in identities and name not in artifacts,
             'LF1 scientific writer trial inventory')
        scientific_trial_rows(packet,identities[name])
        artifacts[name]=write_packet(root/name,canonical(packet),MANIFEST_CAP)
    need(set(artifacts)==set(identities),'LF1 scientific writer incomplete inventory')
    m=dict(schema='LF1_P1_SCIENTIFIC_ROUND_1',block=block,snapshot=snapshot,
           seed_sha=sha(canonical(seed_plan)),artifacts=artifacts)
    if stage is not None:
        from .lf1_p0 import progressive_curriculum
        m.update(schema='LF1_PROGRESSIVE_SCIENTIFIC_ROUND_1',stage=stage,tier=tier,
                 curriculum_sha256=sha(canonical(progressive_curriculum(stage,tier))))
    return write_packet(root/'manifest.json',canonical(m),MANIFEST_CAP)


def read_scientific_history(rounds,*,seed_plan):
    """Re-open adjacent persisted rounds; compare counts, never promote.

    Externally reviewed snapshot/manifest identities are mandatory inputs.
    The prospective seed plan binds distinct cohorts. With disjoint seeds
    retention is a count contrast, not paired statistical superiority.
    """
    from .lf1_p0 import scientific_candidate
    from .qualification_reader import scientific_retention,stagnation_review
    need(type(rounds) in (list,tuple) and len(rounds) in (2,3),
         'LF1 scientific history size')
    for row in rounds:
        need(type(row) is dict and set(row)=={'block','snapshot','root','receipt'}
             and type(row['block']) is int and 2<=row['block']<=MAX_BLOCKS
             and digest(row['snapshot']),'LF1 history identity')
    blocks=[x['block'] for x in rounds]
    need(blocks==list(range(blocks[0],blocks[0]+len(blocks))) and
         len({x['snapshot'] for x in rounds})==len(rounds),
         'LF1 history continuity')
    limits=scientific_candidate()
    results=[]
    for row in rounds:
        report=read_scientific_round(row['root'],row['receipt'],block=row['block'],
                                    snapshot=row['snapshot'],seed_plan=seed_plan)
        results.append(report['screen'])
    retention=[]
    for old,new in zip(results,results[1:]):
        retention.append(scientific_retention(old,new,limits)
                         if old['screen_pass'] is True and new['technical_inventory_valid'] is True
                         else None)
    stagnant=stagnation_review(list(zip(blocks,results)),limits) if len(results)==3 else None
    return dict(blocks=blocks,screens=results,retention=retention,stagnation=stagnant,
                two_rounds_pass=all(r['screen_pass'] is True for r in results[-2:]),
                native_measurement_origin_verified=False,committed_parent_verified=False,
                numerical_approved=False,runtime_authorized=False,actual_next=None)


def read_progressive_curriculum(rounds,*,seed_plan,stage,tier,retained_reference=None):
    """Advisory progression from independently re-read existing trial packets.

    Two consecutive screens, retained prior-stage skills and no automatic
    activation. The existing prospective seed plan is research-screen
    evidence, not a final held-out claim. Native origin and committed-parent
    acceptance must be supplied separately by the actual supervisor.
    """
    from .lf1_p0 import progressive_curriculum,scientific_candidate
    from .qualification_reader import scientific_retention,stagnation_review
    scope=progressive_curriculum(stage,tier)
    need(type(rounds) in (list,tuple) and len(rounds) in (2,3),
         'progressive consecutive rounds')
    def read(row,s,t):
        need(type(row) is dict and set(row)=={'block','snapshot','root','receipt'} and
             type(row['block']) is int and digest(row['snapshot']),
             'progressive round identity')
        return read_scientific_round(row['root'],row['receipt'],block=row['block'],
            snapshot=row['snapshot'],seed_plan=seed_plan,stage=s,tier=t)['screen']
    blocks=[r['block'] for r in rounds]
    need(blocks==list(range(blocks[0],blocks[0]+len(blocks))) and
         len({r['snapshot'] for r in rounds})==len(rounds),
         'progressive distinct ordered snapshots')
    screens=[read(r,stage,tier) for r in rounds]
    limits=scientific_candidate()
    retention=[]
    if scope['previous_stage']!=(stage,tier):
        need(retained_reference is not None and retained_reference['block']<blocks[0] and
             retained_reference['snapshot'] not in {r['snapshot'] for r in rounds},
             'progressive prior-stage reference required')
        reference=read(retained_reference,*scope['previous_stage'])
        need(reference['screen_pass'] is True,'progressive reference not passed')
        retention=[scientific_retention(reference,x,limits) if x['technical_inventory_valid'] else None
                   for x in screens]
    else:need(retained_reference is None,'LF1 initial reference scope')
    valid=all(x['technical_inventory_valid'] is True for x in screens)
    passed=valid and all(x['screen_pass'] is True for x in screens[-2:])
    retained=not retention or all(x is not None and x['retention_pass'] is True for x in retention[-2:])
    stagnant=stagnation_review(list(zip(blocks,screens)),limits) if len(screens)==3 else None
    weak=[list(c) for c,n in screens[-1]['quality'].items()
          if n<limits['min_gait_quality_trials'] or
             screens[-1]['gait_quality'][c]<limits['min_gait_quality_trials']]
    decision=('INVALID_EVIDENCE_REVIEW' if not valid else 'RETENTION_REVIEW' if not retained
              else 'NEXT_STAGE_REVIEW' if passed else 'STAGNATION_REVIEW'
              if stagnant and stagnant['status']=='STAGNATION_REVIEW_STOP' else 'CONTINUE_CURRENT_STAGE_REVIEW')
    return dict(stage=stage,tier=tier,blocks=blocks,decision=decision,
        suggested_next=scope['next_stage'] if decision=='NEXT_STAGE_REVIEW' else None,
        weak_steady_commands=weak,screens=screens,retention=retention,stagnation=stagnant,
        native_measurement_origin_verified=False,committed_parent_verified=False,
        runtime_authorized=False,scientific_accepted=False,actual_next=None)


def scientific_fixed_hooks(jax,jp,original_assign,identity):
    """Isolated held evaluation scheduler, preserving reset RNG consumption."""
    from .foundation_contract import cells,transition_cases
    kind=identity['kind']
    stage,tier=identity.get('stage','LF1'),identity.get('tier',0)
    if kind=='steady':
        case=tuple(identity['case']);table=cells(stage,tier)
        need(case in table,'LF1 fixed steady case')
        plan=(case,case,case);slot=table.index(case);kind_id=0
    else:
        need(kind=='transition','LF1 fixed evaluation kind')
        case=tuple(tuple(x) for x in identity['case']);table=transition_cases(stage,tier)
        need(case in table,'LF1 fixed transition case')
        plan=case;slot=table.index(case);kind_id=1
    fixed=jp.asarray(plan,jp.int32)
    def command(s):
        a,b,c=s['plan'];tick=s['tick']
        f=jp.clip(tick-99,0,25);g=jp.clip(tick-299,0,25)
        n=jp.where(tick<300,(25-f)*a+f*b,(25-g)*b+g*c)
        return n.astype(jp.float32)/jp.float32(25000)
    def assign(key):
        s,_=original_assign(key)
        s=dict(s,kind=jp.int32(kind_id),slot=jp.int32(slot),plan=fixed,tick=jp.int32(0))
        return s,command(s)
    def advance(info,closed):
        s=info['lf0_assignment']
        def live(a):
            a=dict(a,tick=jp.minimum(a['tick']+jp.int32(1),jp.int32(499)))
            return a,command(a)
        return jax.lax.cond(closed,lambda a:(a,info['command']),live,s)
    return assign,advance


def scientific_base_kinematics(np,qpos,qvel,limits):
    """Prospective local base frame; native sensor parity remains HELD."""
    q=np.asarray(qpos,np.float64);v=np.asarray(qvel,np.float64)
    need(q.shape==(36,) and v.shape==(35,) and np.isfinite(q).all() and np.isfinite(v).all(),
         'LF1 base kinematic shape/finite')
    tol=limits['reset_quat_error']
    need(type(tol) is float and tol==.00001,'LF1 frozen quaternion limit')
    quat=q[3:7];norm=float(np.linalg.norm(quat))
    need(abs(norm-1.)<=tol,'LF1 endpoint quaternion')
    w,x,y,z=quat/norm
    R=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
    local=R.T@v[:3]
    return [float(local[0]),float(local[1]),float(v[5])],math.degrees(math.acos(float(np.clip(R[2,2],-1.,1.))))


def scientific_native_row(np,raw,model,limits,*,tick,command,terminal,c2_lane_local=None):
    """Same-state raw contact and actual accepted substeps.

    Default historical ten-substep ABI is unchanged. The optional C2 lane
    operand must originate from an independently accepted physical edge;
    this host row converter itself does not prove native origin or dispatch.
    A partial duration can only be a terminal trial (no gait mastery credit).
    """
    from .qualification_reader import replay_substeps,replay_physical_ranges
    exact_limits(limits)
    need(type(tick) is int and 0<=tick<500 and type(terminal) is bool,'LF1 tick boundary')
    w=raw['lf0_contact_detail'];physical=raw['lf0_physical'];sub=raw['lf0_substeps']
    if c2_lane_local is None:
        gait=scientific_gait_from_raw(np,raw,model,limits)
        measured=replay_substeps(sub)
        trace=sub['trace'];target=gait[4]
        need(all(v==target for v in trace['ctrl']),'LF1 all-substep target identity')
    else:
        need(type(c2_lane_local) is dict and set(c2_lane_local)=={'initial_ctrl','applied_targets'},
             'LF1 C2 scientific target inventory')
        fields={'accepted_mask','terminal_at','elapsed_seconds'}
        need(fields<=set(sub),'LF1 C2 scientific duration inventory')
        n=sub['count'];at=sub['terminal_at'];mask=np.asarray(sub['accepted_mask'])
        need(type(n) is int and 0<=n<=10 and type(at) is int and -1<=at<10 and
             n==(10 if at<0 else at) and (n==10 or terminal) and
             mask.shape==(10,) and mask.dtype==np.bool_ and
             np.array_equal(mask,np.arange(10)<n) and
             np.float32(sub['elapsed_seconds'])==np.float32(n)*np.float32(.002),
             'LF1 C2 scientific accepted duration')
        targets=np.asarray(c2_lane_local['applied_targets'],np.float32)
        initial=np.asarray(c2_lane_local['initial_ctrl'],np.float32)
        need(targets.shape==(10,29) and initial.shape==(29,) and
             np.isfinite(targets).all() and np.isfinite(initial).all() and
             np.all(targets[~mask]==0),'LF1 C2 scientific target schema')
        target=targets[n-1] if n else initial
        need(np.array_equal(target,np.asarray(physical['ctrl'],np.float32)),
             'LF1 C2 scientific endpoint applied target')
        # Zero padding is storage, not an Euler step. Trim only after checking
        # the accepted prefix mask and all inactive storage.
        trace={}
        for k,v in sub['trace'].items():
            a=np.asarray(v)
            need(a.ndim>=1 and a.shape[0]==10 and np.all(a[~mask]==0),
                 'LF1 C2 scientific padded trace '+k)
            trace[k]=a[mask].tolist()
        need(np.array_equal(np.asarray(trace['ctrl'],np.float32).reshape(n,29),targets[mask]),
             'LF1 C2 scientific per-substep applied target')
        sub=dict({k:v for k,v in sub.items() if k not in fields},trace=trace)
        measured=replay_substeps(sub,allow_partial=True)
        gait=scientific_gait_from_raw(np,dict(raw,lf0_target=physical['ctrl']),model,limits)
    need(replay_physical_ranges(physical,model['rows'])<=limits['range_abs'],'LF1 endpoint range replay')
    for i in range(measured['count']):
        need(replay_physical_ranges({k:v[i] for k,v in trace.items()},model['rows'])<=limits['range_abs'],
             'LF1 substep range replay')
    flags=[any(x>0 for x in physical[k]) or any(x>0 for x in measured['maxima'][k]) for k in AXES]
    collision=bool(physical['non_foot_floor_contacts'] or physical['foot_foot_contact']
                   or measured['other_contact_ticks'] or measured['foot_foot_ticks'])
    velocity,tilt=scientific_base_kinematics(np,w['qpos'],w['qvel'],limits)
    return [[tick,list(command),velocity,True,True,terminal,False,
             flags[0],flags[1],any(flags[2:]),collision,
             gait[0]>=.05 or gait[1]>=.05,tilt],gait]

def array(np,x,shape,dtype=None,kind=None):
    need(isinstance(x,np.ndarray) and x.shape==shape and
         (dtype is None or x.dtype==dtype) and (kind is None or x.dtype.kind in kind)
         and np.isfinite(x).all(),'array schema')
    return x


def critic_reference(np,weights,obs):
    """Independent float64 critic from exact pre-update frozen parameters."""
    need(obs.ndim>=1 and obs.shape[-1]==216 and obs.dtype==np.float32 and np.isfinite(obs).all(),'critic obs')
    m=array(np,weights["['normalizer'].mean['privileged_state']"],(216,),np.float32)
    s=array(np,weights["['normalizer'].std['privileged_state']"],(216,),np.float32)
    need(np.all(s>0),'critic normalizer')
    sizes=(216,256,256,256,256,1);layers=[]
    for i,(n,k) in enumerate(zip(sizes,sizes[1:])):
        prefix="['params'].value['params']['hidden_"+str(i)+"']"
        w=array(np,weights[prefix+"['kernel']"],(n,k),np.float32).astype(np.float64)
        b=array(np,weights[prefix+"['bias']"],(k,),np.float32).astype(np.float64)
        layers.append((w,b))
    flat=obs.reshape(-1,216);out=np.empty(len(flat),np.float64)
    for i in range(0,len(flat),8192):
        sl=slice(i,min(i+8192,len(flat)))
        x=(flat[sl].astype(np.float64)-m)/s
        for j,(w,b) in enumerate(layers):
            x=x@w+b
            if j!=len(layers)-1:x=x*np.exp(-np.logaddexp(0.,-x))
        out[sl]=x[:,0]
    need(np.isfinite(out).all(),'critic reference finite')
    return out.reshape(obs.shape[:-1])


def replay_gae(np,weights,p,lanes,unroll,limits,*,_reference_values=None):
    """All rows, frozen critic and pinned Brax GAE; no trusted PASS flags."""
    need(type(lanes) is int and 1<=lanes<=LANES and type(unroll) is int and 1<=unroll<=UNROLL,'GAE shape')
    need(set(p)=={'obs','last_obs','reward','discount','truncation','values','bootstrap','vs','advantages'},'GAE inventory')
    x=array(np,p['obs'],(lanes,unroll,216),np.float32)
    last=array(np,p['last_obs'],(lanes,216),np.float32)
    n=(lanes,unroll)
    for k in ('reward','discount','truncation','values','vs','advantages'):
        array(np,p[k],n,np.float32)
    array(np,p['bootstrap'],(lanes,),np.float32)
    d=p['discount'];tr=p['truncation']
    need(np.all((d==0)|(d==1)) and np.all((tr==0)|(tr==1)) and np.all((tr==0)|(d==0)),'GAE boundary')
    # Only the independent cold minibatch reader supplies values calculated
    # by its own FP64 forward/backward reference, never producer witness data.
    if _reference_values is None:value=critic_reference(np,weights,x)
    else:
        value=_reference_values
        need(isinstance(value,np.ndarray) and value.shape==n and value.dtype==np.float64
             and np.isfinite(value).all(),'fused independent critic values')
    boot=critic_reference(np,weights,last)
    term=(1-d.astype(np.float64))*(1-tr)
    mask=1-tr.astype(np.float64)
    rew=p['reward'].astype(np.float64)*.1
    nxt=np.concatenate((value[:,1:],boot[:,None]),axis=1)
    delta=(rew+.98*(1-term)*nxt-value)*mask
    acc=np.zeros(lanes,np.float64);vs=np.empty_like(value)
    for t in range(unroll-1,-1,-1):
        acc=delta[:,t]+.98*(1-term[:,t])*mask[:,t]*.95*acc
        vs[:,t]=value[:,t]+acc
    adv=(rew+.98*(1-term)*np.concatenate((vs[:,1:],boot[:,None]),axis=1)-value)*mask
    critic_error=np.maximum(np.max(np.abs(value-p['values']),axis=1),np.abs(boot-p['bootstrap']))
    value_error=np.abs(vs-p['vs']);adv_error=np.abs(adv-p['advantages'])
    # Use the same R15 GAE/critic limits; caller binds exact frozen contract.
    tol=limits['gae_abs'];ctol=limits['critic_abs']
    need(all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1e-4 for v in (tol,ctol)),'GAE tolerance')
    bad=(critic_error>ctol)|np.any((value_error>tol)|(adv_error>tol),axis=1)
    return dict(rows=lanes*unroll,critic_max=float(critic_error.max()),value_max=float(value_error.max()),
                advantage_max=float(adv_error.max()),failed_lanes=np.flatnonzero(bad).tolist(),pass_gate=not bool(bad.any()))


def native_gae(jax,jp,network,losses,state,data):
    """Production-shape pure forward/GAE witness from pre-update state, no SGD."""
    normalizer=state['normalizer'];params=state['params'].value
    obs=data.observation;last=jax.tree_util.tree_map(lambda a:a[:,-1],data.next_observation)
    v=network.value_network.apply(normalizer,params,obs)
    boot=network.value_network.apply(normalizer,params,last)
    tr=data.extras['state_extras']['truncation'];term=(1-data.discount)*(1-tr)
    vs,adv=losses.compute_gae(tr.T,term.T,(data.reward*jp.float32(.1)).T,v.T,boot,lambda_=.95,discount=.98)
    return dict(obs=obs['privileged_state'],last_obs=last['privileged_state'],reward=data.reward,
                discount=data.discount,truncation=tr,values=v,bootstrap=boot,vs=vs.T,advantages=adv.T)


def state_anchor(np,environment):
    """Actual carry anchor; no fresh reset for a continuation."""
    st=environment['state'];a=st.info['lf0_assignment']
    return dict(kind=np.asarray(a['kind']),slot=np.asarray(a['slot']),tick=np.asarray(a['tick']),
                episode=np.asarray(environment['episodes']),command=np.asarray(st.info['command']))


def tick_packet(np,data,t,*,research_projection=False,c2_held=False,lane_local=False):
    """Lossless lane/tick physical aggregate and endpoint evidence, not raw ten-substep states."""
    ex=data.extras['state_extras'];sub=ex['lf0_substeps']
    def row(a):return np.asarray(a[:,t])
    need(type(research_projection) is bool,'WP5 projected capture scope')
    need(('lf0_wp5_target' in ex)==research_projection,'WP5 explicit projected capture')
    need(type(c2_held) is bool and (not c2_held or research_projection),'WP5 C2 compact capture scope')
    duration={'accepted_mask','terminal_at','elapsed_seconds'}
    need(type(lane_local) is bool and (not lane_local or c2_held) and
         (duration<=set(sub) if lane_local else not duration.intersection(sub)),
         'WP5 lane-local compact capture scope')
    p={k:row(ex[k]) for k in META}
    p.update(discount=row(data.discount),reward=row(data.reward),
             actor_command=row(data.observation['state'])[:,9:12],
             critic_command=row(data.observation['privileged_state'])[:,9:12],
             next_actor_command=row(data.next_observation['state'])[:,9:12],
             next_critic_command=row(data.next_observation['privileged_state'])[:,9:12],
             ctrl=row(ex['lf0_physical']['ctrl']),count=row(sub['count']),finite=row(sub['finite']),
             slip=row(ex['lf0_slip_by_foot']))
    for k in AXES:
        p['max_'+k]=row(sub['maxima'][k]);p['count_'+k]=row(sub['positive_counts'][k])
    for k in CONTACTS:p[k]=row(sub[k])
    for k in ('qpos','qvel','requested_force','actuator_force','joint_applied_force','transmission_force',*AXES):
        p['endpoint_'+k]=row(ex['lf0_physical'][k])
    if research_projection:
        # Numeric leaves only; keep the old flat packet schema for old readers.
        # The provider must supply the actual pre-control state and proposal,
        # not reconstruct a proposal from the terminal state.
        d=ex['lf0_wp5_target']
        fields=('requested','applied','lower','upper','correction','neutral_conflict',
                'initial_outside','outward_risk','reach_within_joint','force_rounding_bound')
        need(type(d) is dict and set(d)=={'start_qpos','start_qvel','proposal'}|({'applied_targets'} if c2_held else set())|({'initial_ctrl'} if lane_local else set())
             and type(d['proposal']) is dict and set(d['proposal'])==set(fields),
             'WP5 projected capture inventory')
        p.update(wp5_start_qpos=row(d['start_qpos']),wp5_start_qvel=row(d['start_qvel']))
        p.update({'wp5_'+k:row(d['proposal'][k]) for k in fields})
        if c2_held:p['wp5_applied_targets']=row(d['applied_targets'])
        if lane_local:
            p['wp5_initial_ctrl']=row(d['initial_ctrl'])
            p.update({k:row(sub[k]) for k in duration})
    return p


def read_tick(np,p,previous,model_rows,lanes,*,projected_model=None,action=None,limits=None,c2_held=False,lane_local=False):
    """Continued lane/episode/assignment validation, including all six endpoint ranges.

    Substep maxima and counts are actual compact measurements; not an independent
    reconstruction of all solver substeps. Excess is reported, not silently
    converted into measurement invalidity or a new training safety threshold.
    """
    from .foundation_contract import cells,transition_cases,transition_numerator
    from .qualification_reader import replay_compact_contact
    need(type(lanes) is int and 1<=lanes<=LANES,'lane inventory')
    expected=set(META)|{'discount','reward','actor_command','critic_command','next_actor_command',
              'next_critic_command','ctrl','count','finite','slip'}|set(CONTACTS)
    expected|={prefix+k for prefix in ('max_','count_') for k in AXES}
    expected|={'endpoint_'+k for k in ('qpos','qvel','requested_force','actuator_force','joint_applied_force','transmission_force',*AXES)}
    projected=projected_model is not None
    need(projected==(action is not None) and projected==(limits is not None),'WP5 projected reader scope')
    need(type(c2_held) is bool and (not c2_held or projected),'WP5 C2 compact reader scope')
    need(type(lane_local) is bool and (not lane_local or c2_held),'WP5 lane-local compact reader scope')
    if lane_local:expected|={'wp5_initial_ctrl','accepted_mask','terminal_at','elapsed_seconds'}
    if projected:
        fields=('requested','applied','lower','upper','correction','neutral_conflict',
                'initial_outside','outward_risk','reach_within_joint','force_rounding_bound')
        expected|={'wp5_start_qpos','wp5_start_qvel'}|{'wp5_'+k for k in fields}
        if c2_held:expected.add('wp5_applied_targets')
    need(set(p)==expected,'physical inventory')
    f32=np.float32;boolean=np.bool_
    for k in ('lf0_kind','lf0_slot','lf0_tick','lf0_episode','lf0_successor_episode','lf0_successor_tick','count',*CONTACTS):
        array(np,p[k],(lanes,),kind='iu')
    for k in ('lf0_closed','lf0_terminal','lf0_valid','finite'):
        array(np,p[k],(lanes,),boolean)
    for k in ('discount','reward','truncation'):array(np,p[k],(lanes,),f32)
    for k in ('lf0_command','lf0_next_command','lf0_successor_command','actor_command','critic_command','next_actor_command','next_critic_command'):
        array(np,p[k],(lanes,3),f32)
    # M1 force/contact witnesses retain their source precision. Exact
    # dtype and bytes are compared to the physical transition before SGD.
    def physical(k,shape):
        x=p[k]
        need(x.dtype==f32 or (projected and x.dtype==np.float64),'physical precision '+k)
        return array(np,x,shape,x.dtype)
    for k in ('lf0_load_bw','slip'):physical(k,(lanes,2))
    for k in ('lf0_contact_state','lf0_contact_active_count','lf0_contact_proof_count','lf0_contact_approach_count'):
        array(np,p[k],(lanes,2),kind='iu')
    for k in ('ctrl','lf0_target'):array(np,p[k],(lanes,29),f32)
    kind,slot,tick,episode=(p['lf0_'+k] for k in ('kind','slot','tick','episode'))
    need(np.all((kind==0)|(kind==1)) and np.all((tick>=0)&(tick<500)) and np.all((episode>=0)&(episode<=MAX_BLOCKS*ROLLOUTS*UNROLL)),'assignment domain')
    need(set(previous)=={'kind','slot','tick','episode','command','known'},'previous anchor')
    for k in ('tick','episode','command'):
        need(np.array_equal(p['lf0_'+k],previous[k]),'continuation '+k)
    known=array(np,previous['known'],(lanes,),boolean)
    for k in ('kind','slot'):need(np.array_equal(p['lf0_'+k][known],previous[k][known]),'continuation '+k)
    table=(tuple((c,c,c) for c in cells('LF1',0)),transition_cases('LF1',0))
    command=p['lf0_command'];nxt=p['lf0_next_command'];succ=p['lf0_successor_command']
    closed=p['lf0_closed'];terminal=p['lf0_terminal'];tr=p['truncation']
    need(np.all((tr==0)|(tr==1)) and not np.any(terminal&(tr!=0)) and np.array_equal(closed,terminal|(tr!=0))
         and np.array_equal(p['discount'],(~closed).astype(f32)),'physical boundary')
    count=p['count']
    if lane_local:
        n=array(np,count,(lanes,),np.int32)
        at=array(np,p['terminal_at'],(lanes,),np.int32)
        mask=array(np,p['accepted_mask'],(lanes,10),boolean)
        elapsed=array(np,p['elapsed_seconds'],(lanes,),f32)
        need(np.all((at>=-1)&(at<10)) and np.array_equal(n,np.where(at<0,10,at)) and
             np.array_equal(mask,np.arange(10)[None,:]<n[:,None]) and
             np.array_equal(elapsed,n.astype(f32)*f32(.002)) and
             np.all((n==10)|(terminal&(tr==0)&(p['discount']==0))),
             'WP5 lane-local compact duration/terminal identity')
    else:need(np.all(count==10),'measurement validity')
    need(np.all(p['lf0_valid']) and np.all(p['finite']),'measurement validity')
    need(np.array_equal(p['lf0_successor_episode'],episode+closed.astype(episode.dtype)) and
         np.array_equal(p['lf0_successor_tick'],np.where(closed,0,(tick+1)%500)),'successor counters')
    need(np.array_equal(nxt[closed],command[closed]) and np.array_equal(nxt[~closed],succ[~closed]),'terminal versus successor command')
    for k,u in (('actor_command',command),('critic_command',command),('next_actor_command',nxt),('next_critic_command',nxt)):
        need(np.array_equal(p[k],u),'observation command '+k)
    for i in range(lanes):
        t=table[int(kind[i])];j=int(slot[i]);n=int(tick[i])
        need(0<=j<len(t),'assignment slot')
        expected_command=np.asarray(transition_numerator(t[j],n),f32)/f32(25000)
        need(np.all(np.abs(command[i]-expected_command)<=1e-7),'actual command')
        if not closed[i] and n<499:
            expected_command=np.asarray(transition_numerator(t[j],n+1),f32)/f32(25000)
            need(np.all(np.abs(succ[i]-expected_command)<=1e-7),'actual successor command')
        replay_compact_contact(*(p[k][i].tolist() for k in ('lf0_contact_state','lf0_load_bw','lf0_contact_active_count','lf0_contact_proof_count','lf0_contact_approach_count')))
    need(np.all(p['slip']>=0),'actual contact slip')
    if projected:
        from .lf1_r4_candidate import SCHEMA,WP5_SHARD
        from .lf1_r4_solver_exit_witness import read_wp4_target
        need(projected_model['rows']==model_rows,'WP5 exact model rows')
        array(np,action,(lanes,29),f32)
        array(np,p['wp5_start_qpos'],(lanes,36),f32)
        array(np,p['wp5_start_qvel'],(lanes,35),f32)
        for k in fields:
            array(np,p['wp5_'+k],(lanes,29))
        array(np,p['wp5_requested'],(lanes,29),f32)
        array(np,p['wp5_applied'],(lanes,29),f32)
        if c2_held:
            targets=array(np,p['wp5_applied_targets'],(lanes,10,29),f32)
            if lane_local:
                initial=array(np,p['wp5_initial_ctrl'],(lanes,29),f32)
                need(np.all(targets[~mask]==0),'WP5 inactive target storage')
                final_target=np.where((count>0)[:,None],targets[np.arange(lanes),np.maximum(count-1,0)],initial)
            else:final_target=targets[:,-1]
        else:final_target=p['wp5_applied']
        need(p['wp5_requested'].tobytes()==p['lf0_target'].tobytes() and
             final_target.tobytes()==p['ctrl'].tobytes(),'WP5 requested/applied target identity')
        # Validate every lane using the existing independent bounded reader.
        # Chunking here only bounds host replay, not dynamics or policy shape.
        for i in range(0,lanes,WP5_SHARD):
            sl=slice(i,min(i+WP5_SHARD,lanes))
            proposal={k:p['wp5_'+k][sl] for k in fields}
            proposal.update(schema=SCHEMA,reachability_certified=False,runtime_authorized=False)
            report=read_wp4_target(np,projected_model,action[sl],p['lf0_target'][sl],
                p['wp5_start_qpos'][sl],p['wp5_start_qvel'][sl],proposal,limits,research_batch=True)
            need(report['measurement_valid'] is True,'WP5 independent projection replay')
        # Do not infer physical provenance or same-solve viability from this.
    else:
        need(np.array_equal(p['ctrl'],p['lf0_target']),'actual target/contact')
    need(len(model_rows)==29,'model axes')
    pairs=(('ctrl','control_range'),('qpos','joint_range'),('requested_force','actuator_force_range'),
           ('actuator_force','actuator_force_range'),('joint_applied_force','joint_force_range'),('transmission_force','joint_force_range'))
    peak=0.;hard={}
    for k in ('qpos','qvel','requested_force','actuator_force','joint_applied_force','transmission_force'):
        if k in ('qpos','qvel'):array(np,p['endpoint_'+k],(lanes,29),f32)
        else:physical('endpoint_'+k,(lanes,29))
    for k,(raw,bound) in zip(AXES,pairs):
        m=physical('max_'+k,(lanes,29))
        c=array(np,p['count_'+k],(lanes,29),kind='iu')
        a=physical('endpoint_'+k,(lanes,29))
        need(m.dtype==a.dtype,'substep/endpoint precision '+k)
        need(np.all(m>=0) and np.all(a>=0) and np.all((c>=0)&(c<=count[:,None])) and np.array_equal(m>0,c>0),'substep magnitude/count')
        bounds=np.asarray([r[bound] for r in model_rows],f32)
        need(bounds.shape==(29,2) and np.isfinite(bounds).all() and np.all(bounds[:,0]<=bounds[:,1]),'model bounds')
        x=p['ctrl'] if raw=='ctrl' else p['endpoint_'+raw]
        ref=np.maximum(np.maximum(bounds[:,0]-x,x-bounds[:,1]),f32(0))
        if bound=='actuator_force_range':
            need(all(type(r['actuator_force_limited']) is bool for r in model_rows),'force bound flags')
            ref=np.where(np.asarray([r['actuator_force_limited'] for r in model_rows]),ref,f32(0))
        peak=max(peak,float(np.max(np.abs(ref.astype(np.float64)-a))))
        hard[k]=int(np.sum(c,dtype=np.int64))
    for k in CONTACTS:need(np.all((p[k]>=0)&(p[k]<=count)),'contact count')
    a,b,c=(p[k] for k in ('nonfoot_floor_ticks','self_contact_ticks','other_contact_ticks'))
    need(np.all((np.maximum(a,b)<=c)&(c<=a+b)) and np.all(p['foot_foot_ticks']<=b),'contact count attribution')
    successor=dict(kind=kind,slot=slot,tick=p['lf0_successor_tick'],episode=p['lf0_successor_episode'],
                   command=succ,known=~closed&(tick<499))
    result=dict(rows=lanes,reset_count=int(closed.sum()),range_max_error=peak,
                excess_substep_axis_counts=hard,independent_substep_reconstruction=False)
    if lane_local:result.update(lane_integrations=int(count.sum()),partial_terminal_count=int((count<10).sum()))
    if projected:
        result.update(requested_applied_replay=True,projection_start_provenance_verified=False,
                      same_solve_viability_verified=False,runtime_authorized=False)
    return successor,result


def packet_write(path,jax,np,value,cap=CAP):
    from .fullstate import leaf_packet
    p=Path(path)
    need(type(cap) is int and 0<cap<=CAP and p.parent.is_dir() and not p.parent.is_symlink(),'packet cap/path')
    raw=leaf_packet(jax,np,value,cap)
    with p.open('xb') as f:
        need(f.write(raw)==len(raw),'packet write');f.flush();os.fsync(f.fileno())
    return dict(bytes=len(raw),sha256=sha(raw))


def packet_read(path,np,receipt,cap=CAP):
    from .fullstate import decode_leaf_packet
    from .qualification_reader import read_fullstate
    need(type(receipt) is dict and set(receipt)=={'bytes','sha256'} and digest(receipt['sha256'])
         and type(receipt['bytes']) is int and 0<receipt['bytes']<=cap<=CAP,'packet receipt')
    return packet_decode(np,read_fullstate(path,receipt['sha256'],receipt['bytes']),receipt,cap=cap)


def packet_decode(np,raw,receipt,cap=CAP):
    from .fullstate import decode_leaf_packet
    need(type(receipt) is dict and set(receipt)=={'bytes','sha256'} and digest(receipt['sha256'])
         and type(receipt['bytes']) is int and 0<receipt['bytes']<=cap<=CAP
         and type(raw) is bytes and len(raw)==receipt['bytes'] and sha(raw)==receipt['sha256'],'packet bytes identity')
    _,a=decode_leaf_packet(np,raw)
    need(all(re.fullmatch(r"\['[A-Za-z0-9_]+'\]",k) for k in a),'flat packet schema')
    return {k[2:-2]:v for k,v in a.items()}


def gradient_only(jax,jp,network,losses,params,normalizer,data,key):
    """Prepared pure production minibatch backward probe. No optimizer or native calls."""
    from .scratch_ppo import PPO,BATCH
    need(data.reward.shape==(BATCH,UNROLL),'production gradient shape')
    need(all(x.shape[:2]==(BATCH,UNROLL) for x in jax.tree_util.tree_leaves(data)),'gradient data shape')
    def loss(q):return losses.compute_ppo_loss(q,normalizer,data,key,network,**PPO)
    (value,metrics),grad=jax.value_and_grad(loss,has_aux=True)(params)
    jax.block_until_ready((value,metrics,grad))
    leaves=jax.tree_util.tree_leaves((value,metrics,grad))
    need(all(x.dtype==jp.float32 and bool(jp.all(jp.isfinite(x))) for x in leaves),'gradient nonfinite/dtype')
    need(jax.tree_util.tree_structure(params)==jax.tree_util.tree_structure(grad),'gradient schema')
    return dict(value=value,metrics=metrics,grad=grad,optimizer_updates=0)


def operation_report(block,events,reset_counts,*,complete):
    """Independent exact tick-order operation prefix. Charge BEGIN even on STOP.

    Reset counts are independently obtained from actual physical packets; partial
    prefixes may omit unavailable suffix counts, never gain committed credit.
    """
    need(type(complete) is bool and type(events) is list and type(reset_counts) is list,'operation schema')
    cap=budget(block)['train'];counts={'control':0,'reset':0};charged=counts.copy()
    stage='initial' if block==1 else 'control';tick=0;pending=None
    need(len(reset_counts)<=ROLLOUTS*UNROLL and all(type(n) is int and 0<=n<=LANES for n in reset_counts),'reset inventory')
    for e in events:
        need(type(e) is dict and set(e)=={'edge','kind','n'} and type(e['n']) is int and e['n']>0,'operation row')
        edge,k,n=e['edge'],e['kind'],e['n']
        if edge=='begin':
            need(pending is None and stage!='end','nested/extra operation')
            want=('reset',LANES) if stage=='initial' else ('control',LANES) if stage=='control' else ('reset',reset_counts[tick-1])
            need((k,n)==want,'operation order/count')
            charged[k]+=n
            need(charged['control']<=cap['control_transitions'] and charged['reset']<=cap['reset_cap'],'operation cap')
            pending=(k,n)
        elif edge=='end':
            need(pending==(k,n),'operation end')
            pending=None;counts[k]+=n
            if stage=='initial':stage='control'
            elif stage=='control':
                tick+=1
                # An incomplete packet may leave the closure unknown; no further operation is accepted.
                if tick>len(reset_counts):stage='unobserved'
                elif reset_counts[tick-1]:stage='fresh'
                else:stage='end' if tick==ROLLOUTS*UNROLL else 'control'
            elif stage=='fresh':stage='end' if tick==ROLLOUTS*UNROLL else 'control'
            else:raise ValueError('operation state')
        else:raise ValueError('operation edge')
        if stage=='unobserved':need(e is events[-1],'unobserved reset boundary')
    done=stage=='end' and pending is None and len(reset_counts)==ROLLOUTS*UNROLL
    need(not complete or done,'incomplete operation inventory')
    return dict(completed=counts,charged=charged,pending=pending,ticks=tick,structural_complete=done,next_stage=stage,
                integrations_completed=10*counts['control'],forwards_completed=11*counts['control']+counts['reset'],
                integrations_charged=10*charged['control'],forwards_charged=11*charged['control']+charged['reset'],
                committed=False,runtime_authorized=False)


RESET_FIELDS={'clearance':'lf0_reset_clearance','load_bw':'lf0_reset_load',
              'valid':'lf0_reset_valid','sampled_base_twist':'lf0_reset_sampled_base_twist',
              'sampled_joint_max':'lf0_reset_sampled_joint_max','max_abs_qvel':'lf0_reset_max_abs_qvel',
              'sampled_joints':'lf0_reset_sampled_joints','effective_joints':'lf0_reset_effective_joints',
              'pose_index':'lf0_reset_pose_index','pose_gaps':'lf0_reset_pose_gaps',
              'support_margin':'lf0_reset_support_margin'}


def exact_limits(limits):
    # Frozen R15 tolerances, not prospective adjustable training values.
    need(all(type(limits[k]) is float and limits[k]==v for k,v in
             (('action_abs',1e-6),('range_abs',1e-6),('logprob_abs',1e-4),
              ('critic_abs',1e-4),('gae_abs',1e-4),('euler_abs',1e-6))), 'R15 tolerance drift')


def json_write(path,value):
    raw=canonical(value)
    need(0<len(raw)<=CAP,'JSON cap')
    with Path(path).open('xb') as f:
        need(f.write(raw)==len(raw),'JSON write');f.flush();os.fsync(f.fileno())
    return dict(bytes=len(raw),sha256=sha(raw))


def read_pre_sgd(np,path,manifest_receipt,model,limits,*,lanes=LANES,unroll=UNROLL,archive=None,research_projection=False,wp5=None):
    """Read all persisted packets, independently recompute numerical gates.

    Result is a pre-update measurement receipt only. Full parent binding, raw
    ten-substep reconstruction, optimizer evidence and block commit are held.
    """
    import json
    from .fullstate import decode_leaf_packet
    from .qualification_reader import read_fullstate,replay_behavior_packet,replay_behavior_logits,replay_fresh_reset_geometry
    exact_limits(limits)
    path=Path(path)
    need(path.is_dir() and not path.is_symlink(),'rollout directory')
    need(type(lanes) is int and 1<=lanes<=LANES and type(unroll) is int and 1<=unroll<=UNROLL,'rollout shape')
    need(type(manifest_receipt.get('bytes')) is int and 0<manifest_receipt['bytes']<=CAP,'manifest cap')
    need(type(research_projection) is bool and not (research_projection and archive is not None),
         'WP5 projected pre-SGD reader scope')
    c2_held=bool(getattr(wp5,'c2_held',False))
    lane_local=bool(getattr(wp5,'lane_local',False))
    pilot_native=bool(getattr(wp5,'pilot_native',False))
    consumed_pilot=getattr(wp5,'consumed_pilot',None)
    continuation=bool(getattr(wp5,'continuation_held',False))
    need(not continuation or (not pilot_native and consumed_pilot is None and
         lane_local and c2_held and lanes==LANES and research_projection and not wp5.pilot_held),
         'WP5 continuation pre-SGD scope')
    need(not lane_local or (c2_held and research_projection and (wp5.pilot_held or continuation)),
         'WP5 lane-local pre-SGD scope')
    if wp5 is not None:
        from .lf1_p1_transaction import WP5Rollout
        need(type(wp5) is WP5Rollout and research_projection and (lanes,unroll)==(wp5.lanes,UNROLL)
             and lanes==(256 if wp5.pilot_held else LANES)
             and wp5.inputs['model'] is model and wp5.limits is limits and len(wp5.parts)*wp5.size==lanes,
             'WP5 physical transaction scope')
        if pilot_native:
            from .lf1_r4_candidate import wp5_live_worker,WP5_PILOT_SCOPE
            need(wp5_live_worker(capture=wp5.parts[0][0],plan_sha256=wp5.plan)[4]['scope']==WP5_PILOT_SCOPE,
                 'WP5 pilot persisted loss input claim')
        if continuation and wp5.jax.default_backend()!='cpu':
            from .lf1_r4_candidate import wp5_live_worker,WP5_CONTINUATION_SCOPE
            need(wp5_live_worker()[4]['scope']==WP5_CONTINUATION_SCOPE,
                 'WP5 continuation persisted loss input claim')
        if consumed_pilot is not None:
            need(not pilot_native and lane_local and wp5.jax.default_backend()=='cpu' and
                 path==wp5.parts[0][0].out.parent/'rollout_00',
                 'WP5 consumed pre-SGD reader scope')
    if archive is not None:
        from .lf1_r3_archive import R2Archive
        need(type(archive) is R2Archive and archive.verified,'R2 archive reader identity')
    raw=(read_fullstate(path/'manifest.json',manifest_receipt['sha256'],manifest_receipt['bytes']) if archive is None else
         archive.rollout_get(path,'manifest.json',manifest_receipt))
    m=json.loads(raw)
    need(raw==canonical(m) and type(m) is dict and set(m)=={'schema','lanes','unroll','artifacts'}
         and m['schema']==('LF1_P1_PRE_SGD_WP5_CONTINUATION_1' if continuation else
                           'LF1_P1_PRE_SGD_WP5_C2_LANE_LOCAL_1' if lane_local else
                           'LF1_P1_PRE_SGD_WP5_C2_HELD_1' if c2_held else
                           'LF1_P1_PRE_SGD_WP5_RESEARCH_1' if research_projection else 'LF1_P1_PRE_SGD_1')
         and m['lanes']==lanes and m['unroll']==unroll,'manifest identity')
    receipts=m['artifacts']
    names={'weights.leaf','start.leaf','end.leaf','behavior.leaf','logits.leaf','gae.leaf','resets.json'}
    names|={'tick_%02d.leaf'%t for t in range(unroll)}
    need(set(receipts)==names,'rollout artifact inventory')
    if archive is None:
        need({p.name for p in path.iterdir()}-{'report.json','failure.json'}==names|{'manifest.json'},'rollout local inventory')
    def read(name):
        return (packet_read(path/name,np,receipts[name]) if archive is None else
                packet_decode(np,archive.rollout_get(path,name,receipts[name]),receipts[name]))
    def blob(name):
        r=receipts[name]
        need(type(r) is dict and set(r)=={'bytes','sha256'} and type(r['bytes']) is int
             and 0<r['bytes']<=CAP and digest(r['sha256']),'artifact bound')
        return (read_fullstate(path/name,r['sha256'],r['bytes']) if archive is None else archive.rollout_get(path,name,r))
    # The live audit reads the same sealed pre-SGD manifest twice before
    # Adam. Reuse only the independent network arithmetic of the first
    # complete read; authenticate every operand again and still execute all
    # physical/learner transport, tick, reset and end-anchor checks below.
    # No persisted PASS flag, recovered scope or cold reader can reuse this.
    live=None;numeric_key=None;cached=None
    if wp5 is not None and archive is None and consumed_pilot is None:
        from .lf1_r4_solver_exit_witness import _wp5_live
        live=_wp5_live.get()
        if live is not None:
            from copy import deepcopy
            numeric_key=sha(canonical([str(path.resolve()),manifest_receipt,wp5.plan,
                                       model,limits,lanes,unroll]))
            cached=live.get('pre_sgd_numeric')
            if cached is not None:
                need(cached['owner'] is wp5 and cached['key']==numeric_key and
                     cached['reads']==1,'WP5 live pre-SGD numeric reuse identity')
    behavior=read('behavior.leaf')
    gae=read('gae.leaf')
    if cached is None:
        _,weights=decode_leaf_packet(np,blob('weights.leaf'))
        behavior_report=replay_behavior_packet(np,weights,behavior,lanes,unroll,limits)
        logits=read('logits.leaf')
        logit_report=replay_behavior_logits(np,behavior,logits,lanes,unroll)
        del logits
        gae_report=replay_gae(np,weights,gae,lanes,unroll,limits)
    else:
        from .lf1_p1_chain import read_packet
        for name in ('weights.leaf','logits.leaf'):
            read_packet(path/name,receipts[name],CAP,verify_only=True)
        behavior_report,logit_report,gae_report=deepcopy(cached['reports'])
    start=read('start.leaf');end=read('end.leaf')
    for a in (start,end):
        need(set(a)=={'kind','slot','tick','episode','command'},'anchor inventory')
        for k in ('kind','slot','tick','episode'):array(np,a[k],(lanes,),kind='iu')
        array(np,a['command'],(lanes,3),np.float32)
    previous=dict(start,known=np.ones(lanes,dtype=bool))
    closed=np.zeros((lanes,unroll),bool);reports=[]
    interventions=0;lane_integrations=0;partial_terminals=0
    skills={}
    if continuation:
        from .foundation_contract import cells,transition_cases
        tables=(cells('LF1',0),transition_cases('LF1',0))
        skills={(kind,slot):dict(rows=0,integrated_substeps=0,tracking_sse=np.zeros(3,np.float64),
            terminal_count=0,reset_count=0,intervened_substeps=0,zero_duration_rows=0)
            for kind,table in enumerate(tables) for slot in range(len(table))}
    neutral=np.asarray(model['neutral'][7:],np.float32)
    bounds=np.asarray([r['control_range'] for r in model['rows']],np.float32)
    need(neutral.shape==(29,) and bounds.shape==(29,2) and np.isfinite(neutral).all()
         and np.isfinite(bounds).all() and np.all(bounds[:,0]<=neutral) and np.all(neutral<=bounds[:,1]),'target model')
    lo=np.maximum(bounds[:,0],neutral-np.float32(.5));hi=np.minimum(bounds[:,1],neutral+np.float32(.5))
    for t in range(unroll):
        p=read('tick_%02d.leaf'%t)
        projection_args=(dict(projected_model=model,action=behavior['action'][:,t],limits=limits)
                         if research_projection else {})
        previous,report=read_tick(np,p,previous,model['rows'],lanes,c2_held=c2_held,lane_local=lane_local,**projection_args)
        lane_integrations+=int(p['count'].sum(dtype=np.int64))
        partial_terminals+=int(np.count_nonzero(p['count']<10))
        if wp5 is not None:wp5.verify_tick(t,p,behavior,gae)
        if pilot_native or continuation:
            need(c2_held,'WP5 C2 metrics require target transport')
            intervened=np.any(p['wp5_applied_targets']!=p['lf0_target'][:,None,:],axis=-1)
            if lane_local:intervened=intervened&p['accepted_mask']
            interventions+=int(np.count_nonzero(intervened))
            if continuation:
                # Same unnoised privileged-state ABI as the existing pilot
                # metric. Weight the pre-control error by actual integrated
                # substeps; this is not substep-resolved velocity or mastery.
                error=(gae['obs'][:,t,[112,113,105]].astype(np.float64)-
                       p['lf0_command'].astype(np.float64))
                weight=p['count'].astype(np.int64)
                for (kind,slot),metrics in skills.items():
                    mask=(p['lf0_kind']==kind)&(p['lf0_slot']==slot)
                    metrics['rows']+=int(mask.sum())
                    metrics['integrated_substeps']+=int(weight[mask].sum())
                    metrics['tracking_sse']+=np.sum(error[mask]**2*weight[mask,None],axis=0)
                    metrics['terminal_count']+=int(p['lf0_terminal'][mask].sum())
                    metrics['reset_count']+=int(p['lf0_closed'][mask].sum())
                    metrics['intervened_substeps']+=int(intervened[mask].sum())
                    metrics['zero_duration_rows']+=int((weight[mask]==0).sum())
        closed[:,t]=p['lf0_closed']
        need(np.array_equal(behavior['obs'][:,t,9:12],p['actor_command']) and
             np.array_equal(gae['obs'][:,t,9:12],p['critic_command']),'network/physical command binding')
        for k in ('reward','discount','truncation'):need(np.array_equal(gae[k][:,t],p[k]),'GAE/physical '+k)
        action=behavior['action'][:,t];w=np.abs(action)
        target=(np.float32(1)-w)*neutral+w*np.where(action>=0,hi,lo)
        need(np.max(np.abs(target-p['lf0_target']))<=limits['action_abs'],'action target identity')
        need(report['range_max_error']<=limits['range_abs'],'endpoint range identity')
        if t==unroll-1:need(np.array_equal(gae['last_obs'][:,9:12],p['next_critic_command']),'bootstrap command')
        reports.append(report)
    for k in ('tick','episode','command'):need(np.array_equal(previous[k],end[k]),'end anchor '+k)
    known=previous['known']
    for k in ('kind','slot'):need(np.array_equal(previous[k][known],end[k][known]),'end anchor '+k)
    fresh_raw=blob('resets.json');fresh=json.loads(fresh_raw)
    need(fresh_raw==canonical(fresh),'fresh JSON canonical')
    need(replay_fresh_reset_geometry(np,fresh,closed,limits,model)==int(closed.sum()),'fresh reset reconciliation')
    passed=bool(behavior_report['pass'] and gae_report['pass_gate'] and
                all(logit_report[k]['nonfinite_rows']==0 for k in ('delivered','stacked','matched')))
    result=dict(rows=lanes*unroll,behavior=behavior_report,logits=logit_report,gae=gae_report,
                physical=reports,start_sha256=receipts['start.leaf']['sha256'],end_sha256=receipts['end.leaf']['sha256'],
                weights_sha256=receipts['weights.leaf']['sha256'],fresh_resets=int(closed.sum()),
                pre_sgd_measurements_pass=passed and not research_projection,parent_fullstate_bound=False,
                independent_substep_reconstruction=False,committed=False,runtime_authorized=False)
    if pilot_native:
        # Pinned G1 privileged observations carry unnoised pelvis gyro at
        # 103:106 and pelvis-local linear velocity at 112:115.
        observed=gae['obs'][...,[112,113,105]].astype(np.float64)
        command=gae['obs'][...,9:12].astype(np.float64)
        result['pilot_metrics']=dict(precontrol_tracking_rmse=np.sqrt(np.mean(
            np.square(observed-command),axis=(0,1))).tolist(),
            reward_mean=float(np.mean(gae['reward'],dtype=np.float64)),
            reset_lanes=int(closed.sum()),intervened_lane_substeps=interventions,
            intervention_fraction=interventions/lane_integrations if lane_integrations else None)
        if lane_local:result['pilot_metrics'].update(lane_integrations=lane_integrations,
            partial_terminal_count=partial_terminals)
    if continuation:
        need(sum(v['rows'] for v in skills.values())==lanes*unroll and
             sum(v['integrated_substeps'] for v in skills.values())==lane_integrations and
             sum(v['reset_count'] for v in skills.values())==int(closed.sum()) and
             sum(v['intervened_substeps'] for v in skills.values())==interventions,
             'WP5 continuation per-command exposure accounting')
        per_command=[]
        for (kind,slot),v in skills.items():
            n=v['integrated_substeps']
            err=v['tracking_sse']
            per_command.append(dict(kind=kind,slot=slot,case=tables[kind][slot],
                **{k:x for k,x in v.items() if k!='tracking_sse'},
                integrated_seconds=n*.002,
                precontrol_tracking_rmse_weighted=(np.sqrt(err/n).tolist() if n else None),
                intervention_fraction=v['intervened_substeps']/n if n else None))
        result['continuation_training_metrics']=dict(stage='LF1',tier=0,per_command=per_command,
            reward_mean=float(np.mean(gae['reward'],dtype=np.float64)),
            integrated_substeps=lane_integrations,partial_terminal_count=partial_terminals,
            intervention_fraction=interventions/lane_integrations if lane_integrations else None,
            on_policy_training_measurement=True,held_out_evaluation=False,scientific_acceptance=False)
    if lane_local:result.update(lane_integrations=lane_integrations,partial_terminal_count=partial_terminals)
    if research_projection:
        result.update(research_projected_numeric_transport_pass=passed,
                      requested_applied_replay=True,projection_start_provenance_verified=False,
                      same_solve_viability_verified=False,production_admission=False)
        if wp5 is not None:
            result.update(pre_sgd_measurements_pass=passed and (not c2_held or pilot_native or consumed_pilot is not None or
                              (continuation and getattr(wp5,'continuation_native',False))),same_solve_viability_verified=True,
                          projection_start_provenance_verified=True,physical_plan_sha256=wp5.plan,
                          reset_distribution_verified=False)
    if live is not None and result['pre_sgd_measurements_pass'] is True:
        # Populate only after complete successful first independent acceptance.
        # Store a private copy: callers may annotate their returned report.
        # A failed report is returned normally for the existing STOP evidence.
        if cached is None:
            live['pre_sgd_numeric']=dict(owner=wp5,key=numeric_key,reads=1,
                reports=deepcopy((behavior_report,logit_report,gae_report)))
        else:
            cached['reads']=2
    return result


class PreSGDCapture:
    """Exclusive held capture adapter for the separate P1 audit-only learner."""
    def __init__(self,path,jax,np,model,limits,*,lanes=LANES,unroll=UNROLL,research_projection=False,wp5=None):
        exact_limits(limits)
        self.path=Path(path);self.jax=jax;self.np=np
        self.model=model;self.limits=limits;self.lanes=lanes;self.unroll=unroll
        need(type(research_projection) is bool,'WP5 capture scope')
        self.research_projection=research_projection
        self.wp5=wp5
        self.c2_held=bool(getattr(wp5,'c2_held',False))
        self.lane_local=bool(getattr(wp5,'lane_local',False))
        self.continuation=bool(getattr(wp5,'continuation_held',False))
        need(not self.continuation or (self.lane_local and self.c2_held and
             research_projection and lanes==LANES and not wp5.pilot_held),
             'WP5 continuation capture scope')
        need(not self.lane_local or (self.c2_held and research_projection and
                                     (wp5.pilot_held or self.continuation)),
             'WP5 lane-local capture scope')
        need(not self.c2_held or research_projection,'WP5 C2 capture scope')
        need(self.path.parent.is_dir() and not self.path.parent.is_symlink(),'capture parent')
        self.path.mkdir(exist_ok=False)

    def __call__(self,state,end,data,stacked,matched,delivered_logits,stacked_logits,matched_logits,gae):
        np=self.np;jax=self.jax;path=self.path;receipts={}
        def put(name,value):receipts[name]=packet_write(path/name,jax,np,value)
        def clean(x):
            a=np.asarray(x);finite=np.isfinite(a)
            return np.where(finite,a,np.float32(0)),finite
        try:
            put('weights.leaf',dict(params=state['params'],normalizer=state['normalizer']))
            put('start.leaf',state_anchor(np,state['environment']))
            put('end.leaf',state_anchor(np,end))
            s,sf=clean(stacked);m,mf=clean(matched)
            put('behavior.leaf',dict(obs=np.asarray(data.observation['state']),
                raw=np.asarray(data.extras['policy_extras']['raw_action']),
                action=np.asarray(data.action),delivered=np.asarray(data.extras['policy_extras']['log_prob']),
                stacked=s,matched=m,stacked_finite=sf,matched_finite=mf))
            logits={}
            for k,v in (('delivered',delivered_logits),('stacked',stacked_logits),('matched',matched_logits)):
                logits[k],logits[k+'_finite']=clean(v)
            put('logits.leaf',logits);del logits
            put('gae.leaf',gae)
            ex=data.extras['state_extras'];fresh=[]
            for t in range(self.unroll):
                p=tick_packet(np,data,t,research_projection=self.research_projection,c2_held=self.c2_held,
                              lane_local=self.lane_local)
                put('tick_%02d.leaf'%t,p)
                ids=np.flatnonzero(p['lf0_closed'])
                rec=dict(tick=t,lanes=ids.tolist())
                for k,v in RESET_FIELDS.items():rec[k]=np.asarray(ex[v])[ids,t].tolist()
                fresh.append(rec)
            receipts['resets.json']=json_write(path/'resets.json',fresh)
            schema=('LF1_P1_PRE_SGD_WP5_CONTINUATION_1' if self.continuation else
                    'LF1_P1_PRE_SGD_WP5_C2_LANE_LOCAL_1' if self.lane_local else
                    'LF1_P1_PRE_SGD_WP5_C2_HELD_1' if self.c2_held else
                    'LF1_P1_PRE_SGD_WP5_RESEARCH_1' if self.research_projection else 'LF1_P1_PRE_SGD_1')
            manifest=json_write(path/'manifest.json',dict(schema=schema,lanes=self.lanes,
                                                         unroll=self.unroll,artifacts=receipts))
            report=read_pre_sgd(np,path,manifest,self.model,self.limits,lanes=self.lanes,unroll=self.unroll,
                                research_projection=self.research_projection,wp5=self.wp5)
            json_write(path/'report.json',report)
            return report['pre_sgd_measurements_pass']
        except BaseException as exc:
            # Never overwrite existing evidence; preserve bounded failure attribution.
            json_write(path/'failure.json',dict(type=type(exc).__name__,message=str(exc)[:4096],artifacts=receipts))
            raise


def cast_witness(np,x,target_dtype,*,active):
    """Pure-array narrowing attribution; no global monkeypatch or suppression."""
    need(type(active) is bool and isinstance(x,np.ndarray) and x.dtype.kind=='f','cast witness floating input')
    dst=np.dtype(target_dtype)
    need(dst.kind=='f','cast witness floating target')
    finite=np.isfinite(x)
    bounds=np.finfo(dst)
    outside=finite&((x<bounds.min)|(x>bounds.max))
    bad=int((~finite|outside).sum())
    report=dict(source_dtype=str(x.dtype),target_dtype=str(dst),shape=list(x.shape),
                nonfinite=int((~finite).sum()),outside=int(outside.sum()),active=active,
                max_abs=float(np.max(np.abs(x[finite].astype(np.float64)))) if finite.any() else None,
                valid=not bool(active and bad))
    return report


def replay_candidate_block(np,root,header,journal,initial_raw,candidate_raw,model,limits,operation_events):
    """Re-open every actual P1 pre-SGD packet named by the P0 journal.

    This is a measured candidate review, not final commit: the P0 journal has
    no raw Adam/update evidence or fullstate-parent binding for each rollout.
    Deliberately returns committed=False even when all measurements pass.
    """
    from .lf1_p0 import replay,check_candidate_snapshot
    import json
    root=Path(root)
    need(root.is_dir() and not root.is_symlink(),'candidate root')
    status=replay(header,journal)
    need(status['structural_complete'],'block incomplete')
    snap=check_candidate_snapshot(np,initial_raw,candidate_raw,header,journal)
    events=[x['event'] for x in journal if x['event']['kind']=='pre_sgd']
    need(len(events)==ROLLOUTS,'pre-SGD count')
    reset_counts=[];last=None;reports=[]
    for i,event in enumerate(events):
        path=root/('rollout_%02d'%i)
        mp=path/'manifest.json'
        need(path.is_dir() and not path.is_symlink() and mp.is_file() and not mp.is_symlink()
             and 0<mp.stat().st_size<=CAP,'manifest path')
        raw=mp.read_bytes()
        manifest=dict(bytes=len(raw),sha256=sha(raw))
        # For P1 candidate review the P0 three journal references bind the
        # actual behavior leaf, GAE leaf and entire physical/rollout manifest.
        m=json.loads(raw)
        need(raw==canonical(m) and event['behavior_packet']==m['artifacts']['behavior.leaf']['sha256']
             and event['gae_packet']==m['artifacts']['gae.leaf']['sha256']
             and event['physical_packet']==manifest['sha256'],'journal/packet identity')
        report=read_pre_sgd(np,path,manifest,model,limits)
        need(report['pre_sgd_measurements_pass'],'pre-SGD measurement failure')
        if last is not None:need(last==report['start_sha256'],'cross-rollout anchor')
        last=report['end_sha256']
        reset_counts.extend(x['reset_count'] for x in report['physical'])
        reports.append(dict(rollout=i,manifest=manifest['sha256'],weights=report['weights_sha256'],
                           start=report['start_sha256'],end=last,fresh_resets=report['fresh_resets'],
                           behavior_max=report['behavior']['independent']['max_error'],
                           gae_max=max(report['gae']['value_max'],report['gae']['advantage_max'])))
    operations=operation_report(header['block'],operation_events,reset_counts,complete=True)
    need(operations['completed']['control']==status['completed_collection_controls'],'control/journal identity')
    return dict(snapshot=snap,operations=operations,rollouts=reports,measurement_replay_complete=True,
                fullstate_parent_bound=False,optimizer_evidence_verified=False,
                committed=False,runtime_authorized=False)


def held_admission():
    """No implicit runtime authority from source preparation or a static PASS."""
    return dict(schema='LF1_P1_HELD_1',runtime_authorized=False,production_admission=False,
                optimizer_updates=0,committed_training_transitions=0,
                pending=['distinct_native_loader_and_supervisor','fullstate_parent_binding',
                         'actual_optimizer_transaction','independent_committed_block_reader',
                         'native_scientific_evaluator','gradient_GPU_resource_qualification',
                         'owner_numerical_and_runtime_GO'])
