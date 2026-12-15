"""Independent host qualification composition and fullstate artifact integrity."""
import hashlib
import json
import math
from pathlib import Path
from .foundation_contract import (cells,transition_cases,steady_trial,transition_trial,
                                  round_screen, HORIZON,
                                  BLOCK_TRANSITIONS,BLOCK_UPDATES,MAX_BLOCKS)


def read_fullstate(path, expected_sha, expected_size):
    """Verify bytes of a candidate checkpoint, never unpickle or deserialize."""
    p=Path(path)
    if p.is_symlink() or type(expected_size) is not int or expected_size<=0 or p.stat().st_size!=expected_size:
        raise ValueError('checkpoint size/path')
    raw=p.read_bytes()
    if len(raw)!=expected_size or hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError('checkpoint digest')
    return raw


def write_gae_evidence(path, rows, *, max_bytes):
    """Exclusive, bounded evidence only; no acceptance or runtime authority."""
    if type(max_bytes) is not int or max_bytes<=0:
        raise ValueError('GAE evidence cap')
    raw=json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    if not raw or len(raw)>max_bytes:
        raise ValueError('GAE evidence cap exceeded')
    with Path(path).open('xb') as out:
        out.write(raw)
    return dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read_gae_evidence(path, receipt, *, lanes, unroll, selected_lanes, max_bytes, tolerance=None):
    """Replay persisted raw inputs independently, never trust producer PASS/errors.

    Tolerance is HELD unless supplied by a later approved numerical contract.
    Even a comparison PASS is not integrated/native/production admission.
    """
    from .learning_contract import rollout_shape, gae_reference
    rollout_shape(lanes,unroll,qualification_only=True)
    if (type(max_bytes) is not int or max_bytes<=0 or type(receipt.get('bytes')) is not int
        or not 0<receipt['bytes']<=max_bytes):
        raise ValueError('GAE evidence cap')
    if (type(selected_lanes) is not tuple or not selected_lanes
        or any(type(i) is not int or not 0<=i<lanes for i in selected_lanes)
        or len(set(selected_lanes))!=len(selected_lanes)):
        raise ValueError('GAE lane inventory')
    if tolerance is not None and (type(tolerance) not in (float,int) or not math.isfinite(tolerance) or tolerance<0):
        raise ValueError('GAE tolerance')
    def strict_pairs(pairs):
        d={}
        for k,v in pairs:
            if k in d:
                raise ValueError('duplicate JSON key')
            d[k]=v
        return d
    rows=json.loads(read_fullstate(path,receipt['sha256'],receipt['bytes']),object_pairs_hook=strict_pairs)
    if type(rows) is not list or len(rows)!=len(selected_lanes):
        raise ValueError('GAE evidence coverage')
    measured=[]
    fields={'lane','reward','values','bootstrap','termination','truncation','native_values','native_advantage',
            'reference_values','reference_advantage','max_value_error','max_advantage_error'}
    for lane,row in zip(selected_lanes,rows):
        if type(row) is not dict or set(row)!=fields or type(row['lane']) is not int or row['lane']!=lane:
            raise ValueError('GAE row identity')
        vectors=('reward','values','termination','truncation','native_values','native_advantage','reference_values','reference_advantage')
        if any(type(row[k]) is not list or len(row[k])!=unroll or any(type(x) not in (int,float) or not math.isfinite(x) for x in row[k]) for k in vectors):
            raise ValueError('GAE vector schema')
        if any(x not in (0,1) for k in ('termination','truncation') for x in row[k]):
            raise ValueError('GAE boundary mask')
        vs,adv=gae_reference(row['reward'],row['values'],row['bootstrap'],tuple(map(bool,row['termination'])),
                             tuple(map(bool,row['truncation'])),discount=.98,lambda_=.95,reward_scaling=.1)
        ev=max(abs(a-b) for a,b in zip(vs,row['native_values']))
        ea=max(abs(a-b) for a,b in zip(adv,row['native_advantage']))
        if tuple(row['reference_values'])!=vs or tuple(row['reference_advantage'])!=adv:
            raise ValueError('producer reference mismatch')
        if row['max_value_error']!=ev or row['max_advantage_error']!=ea:
            raise ValueError('producer error mismatch')
        measured.append(dict(lane=lane,max_value_error=ev,max_advantage_error=ea))
    return dict(lanes=measured,comparison_pass=None if tolerance is None else all(max(x['max_value_error'],x['max_advantage_error'])<=tolerance for x in measured),
                numerical_approved=False,runtime_authorized=False,integrated_pass=None)


def replay_substeps(evidence,*,allow_partial=False):
    """Rebuild compact counts/maxima from all ten persisted solver rows.

    Coverage and arithmetic only, not a physical PASS. Model/force formulas
    and contact-pair parity require independent native witnesses.
    """
    names=('ctrl_excess','joint_excess','requested_force_excess',
           'applied_force_excess','joint_applied_excess','transmission_force_excess')
    raw_vectors=('qpos','qvel','ctrl','requested_force','actuator_force',
                 'joint_applied_force','transmission_force')
    fields=set(names+raw_vectors+('foot_foot_contact','non_foot_floor_contacts'))
    base={'count','finite','maxima','positive_counts','foot_foot_ticks','other_contact_ticks','trace'}
    attribution={'nonfoot_floor_ticks','self_contact_ticks'}
    if type(evidence) is not dict or set(evidence) not in (base,base|attribution):
        raise ValueError('substep evidence schema')
    n=evidence['count']
    if (type(allow_partial) is not bool or type(n) is not int or
        not (0<=n<=10 if allow_partial else n==10) or evidence['finite'] is not True):
        raise ValueError('substep coverage/validity')
    trace=evidence['trace']
    extended={'actuator_length','actuator_velocity','contact_geom','contact_dist','contact_margin'}
    split={'nonfoot_floor_count','self_contact_count'} if attribution<=set(evidence) else set()
    if type(trace) is not dict or set(trace) not in (fields|split,fields|extended|split):
        raise ValueError('substep trace schema')
    for k in names+raw_vectors:
        rows=trace[k]
        if type(rows) is not list or len(rows)!=n or any(type(row) is not list or len(row)!=29 or any(type(v) not in (int,float) or not math.isfinite(v) or (k in names and v<0) for v in row) for row in rows):
            raise ValueError('substep vector '+k)
    feet=trace['foot_foot_contact']
    other=trace['non_foot_floor_contacts']
    if type(feet) is not list or len(feet)!=n or any(type(v) is not bool for v in feet):
        raise ValueError('substep foot contact')
    if type(other) is not list or len(other)!=n or any(type(v) is not int or v<0 for v in other):
        raise ValueError('substep other contact')
    maxima={k:[max((trace[k][t][i] for t in range(n)),default=0.) for i in range(29)] for k in names}
    counts={k:[sum(trace[k][t][i]>0 for t in range(n)) for i in range(29)] for k in names}
    got_counts=evidence['positive_counts']
    got_max=evidence['maxima']
    if (type(got_counts) is not dict or set(got_counts)!=set(names)
        or any(type(v) is not list or len(v)!=29 or any(type(x) is not int for x in v) for v in got_counts.values())
        or type(got_max) is not dict or set(got_max)!=set(names)
        or any(type(v) is not list or len(v)!=29 or any(type(x) not in (int,float) or not math.isfinite(x) for x in v) for v in got_max.values())
        or got_counts!=counts or got_max!=maxima):
        raise ValueError('substep aggregate mismatch')
    if (type(evidence['foot_foot_ticks']) is not int or evidence['foot_foot_ticks']!=sum(feet)
        or type(evidence['other_contact_ticks']) is not int or evidence['other_contact_ticks']!=sum(v>0 for v in other)):
        raise ValueError('substep contact count mismatch')
    if split:
        for key in ('nonfoot_floor','self_contact'):
            a=trace[key+'_count'];v=evidence[key+'_ticks']
            if type(a) is not list or len(a)!=n or any(type(x) is not int or x<0 for x in a) or type(v) is not int or v!=sum(x>0 for x in a):
                raise ValueError('substep contact attribution')
        if any(a+b!=c for a,b,c in zip(trace['nonfoot_floor_count'],trace['self_contact_count'],other)):
            raise ValueError('substep legacy contact conservation')
    return dict(count=n,maxima=maxima,positive_counts=counts,foot_foot_ticks=sum(feet),
                other_contact_ticks=sum(v>0 for v in other),physical_pass=None)


def replay_reward_terms(terms,reward,expected_terms,*,tolerance=None,accepted_substeps=None):
    """Recompute scaled source reward; optional held LF1 partial terminal.

    Full controls retain the historical .02 factor. A terminal event keeps
    its original full-control weight, even when zero Euler steps ran.
    """
    if (type(expected_terms) is not tuple or not expected_terms or len(set(expected_terms))!=len(expected_terms)
        or type(terms) is not dict or set(terms)!=set(expected_terms)
        or any(type(v) not in (float,int) or not math.isfinite(v) for v in terms.values())
        or type(reward) not in (float,int) or not math.isfinite(reward)):
        raise ValueError('reward inventory')
    if tolerance is not None and (type(tolerance) not in (int,float) or not math.isfinite(tolerance) or tolerance<0):
        raise ValueError('reward tolerance')
    if accepted_substeps is None:
        expected=.02*math.fsum(terms[k] for k in expected_terms)
    else:
        if type(accepted_substeps) is not int or not 0<=accepted_substeps<=10 or 'termination' not in terms:
            raise ValueError('LF1 elapsed reward inventory')
        expected=.002*accepted_substeps*math.fsum(terms[k] for k in expected_terms if k!='termination')+.02*terms['termination']
    error=abs(expected-reward)
    return dict(expected=expected,error=error,comparison_pass=None if tolerance is None else error<=tolerance,
                numerical_approved=False)


def write_rollout_evidence(path,data,*,lanes,unroll,max_bytes):
    """Persist the entire bounded raw-trace audit, never a production batch."""
    from .numerical_proposal import rollout_qualification_caps
    rollout_qualification_caps(lanes,unroll,raw_trace=True)
    if data.reward.shape!=(lanes,unroll):
        raise ValueError('rollout evidence shape')
    ex=data.extras['state_extras']
    def select(v,i,t):
        if isinstance(v,dict):
            return {k:select(x,i,t) for k,x in v.items()}
        return v[i,t].tolist()
    rows=[]
    for i in range(lanes):
        for t in range(unroll):
            rows.append(dict(lane=i,index=t,reward=select(data.reward,i,t),
                             discount=select(data.discount,i,t),
                             action=select(data.action,i,t),
                             policy_extras=select(data.extras['policy_extras'],i,t),
                             observation=select(data.observation,i,t),
                             next_observation=select(data.next_observation,i,t),
                             actor_command=data.observation['state'][i,t,9:12].tolist(),
                             critic_command=data.observation['privileged_state'][i,t,9:12].tolist(),
                             next_actor_command=data.next_observation['state'][i,t,9:12].tolist(),
                             next_critic_command=data.next_observation['privileged_state'][i,t,9:12].tolist(),
                             extras=select(ex,i,t)))
    return write_gae_evidence(path,rows,max_bytes=max_bytes)


def read_rollout_evidence(path,receipt,*,stage,tier,lanes,unroll,max_bytes,expected_terms,
                          command_tolerance=1e-7,reward_tolerance=None,model_rows=None):
    """Independent bounded trace replay: identity, raw substep aggregation, reward.

    Does not establish native solver parity, actual collision completeness,
    or a qualified policy. Expected inventory must be independently pinned.
    """
    from .numerical_proposal import rollout_qualification_caps
    from .foundation_contract import transition_numerator
    rollout_qualification_caps(lanes,unroll,raw_trace=True)
    if (type(max_bytes) is not int or max_bytes<=0 or type(receipt.get('bytes')) is not int
        or not 0<receipt['bytes']<=max_bytes):
        raise ValueError('rollout evidence cap')
    if type(command_tolerance) not in (int,float) or not math.isfinite(command_tolerance) or command_tolerance<0:
        raise ValueError('command tolerance')
    def strict_pairs(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate JSON key')
            d[k]=v
        return d
    rows=json.loads(read_fullstate(path,receipt['sha256'],receipt['bytes']),object_pairs_hook=strict_pairs)
    if type(rows) is not list or len(rows)!=lanes*unroll:
        raise ValueError('rollout evidence coverage')
    steady=cells(stage,tier)
    transitions=transition_cases(stage,tier)
    def vector(v,n):
        if type(v) is not list or len(v)!=n or any(type(x) not in (int,float) or not math.isfinite(x) for x in v):
            raise ValueError('rollout vector')
        return v
    def integer(v,lo,hi):
        if type(v) is not int or not lo<=v<=hi: raise ValueError('rollout integer')
        return v
    resets=0
    peak_reward_error=0.
    physical=[]
    previous=None
    previous_obs=None
    peak_action_error=0.
    peak_range_error=0.
    for index,row in enumerate(rows):
        i,t=divmod(index,unroll)
        if type(row) is not dict or set(row)!={'lane','index','reward','discount','action','policy_extras','observation','next_observation','actor_command','critic_command','next_actor_command','next_critic_command','extras'}:
            raise ValueError('rollout row schema')
        if type(row['lane']) is not int or type(row['index']) is not int or (row['lane'],row['index'])!=(i,t):
            raise ValueError('rollout row identity')
        ex=row['extras']
        kind=integer(ex['lf0_kind'],0,1)
        table=steady if kind==0 else transitions
        slot=integer(ex['lf0_slot'],0,len(table)-1)
        tick=integer(ex['lf0_tick'],0,499)
        episode=integer(ex['lf0_episode'],0,unroll)
        plan=(table[slot],)*3 if kind==0 else table[slot]
        expected=[x/25000 for x in transition_numerator(plan,tick)]
        command=vector(ex['lf0_command'],3)
        if any(abs(a-b)>command_tolerance for a,b in zip(command,expected)):
            raise ValueError('command table mismatch')
        if vector(row['actor_command'],3)!=command or vector(row['critic_command'],3)!=command:
            raise ValueError('actor/critic command mismatch')
        next_cmd=vector(ex['lf0_next_command'],3)
        if vector(row['next_actor_command'],3)!=next_cmd or vector(row['next_critic_command'],3)!=next_cmd:
            raise ValueError('next observation command mismatch')
        successor=vector(ex['lf0_successor_command'],3)
        succ_ep=integer(ex['lf0_successor_episode'],0,unroll)
        succ_tick=integer(ex['lf0_successor_tick'],0,499)
        closed,terminal=ex['lf0_closed'],ex['lf0_terminal']
        trunc=ex['truncation']
        if type(closed) is not bool or type(terminal) is not bool or type(trunc) not in (int,float) or trunc not in (0,1) or (terminal and trunc) or closed!=(terminal or bool(trunc)) or row['discount']!=int(not closed):
            raise ValueError('rollout boundary')
        if succ_ep!=episode+int(closed) or succ_tick!=(0 if closed else (tick+1)%500):
            raise ValueError('successor identity')
        if closed and next_cmd!=command:
            raise ValueError('terminal command was refreshed')
        if not closed and next_cmd!=successor:
            raise ValueError('live successor command mismatch')
        if not closed and tick<499:
            expected_next=[x/25000 for x in transition_numerator(plan,tick+1)]
            if any(abs(a-b)>command_tolerance for a,b in zip(successor,expected_next)):
                raise ValueError('live successor plan mismatch')
        if t==0 and (episode!=0 or tick!=0):
            raise ValueError('not a fresh audit')
        if t:
            if (episode,tick,command)!=previous[:3]:
                raise ValueError('cross-row lifecycle')
            if previous[3] is not None and (kind,slot)!=previous[3]:
                raise ValueError('assignment changed without refresh')
        previous=(succ_ep,succ_tick,successor,(kind,slot) if not closed and tick<499 else None)
        if ex['lf0_valid'] is not True or any(abs(x)>1 for x in vector(row['action'],29)):
            raise ValueError('rollout validity/action')
        policy=row['policy_extras']
        if type(policy) is not dict or set(policy)!={'raw_action','log_prob'}:
            raise ValueError('raw policy schema')
        raw=vector(policy['raw_action'],29)
        if type(policy['log_prob']) not in (int,float) or not math.isfinite(policy['log_prob']):
            raise ValueError('raw logprob')
        peak_action_error=max(peak_action_error,max(abs(math.tanh(a)-b) for a,b in zip(raw,row['action'])))
        for obs,cmd in ((row['observation'],command),(row['next_observation'],next_cmd),(ex['lf0_successor_observation'],successor)):
            if type(obs) is not dict or set(obs)!={'state','privileged_state'}:
                raise ValueError('full observation schema')
            if vector(obs['state'],103)[9:12]!=cmd or vector(obs['privileged_state'],216)[9:12]!=cmd:
                raise ValueError('full observation command')
        if t and row['observation']!=previous_obs:
            raise ValueError('full successor observation mismatch')
        previous_obs=ex['lf0_successor_observation']
        if not closed and previous_obs!=row['next_observation']:
            raise ValueError('live full successor mismatch')
        target=vector(ex['lf0_target'],29)
        substeps=replay_substeps(ex['lf0_substeps'])
        if any(v!=target for v in ex['lf0_substeps']['trace']['ctrl']):
            raise ValueError('substep target identity')
        if vector(ex['lf0_physical']['ctrl'],29)!=target:
            raise ValueError('endpoint target identity')
        if model_rows is not None:
            for k in range(10):
                peak_range_error=max(peak_range_error,replay_physical_ranges({name:values[k] for name,values in ex['lf0_substeps']['trace'].items()},model_rows))
            peak_range_error=max(peak_range_error,replay_physical_ranges(ex['lf0_physical'],model_rows))
        physical.append(substeps)
        reward=replay_reward_terms(ex['lf0_reward_scaled_terms'],row['reward'],expected_terms,tolerance=reward_tolerance)
        peak_reward_error=max(peak_reward_error,reward['error'])
        resets+=int(closed)
    return dict(rows=len(rows),initial_resets=lanes,fresh_resets=resets,
                physics_integrations=10*len(rows),logical_forwards=11*len(rows)+lanes+resets,
                peak_action_error=peak_action_error,logprob_independently_replayed=False,
                peak_range_error=None if model_rows is None else peak_range_error,
                peak_reward_error=peak_reward_error,reward_comparison_pass=None if reward_tolerance is None else peak_reward_error<=reward_tolerance,
                physical=physical,integrated_pass=None,numerical_approved=False,runtime_authorized=False)


def gait_metrics(rows):
    """Observed loaded support, sliding distance, transfers and target rate.
    
    Each row: (left_load_BW, right_load_BW, left_slip_mps, right_slip_mps,
               29 targets); dt=.02; loaded threshold .05 as proposal.
    No gait threshold selected and no credit for missing rows.
    """
    if len(rows)!=HORIZON: raise ValueError('gait horizon')
    counts=[0,0,0,0]
    transfer=[0,0]
    prev=None
    last=None
    distance=[0.,0.]
    rate=0.
    for l,r,ls,rs,targets in rows:
        if len(targets)!=29 or any(type(x) not in (int,float) or not math.isfinite(x) for x in (l,r,ls,rs,*targets)) or min(l,r,ls,rs)<0:
            raise ValueError('gait row')
        loaded=(l>=.05,r>=.05)
        counts[int(loaded[0])+2*int(loaded[1])]+=1
        if last is not None:
            for i in range(2): transfer[i]+=int(not last[i] and loaded[i])
        for i,v in enumerate((ls,rs)):
            if loaded[i]: distance[i]+=.02*v
        if prev is not None: rate+=sum((a-b)**2 for a,b in zip(targets,prev))
        prev=targets
        last=loaded
    return dict(support_ticks=counts,touchdowns=transfer,loaded_slip_distance=distance,
                target_rate_rms=math.sqrt(rate/(29*(HORIZON-1)))/.02)


def replay_round(stage,tier,seeds,steady,transitions):
    """Read actual row inventories; no trusted producer PASS labels.
    
    Steady rows map (command,seed)->rows, transition rows map (case,seed)->rows.
    Return measured transition quality, steady gate, and missing inventory.
    Retention/symmetry/gait thresholds need approval; cannot advance.
    """
    seeds=tuple(seeds)
    if len(seeds)!=32 or len(set(seeds))!=32 or any(type(x) is not int or x<0 for x in seeds):
        raise ValueError('seed set')
    table=cells(stage,tier)
    cases=transition_cases(stage,tier)
    expected={(c,s) for c in table for s in seeds}
    expected_t={(c,s) for c in cases for s in seeds}
    for key in (*steady.keys(),*transitions.keys()):
        if type(key) is not tuple or len(key)!=2 or type(key[1]) is not int:
            raise ValueError('trial key')
    if set(steady)-expected or set(transitions)-expected_t:
        raise ValueError('extra trial')
    measured=[(c,s,*steady_trial(c,rows)) for (c,s),rows in steady.items()]
    steady_result=round_screen(stage,tier,measured,seeds)
    tm={(c,s):transition_trial(stage,tier,c,rows) for (c,s),rows in transitions.items()}
    # Retained commands are already required by cells(). Mirror quality gap
    # is measured with paired seed counts, no rounded percentages.
    quality={c:sum(status=='complete' and not hard and n>=36 for cc,s,status,hard,n in measured if cc==c) for c in table}
    gaps={c:abs(quality[c]-quality[(c[0],-c[1],-c[2])])/32 for c in table}
    return dict(steady=steady_result,transition=tm,transition_missing=len(expected_t-set(tm)),
                transition_bad=sum(x['status']!='complete' or x['hard'] for x in tm.values()),
                mirror_gap=gaps,retention_cells=table,gait_approved=False,
                numerical_approved=False,actual_next=None)


def proposed_budget(stage,tier):
    n=len(cells(stage,tier)); t=len(transition_cases(stage,tier))
    return dict(train_block_steps=BLOCK_TRANSITIONS,train_block_updates=BLOCK_UPDATES,
                max_stage_blocks=MAX_BLOCKS[stage],steady_trials=n*32,transition_trials=t*32,
                eval_physical_cap=(n+t)*32*HORIZON,eval_reset_cap=(n+t)*32,
                numerical_approved=False,runtime_authorized=False)


def integrated_screen(stage,tier,seeds,steady,transitions,gait):
    """Prospective screen; transition uses 90% windows, same cell counts.
    
    Raw gait measurements required for every complete steady trial. Thresholds
    for slip/transfer/smoothness remain unresolved, so no integrated PASS.
    """
    seeds=tuple(seeds)
    result=replay_round(stage,tier,seeds,steady,transitions)
    expected={key for key,rows in steady.items() if steady_trial(key[0],rows)[0]=='complete'}
    if set(gait)-expected:
        raise ValueError('unexpected gait rows')
    result['gait_missing']=len(expected-set(gait))
    result['gait']={key:gait_metrics(rows) for key,rows in gait.items()}
    ts={}
    for case in transition_cases(stage,tier):
        trials=[result['transition'][(case,s)] for s in seeds if (case,s) in result['transition']]
        quality=sum(t['status']=='complete' and not t['hard'] and min(t['strict_windows'])>=9 for t in trials)
        complete=sum(t['status']=='complete' for t in trials)
        ts[case]=dict(complete=complete,quality=quality,screen_pass=len(trials)==32 and complete>=31 and quality>=29
                      and all(not t['hard'] and t['status'] not in ('invalid','censored') for t in trials))
    result['transition_screen_proposed']=ts
    result['mirror_screen_proposed']=all(v<=.05 for v in result['mirror_gap'].values())
    result['integrated_pass']=None
    return result


def replay_physical_ranges(sample,model_rows):
    """Independently reconstruct six excess families in binary32.

    Raw demand/transmission values are inputs, not independently reconstructed
    torques; model identity and contact/force parity remain separate gates.
    """
    import struct
    def f32(x):
        return struct.unpack('f',struct.pack('f',x))[0]
    if len(model_rows)!=29:
        raise ValueError('physical model axis count')
    families=(('ctrl','control_range','ctrl_excess'),
              ('qpos','joint_range','joint_excess'),
              ('requested_force','actuator_force_range','requested_force_excess'),
              ('actuator_force','actuator_force_range','applied_force_excess'),
              ('joint_applied_force','joint_force_range','joint_applied_excess'),
              ('transmission_force','joint_force_range','transmission_force_excess'))
    peak=0.
    for raw,bound,reported in families:
        for key in (raw,reported):
            if (len(sample[key])!=29 or any(type(x) not in (float,int) or not math.isfinite(x) for x in sample[key])):
                raise ValueError('physical vector '+key)
        for i,row in enumerate(model_rows):
            lo,hi=map(f32,row[bound])
            if not math.isfinite(lo) or not math.isfinite(hi) or lo>hi:
                raise ValueError('physical bounds')
            if type(row['actuator_force_limited']) is not bool:
                raise ValueError('physical limit flag')
            x=f32(sample[raw][i])
            expected=max(0.,f32(lo-x),f32(x-hi))
            if bound=='actuator_force_range' and not row['actuator_force_limited']:
                expected=0.
            if sample[reported][i]<0:
                raise ValueError('negative reported excess')
            peak=max(peak,abs(expected-sample[reported][i]))
    return peak


COMPACT_AXES=('ctrl_excess','joint_excess','requested_force_excess',
              'applied_force_excess','joint_applied_excess','transmission_force_excess')
COMPACT_META=('lf0_kind','lf0_slot','lf0_tick','lf0_episode','lf0_closed',
              'lf0_terminal','truncation','lf0_successor_episode','lf0_successor_tick',
              'lf0_valid','lf0_contact_state','lf0_load_bw','lf0_contact_active_count',
              'lf0_contact_proof_count','lf0_contact_approach_count')
COMPACT_CONTACTS=('foot_foot_ticks','other_contact_ticks','nonfoot_floor_ticks','self_contact_ticks')


def replay_compact_contact(support,load,active,proof,approach):
    if any(type(x) is not list or len(x)!=2 for x in (support,load,active,proof,approach)):
        raise ValueError('compact contact shape')
    for k,v,a,p,c in zip(support,load,active,proof,approach):
        if type(k) is not int or k not in (0,1,2,4) or any(type(x) is not int or x<0 for x in (a,p,c)) or p+c>a or type(v) not in (int,float) or not math.isfinite(v) or v<0:
            raise ValueError('compact contact classification')
        if (v>0)!=(k==1) or (a==0)!=(k==0) or (k==1 and p+c>=a) or (k==2 and p!=a) or (k==4 and (c==0 or p+c!=a)):
            raise ValueError('compact false support/certificate')
    return True


def write_compact_evidence(path,np,data,*,lanes,unroll,max_bytes):
    """Bounded N5 persisted lane lifecycle plus per-tick per-axis aggregates.

    No raw ten-substep traces, no simulation/replay. Independent reader cannot
    recover discarded per-lane physical magnitudes; N4 raw parity is mandatory.
    """
    from .numerical_proposal import rollout_qualification_caps
    rollout_qualification_caps(lanes,unroll,raw_trace=False)
    if data.reward.shape!=(lanes,unroll):
        raise ValueError('compact rollout shape')
    ex=data.extras['state_extras']
    sub=ex['lf0_substeps']
    if 'trace' in sub:
        raise ValueError('compact mode contains raw trace')
    rows=[]
    for t in range(unroll):
        def lane(v):
            a=np.asarray(v[:,t])
            if a.shape[0]!=lanes or not np.isfinite(a).all():
                raise ValueError('compact array')
            return a
        count=lane(sub['count'])
        finite=lane(sub['finite'])
        if count.shape!=(lanes,) or finite.shape!=(lanes,) or not (count==10).all() or not finite.all():
            raise ValueError('compact substep coverage')
        maxima,counts={},{}
        for k in COMPACT_AXES:
            m=lane(sub['maxima'][k])
            c=lane(sub['positive_counts'][k])
            if (m.shape!=(lanes,29) or c.shape!=(lanes,29)
                or c.dtype.kind not in 'iu' or (m<0).any() or (c<0).any() or (c>10).any()
                or not ((m>0)==(c>0)).all()):
                raise ValueError('compact axis '+k)
            maxima[k]=m.max(axis=0).tolist()
            counts[k]=c.sum(axis=0,dtype=np.int64).tolist()
        contacts={}
        for k in COMPACT_CONTACTS:
            a=lane(sub[k])
            if a.shape!=(lanes,) or a.dtype.kind not in 'iu' or (a<0).any() or (a>10).any():
                raise ValueError('compact contact counts')
            contacts[k]=int(a.sum(dtype=np.int64))
        # Preserve all lane lifecycle integers/flags for independent replay.
        meta={k:lane(ex[k]).tolist() for k in COMPACT_META}
        cmd=lane(ex['lf0_command'])
        nxt=lane(ex['lf0_next_command'])
        successor=lane(ex['lf0_successor_command'])
        if any(a.shape!=(lanes,3) for a in (cmd,nxt,successor)):
            raise ValueError('compact command shape')
        for obs,expected in ((data.observation,cmd),(data.next_observation,nxt)):
            for k in ('state','privileged_state'):
                if not np.array_equal(lane(obs[k])[:,9:12],expected):
                    raise ValueError('compact observation command')
        rows.append(dict(tick=t,lanes=lanes,meta=meta,command=cmd.tolist(),
                         next_command=nxt.tolist(),successor_command=successor.tolist(),
                         discount=lane(data.discount).tolist(),maxima=maxima,counts=counts,
                         contacts=contacts,substeps=int(count.sum(dtype=np.int64))))
    return write_gae_evidence(path,rows,max_bytes=max_bytes)


def read_compact_evidence(path,receipt,*,stage,tier,lanes,unroll,max_bytes,
                          command_tolerance=1e-7):
    """Read N5 compact evidence without native imports or producer PASS.

    Exact lane/tick coverage and lifecycle, bounded physical aggregates only.
    Does not independently prove omitted per-lane force or observation values.
    """
    from .numerical_proposal import rollout_qualification_caps
    from .foundation_contract import transition_numerator
    rollout_qualification_caps(lanes,unroll,raw_trace=False)
    if (type(max_bytes) is not int or max_bytes<=0 or type(receipt.get('bytes')) is not int
        or not 0<receipt['bytes']<=max_bytes):
        raise ValueError('compact evidence cap')
    if type(command_tolerance) not in (float,int) or not math.isfinite(command_tolerance) or command_tolerance<0:
        raise ValueError('compact tolerance')
    def strict(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate compact key')
            d[k]=v
        return d
    rows=json.loads(read_fullstate(path,receipt['sha256'],receipt['bytes']),object_pairs_hook=strict)
    if type(rows) is not list or len(rows)!=unroll:
        raise ValueError('compact tick coverage')
    steady=cells(stage,tier)
    transitions=transition_cases(stage,tier)
    previous=None
    resets=0
    def integer(v,lo,hi):
        if type(v) is not int or not lo<=v<=hi: raise ValueError('compact integer')
        return v
    def vector(v,n):
        if type(v) is not list or len(v)!=n or any(type(x) not in (float,int) or not math.isfinite(x) for x in v):
            raise ValueError('compact vector')
        return v
    def near(a,b):
        return all(abs(x-y)<=command_tolerance for x,y in zip(a,b))
    for t,row in enumerate(rows):
        if (type(row) is not dict or set(row)!={'tick','lanes','meta','command','next_command','successor_command','discount','maxima','counts','contacts','substeps'}
            or integer(row['tick'],0,unroll-1)!=t or integer(row['lanes'],1,lanes)!=lanes
            or integer(row['substeps'],0,10*lanes)!=10*lanes):
            raise ValueError('compact row schema')
        meta=row['meta']
        if type(meta) is not dict or set(meta)!=set(COMPACT_META):
            raise ValueError('compact metadata schema')
        for a in (*meta.values(),row['command'],row['next_command'],row['successor_command'],row['discount']):
            if type(a) is not list or len(a)!=lanes:
                raise ValueError('compact lane coverage')
        current=[]
        for i in range(lanes):
            kind=integer(meta['lf0_kind'][i],0,1)
            table=steady if kind==0 else transitions
            slot=integer(meta['lf0_slot'][i],0,len(table)-1)
            tick=integer(meta['lf0_tick'][i],0,499)
            ep=integer(meta['lf0_episode'][i],0,unroll)
            plan=(table[slot],)*3 if kind==0 else table[slot]
            command=vector(row['command'][i],3)
            nxt=vector(row['next_command'][i],3)
            succ=vector(row['successor_command'][i],3)
            if not near(command,[x/25000 for x in transition_numerator(plan,tick)]):
                raise ValueError('compact command identity')
            closed,terminal,trunc=meta['lf0_closed'][i],meta['lf0_terminal'][i],meta['truncation'][i]
            discount=row['discount'][i]
            if (meta['lf0_valid'][i] is not True or type(closed) is not bool or type(terminal) is not bool
                or type(trunc) not in (float,int) or trunc not in (0,1) or (terminal and trunc)
                or closed!=(terminal or bool(trunc)) or type(discount) not in (float,int) or discount!=int(not closed)):
                raise ValueError('compact boundary')
            support=meta['lf0_contact_state'][i];load=vector(meta['lf0_load_bw'][i],2)
            replay_compact_contact(support,load,meta['lf0_contact_active_count'][i],meta['lf0_contact_proof_count'][i],meta['lf0_contact_approach_count'][i])
            se=integer(meta['lf0_successor_episode'][i],0,unroll)
            st=integer(meta['lf0_successor_tick'][i],0,499)
            if se!=ep+int(closed) or st!=(0 if closed else (tick+1)%500):
                raise ValueError('compact successor')
            if (closed and nxt!=command) or (not closed and nxt!=succ):
                raise ValueError('compact next command')
            if not closed and tick<499 and not near(succ,[x/25000 for x in transition_numerator(plan,tick+1)]):
                raise ValueError('compact next plan')
            if t==0 and (ep!=0 or tick!=0):
                raise ValueError('compact not fresh')
            if t and ((ep,tick,command)!=previous[i][:3] or (previous[i][3] is not None and (kind,slot)!=previous[i][3])):
                raise ValueError('compact cross-row lineage')
            current.append((se,st,succ,(kind,slot) if not closed and tick<499 else None))
            resets+=int(closed)
        previous=current
        for k in ('maxima','counts'):
            if type(row[k]) is not dict or set(row[k])!=set(COMPACT_AXES):
                raise ValueError('compact axis inventory')
        for k in COMPACT_AXES:
            m=vector(row['maxima'][k],29)
            c=row['counts'][k]
            if type(c) is not list or len(c)!=29:
                raise ValueError('compact count shape')
            if any(v<0 or (v>0)!=(integer(n,0,10*lanes)>0) for v,n in zip(m,c)):
                raise ValueError('compact count/max inconsistency')
        if type(row['contacts']) is not dict or set(row['contacts'])!=set(COMPACT_CONTACTS):
            raise ValueError('compact contact inventory')
        for v in row['contacts'].values(): integer(v,0,10*lanes)
        cc=row['contacts'];a,b,c=cc['nonfoot_floor_ticks'],cc['self_contact_ticks'],cc['other_contact_ticks']
        if not max(a,b)<=c<=a+b or cc['foot_foot_ticks']>b:raise ValueError('compact contact attribution')
    n=lanes*unroll
    return dict(rows=n,initial_resets=lanes,fresh_resets=resets,physics_integrations=10*n,
                logical_forwards=11*n+lanes+resets,compact_schema_pass=True,
                independent_physical_replay=False,integrated_pass=None,numerical_approved=False,
                runtime_authorized=False)


def reset_acceleration_report(np,cpu,device,limits):
    """Same frozen absolute+relative gate, explicit per-DOF raw errors."""
    a=np.asarray(cpu['qacc'],dtype=np.float64)
    b=np.asarray(device['qacc'],dtype=np.float64)
    if a.shape!=(35,) or b.shape!=(35,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('reset acceleration shape')
    x,y=limits['reset_qacc_abs'],limits['reset_qacc_rel']
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in (x,y)):
        raise ValueError('reset acceleration tolerance')
    error=np.abs(a-b)
    bound=x+y*np.maximum(np.abs(a),np.abs(b))
    if not np.isfinite(error).all() or not np.isfinite(bound).all():
        raise ValueError('reset acceleration report finite')
    bad=np.flatnonzero(error>bound)
    return dict(cpu=a.tolist(),device=b.tolist(),abs_error=error.tolist(),
                allowed_error=bound.tolist(),failed_dofs=bad.tolist(),
                max_abs_error=float(error.max()),pass_gate=bool(not bad.size))


def replay_constraint_side(np,side,limits):
    """Replay actual dense constraints, not just decoded contact normal loads."""
    def arr(key,shape=None):
        a=np.asarray(side[key],dtype=np.float64)
        if (shape is not None and a.shape!=shape) or not np.isfinite(a).all():
            raise ValueError('constraint witness '+key)
        return a
    J=arr('efc_J')
    if J.ndim!=2 or J.shape[1]!=35:raise ValueError('constraint Jacobian shape')
    lam=arr('efc_force',(J.shape[0],))
    qfrc=arr('qfrc_constraint',(35,))
    arr('qacc_smooth',(35,))
    force_error=float(np.max(np.abs(J.T@lam-qfrc)))
    if force_error>limits['force_abs']:raise ValueError('constraint generalized force replay')
    used=set();peak_j=0.;peak_force=0.
    for row in side['contacts']:
        a=row['efc_address']
        if a<0:continue
        if type(a) is not int or row['dim']!=3 or a+4>len(lam) or used.intersection(range(a,a+4)):
            raise ValueError('contact constraint address/dimension')
        used.update(range(a,a+4))
        frame=np.asarray(row['frame'],dtype=np.float64)
        jac=np.asarray(row['jacobian_world'],dtype=np.float64)
        mu=np.asarray(row['friction'],dtype=np.float64)
        force=np.asarray(row['force'],dtype=np.float64)
        if (frame.shape!=(3,3) or jac.shape!=(3,35) or mu.shape!=(5,) or force.shape!=(6,)
            or not all(np.isfinite(v).all() for v in (frame,jac,mu,force))
            or np.any(mu<0) or row['margin']!=0):
            raise ValueError('contact frame/friction schema')
        tol=limits['euler_abs']
        if np.max(np.abs(frame@frame.T-np.eye(3)))>tol or abs(np.linalg.det(frame)-1)>tol:
            raise ValueError('contact frame orthonormality')
        if np.max(np.abs(frame[0]-np.array([0.,0.,1.])))>tol:
            raise ValueError('contact normal direction')
        local=frame@jac
        expected=np.stack((local[0]+mu[0]*local[1],local[0]-mu[0]*local[1],
                           local[0]+mu[1]*local[2],local[0]-mu[1]*local[2]))
        ej=float(np.max(np.abs(J[a:a+4]-expected)))
        if ej>tol:raise ValueError('contact pyramid Jacobian replay')
        x=lam[a:a+4]
        decoded=np.array([x.sum(),(x[0]-x[1])*mu[0],(x[2]-x[3])*mu[1],0.,0.,0.])
        ef=float(np.max(np.abs(decoded-force)))
        if np.min(x)<0 or ef>limits['force_abs']:raise ValueError('contact pyramid force replay')
        peak_j=max(peak_j,ej);peak_force=max(peak_force,ef)
    return dict(contact_jacobian_error=peak_j,contact_force_error=peak_force,
                generalized_force_error=force_error)


def replay_reset_pair(np,cpu,device,model,limits):
    """Independent contact pairing by geometry and point, not slot order.

    Require a unique perfect matching within the prospective point tolerance.
    Ambiguity is HOLD, not an arbitrary nearest-neighbor selection.
    """
    keys=('reset_quat_error','reset_min_height','reset_max_tilt_deg','reset_max_penetration',
          'reset_min_load_bw','contact_point','contact_distance','contact_load_bw','contact_tangent',
          'reset_qacc_abs','reset_qacc_rel')
    if any(type(limits[k]) not in (float,int) or not math.isfinite(limits[k]) or limits[k]<0 for k in keys):
        raise ValueError('reset tolerance')
    for k in ('qpos','qvel','ctrl','act','time'):
        if not np.array_equal(np.asarray(cpu['initial'][k],dtype=np.float32),np.asarray(device[k],dtype=np.float32)):
            raise ValueError('CPU/MJX initial '+k)
    if not np.all(np.asarray(cpu['initial']['qacc_warmstart'])==0):
        raise ValueError('CPU reset warmstart')
    if cpu['finite'] is not True or device['finite'] is not True:
        raise ValueError('nonfinite reset')
    q=np.asarray(device['qpos'])
    w,x,y,z=q[3:7]
    norm=float(np.linalg.norm(q[3:7]))
    if norm<=0: raise ValueError('reset quaternion')
    tilt=math.degrees(math.acos(max(-1.,min(1.,1-2*(x*x+y*y)/(norm*norm)))))
    if abs(norm-1)>limits['reset_quat_error'] or q[2]<limits['reset_min_height'] or tilt>limits['reset_max_tilt_deg']:
        raise ValueError('reset pose feasibility')
    for i,r in enumerate(model['rows']):
        for field in ('control_range','joint_range'):
            lo,hi=np.asarray(r[field],dtype=np.float32)
            if not lo<=q[i+7]<=hi: raise ValueError('reset joint range')
    acceleration=reset_acceleration_report(np,cpu,device,limits)
    left=[r for r in cpu['contacts'] if r['efc_address']>=0]
    right=device['contacts']
    bw=model['mass']*abs(model['gravity'][2])
    if bw<=0 or not math.isfinite(bw) or len(left)!=len(right) or not left:
        raise ValueError('reset active contact inventory')
    def pair(r): return tuple(sorted(r['geom']))
    options=[[j for j,b in enumerate(right) if pair(a)==pair(b) and np.linalg.norm(np.asarray(a['point'])-b['point'])<=limits['contact_point']] for a in left]
    solutions=[]
    def search(i,used,order):
        if len(solutions)>1:return
        if i==len(left):
            solutions.append(order);return
        for j in options[i]:
            if j not in used: search(i+1,used|{j},order+[j])
    search(0,set(),[])
    if len(solutions)!=1: raise ValueError('reset contact match absent/ambiguous')
    loads=[0.,0.];peak_world_j=0.;peak_world_force=0.
    side_reports=[replay_constraint_side(np,x,limits) for x in (cpu,device)]
    allowed={tuple(sorted((model['geom_ids']['floor'],model['geom_ids'][k]))) for k in ('left_foot','right_foot')}
    for a,j in zip(left,solutions[0]):
        b=right[j]
        if pair(a) not in allowed: raise ValueError('reset non-foot contact')
        if a['geom']!=b['geom']:raise ValueError('contact ordered geom identity')
        if np.max(np.abs(np.asarray(a['frame'])-np.asarray(b['frame'])))>limits['euler_abs']:
            raise ValueError('CPU/MJX contact frame parity')
        for k in ('friction','solref','solimp'):
            if not np.array_equal(np.asarray(a[k],dtype=np.float32),np.asarray(b[k],dtype=np.float32)):
                raise ValueError('CPU/MJX contact parameter '+k)
        peak_world_j=max(peak_world_j,float(np.max(np.abs(np.asarray(a['jacobian_world'])-np.asarray(b['jacobian_world'])))))
        peak_world_force=max(peak_world_force,float(np.max(np.abs(np.asarray(a['force'][:3])@np.asarray(a['frame'])-np.asarray(b['force'][:3])@np.asarray(b['frame'])))))
        if min(a['distance'],b['distance']) < -limits['reset_max_penetration']:
            raise ValueError('reset penetration')
        if abs(a['distance']-b['distance'])>limits['contact_distance'] or abs(a['tangent_speed']-b['tangent_speed'])>limits['contact_tangent']:
            raise ValueError('reset contact geometry/velocity parity')
        for i,row in enumerate((a,b)):
            force=row['force'][0]
            if force<0 or not math.isfinite(force): raise ValueError('reset normal force')
            loads[i]+=force/bw
        if abs(a['force'][0]-b['force'][0])/bw>limits['contact_load_bw']:
            raise ValueError('reset load parity')
    if min(loads)<limits['reset_min_load_bw'] or min(loads)<=0:
        raise ValueError('reset unloaded')
    if not acceleration['pass_gate']:raise ValueError('reset acceleration parity')
    return dict(matched=len(left),tilt_deg=tilt,root_height=float(q[2]),loaded_bw=loads,
                qacc_max_error=acceleration['max_abs_error'],constraint_replay=side_reports,
                cross_world_jacobian_max_error=peak_world_j,cross_world_contact_force_max_error=peak_world_force)


def replay_behavior_packet(np,arrays,packet,lanes,unroll,limits):
    """All lane/tick rows; independent float64 Actor and density in bounded chunks.

    The two native replay arrays are actual stored values, not regenerated GPU
    logits. Nonfinite values are explicitly masked (never eligible to PASS).
    """
    shapes=dict(obs=(lanes,unroll,103),raw=(lanes,unroll,29),action=(lanes,unroll,29),
                delivered=(lanes,unroll),stacked=(lanes,unroll),matched=(lanes,unroll),
                stacked_finite=(lanes,unroll),matched_finite=(lanes,unroll))
    if set(packet)!=set(shapes):raise ValueError('behavior packet inventory')
    for k,shape in shapes.items():
        a=packet[k]
        dtype=np.bool_ if k.endswith('_finite') else np.float32
        if a.shape!=shape or a.dtype!=dtype or not np.isfinite(a).all():raise ValueError('behavior packet '+k)
    for key in ('stacked','matched'):
        if np.any(packet[key][~packet[key+'_finite']]!=0):raise ValueError('behavior finite mask')
    obs=packet['obs'].reshape(-1,103);raw=packet['raw'].reshape(-1,29)
    action=packet['action'].reshape(-1,29);delivered=packet['delivered'].reshape(-1)
    mean=np.asarray(arrays["['normalizer'].mean['state']"],dtype=np.float64)
    std=np.asarray(arrays["['normalizer'].std['state']"],dtype=np.float64)
    if mean.shape!=(103,) or std.shape!=(103,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
        raise ValueError('behavior normalizer')
    layers=[]
    sizes=(103,512,256,64,58)
    for i,(n,k) in enumerate(zip(sizes,sizes[1:])):
        prefix="['params'].policy['params']['hidden_"+str(i)+"']"
        w=np.asarray(arrays[prefix+"['kernel']"],dtype=np.float64);b=np.asarray(arrays[prefix+"['bias']"],dtype=np.float64)
        if w.shape!=(n,k) or b.shape!=(k,) or not np.isfinite(w).all() or not np.isfinite(b).all():raise ValueError('behavior weights')
        layers.append((w,b))
    ref=np.empty(lanes*unroll,dtype=np.float64)
    action_error=0.
    for begin in range(0,len(ref),8192):
        sl=slice(begin,min(begin+8192,len(ref)))
        x=(obs[sl].astype(np.float64)-mean)/std
        for i,(w,b) in enumerate(layers):
            x=x@w+b
            if i!=len(layers)-1:x=x*np.exp(-np.logaddexp(0.,-x))
        loc,scale=np.split(x,2,axis=-1);scale=np.logaddexp(0.,scale)+.001
        z=raw[sl].astype(np.float64)
        ref[sl]=np.sum(-.5*((z-loc)/scale)**2-.5*math.log(2*math.pi)-np.log(scale)
                        -2*(math.log(2)-z-np.logaddexp(0.,-2*z)),axis=-1)
        action_error=max(action_error,float(np.max(np.abs(np.tanh(z)-action[sl]))))
    if not np.isfinite(ref).all():raise ValueError('behavior independent nonfinite')
    tol=limits['logprob_abs']
    result=dict(rows=len(ref),action_max_error=action_error,action_domain=bool(np.all(np.abs(action)<=1)))
    masks=[]
    for key,v,finite in (('stacked',packet['stacked'].reshape(-1),packet['stacked_finite'].reshape(-1)),
                         ('matched',packet['matched'].reshape(-1),packet['matched_finite'].reshape(-1)),
                         ('independent',ref,np.ones(len(ref),dtype=bool))):
        err=np.abs(v.astype(np.float64)-delivered)
        bad=(~finite)|(err>tol);masks.append(bad)
        ids=np.flatnonzero(bad)
        result[key]=dict(nonfinite=int((~finite).sum()),violations=len(ids),
            max_error=float(err[finite].max()) if np.any(finite) else None,
            p99_error=float(np.percentile(err[finite],99)) if np.any(finite) else None,
            first_failures=[[int(i//unroll),int(i%unroll)] for i in ids[:8]])
    # Full IDs are derivable from the packet for native contexts, independent
    # replay is deterministic for all rows. Persist the union as integer flat IDs.
    result['invalid_flat_ids']=np.flatnonzero(masks[0]|masks[1]|masks[2]).tolist()
    result['pass']=bool(not result['invalid_flat_ids'] and result['action_domain'] and action_error<=limits['action_abs'])
    return result


def replay_behavior_logits(np,packet,logits,lanes,unroll):
    """Independent density attribution from actual logits; no new tolerance.

    Stored logits are from original inference, stacked and per-tick calls,
    not a new network pass. Nonfinite components are explicitly masked.
    """
    keys=('delivered','stacked','matched')
    if set(logits)!={k+s for k in keys for s in ('','_finite')}:
        raise ValueError('behavior logits inventory')
    for k in keys:
        a=logits[k];mask=logits[k+'_finite']
        if (a.shape!=(lanes,unroll,58) or a.dtype!=np.float32
            or mask.shape!=a.shape or mask.dtype!=np.bool_
            or not np.isfinite(a).all() or np.any(a[~mask]!=0)):
            raise ValueError('behavior logits schema '+k)
    raw=packet['raw'].reshape(-1,29)
    count=lanes*unroll
    if raw.shape!=(count,29) or raw.dtype!=np.float32 or not np.isfinite(raw).all():
        raise ValueError('behavior logits raw binding')
    report=dict(rows=count)
    actual=logits['delivered'].reshape(-1,58)
    actual_finite=logits['delivered_finite'].reshape(-1,58).all(axis=1)
    for key in keys:
        x=logits[key].reshape(-1,58)
        finite=logits[key+'_finite'].reshape(-1,58).all(axis=1)
        native=packet[key].reshape(-1)
        native_finite=np.ones(count,dtype=bool) if key=='delivered' else packet[key+'_finite'].reshape(-1)
        usable=finite & native_finite
        maximum=None;min_sigma=None;delta=None
        for begin in range(0,count,8192):
            sl=slice(begin,min(begin+8192,count))
            good=usable[sl]
            if np.any(good):
                mu,scale=np.split(x[sl][good].astype(np.float64),2,axis=-1)
                scale=np.logaddexp(0.,scale)+.001
                z=raw[sl][good].astype(np.float64)
                logp=np.sum(-.5*((z-mu)/scale)**2-.5*math.log(2*math.pi)-np.log(scale)
                            -2*(math.log(2)-z-np.logaddexp(0.,-2*z)),axis=-1)
                if not np.isfinite(logp).all():raise ValueError('behavior logit reference nonfinite')
                err=float(np.max(np.abs(logp-native[sl][good])))
                minimum=float(np.min(scale))
                maximum=err if maximum is None else max(maximum,err)
                min_sigma=minimum if min_sigma is None else min(min_sigma,minimum)
            both=(finite & actual_finite)[sl]
            if np.any(both):
                change=float(np.max(np.abs(x[sl][both].astype(np.float64)-actual[sl][both])))
                delta=change if delta is None else max(delta,change)
        report[key]=dict(nonfinite_rows=int((~finite).sum()),density_compared_rows=int(usable.sum()),
                         max_density_error=maximum,min_sigma=min_sigma,max_logit_delta_from_delivered=delta)
    return report


def reset_distribution_summary(np,sampled,effective,index,neutral):
    """Descriptive, not a new scientific threshold or native admission waiver."""
    a=np.asarray(sampled,dtype=np.float64);b=np.asarray(effective,dtype=np.float64);i=np.asarray(index)
    n=np.asarray(neutral,dtype=np.float32).astype(np.float64)
    if a.ndim!=2 or a.shape[1]!=29 or b.shape!=a.shape or i.shape!=(len(a),) or n.shape!=(29,) or not np.isfinite(a).all() or not np.isfinite(b).all() or i.dtype.kind not in 'iu' or np.any((i<0)|(i>8)):
        raise ValueError('reset distribution shape')
    va=a.var(axis=0) if len(a) else np.zeros(29);vb=b.var(axis=0) if len(b) else np.zeros(29)
    return dict(lanes=len(a),candidate_counts=np.bincount(i,minlength=9).tolist(),
        unchanged=int(np.count_nonzero(np.all(a==b,axis=1))),neutral=int(np.count_nonzero(np.all(b==n,axis=1))),
        sampled_joint_variance=va.tolist(),effective_joint_variance=vb.tolist(),
        variance_retained=float(vb.sum()/va.sum()) if va.sum()>0 else None,
        upper_variance_retained=float(vb[12:].sum()/va[12:].sum()) if va[12:].sum()>0 else None,
        lower_variance_retained=float(vb[:12].sum()/va[:12].sum()) if va[:12].sum()>0 else None,
        rms_joint_correction=float(np.sqrt(np.mean((a-b)**2))) if len(a) else None)


def replay_network_rows(np,arrays,rows,gae):
    """Independent NumPy float64 Swish MLP + NormalTanh density and critic.

    Parameters/normalizer come from the exact persisted typed-leaf packet.
    No Brax/JAX inference function used. Compare errors prospectively.
    """
    def network(obs,which,key,sizes):
        x=np.asarray(obs,dtype=np.float64)
        m=np.asarray(arrays["['normalizer'].mean['"+key+"']"],dtype=np.float64)
        s=np.asarray(arrays["['normalizer'].std['"+key+"']"],dtype=np.float64)
        if m.shape!=(sizes[0],) or s.shape!=m.shape or not (s>0).all() or x.shape[-1]!=sizes[0]:
            raise ValueError('normalizer shape/domain')
        x=(x-m)/s
        for i,(n,k) in enumerate(zip(sizes,sizes[1:])):
            prefix="['params']."+which+"['params']['hidden_"+str(i)+"']"
            w=np.asarray(arrays[prefix+"['kernel']"],dtype=np.float64)
            b=np.asarray(arrays[prefix+"['bias']"],dtype=np.float64)
            if w.shape!=(n,k) or b.shape!=(k,): raise ValueError('network weight shape')
            x=x@w+b
            if i<len(sizes)-2:x=x*np.exp(-np.logaddexp(0.,-x))
        if not np.isfinite(x).all(): raise ValueError('network replay nonfinite')
        return x
    obs=np.asarray([r['observation']['state'] for r in rows])
    raw=np.asarray([r['policy_extras']['raw_action'] for r in rows],dtype=np.float64)
    delivered=np.asarray([r['policy_extras']['log_prob'] for r in rows])
    logits=network(obs,'policy','state',(103,512,256,64,58))
    loc,scale=np.split(logits,2,axis=-1)
    scale=np.logaddexp(0.,scale)+.001
    logp=np.sum(-.5*(raw/scale-loc/scale)**2-.5*math.log(2*math.pi)-np.log(scale)
                -2*(math.log(2)-raw-np.logaddexp(0.,-2*raw)),axis=-1)
    values=network([r['observation']['privileged_state'] for r in rows],
                   'value','privileged_state',(216,256,256,256,256,1))[:,0]
    by={(r['lane'],r['index']):i for i,r in enumerate(rows)}
    peakv=0.
    seen=set()
    for g in gae:
        lane=g['lane']; n=len(g['values'])
        if lane in seen or n<=0: raise ValueError('network GAE coverage')
        seen.add(lane)
        ids=[by[(lane,t)] for t in range(n)]
        last=rows[ids[-1]]['next_observation']['privileged_state']
        boot=network([last],'value','privileged_state',(216,256,256,256,256,1))[0,0]
        for t,i in enumerate(ids):
            r=rows[i];ex=r['extras']
            if (g['reward'][t]!=r['reward'] or g['termination'][t]!=int(ex['lf0_terminal'])
                or g['truncation'][t]!=ex['truncation']):raise ValueError('GAE rollout attribution')
        peakv=max(peakv,float(np.max(np.abs(values[ids]-g['values']))),abs(float(boot)-g['bootstrap']))
    if not np.isfinite(logp).all() or not math.isfinite(peakv):
        raise ValueError('network replay nonfinite')
    return dict(rows=len(rows),gae_lanes=len(seen),logprob_max_error=float(np.max(np.abs(logp-delivered))),
                critic_max_error=peakv)


def replay_physical_sample(np,sample,model,limits):
    """Raw physical arithmetic from actual model, transmission and contact rows."""
    rows=model['rows']
    if model['actuator_gravity_compensation'] is not False:
        raise ValueError('actuator gravity compensation held')
    if replay_physical_ranges(sample,rows)>limits['range_abs']:
        raise ValueError('physical range reconstruction')
    def arr(name,n=29):
        a=np.asarray(sample[name],dtype=np.float64)
        if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('physical '+name)
        return a
    q,v,ctrl=arr('qpos'),arr('qvel'),arr('ctrl')
    length,velocity=arr('actuator_length'),arr('actuator_velocity')
    if not np.array_equal(q,length) or not np.array_equal(v,velocity):
        raise ValueError('unit gear transmission length/velocity')
    demand=[];applied=[];joint=[]
    for i,row in enumerate(rows):
        if row['gear']!=[1.,0.,0.,0.,0.,0.] or row['joint']!=i+1 or row['actuator']!=i:
            raise ValueError('transmission model identity')
        lo,hi=row['control_range'];g=row['gain'];b=row['bias']
        f=g[0]*min(max(ctrl[i],lo),hi)+b[0]+b[1]*length[i]+b[2]*velocity[i]
        demand.append(f)
        lo,hi=row['actuator_force_range']
        a=min(max(f,lo),hi) if row['actuator_force_limited'] else f
        applied.append(a)
        lo,hi=row['joint_force_range']
        joint.append(min(max(a,lo),hi))
    error=max(float(np.max(np.abs(arr(k)-value))) for k,value in
              (('requested_force',demand),('actuator_force',applied),
               ('transmission_force',applied),('joint_applied_force',joint)))
    if error>limits['force_abs']:
        raise ValueError('actuator demand/applied force reconstruction')
    geom=np.asarray(sample['contact_geom'])
    dist=np.asarray(sample['contact_dist']); margin=np.asarray(sample['contact_margin'])
    if (geom.dtype.kind not in 'iu' or geom.ndim!=2 or geom.shape[1]!=2 or dist.shape!=margin.shape
        or dist.shape!=(len(geom),) or not np.isfinite(dist).all() or not np.isfinite(margin).all()):
        raise ValueError('contact slot schema')
    ids=model['geom_ids']
    feet={tuple(sorted((ids['floor'],ids[k]))) for k in ('left_foot','right_foot')}
    ff=tuple(sorted((ids['left_foot'],ids['right_foot'])))
    other=0;foot_foot=False;self_count=0;nonfoot_count=0
    for g,d,m in zip(geom,dist,margin):
        if d<m:
            if min(g)<0 or max(g)>=model['geom_count']:raise ValueError('active contact geom')
            pair=tuple(sorted(map(int,g)))
            other+=int(pair not in feet);foot_foot|=pair==ff
            self_count+=int(ids['floor'] not in pair)
            nonfoot_count+=int(ids['floor'] in pair and pair not in feet)
    if type(sample['non_foot_floor_contacts']) is not int or sample['non_foot_floor_contacts']!=other or type(sample['foot_foot_contact']) is not bool or sample['foot_foot_contact']!=foot_foot:
        raise ValueError('contact flags reconstructed')
    for k,v in (('nonfoot_floor_count',nonfoot_count),('self_contact_count',self_count)):
        if type(sample.get(k)) is not int or sample[k]!=v:raise ValueError('physical contact attribution '+k)
    return error


def replay_lifecycle_fixture(record,stage,tier,terms,limits):
    """Scripted N3 actual step/reset witness; never natural locomotion credit."""
    from .foundation_contract import transition_numerator
    from .numerical_proposal import lifecycle_fixtures
    f=record['fixture']
    if f not in lifecycle_fixtures():raise ValueError('fixture identity')
    b,t,s=(record[k] for k in ('before','terminal','successor'))
    plan=transition_cases(stage,tier)[0]
    def vector(v,n):
        if type(v) is not list or len(v)!=n or any(type(x) not in (int,float) or not math.isfinite(x) for x in v):
            raise ValueError('fixture vector')
        return v
    def expected(meta):
        kind,slot,tick=(meta[k] for k in ('kind','slot','tick'))
        table=cells(stage,tier) if kind==0 else transition_cases(stage,tier)
        if type(kind) is not int or kind not in (0,1) or type(slot) is not int or not 0<=slot<len(table):
            raise ValueError('fixture assignment')
        c=(table[slot],)*3 if kind==0 else table[slot]
        return [x/25000 for x in transition_numerator(c,tick)]
    for m in (b,t,s):
        c=vector(m['command'],3)
        if any(abs(x-y)>1e-7 for x,y in zip(c,expected(m))):raise ValueError('fixture command')
        for k,n in (('state',103),('privileged_state',216)):
            if vector(m['observation'][k],n)[9:12]!=c:raise ValueError('fixture observation command')
        vector(m['last_act'],29);vector(m['last_last_act'],29)
        vector(m['phase'],2);vector(m['phase_dt'],1)
        vector(m['qpos'],36);vector(m['ctrl'],29)
        if type(m['time']) not in (int,float) or not math.isfinite(m['time']):raise ValueError('fixture time')
    if (b['kind'],b['slot'],b['tick'],b['step'],b['substeps'])!=(1,0,f['assignment_tick'],f['episode_step'],0):
        raise ValueError('fixture pre metadata')
    if t['step']!=b['step']+1 or t['used_command']!=b['command'] or t['substeps']!=10 or abs(t['time']-b['time']-.02)>1e-6:
        raise ValueError('fixture actual step identity')
    if record['actual_done'] is not False or type(record['done']) is not bool or record['done']!=f['terminal_injected']:
        raise ValueError('fixture injected/native terminal distinction')
    timeout=f['episode_step']==999 and not record['done']
    if type(record['timeout']) is not bool or record['timeout']!=timeout:
        raise ValueError('fixture timeout')
    closed=record['done'] or timeout
    if t['last_act']!=record['action'] or t['last_last_act']!=b['last_act']:
        raise ValueError('fixture action history')
    for x,y,dt in zip(b['phase'],t['phase'],b['phase_dt']*2):
        if abs(math.fmod(x+dt+math.pi,2*math.pi)-math.pi-y)>1e-6:raise ValueError('fixture phase')
    if closed:
        if t['command']!=b['command'] or t['tick']!=b['tick'] or t['assignment_key']!=b['assignment_key']:
            raise ValueError('fixture terminal command retained')
        if (s['step'],s['tick'],s['time'],s['substeps'],record['episode'])!=(0,0,0.,0,1) or s['last_act']!=[0.]*29 or s['last_last_act']!=[0.]*29 or s['ctrl']!=s['qpos'][7:] or record['reset_key_before']==record['reset_key_after']:
            raise ValueError('fixture fresh reset')
    else:
        if s!=t or record['episode']!=0 or record['reset_key_before']!=record['reset_key_after']:
            raise ValueError('fixture live successor')
        if t['tick']!=(b['tick']+1)%500 or (b['tick']==499)==(b['assignment_key']==t['assignment_key']):
            raise ValueError('fixture refresh identity')
        if b['tick']<499 and (t['kind'],t['slot'])!=(b['kind'],b['slot']):
            raise ValueError('fixture premature assignment')
    if replay_reward_terms(record['reward_terms'],record['reward'],terms,tolerance=limits['reward_abs'])['comparison_pass'] is not True:
        raise ValueError('fixture reward')
    return dict(fixture=f['id'],fresh_reset=closed,natural_locomotion_credit=False)


def read_operation_ledger(raw):
    """Independent event replay; begin without end is STOP, never complete."""
    from .numerical_proposal import check_phase_counts
    counters=('control_transitions','resets','cpu_forwards','integrations','forwards',
              'optimizer_updates','committed_training_transitions')
    phases=('N1','N2','N3','N4','N5')
    result={};phase=None;pending=None
    if not raw.endswith(b'\n'):raise ValueError('partial operation ledger')
    for line in raw.splitlines():
        row=json.loads(line)
        if json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()!=line:
            raise ValueError('operation JSON')
        e=row['event']
        if e=='phase_start':
            if set(row)!={'event','phase'} or phase is not None or len(result)>=5 or row['phase']!=phases[len(result)]:
                raise ValueError('operation phase order')
            phase=row['phase'];counts=dict.fromkeys(counters,0)
        elif e in ('begin','end'):
            if set(row)!={'event','phase','kind','n'} or row['phase']!=phase or phase is None or type(row['n']) is not int or row['n']<=0 or row['kind'] not in ('control','reset','cpu_forward'):
                raise ValueError('operation event')
            pair=(row['kind'],row['n'])
            if e=='begin':
                if pending is not None:raise ValueError('nested operation')
                pending=pair
            else:
                if pending!=pair:raise ValueError('operation completion')
                k,n=pair;pending=None
                if k=='control':
                    counts['control_transitions']+=n;counts['integrations']+=10*n;counts['forwards']+=11*n
                elif k=='reset':counts['resets']+=n;counts['forwards']+=n
                else:counts['cpu_forwards']+=n
        elif e=='phase_end':
            if set(row)!={'event','phase','counts'} or phase is None or pending is not None or row['phase']!=phase or row['counts']!=counts:
                raise ValueError('operation phase closure')
            check_phase_counts(phase,counts);result[phase]=counts;phase=None
        else:raise ValueError('operation event unknown')
    if phase is not None or pending is not None or tuple(result)!=phases:
        raise ValueError('incomplete operation ledger')
    return result




def replay_view_qpos(np,raw,view,limits):
    """Pinned smooth.kinematics normalizes only the free-root quaternion."""
    a=np.asarray(raw);b=np.asarray(view)
    if a.shape!=(36,) or b.shape!=a.shape or a.dtype.kind!='f' or b.dtype.kind!='f' or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('view qpos schema')
    if not np.array_equal(a[:3],b[:3]) or not np.array_equal(a[7:],b[7:]):
        raise ValueError('view non-quaternion identity')
    q=a[3:7].astype(np.float64);actual=b[3:7].astype(np.float64)
    norm=np.linalg.norm(q)
    if not norm>0 or abs(norm-1)>limits['euler_abs']:
        raise ValueError('view integrated quaternion norm')
    expected=q/norm
    # Float32 normalization error bound, capped by existing Euler tolerance.
    bound=np.minimum(limits['euler_abs'],8*np.finfo(np.float32).eps*np.abs(expected))
    if np.any(np.abs(expected-actual)>bound) or abs(np.linalg.norm(actual)-1)>limits['euler_abs']:
        raise ValueError('view quaternion normalization')
    return True


def independent_self_gaps(np,centers,rotations,sizes):
    """Independent Float64 segment closest points and SAT via box vertices."""
    from itertools import product
    def capsule(i,j):
        p,q=centers[i],centers[j];r,t=rotations[i],rotations[j]
        a,b=p-r[:,2]*sizes[i,1],p+r[:,2]*sizes[i,1]
        c,d=q-t[:,2]*sizes[j,1],q+t[:,2]*sizes[j,1]
        def pt(x,y,z):
            h=z-y
            k=np.clip(np.dot(x-y,h)/np.dot(h,h),0.,1.)
            return np.linalg.norm(x-y-k*h)
        values=[pt(a,c,d),pt(b,c,d),pt(c,a,b),pt(d,a,b)]
        v,w=b-a,d-c
        # Independently solve the 3x2 least-squares interior candidate.
        mat=np.stack((v,-w),axis=1)
        k,_,rank,_=np.linalg.lstsq(mat,c-a,rcond=None)
        if rank==2 and np.all(k>=0) and np.all(k<=1):
            values.append(np.linalg.norm(a-c+mat@k))
        return min(values)-sizes[i,0]-sizes[j,0]
    i,j=4,5
    signs=np.asarray(list(product((-1.,1.),repeat=3)))
    v=signs*sizes[i]@rotations[i].T+centers[i]
    w=signs*sizes[j]@rotations[j].T+centers[j]
    axes=[*rotations[i].T,*rotations[j].T]
    axes.extend(np.cross(a,b) for a in rotations[i].T for b in rotations[j].T)
    gaps=[]
    for a in axes:
        length=np.linalg.norm(a)
        if length>1e-6:
            x=v@(a/length);y=w@(a/length)
            gaps.append(max(y.min()-x.max(),x.min()-y.max()))
    return np.array([capsule(0,1),capsule(2,3),max(gaps)])


def replay_pose_model_binding(np,model,model_copy):
    """Bind self-collision dimensions and pair inventory to actual model-copy digests."""
    import hashlib
    scope=model['reset_geometry']['collision_pose'];fields=scope['model_fields']
    expected={'geom_size','geom_type','pair_geom1','pair_geom2','pair_dim','pair_margin','pair_gap'}
    if set(fields)!=expected:raise ValueError('reset pose model field inventory')
    rows={r['field']:r for r in model_copy['fields']}
    for k,v in fields.items():
        row=rows[k];a=np.asarray(v,dtype=np.dtype(row['dtype']))
        if list(a.shape)!=row['shape'] or not np.isfinite(a).all() or hashlib.sha256(a.tobytes()).hexdigest()!=row['sha256']:
            raise ValueError('reset pose model digest '+k)
    if not np.array_equal(np.asarray(fields['geom_size'])[scope['ids']],np.asarray(scope['sizes'])):
        raise ValueError('reset pose bound sizes')
    actual={(min(a,b),max(a,b),d) for a,b,d in zip(fields['pair_geom1'],fields['pair_geom2'],fields['pair_dim'])}
    expected={(8,55,1),(22,71,1),(17,31,1),(0,17,3),(0,31,3)}
    if actual!=expected or len(fields['pair_dim'])!=5 or any(fields['pair_margin']) or any(fields['pair_gap']):
        raise ValueError('reset pose bound pairs')
    return True


def independent_support_margin(np,c,r,s):
    """Enumerate all box corners and four lower-sole corners independently."""
    from itertools import product
    corners=np.asarray(list(product((-1.,1.),repeat=3)))
    sole=corners[corners[:,2]==-1]
    z=(np.einsum('fij,fkj->fki',r,s[:,None,:]*corners[None,:,:])+c[:,None,:])[...,2]
    upper=(np.einsum('fij,fkj->fki',r,s[:,None,:]*sole[None,:,:])+c[:,None,:])[...,2]
    return .004+float(z.min())-float(upper.max())


def independent_r13_bank(np,sampled,neutral):
    """Independent constrained two-variable least squares via normal equations."""
    q=np.asarray(sampled,dtype=np.float32);n=np.asarray(neutral,dtype=np.float32)
    d=q-n
    # Solve for the common sagittal delta; all non-sagittal leg deltas are zero.
    a=np.array([[1.,0.],[0.,1.],[-1.,-1.]]*2,dtype=np.float64)
    b=d[..., [0,3,4,6,9,10]].astype(np.float64)
    x=b@np.linalg.pinv(a).T
    leg=np.zeros(d.shape[:-1]+(12,),dtype=np.float32)
    for j in (0,6):
        leg[...,j]=x[...,0];leg[...,j+3]=x[...,1];leg[...,j+4]=-x[...,0]-x[...,1]
    def make(l,u):
        return np.concatenate((n[:12]+l*leg,q[...,12:] if u==1 else n[12:]+u*d[...,12:]),axis=-1)
    return np.stack((q,make(1,1),make(.5,1),make(.25,1),make(0,1),make(1,.5),make(0,.5),make(1,0),np.broadcast_to(n,q.shape)),axis=-2)


def independent_r13_scope(np,model,scope):
    """Independently verify exact numerical identity, not container identity."""
    from .foundation_contract import JOINTS
    labels=['sample','symmetric_full','symmetric_half','symmetric_quarter','neutral_legs',
            'symmetric_full_upper_half','neutral_legs_upper_half','symmetric_full_upper_neutral','neutral_all']
    rows=model['rows']
    axes=np.asarray([[0.,1.,0.],[1.,0.,0.],[0.,0.,1.],[0.,1.,0.],[0.,1.,0.],[1.,0.,0.]]*2)
    if len(rows)!=29:raise ValueError('R13 candidate model binding')
    if [r.get('name') for r in rows]!=list(JOINTS):
        raise ValueError('R13 candidate model binding names')
    for i,r in enumerate(rows):
        for field,value in (('joint',i+1),('qpos',i+7),('dof',i+6),('actuator',i)):
            if type(r.get(field)) is not int or r[field]!=value:
                raise ValueError('R13 candidate model binding addresses')
    vectors=[r.get('axis') for r in rows[:12]]
    if any(type(v) not in (tuple,list) or len(v)!=3 or any(type(x) not in (int,float) for x in v) for v in vectors):
        raise ValueError('R13 candidate model binding axis schema')
    actual=np.asarray(vectors)
    if actual.shape!=(12,3) or not np.array_equal(actual,axes):
        raise ValueError('R13 candidate model binding axis')
    for r in rows:
        for field in ('control_range','joint_range'):
            v=r.get(field)
            if (type(v) not in (tuple,list) or len(v)!=2 or any(type(x) not in (int,float) for x in v)
                    or not all(math.isfinite(x) for x in v) or v[0]>v[1]):
                raise ValueError('R13 candidate model binding range')
    bounds=np.asarray([[max(r['control_range'][0],r['joint_range'][0]),min(r['control_range'][1],r['joint_range'][1])] for r in rows])
    q=np.asarray(model['neutral'][7:])
    if (scope.get('candidate_mode')!='LF0_LOCAL_MIN_DEVIATION_BANK_V1' or scope.get('candidate_labels')!=labels
        or q.shape!=(29,) or q.dtype.kind not in 'fiu' or not np.isfinite(q).all()
        or not np.array_equal(q[:6],q[6:12]) or np.any(q[[1,2,5,7,8,11]]!=0)
        or not np.array_equal(bounds,np.asarray(scope['joint_bounds'])) or not np.isfinite(bounds).all()
        or not np.all((q>=bounds[:,0])&(q<=bounds[:,1]))):
        raise ValueError('R13 candidate model binding')
    return bounds


def replay_pose_projection(np,witness,qpos,model,limits,*,actual_centers=None,actual_rotations=None):
    """Verify selected ladder, prior rejection, and actual geometry certificates.

    FK candidates are producer measurements. Reader independently checks
    geometry arithmetic; it does not re-run FK or native collision detection.
    """
    scope=model['reset_geometry']['collision_pose']
    if (scope['mode']!='LF0_COLLISION_FREE_LADDER_V1' or scope['ids']!=[8,55,22,71,17,31]
        or scope['pairs']!=[[8,55],[22,71],[17,31]] or scope['alphas']!=[1.,.875,.75,.625,.5,.375,.25,.125,0.]
        or scope['clearance']!=limits['euler_abs']):
        raise ValueError('reset pose scope')
    q=np.asarray(qpos,dtype=np.float64);shape=q.shape[:-1];eps=limits['euler_abs']
    def arr(key,tail):
        a=np.asarray(witness[key])
        if a.shape!=shape+tail or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
            raise ValueError('reset pose '+key)
        return a
    old=arr('sampled_qpos',(36,));p=arr('pose_qpos',(36,))
    idx=arr('pose_index',());gaps=arr('pose_gaps',(9,3))
    centers=arr('pose_centers',(9,6,3));rot=arr('pose_rotations',(9,6,3,3))
    ac=arr('pose_actual_centers',(6,3));ar=arr('pose_actual_rotations',(6,3,3));ag=arr('pose_actual_gaps',(3,))
    support='support_min_depth' in scope
    if support:
        if scope.get('support_mode')!='LF0_BILATERAL_SOLE_DEPTH_V1' or scope['support_min_depth']!=limits['contact_distance']:
            raise ValueError('reset support scope')
        margins=arr('pose_support_margin',(9,));actual_margin=arr('pose_actual_support_margin',())
    if idx.dtype.kind not in 'iu' or np.any(idx<0) or np.any(idx>8):
        raise ValueError('reset pose index')
    for key in ('pose_valid','pose_actual_valid'):
        a=np.asarray(witness[key])
        if a.shape!=shape or a.dtype.kind!='b' or not a.all():raise ValueError('reset pose validity')
    if actual_centers is not None and not np.array_equal(ac,actual_centers):raise ValueError('reset actual self centers')
    if actual_rotations is not None and not np.array_equal(ar,actual_rotations):raise ValueError('reset actual self rotations')
    neutral=np.asarray(model['neutral'],dtype=np.float64)
    sizes=np.asarray(scope['sizes'],dtype=np.float64)
    if sizes.shape!=(6,3) or not np.isfinite(sizes).all() or np.any(sizes[:4,:2]<=0) or np.any(sizes[4:]<=0):
        raise ValueError('reset pose sizes')
    if not np.array_equal(old[...,:7],p[...,:7]) or not np.array_equal(p[...,7:],q[...,7:]):
        raise ValueError('reset pose effective identity')
    local='candidate_mode' in scope
    if local:
        bounds=independent_r13_scope(np,model,scope)
        bank=independent_r13_bank(np,old[...,7:],neutral[7:])
        expected=np.take_along_axis(bank,idx[...,None,None],axis=-2)[...,0,:]
    else:expected=neutral[7:]+np.asarray(scope['alphas'])[idx][...,None]*(old[...,7:]-neutral[7:])
    if np.any(np.abs(expected-p[...,7:])>eps) or np.any(np.where((idx==0)[...,None],old[...,7:]!=p[...,7:],False)):
        raise ValueError('reset pose contraction')
    if np.any(np.abs(old[...,7:]-neutral[7:])>.5*np.abs(neutral[7:])+eps):
        raise ValueError('reset sampled envelope')
    for lane in np.ndindex(shape):
        i=int(idx[lane]);h=gaps[lane];c=centers[lane];r=rot[lane]
        tested=9 if local else i+1
        if not local and (np.any(h[i+1:]!=0) or np.any(c[i+1:]!=0) or np.any(r[i+1:]!=0)):
            raise ValueError('reset pose unevaluated padding')
        feasible=np.all(h>=eps,axis=1)
        if support:
            mm=margins[lane]
            if not local and np.any(mm[i+1:]!=0):raise ValueError('reset support padding')
            for k in range(tested):
                reconstructed=independent_support_margin(np,c[k,4:],r[k,4:],sizes[4:])
                if abs(reconstructed-mm[k])>eps:raise ValueError('reset support candidate arithmetic')
            feasible=feasible&(mm>=scope['support_min_depth']+eps)&np.all(r[:,4:,2,2]>0,axis=1)
            actual=independent_support_margin(np,ac[lane][4:],ar[lane][4:],sizes[4:])
            if abs(actual-actual_margin[lane])>eps or actual_margin[lane]<scope['support_min_depth'] or not np.all(ar[lane][4:,2,2]>0):
                raise ValueError('reset actual support arithmetic')
        if local:
            candidates=bank[lane];b=bounds.astype(np.float32)
            feasible=feasible&np.all((candidates>=b[:,0])&(candidates<=b[:,1]),axis=-1)
            cost=np.linalg.norm(candidates.astype(np.float64)-old[lane][7:],axis=-1)
            if (not feasible[i] or (feasible[0] and i!=0) or cost[i]>np.min(cost[feasible])+eps
                or np.any(feasible[:i]&np.all(candidates[:i]==candidates[i],axis=-1))):
                raise ValueError('R13 minimum deviation candidate')
        elif np.any(feasible[:i]) or not feasible[i]:
            raise ValueError('reset pose first feasible')
        for k in range(tested):
            reconstructed=independent_self_gaps(np,c[k],r[k],sizes)
            if np.max(np.abs(reconstructed-h[k]))>eps:
                raise ValueError('reset pose candidate geometry')
        shift=np.asarray([0.,0.,float(np.asarray(witness['delta_z'])[lane])])
        if np.max(np.abs(c[i]+shift-ac[lane]))>eps or np.max(np.abs(r[i]-ar[lane]))>eps:
            raise ValueError('reset pose final FK identity')
        reconstructed=independent_self_gaps(np,ac[lane],ar[lane],sizes)
        if np.max(np.abs(reconstructed-ag[lane]))>eps or np.any(reconstructed<0) or np.any(ag[lane]<0):
            raise ValueError('reset pose actual collision')
    return True


def replay_reset_geometry(np,witness,qpos,model,limits,*,centers=None,rotations=None,self_centers=None,self_rotations=None):
    """Independent corner enumeration; accepts single reset or a batch.

    Compare actual final geom poses where present, preserve sampled joints,
    verify root-only shift and exact target using the existing euler tolerance.
    This is a geometric check, not a new force or solver tolerance.
    """
    from itertools import product
    scope=model['reset_geometry'];eps=limits['euler_abs']
    ids=[model['geom_ids'][k] for k in ('floor','left_foot','right_foot')]
    if (scope['mode']!='LF0_GEOMETRY_ROOT_Z_V1' or scope['ids']!=ids
        or scope['target_depth']!=.004 or scope['fk_only'] is not True
        or scope['root_z_only'] is not True):
        raise ValueError('reset geometry identity')
    sizes=np.asarray(scope['foot_sizes'],dtype=np.float64)
    if sizes.shape!=(2,3) or not np.isfinite(sizes).all() or np.any(sizes<=0):
        raise ValueError('reset geometry box sizes')
    q=np.asarray(qpos,dtype=np.float64);shape=q.shape[:-1]
    if q.ndim not in (1,2) or q.shape[-1]!=36 or not np.isfinite(q).all():
        raise ValueError('reset geometry qpos')
    def arr(name,tail):
        a=np.asarray(witness[name],dtype=np.float64)
        if a.shape!=shape+tail or not np.isfinite(a).all():
            raise ValueError('reset geometry '+name)
        return a
    if 'collision_pose' in scope:
        replay_pose_projection(np,witness,qpos,model,limits,actual_centers=self_centers,actual_rotations=self_rotations)
    old=arr('pose_qpos' if 'collision_pose' in scope else 'sampled_qpos',(36,));before=arr('before_clearance',(2,))
    delta=arr('delta_z',());after=arr('after_clearance',(2,))
    center=arr('centers',(2,3));rot=arr('rotations',(2,3,3))
    load=arr('load_bw',(2,))
    valid=np.asarray(witness['valid'])
    if valid.shape!=shape or valid.dtype.kind!='b' or not valid.all():
        raise ValueError('reset geometry validity')
    if centers is not None and not np.array_equal(center,np.asarray(centers,dtype=np.float64)):
        raise ValueError('reset actual geometry centers')
    if rotations is not None and not np.array_equal(rot,np.asarray(rotations,dtype=np.float64)):
        raise ValueError('reset actual geometry rotations')
    signs=np.asarray(list(product((-1.,1.),repeat=3)))
    corners=np.einsum('...fij,fkj->...fki',rot,sizes[:,None,:]*signs[None,:,:])+center[...,None,:]
    actual=np.min(corners[...,2],axis=-1)-float(scope['floor_z'])
    target=scope['target_depth']
    neutral=np.asarray(model['neutral'],dtype=np.float32)
    if (np.any(old[...,2]!=float(neutral[2])) or np.any(q[...,7:]!=old[...,7:])
        or np.any(q[...,:2]!=old[...,:2]) or np.any(np.abs(q[...,3:7]-old[...,3:7])>eps)
        or np.any(np.abs(q[...,2]-old[...,2]-delta)>eps)
        or np.any(np.abs(delta+target+np.min(before,axis=-1))>eps)
        or np.any(np.abs(actual-after)>eps) or np.any(np.abs(after-before-delta[...,None])>eps)
        or np.any(np.abs(np.min(actual,axis=-1)+target)>eps)
        or np.any(actual < -limits['reset_max_penetration'])
        or np.any(q[...,2]<limits['reset_min_height'])
        or np.any(load<0) or np.any(np.sum(load,axis=-1)<limits['reset_min_load_bw'])):
        raise ValueError('reset geometry arithmetic')
    return dict(resets=int(np.prod(shape)) if shape else 1,
                min_clearance=float(np.min(actual)),min_load_bw=float(np.min(np.sum(load,axis=-1))))


def replay_reset_velocity(np,witness,qvel):
    """Independent replay of the R6 input conditioning, no tolerance waiver."""
    actual=np.asarray(qvel)
    sampled=np.asarray(witness['sampled_qvel'])
    if (actual.ndim not in (1,2) or actual.shape[-1]!=35 or sampled.shape!=actual.shape
            or actual.dtype.kind!='f' or sampled.dtype.kind!='f'
            or not np.isfinite(sampled).all() or not np.isfinite(actual).all()
            or np.any(np.abs(sampled[...,:6])>.5) or np.any(sampled[...,6:]!=0)
            or np.any(actual!=0)):
        raise ValueError('reset velocity conditioning')
    return True


def replay_initial_reset_loads(np,geom,dist,margin,forces,types,load_bw,model,limits):
    """Independent raw initial batch force attribution, including N5 typed packet."""
    g=np.asarray(geom);d=np.asarray(dist,dtype=np.float64);m=np.asarray(margin,dtype=np.float64)
    f=np.asarray(forces,dtype=np.float64);ty=np.asarray(types);load=np.asarray(load_bw,dtype=np.float64)
    if (g.ndim!=3 or g.shape[0]==0 or g.shape[1:]!=(14,2) or g.dtype.kind not in 'iu' or d.shape!=g.shape[:2]
        or m.shape!=d.shape or f.ndim!=2 or f.shape[0]!=g.shape[0] or ty.shape!=f.shape
        or ty.dtype.kind not in 'iu' or load.shape!=(g.shape[0],2) or not all(np.isfinite(x).all() for x in (d,m,f,load))):
        raise ValueError('initial reset raw load schema')
    dims={(r['geom1'],r['geom2']):r['dim'] for r in model['explicit_contact_pairs']}
    ids=model['geom_ids'];feet=(ids['left_foot'],ids['right_foot']);floor=ids['floor']
    pairs=[tuple(x) for x in g[0]]
    expected={(floor,feet[0]):4,(floor,feet[1]):4,(feet[0],feet[1]):4,(8,55):1,(22,71):1}
    if set(dims)!=set(expected) or any(pairs.count(k)!=v for k,v in expected.items()) or not np.all(g==g[0]):
        raise ValueError('initial reset raw slot inventory')
    if any(dims[k]!=(3 if k[0]==floor else 1) for k in expected):raise ValueError('initial reset raw dimensions')
    widths=[1 if dims[k]==1 else 4 for k in pairs]
    start=f.shape[1]-sum(widths)
    if start<0:raise ValueError('initial reset raw row address')
    reconstructed=np.zeros_like(load);active_foot=np.zeros(load.shape,dtype=bool)
    for i,(pair,width) in enumerate(zip(pairs,widths)):
        active=d[:,i]<m[:,i];rows=f[:,start:start+width]
        if not np.all(ty[:,start:start+width]==(5 if width==1 else 6)):
            raise ValueError('initial reset raw constraint type')
        if np.any(rows[active]<0) or np.any(d[active,i]<-limits['reset_max_penetration']):
            raise ValueError('initial reset raw active rows')
        if pair[0]!=floor or pair[1] not in feet:
            if np.any(active):raise ValueError('initial reset raw self contact')
        else:
            j=feet.index(pair[1]);active_foot[:,j]|=active
            reconstructed[:,j]+=np.where(active,rows.sum(axis=1),0.)
        start+=width
    bw=model['mass']*abs(model['gravity'][2])
    if not math.isfinite(bw) or bw<=0 or np.any(load<0):raise ValueError('initial reset body weight')
    peak=float(np.max(np.abs(reconstructed-load*bw)))
    total=reconstructed.sum(axis=1)/bw
    if (peak>limits['force_abs'] or np.any(active_foot&(reconstructed<=0))
        or np.any(total<limits['reset_min_load_bw']) or np.any(~active_foot.any(axis=1))):
        raise ValueError('initial reset raw support')
    return dict(resets=len(g),peak_force_error=peak,min_load_bw=float(total.min()))


def replay_reset_failure_solver(np,diagnostic,limits):
    """Offline diagnostic only: report actual residuals, never grant PASS."""
    s=diagnostic['solver']
    keys={'ctrl','qacc','qacc_smooth','qacc_warmstart','qfrc_smooth','qfrc_constraint','efc_J','efc_aref','efc_force','efc_type'}
    if set(s)!=keys:raise ValueError('reset failure solver inventory')
    def arr(k,shape):
        a=np.asarray(s[k],dtype=np.float64)
        if a.shape!=shape or not np.isfinite(a).all():raise ValueError('reset failure solver '+k)
        return a
    qvel=np.asarray(diagnostic['qvel'],dtype=np.float64)
    if qvel.shape!=(35,) or not np.isfinite(qvel).all():raise ValueError('reset failure qvel')
    n=len(s['efc_force']);f=arr('efc_force',(n,));j=arr('efc_J',(n,35))
    aref=arr('efc_aref',(n,));qa=arr('qacc',(35,));smooth=arr('qacc_smooth',(35,))
    arr('ctrl',(29,));arr('qacc_warmstart',(35,));arr('qfrc_smooth',(35,))
    cf=arr('qfrc_constraint',(35,));ty=np.asarray(s['efc_type'])
    if ty.shape!=(n,) or ty.dtype.kind not in 'iu':raise ValueError('reset failure constraint types')
    residual=j@qa-aref;velocity=j@qvel
    slots=[]
    for c in diagnostic['contacts']:
        a=c['address'];dim=c['dim'];width=1 if dim==1 else 2*(dim-1)
        if a<0 or a+width>n:
            if c['distance']<c['margin']:raise ValueError('active reset failure row missing')
            continue
        sl=slice(a,a+width)
        if abs(float(f[sl].sum())-c['normal_force'])>limits['force_abs'] or abs(float(velocity[sl].mean())-c['normal_velocity'])>limits['euler_abs']:
            raise ValueError('reset failure slot identity')
        if c['distance']<c['margin']:
            slots.append(dict(slot=c['slot'],geom=c['geom'],type=ty[sl].tolist(),
                normal_force=float(f[sl].sum()),min_residual=float(residual[sl].min()),
                max_residual=float(residual[sl].max()),mean_velocity=float(velocity[sl].mean()),
                negative_multiplier_rows=int(np.count_nonzero(f[sl]<0))))
    return dict(status='DIAGNOSTIC_ONLY',active_slots=slots,
        qacc_base_z=float(qa[2]),smooth_qacc_base_z=float(smooth[2]),
        generalized_constraint_force_error=float(np.max(np.abs(j.T@f-cf))))


def replay_reset_diagnostic(np,row,arrays,witness,model,limits):
    """Bind successful N3 diagnostic to the actual packet and contact rows."""
    if (set(row)!={'qpos','qvel','geometry','contact_valid','contacts'}
            or row['geometry']!=witness or row['contact_valid'] is not True):
        raise ValueError('reset diagnostic identity')
    for key in ('qpos','qvel'):
        a=arrays['.'+key]
        if not np.array_equal(a,np.asarray(row[key],dtype=a.dtype)):
            raise ValueError('reset diagnostic '+key)
    replay_reset_velocity(np,witness,arrays['.qvel'])
    g=arrays['.contact.geom'];dist=arrays['.contact.dist']
    margin=arrays['.contact.includemargin'];forces=arrays['.efc_force']
    types=arrays['.efc_type'];jac=arrays['.efc_J'];qvel=arrays['.qvel']
    dims={(r['geom1'],r['geom2']):r['dim'] for r in model['explicit_contact_pairs']}
    ns=[1 if dims[tuple(pair)]==1 else 2*(dims[tuple(pair)]-1) for pair in g]
    start=len(forces)-sum(ns)
    if start<0 or len(row['contacts'])!=len(g):
        raise ValueError('reset diagnostic slot coverage')
    load=[0.,0.];active_feet=set()
    ids=model['geom_ids'];feet=(ids['left_foot'],ids['right_foot'])
    for i,(r,n) in enumerate(zip(row['contacts'],ns)):
        dim=dims[tuple(g[i])]
        if (set(r)!={'slot','geom','distance','margin','address','dim','normal_velocity','normal_force'}
                or r['slot']!=i or r['geom']!=g[i].tolist() or r['distance']!=float(dist[i])
                or r['margin']!=float(margin[i]) or r['address']!=start or r['dim']!=dim
                or not np.all(types[start:start+n]==(5 if dim==1 else 6))):
            raise ValueError('reset diagnostic contact identity')
        normal=float(np.mean(jac[start:start+n]@qvel))
        force=float(np.sum(forces[start:start+n]))
        if (type(r['normal_velocity']) not in (int,float) or type(r['normal_force']) not in (int,float)
                or not math.isfinite(r['normal_velocity']) or not math.isfinite(r['normal_force'])
                or abs(r['normal_velocity']-normal)>limits['euler_abs']
                or abs(r['normal_force']-force)>limits['force_abs']):
            raise ValueError('reset diagnostic contact arithmetic')
        if dist[i]<margin[i]:
            pair=tuple(g[i])
            if pair[0]!=ids['floor'] or pair[1] not in feet or force<0 or dist[i]<-limits['reset_max_penetration']:
                raise ValueError('reset diagnostic active contact')
            foot=feet.index(pair[1]);active_feet.add(foot)
            load[foot]+=force
        start+=n
    bw=model['mass']*abs(model['gravity'][2])
    if (bw<=0 or not active_feet or any(load[i]<=0 for i in active_feet)
            or np.max(np.abs(np.asarray(load)-bw*np.asarray(witness['load_bw'])))>limits['force_abs']
            or sum(load)/bw<limits['reset_min_load_bw']):
        raise ValueError('reset diagnostic load')
    return True


def replay_fresh_reset_geometry(np,records,closed,limits,model=None):
    """One compact record per tick; reconcile each fresh reset lane."""
    closed=np.asarray(closed)
    if closed.ndim!=2 or closed.dtype.kind!='b' or len(records)!=closed.shape[1]:
        raise ValueError('fresh reset geometry coverage')
    n=0
    for t,row in enumerate(records):
        ids=np.flatnonzero(closed[:,t]).tolist()
        keys={'tick','lanes','clearance','load_bw','valid','sampled_base_twist','sampled_joint_max','max_abs_qvel'}
        if model is not None:keys|={'sampled_joints','effective_joints','pose_index','pose_gaps'}
        support=model is not None and 'support_min_depth' in model['reset_geometry']['collision_pose']
        if support:keys.add('support_margin')
        if set(row)!=keys or row['tick']!=t or row['lanes']!=ids:
            raise ValueError('fresh reset geometry lanes')
        a=np.asarray(row['clearance'],dtype=np.float64);b=np.asarray(row['load_bw'],dtype=np.float64)
        sampled=np.asarray(row['sampled_base_twist'],dtype=np.float64)
        sampled_joint=np.asarray(row['sampled_joint_max'],dtype=np.float64)
        effective=np.asarray(row['max_abs_qvel'],dtype=np.float64)
        if (sampled.shape!=((len(ids),6) if ids else (0,)) or effective.shape!=(len(ids),)
                or sampled_joint.shape!=effective.shape or not np.isfinite(sampled_joint).all()
                or np.any(sampled_joint!=0)
                or not np.isfinite(sampled).all() or np.any(np.abs(sampled)>.5)
                or not np.isfinite(effective).all() or np.any(effective!=0)):
            raise ValueError('fresh reset velocity')
        if (a.shape!=(len(ids),) or b.shape!=a.shape or len(row['valid'])!=len(ids)
            or not all(x is True for x in row['valid']) or not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(np.abs(a+.004)>limits['euler_abs'])
            or np.any(a < -limits['reset_max_penetration']) or np.any(b<limits['reset_min_load_bw'])):
            raise ValueError('fresh reset geometry limits')
        if model is not None:
            sample=np.asarray(row['sampled_joints']);pose=np.asarray(row['effective_joints']);idx=np.asarray(row['pose_index']);gaps=np.asarray(row['pose_gaps'])
            if not ids:
                if any(len(row[k]) for k in ('sampled_joints','effective_joints','pose_index','pose_gaps')):raise ValueError('empty reset pose')
            else:
                neutral=np.asarray(model['neutral'][7:]);alphas=np.asarray(model['reset_geometry']['collision_pose']['alphas'])
                if (sample.shape!=(len(ids),29) or pose.shape!=sample.shape or idx.shape!=(len(ids),) or idx.dtype.kind not in 'iu' or np.any(idx<0) or np.any(idx>=len(alphas)) or gaps.shape!=(len(ids),3) or not all(np.isfinite(a).all() for a in (sample,pose,gaps)) or np.any(gaps<0)):
                    raise ValueError('fresh reset pose schema')
                scope=model['reset_geometry']['collision_pose']
                if 'candidate_mode' in scope:
                    bounds=independent_r13_scope(np,model,scope).astype(np.float32)
                    bank=independent_r13_bank(np,sample,neutral)
                    expected=bank[np.arange(len(ids)),idx]
                    if np.any((pose<bounds[:,0])|(pose>bounds[:,1])):raise ValueError('fresh reset joint domain')
                else:expected=neutral+alphas[idx,None]*(sample-neutral)
                if np.any(np.abs(sample-neutral)>.5*np.abs(neutral)+limits['euler_abs']) or np.any(np.abs(pose-expected)>limits['euler_abs']) or np.any(np.where((idx==0)[:,None],sample!=pose,False)):
                    raise ValueError('fresh reset pose arithmetic')
        if support:
            margin=np.asarray(row['support_margin'],dtype=np.float64)
            if margin.shape!=(len(ids),) or not np.isfinite(margin).all() or np.any(margin<model['reset_geometry']['collision_pose']['support_min_depth']):
                raise ValueError('fresh reset support margin')
        n+=len(ids)
    return n


def replay_raw_fresh_reset_records(rows,records,lanes,unroll):
    """Reconcile the N4 compact reset summary against every raw trace row."""
    by={(r['lane'],r['index']):r['extras'] for r in rows}
    if len(rows)!=lanes*unroll or set(by)!={(i,t) for i in range(lanes) for t in range(unroll)} or len(records)!=unroll:
        raise ValueError('raw reset record coverage')
    mapping={'clearance':'lf0_reset_clearance','load_bw':'lf0_reset_load',
             'valid':'lf0_reset_valid','sampled_base_twist':'lf0_reset_sampled_base_twist',
             'sampled_joint_max':'lf0_reset_sampled_joint_max','max_abs_qvel':'lf0_reset_max_abs_qvel'}
    if records and 'sampled_joints' in records[0]:
        mapping.update(sampled_joints='lf0_reset_sampled_joints',effective_joints='lf0_reset_effective_joints',pose_index='lf0_reset_pose_index',pose_gaps='lf0_reset_pose_gaps')
    if records and 'support_margin' in records[0]:mapping['support_margin']='lf0_reset_support_margin'
    for t,rec in enumerate(records):
        selected=[i for i in range(lanes) if by[(i,t)]['lf0_closed']]
        if rec['tick']!=t or rec['lanes']!=selected:
            raise ValueError('raw reset lane mismatch')
        for k,v in mapping.items():
            if rec[k]!=[by[(i,t)][v] for i in selected]:
                raise ValueError('raw reset measurement mismatch '+k)
    return True


def replay_euler_metadata(np,start,endpoints):
    """Replay source/endpoint constraint types without dtype coercion."""
    source=start['.efc_type']
    if source.dtype not in (np.dtype('int32'),np.dtype('int64')) or source.ndim!=1:
        raise ValueError('Euler source constraint metadata')
    if len(endpoints)!=4:
        raise ValueError('Euler metadata endpoint coverage')
    for endpoint in endpoints:
        actual=endpoint['.efc_type']
        if actual.dtype!=np.dtype('int32') or not np.array_equal(source,actual):
            raise ValueError('Euler constraint metadata')
    return True




def replay_spatial_force(np,endpoint,view,model,topology,limits):
    """Independent float64 RNE arithmetic from PRE-solver endpoint efc_force.

    Pinned forward calls sensor_acc before solver; position/constraint stages
    preserve input efc_force. Use view geometry, not endpoint geometry; include
    every static contact slot, even inactive slots (upstream address semantics).
    Existing force_abs bounds arithmetic, never substitutes for all-leaf parity.
    """
    parents,roots,gbody=(np.asarray(topology[k]) for k in ('body_parentid','body_rootid','geom_bodyid'))
    nb=len(parents)
    if (parents.shape!=(nb,) or roots.shape!=(nb,) or gbody.shape!=(model['geom_count'],)
            or any(x.dtype.kind not in 'iu' for x in (parents,roots,gbody))
            or not nb or parents[0]!=0 or roots[0]!=0
            or any(not 0<=parents[i]<i for i in range(1,nb))
            or any(roots[i]!=(i if parents[i]==0 else roots[parents[i]]) for i in range(1,nb))
            or np.any(gbody<0) or np.any(gbody>=nb) or gbody[model['geom_ids']['floor']]!=0):
        raise ValueError('spatial replay topology')
    def arr(a,key,shape):
        x=np.asarray(a['.'+key])
        if x.shape!=shape or x.dtype.kind!='f' or not np.isfinite(x).all():
            raise ValueError('spatial replay '+key)
        return x.astype(np.float64)
    replay_view_qpos(np,endpoint['.qpos'],view['.qpos'],limits)
    for k in ('qvel','ctrl','time','xfrc_applied','contact.geom','efc_type'):
        if not np.array_equal(endpoint['.'+k],view['.'+k]):
            raise ValueError('spatial temporal identity '+k)
    geom=np.asarray(view['.contact.geom'])
    if geom.ndim!=2 or geom.shape[1]!=2 or geom.dtype.kind not in 'iu' or np.any(geom<0) or np.any(geom>=len(gbody)):
        raise ValueError('spatial contact geometry')
    dims={(x['geom1'],x['geom2']):x['dim'] for x in model['explicit_contact_pairs']}
    if any(tuple(x) not in dims or dims[tuple(x)] not in (1,3) for x in geom):
        raise ValueError('spatial contact scope')
    sizes=[1 if dims[tuple(x)]==1 else 4 for x in geom]
    typ=np.asarray(view['.efc_type']);ne=len(typ)
    efc=arr(endpoint,'efc_force',(ne,))
    start=ne-sum(sizes)
    if start<0:raise ValueError('spatial constraint rows')
    positions=arr(view,'contact.pos',(len(geom),3))
    frames=arr(view,'contact.frame',(len(geom),3,3))
    friction=arr(view,'contact.friction',(len(geom),5))
    com=arr(view,'subtree_com',(nb,3))
    xpos=arr(view,'xipos',(nb,3))
    applied=arr(endpoint,'xfrc_applied',(nb,6))
    ext=np.zeros((nb,6),dtype=np.float64)
    def spatial(force,torque,offset):
        return np.concatenate((torque-np.cross(offset,force),force))
    for i in range(1,nb):
        ext[i]=spatial(applied[i,:3],applied[i,3:],com[roots[i]]-xpos[i])
    for i,n in enumerate(sizes):
        if not np.all(typ[start:start+n]==(5 if n==1 else 6)):
            raise ValueError('spatial constraint type')
        p=efc[start:start+n];start+=n
        local=np.zeros(3)
        local[0]=sum(p)
        if n==4:
            local[1]=(p[0]-p[1])*friction[i,0]
            local[2]=(p[2]-p[3])*friction[i,1]
        force=local@frames[i]
        for sign,g in zip((-1,1),geom[i]):
            b=gbody[g]
            if b:ext[b]+=sign*spatial(force,np.zeros(3),com[roots[b]]-positions[i])
    actual_ext=arr(view,'cfrc_ext',(nb,6))
    err_ext=float(np.max(np.abs(ext-actual_ext)))
    cinert=arr(view,'cinert',(nb,10));cvel=arr(view,'cvel',(nb,6));cacc=arr(view,'cacc',(nb,6))
    def inertia(i,v):
        tensor=i[np.array([[0,3,4],[3,1,5],[4,5,2]])]
        return np.concatenate((tensor@v[:3]+np.cross(i[6:9],v[3:]),
                               i[9]*v[3:]-np.cross(i[6:9],v[:3])))
    internal=np.zeros_like(ext)
    for i in range(1,nb):
        v=cvel[i];momentum=inertia(cinert[i],v)
        bias=np.concatenate((np.cross(v[:3],momentum[:3])+np.cross(v[3:],momentum[3:]),
                             np.cross(v[:3],momentum[3:])))
        internal[i]=inertia(cinert[i],cacc[i])+bias-ext[i]
    for i in range(nb-1,0,-1):internal[parents[i]]+=internal[i]
    err_int=float(np.max(np.abs(internal-arr(view,'cfrc_int',(nb,6)))))
    if not math.isfinite(err_ext+err_int) or max(err_ext,err_int)>limits['force_abs']:
        raise ValueError('spatial RNE arithmetic')
    return dict(external_max_abs=err_ext,internal_max_abs=err_int,contact_slots=len(geom))


def replay_spatial_topology(np,topology,model_copy):
    """Bind receipt arrays to actual CPU/MJX-copy digests, no native reader imports."""
    import hashlib
    if set(topology)!={'geom_bodyid','body_parentid','body_rootid'}:
        raise ValueError('spatial topology inventory')
    rows={r['field']:r for r in model_copy['fields']}
    for k,values in topology.items():
        row=rows[k];dtype=np.dtype(row['dtype'])
        if dtype.kind not in 'iu' or any(type(x) is not int for x in values):
            raise ValueError('spatial topology type')
        a=np.asarray(values,dtype=dtype)
        if list(a.shape)!=row['shape'] or a.tolist()!=values or hashlib.sha256(a.tobytes()).hexdigest()!=row['sha256']:
            raise ValueError('spatial topology digest')
    return True


def read_native_attempt(root,out,auth,c):
    """Independent persisted N1–N5 reader; no JAX/MuJoCo/SGD imports."""
    import numpy as np
    from .native_qualification import (file_bytes,exact_json,require,sha,verify_seeds,storage_check)
    from .fullstate import decode_leaf_packet
    from .source_projection import config_digest,reset_extension_witness
    from .numerical_proposal import lifecycle_fixtures
    res,lim=c['resources'],c['limits']
    cap=res['artifact_bytes']; snapcap=res['snapshot_bytes']
    p=exact_json(file_bytes(out/'producer.json',cap))
    require(type(p) is dict and set(p)=={'authorization','artifacts','optimizer_updates','committed_training_transitions'}
            and p['authorization']==auth and type(p['optimizer_updates']) is int and p['optimizer_updates']==0
            and type(p['committed_training_transitions']) is int and p['committed_training_transitions']==0,'producer identity')
    artifacts=p['artifacts']
    names={'model.json','identity.json','N1.json','N2.json','N3.json','N4_gae.json','operations.jsonl','seed_receipt.json'}
    for phase in ('N4','N5'):
        names.update(phase+x for x in ('_initial.leaf','_frozen.leaf','_continuity.json','_rollout.json','_reset_geometry.json','_behavior.leaf','_behavior.json','_behavior_logits.leaf','_behavior_logits.json'))
    for i in range(8):
        names.update(('N1_%02d_start.leaf'%i,'N1_%02d_pair.json'%i,'N1_%02d_replay.json'%i,'N2_%02d_pair.json'%i))
        names.update('N2_%02d_%s.leaf'%(i,k) for k in ('original','instrumented','original_view','instrumented_view'))
    for i in range(12):
        names.update(('N3_%02d_terminal.leaf'%i,'N3_%02d_precheck.json'%i,'N3_%02d_pair.json'%i,
                      'N3_%02d_contact.json'%i,
                      'N3_%02d_start.leaf'%i,'N3_%02d_successor.leaf'%i,
                      'N3_%02d_start_reset.json'%i,'N3_%02d_successor_reset.json'%i))
    require(set(artifacts)==names,'artifact inventory')
    actual={x.name for x in out.iterdir()}
    require(actual==names|{'attempt.json','dispatch.json','producer.json','worker.log','reader.log','gpu.jsonl'},'unexpected/missing artifacts')
    def raw(name):
        a=artifacts[name]
        require(type(a) is dict and set(a)=={'bytes','sha256'} and type(a['bytes']) is int and
                0<a['bytes']<=(snapcap if name.endswith('.leaf') and not name.endswith(('_behavior.leaf','_behavior_logits.leaf')) else cap),'artifact receipt')
        return read_fullstate(out/name,a['sha256'],a['bytes'])
    def doc(name):return exact_json(raw(name))
    require(doc('seed_receipt.json')==verify_seeds(root,c),'seed reader identity')
    counts=read_operation_ledger(raw('operations.jsonl'))
    model=doc('model.json')
    ident=doc('identity.json')
    require(len(model['rows'])==29 and model['compiled_schema_pass'] is True and ident['model_copy']['match'] is True,'model witness')
    require(config_digest(ident['config'])==c['config_sha256']==ident['config_sha256']
            and ident['projection_sha256']==c['projection_sha256'],'source/config identity')
    require(ident['reset_projection']==reset_extension_witness(c['projection_sha256']),'reset projection identity')
    from .model_binding import collision_source_witness,solver_source_witness,spatial_force_source_witness
    spatial=ident['spatial_force_adapter']
    require({k:v for k,v in spatial.items() if k!='topology'}==spatial_force_source_witness(root,c),'spatial adapter identity')
    replay_spatial_topology(np,spatial['topology'],ident['model_copy'])
    replay_pose_model_binding(np,model,ident['model_copy'])
    scope=model['reset_geometry']['collision_pose']
    require(scope.get('support_mode')=='LF0_BILATERAL_SOLE_DEPTH_V1' and scope.get('support_min_depth')==lim['contact_distance'],'R12 support projection scope')
    independent_r13_scope(np,model,scope)
    solver=ident['solver_adapter'];solver_source=solver_source_witness(root,c)
    require(all(solver.get(k)==v for k,v in solver_source.items()) and solver['mode']=='LF0_CPU_STYLE_NEWTON_SEARCH_V1'
            and solver['process_local'] is True and solver['nv']==35 and solver['iterations']==3
            and solver['ls_iterations']==5 and solver['cone']==0 and solver['solver']==2,'solver adapter identity')
    adapter=ident['collision_adapter']
    source=collision_source_witness(root,c)
    require(all(adapter.get(k)==v for k,v in source.items()) and adapter['mode']=='LF0_CPU_PLANE_BOX_ZERO_MARGIN_V1'
            and adapter['process_local'] is True and adapter['static_slots_per_pair']==4,'contact adapter identity')
    expected_pairs={(model['geom_ids']['floor'],model['geom_ids'][k]) for k in ('left_foot','right_foot')}
    require(len(adapter['pairs'])==2 and {tuple(x['geom']) for x in adapter['pairs']}==expected_pairs
            and all(x['dim']==3 and x['margin']==x['gap']==0. for x in adapter['pairs']),'contact adapter pair scope')
    terms=tuple('reward/'+k for k in ident['config']['reward_config']['scales'])
    require(set(terms)==set(ident['reward_terms']),'reward term inventory')
    n1=doc('N1.json')
    require(len(n1)==8,'N1 coverage')
    for i,row in enumerate(n1):
        require(row['index']==i and row['seed']==c['seeds']['N1'][i] and row['fixture_scale']==((1.,.5,1.5)[i] if i<3 else None),'N1 fixture identity')
        require(doc('N1_%02d_pair.json'%i)==row,'N1 per-fixture evidence')
        require(row['acceleration_report']==reset_acceleration_report(np,row['cpu'],row['device'],lim),'N1 acceleration report replay')
        require(row['contact_valid'] is True and row['observation_shapes']==[[103],[216]],'N1 reset validity')
        replay=replay_reset_pair(np,row['cpu'],row['device'],model,lim)
        replay['reset_geometry']=replay_reset_geometry(np,row['reset_geometry'],row['device']['qpos'],model,lim)
        require(doc('N1_%02d_replay.json'%i)==replay,'N1 independent replay receipt')
        require(row['start_packet']=='N1_%02d_start.leaf'%i,'N1 start packet name')
        _,start=decode_leaf_packet(np,raw(row['start_packet']))
        for k in ('qpos','qvel','ctrl','act','time','qacc_warmstart','qacc','qacc_smooth','efc_J','efc_force','qfrc_constraint'):
            a=start['.'+k]
            require(np.array_equal(a,np.asarray(row['device'][k],dtype=a.dtype)),'N1 actual start '+k)
        for contact in row['device']['contacts']:
            irow=contact['id']
            for key,field in (('geom','geom'),('distance','dist'),('point','pos'),('frame','frame'),('friction','friction'),('margin','includemargin'),('solref','solref'),('solimp','solimp')):
                a=start['.contact.'+field][irow]
                require(np.array_equal(a,np.asarray(contact[key],dtype=a.dtype)),'N1 actual contact '+key)
        active=np.flatnonzero(start['.contact.dist']<start['.contact.includemargin']).tolist()
        require(active==[x['id'] for x in row['device']['contacts']],'N1 active slot coverage')
        feet=model['reset_geometry']['ids'][1:]
        replay_reset_geometry(np,row['reset_geometry'],start['.qpos'],model,lim,
                              centers=start['.geom_xpos'][feet],rotations=start['.geom_xmat'][feet],
                              self_centers=start['.geom_xpos'][model['reset_geometry']['collision_pose']['ids']],
                              self_rotations=start['.geom_xmat'][model['reset_geometry']['collision_pose']['ids']])
        replay_reset_velocity(np,row['reset_geometry'],start['.qvel'])
        q=np.asarray(row['reset_geometry']['sampled_qpos'],dtype=np.float32)
        v=np.asarray(row['reset_geometry']['sampled_qvel'],dtype=np.float32)
        neutral=np.asarray(model['neutral'],dtype=np.float32)
        scale=row['fixture_scale']
        if scale is not None:
            require(np.array_equal(q[:7],neutral[:7]) and np.array_equal(q[7:],neutral[7:]*np.float32(scale)) and not np.any(v),'deterministic reset state')
        else:
            lo=np.minimum(neutral[7:]*np.float32(.5),neutral[7:]*np.float32(1.5))
            hi=np.maximum(neutral[7:]*np.float32(.5),neutral[7:]*np.float32(1.5))
            require(np.all(q[7:]>=lo) and np.all(q[7:]<=hi) and np.all(np.abs(v[:6])<=.5) and not np.any(v[6:]),'source reset envelope')
        require(row['device']['time']==0,'N1 reset time')
    n2=doc('N2.json')
    require(len(n2)==8,'N2 coverage')
    peak_euler=0.; peak_force=0.
    def pair_compare(a,b):
        h1,x=decode_leaf_packet(np,raw(a));h2,y=decode_leaf_packet(np,raw(b))
        require(h1['structure_sha256']==h2['structure_sha256'] and tuple(x)==tuple(y),'Euler static structure')
        peak=0.
        for k in x:
            v,w=x[k],y[k]
            require(v.shape==w.shape and v.dtype==w.dtype,'Euler leaf schema')
            if v.dtype.kind in 'fc':
                e=float(np.max(np.abs(v.astype(np.complex128 if v.dtype.kind=='c' else np.float64)-w.astype(np.complex128 if v.dtype.kind=='c' else np.float64)))) if v.size else 0.
                require(math.isfinite(e) and e<=lim['euler_abs'],'Euler numeric parity')
                peak=max(peak,e)
            else:require(np.array_equal(v,w),'Euler discrete parity')
        return peak
    for i,row in enumerate(n2):
        require(doc('N2_%02d_pair.json'%i)==row,'N2 per-fixture evidence')
        names2={k:'N2_%02d_%s.leaf'%(i,k) for k in ('original','instrumented','original_view','instrumented_view')}
        require(row['index']==i and row['packets']==names2 and row['start_packet']==n1[i]['start_packet']
                and row['execution_context']=='LF0_MATCHED_SCAN_EULER_V1','N2 packet identity')
        _,source_arrays=decode_leaf_packet(np,raw(row['start_packet']))
        replay_euler_metadata(np,source_arrays,[decode_leaf_packet(np,raw(name))[1] for name in names2.values()])
        expected_action=[(0.,.25,-.25)[i%4]]*29 if i%4!=3 else [.25 if j%2==0 else -.25 for j in range(29)]
        require(row['action']==expected_action,'N2 action manifest')
        replay_target(np,row['action'],row['target'],model,lim)
        for a,b in (('original','instrumented'),('original_view','instrumented_view')):
            peak_euler=max(peak_euler,pair_compare(names2[a],names2[b]))
        for key in ('original','instrumented'):
            _,endpoint=decode_leaf_packet(np,raw(names2[key]))
            _,view=decode_leaf_packet(np,raw(names2[key+'_view']))
            report=replay_spatial_force(np,endpoint,view,model,spatial['topology'],lim)
            peak_force=max(peak_force,report['external_max_abs'],report['internal_max_abs'])
        replay_substeps(row['substeps'])
        trace=row['substeps']['trace']
        require(all(x==row['target'] for x in trace['ctrl']),'N2 actual target')
        require(trace['qpos'][0]==n1[i]['device']['qpos'][7:] and trace['qvel'][0]==n1[i]['device']['qvel'][6:],'N2 start physical identity')
        for t in range(10):peak_force=max(peak_force,replay_physical_sample(np,{k:v[t] for k,v in trace.items()},model,lim))
    n3=doc('N3.json')
    require(len(n3)==12,'N3 coverage')
    n3resets=12
    for i,row in enumerate(n3):
        require(doc('N3_%02d_pair.json'%i)==row,'N3 per-fixture evidence')
        packet='N3_%02d_terminal.leaf'%i
        require(doc('N3_%02d_precheck.json'%i)==dict(fixture=row['fixture'],seed=row['seed'],actual_done=row['actual_done'],done=row['done'],timeout=row['timeout'],contact_valid=True,substeps_finite=True,substeps=10,terminal_packet=packet),'N3 precheck identity')
        _,terminal=decode_leaf_packet(np,raw(packet))
        for k in ('qpos','ctrl','time'):
            a=terminal['.'+k]
            require(np.array_equal(a,np.asarray(row['terminal'][k],dtype=a.dtype)),'N3 terminal packet '+k)
        evidence=doc('N3_%02d_contact.json'%i)
        replay_view_qpos(np,terminal['.qpos'],np.asarray(evidence['lf0_contact_detail']['qpos'],dtype=terminal['.qpos'].dtype),lim)
        for key in ('qvel','ctrl','time'):
            a=terminal['.'+key]
            require(np.array_equal(a,np.asarray(evidence['lf0_contact_detail'][key],dtype=a.dtype)),'N3 same-state contact '+key)
        require(evidence['lf0_reward_raw']==row['raw_terms'],'N3 contact reward identity')
        require('approach_proof' in evidence['lf0_contact_detail'] and 'approach_count' in evidence['lf0_contact_detail'],'R11 N3 raw contact schema')
        replay_slip(np,evidence,model,lim)
        require(row['fixture']==lifecycle_fixtures()[i] and row['seed']==c['seeds']['N3'][i],'N3 fixture identity')
        fresh=replay_lifecycle_fixture(row,c['stage'],c['tier'],terms,lim)['fresh_reset']
        n3resets+=int(fresh)
        for label,meta,w in (('start','before',row['reset_geometry']),('successor','successor',row['successor_reset_geometry'])):
            _,reset=decode_leaf_packet(np,raw('N3_%02d_%s.leaf'%(i,label)))
            require(np.array_equal(reset['.qpos'],np.asarray(row[meta]['qpos'],dtype=reset['.qpos'].dtype)),'N3 reset packet identity')
            diagnostic=doc('N3_%02d_%s_reset.json'%(i,label))
            if label=='start' or fresh:
                feet=model['reset_geometry']['ids'][1:]
                replay_reset_geometry(np,w,reset['.qpos'],model,lim,centers=reset['.geom_xpos'][feet],rotations=reset['.geom_xmat'][feet],
                    self_centers=reset['.geom_xpos'][model['reset_geometry']['collision_pose']['ids']],
                    self_rotations=reset['.geom_xmat'][model['reset_geometry']['collision_pose']['ids']])
                replay_reset_diagnostic(np,diagnostic,reset,w,model,lim)
            else:require(w is None and diagnostic is None,'N3 live reset witness')
        replay_target(np,row['action'],row['terminal']['ctrl'],model,lim)
        replay_raw_reward(row['raw_terms'],row['reward_terms'],ident['config']['reward_config']['scales'],lim)
    require(counts['N3']['resets']==n3resets,'N3 reset count')
    results={}
    for phase,lanes in (('N4',16),('N5',8192)):
        initial=phase+'_initial.leaf'; frozen=phase+'_frozen.leaf'
        header,arrays=decode_leaf_packet(np,raw(initial))
        def env_leaf(suffix):
            found=[a for k,a in arrays.items() if k.startswith("['environment']") and k.endswith(suffix)]
            require(len(found)==1,'initial reset leaf '+suffix)
            return found[0]
        w={k:env_leaf("['lf0_reset_geometry']['"+k+"']") for k in ('sampled_qpos','before_clearance','delta_z','after_clearance','centers','rotations','load_bw','valid','sampled_qvel','pose_qpos','pose_index','pose_valid','pose_gaps','pose_centers','pose_rotations','pose_actual_centers','pose_actual_rotations','pose_actual_gaps','pose_actual_valid','pose_support_margin','pose_actual_support_margin')}
        feet=model['reset_geometry']['ids'][1:]
        reset_report=replay_reset_geometry(np,w,env_leaf('.data.qpos'),model,lim,
            centers=env_leaf('.data.geom_xpos')[:,feet],rotations=env_leaf('.data.geom_xmat')[:,feet],
            self_centers=env_leaf('.data.geom_xpos')[:,model['reset_geometry']['collision_pose']['ids']],
            self_rotations=env_leaf('.data.geom_xmat')[:,model['reset_geometry']['collision_pose']['ids']])
        require(reset_report['resets']==lanes,'initial reset geometry coverage')
        results[phase+'_initial_load']=replay_initial_reset_loads(np,env_leaf('.data.contact.geom'),env_leaf('.data.contact.dist'),
            env_leaf('.data.contact.includemargin'),env_leaf('.data.efc_force'),env_leaf('.data.efc_type'),w['load_bw'],model,lim)
        replay_reset_velocity(np,w,env_leaf('.data.qvel'))
        results[phase+'_initial_distribution']=reset_distribution_summary(np,w['sampled_qpos'][:,7:],w['pose_qpos'][:,7:],w['pose_index'],model['neutral'][7:])
        _,bp=decode_leaf_packet(np,raw(phase+'_behavior.leaf'))
        packet={k[2:-2]:v for k,v in bp.items() if k.startswith("['") and k.endswith("']")}
        behavior=replay_behavior_packet(np,arrays,packet,lanes,32,lim)
        recorded=doc(phase+'_behavior.json')
        require(behavior['pass'] is True and recorded['pass'] is True and recorded['rows']==behavior['rows']
                and recorded['invalid_flat_ids']==behavior['invalid_flat_ids']==[],'R13 independent behavior identity')
        for key in ('stacked','matched'):
            require(recorded[key]==behavior[key],'native behavior replay summary')
        require(abs(recorded['independent']['max_error']-behavior['independent']['max_error'])<=lim['euler_abs'],'independent behavior summary')
        require(np.array_equal(packet['obs'][:,0],env_leaf(".obs['state']")),'initial behavior observation binding')
        results[phase+'_behavior']=behavior
        _,lp=decode_leaf_packet(np,raw(phase+'_behavior_logits.leaf'))
        logit_packet={k[2:-2]:v for k,v in lp.items() if k.startswith("['") and k.endswith("']")}
        diagnostic=replay_behavior_logits(np,packet,logit_packet,lanes,32)
        require(diagnostic==doc(phase+'_behavior_logits.json') and all(diagnostic[k]['nonfinite_rows']==0 for k in ('delivered','stacked','matched')),'R15 actual logits diagnostic identity')
        results[phase+'_behavior_logits']=diagnostic
        del lp,logit_packet
        h2,fa=decode_leaf_packet(np,raw(frozen))
        expected={k for k in arrays if any(k.startswith("['"+p+"']") for p in ('params','optimizer','normalizer','sgd_key','env_steps','optimizer_updates','rollouts'))}
        require(set(fa)==expected and all(arrays[k].dtype==fa[k].dtype and arrays[k].shape==fa[k].shape
                and arrays[k].tobytes()==fa[k].tobytes() for k in fa),'frozen learning state')
        for k in ('env_steps','optimizer_updates','rollouts'):
            a=arrays["['"+k+"']"]
            require(a.shape==() and a.dtype.kind in 'iu' and int(a)==0,'zero counter')
        continuity=doc(phase+'_continuity.json')
        require(continuity['device_exact'] is True and continuity['before']==continuity['after']==artifacts[frozen]['sha256']
                and continuity['optimizer_updates']==continuity['committed_training_transitions']==0
                and continuity['initial_snapshot']==dict(block=0,env_steps=0,optimizer_updates=0,**artifacts[initial]),'fullstate continuity receipt')
        leaves=continuity['device_leaves']
        require(len(leaves)==len(header['leaves']) and all(x['path']==y['path'] and x['shape']==y['shape']
                and x['dtype']==str(np.dtype(y['dtype'])) and x['exact'] is True and x['max_abs_error']==0
                for x,y in zip(leaves,header['leaves'])),'device leaf inventory')
        path=out/(phase+'_rollout.json');rec=artifacts[path.name]
        if phase=='N4':
            report=read_rollout_evidence(path,rec,stage=c['stage'],tier=c['tier'],lanes=lanes,unroll=32,max_bytes=cap,
                    expected_terms=terms,reward_tolerance=lim['reward_abs'],model_rows=model['rows'])
            require(report['reward_comparison_pass'] is True and report['peak_action_error']<=lim['action_abs']
                    and report['peak_range_error']<=lim['range_abs'],'raw rollout error')
            rows=doc(path.name)
            for row in rows:
                i,t=row['lane'],row['index']
                for key,value in (('obs',row['observation']['state']),('raw',row['policy_extras']['raw_action']),('action',row['action']),('delivered',row['policy_extras']['log_prob'])):
                    require(np.array_equal(packet[key][i,t],np.asarray(value,dtype=np.float32)),'N4 behavior raw row '+key)
                ex=row['extras'];trace=ex['lf0_substeps']['trace']
                replay_target(np,row['action'],ex['lf0_target'],model,lim)
                replay_raw_reward(ex['lf0_reward_raw'],ex['lf0_reward_scaled_terms'],ident['config']['reward_config']['scales'],lim)
                require('approach_proof' in ex['lf0_contact_detail'] and 'approach_count' in ex['lf0_contact_detail'] and all(k in ex for k in ('lf0_contact_active_count','lf0_contact_proof_count','lf0_contact_approach_count')),'R11 raw contact schema')
                replay_slip(np,ex,model,lim)
                if ex['lf0_closed']:
                    witness=ex['lf0_reset_pose_witness']
                    replay_reset_geometry(np,witness,ex['lf0_successor_qpos'],model,lim)
                    replay_reset_velocity(np,witness,ex['lf0_successor_qvel'])
                    if (witness['sampled_qpos'][7:]!=ex['lf0_reset_sampled_joints'] or witness['pose_qpos'][7:]!=ex['lf0_reset_effective_joints']
                        or witness['pose_index']!=ex['lf0_reset_pose_index'] or witness['pose_actual_gaps']!=ex['lf0_reset_pose_gaps']
                        or witness['pose_actual_support_margin']!=ex['lf0_reset_support_margin']):
                        raise ValueError('N4 raw fresh pose identity')
                for t in range(10):peak_force=max(peak_force,replay_physical_sample(np,{k:v[t] for k,v in trace.items()},model,lim))
                peak_force=max(peak_force,replay_physical_sample(np,ex['lf0_physical'],model,lim))
            gae=read_gae_evidence(out/'N4_gae.json',artifacts['N4_gae.json'],lanes=16,unroll=32,
                                   selected_lanes=tuple(range(16)),max_bytes=cap,tolerance=lim['gae_abs'])
            require(gae['comparison_pass'] is True,'GAE replay')
            net=replay_network_rows(np,arrays,rows,doc('N4_gae.json'))
            require(net['rows']==512 and net['gae_lanes']==16 and net['logprob_max_error']<=lim['logprob_abs']
                    and net['critic_max_error']<=lim['critic_abs'],'independent network replay')
            results['network']=net
            closed=np.asarray([r['extras']['lf0_closed'] for r in rows],dtype=bool).reshape(lanes,32)
            replay_raw_fresh_reset_records(rows,doc(phase+'_reset_geometry.json'),lanes,32)
            del rows
        else:
            report=read_compact_evidence(path,rec,stage=c['stage'],tier=c['tier'],lanes=lanes,unroll=32,max_bytes=cap)
            compact=doc(path.name)
            closed=np.asarray([r['meta']['lf0_closed'] for r in compact],dtype=bool).T
            for t,row in enumerate(compact):
                require(np.array_equal(packet['obs'][:,t,9:12],np.asarray(row['command'],dtype=np.float32)),'N5 behavior command binding')
            del compact
        fresh=doc(phase+'_reset_geometry.json')
        require(replay_fresh_reset_geometry(np,fresh,closed,lim,model)==report['fresh_resets'],'fresh reset geometry reconciliation')
        sa=np.asarray([x for r in fresh for x in r['sampled_joints']],dtype=np.float32).reshape(-1,29)
        ea=np.asarray([x for r in fresh for x in r['effective_joints']],dtype=np.float32).reshape(-1,29)
        ix=np.asarray([x for r in fresh for x in r['pose_index']],dtype=np.int32)
        results[phase+'_fresh_distribution']=reset_distribution_summary(np,sa,ea,ix,model['neutral'][7:])
        del packet,bp,fresh
        a=counts[phase]
        require(a['control_transitions']==report['rows'] and a['resets']==report['initial_resets']+report['fresh_resets']
                and a['integrations']==report['physics_integrations'] and a['forwards']==report['logical_forwards'],'rollout count reconciliation')
        results[phase]=dict(rows=report['rows'],resets=a['resets'])
        del arrays,fa,header,h2,report
    gpu_raw=file_bytes(out/'gpu.jsonl',cap)
    require(gpu_raw.endswith(b'\n'),'GPU log partial')
    gpu=[exact_json(l) for l in gpu_raw.splitlines()]
    require(len(gpu)>=2 and all(x['uuid']==res['gpu_uuid'] and x['total_mib']==res['gpu_total_mib']
            and type(x['used_mib']) is int and 0<=x['used_mib']<res['gpu_used_mib_exclusive'] for x in gpu)
            and all(0<=a['elapsed']<b['elapsed'] and b['elapsed']-a['elapsed']<=res['sample_interval_seconds']+6
                    for a,b in zip(gpu,gpu[1:])),'GPU sampling evidence')
    log=file_bytes(out/'worker.log',res['log_bytes'])
    require(log.count(b'LF0_PRODUCER_COMPLETE_ZERO_SGD')==1,'worker completion log')
    storage_check(out,res)
    return dict(status='LF0_NATIVE_TECHNICAL_EVIDENCE_REPLAYED',counts=counts,results=results,
                euler_max_abs_error=peak_euler,force_max_abs_error=peak_force,
                gpu_sampled_peak_mib=max(x['used_mib'] for x in gpu),optimizer_updates=0,
                committed_training_transitions=0,lf1_authorized=False,actual_next=None)


def replay_target(np,action,target,model,limits):
    a=np.asarray(action,dtype=np.float32);actual=np.asarray(target,dtype=np.float32)
    neutral=np.asarray(model['neutral'][7:],dtype=np.float32)
    ranges=np.asarray([r['control_range'] for r in model['rows']],dtype=np.float32)
    if a.shape!=(29,) or actual.shape!=(29,) or not np.isfinite(a).all() or not np.isfinite(actual).all() or np.any(np.abs(a)>1):
        raise ValueError('action target schema')
    lo=np.maximum(ranges[:,0],neutral-np.float32(.5));hi=np.minimum(ranges[:,1],neutral+np.float32(.5))
    w=np.abs(a)
    expected=(np.float32(1)-w)*neutral+w*np.where(a>=0,hi,lo)
    if np.any(actual<lo) or np.any(actual>hi) or np.max(np.abs(actual-expected))>limits['action_abs']:
        raise ValueError('independent residual target')
    return float(np.max(np.abs(actual-expected)))


def replay_raw_reward(raw,scaled,scales,limits):
    if type(raw) is not dict or set(raw)!=set(scales) or set(scaled)!={'reward/'+k for k in scales}:
        raise ValueError('raw reward inventory')
    for k,v in raw.items():
        a,b=scales[k],scaled['reward/'+k]
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in (v,a,b)) or abs(v*a-b)>limits['reward_abs']:
            raise ValueError('raw/scaled reward '+k)
        if k in ('collision','termination') and v not in (0,1):
            raise ValueError('raw binary reward '+k)


def replay_slip(np,ex,model,limits):
    """Independent same-state support/slip replay; never trust a PASS flag alone.

    Recompute zero-multiplier residual from actual endpoint J/qacc/aref.
    Negative or missing evidence cannot be relabeled as unloading. No change
    to reset feasibility or scientific support gates.
    """
    w=ex['lf0_contact_detail']; physical=ex['lf0_physical']
    def arr(k,shape=None):
        a=np.asarray(w[k])
        if a.dtype.kind not in 'fiu' or (shape is not None and a.shape!=shape) or not np.isfinite(a).all():
            raise ValueError('slip raw '+k)
        return a.astype(np.float64)
    geom=np.asarray(physical['contact_geom']);dist=np.asarray(physical['contact_dist']);margin=np.asarray(physical['contact_margin'])
    count=len(geom);ids=model['geom_ids']
    if geom.shape!=(count,2) or geom.dtype.kind not in 'iu' or np.any(geom<0) or np.any(geom>=model['geom_count']):
        raise ValueError('slip geometry IDs')
    for k,v in (('geom',geom),('dist',dist),('margin',margin)):
        if not np.array_equal(arr(k,v.shape),v):raise ValueError('slip same-state '+k)
    if dist.shape!=(count,) or margin.shape!=(count,) or not np.isfinite(dist).all() or not np.isfinite(margin).all():
        raise ValueError('slip geometry')
    q=arr('qpos',(36,));v=arr('qvel',(35,));ctrl=arr('ctrl',(29,));arr('time',())
    for k,x in (('qpos',q[7:]),('qvel',v[6:]),('ctrl',ctrl)):
        if not np.array_equal(x,np.asarray(physical[k],dtype=np.float64)):raise ValueError('slip physical '+k)
    active=np.asarray(w['active']);proof=np.asarray(w['proof'])
    approach=np.asarray(w.get('approach_proof',np.zeros_like(active)))
    if any(x.shape!=(2,count) or x.dtype.kind!='b' for x in (active,proof,approach)):
        raise ValueError('slip mask schema')
    load=arr('load',(2,count));f,s,n=(arr(k,(2,count,3)) for k in ('foot_velocity','surface_velocity','normal'))
    addresses=np.asarray(w['efc_address']);dims=np.asarray(w['dim']);efc=arr('efc_force')
    if (addresses.shape!=(count,) or dims.shape!=(count,) or addresses.dtype.kind not in 'iu'
            or dims.dtype.kind not in 'iu' or efc.ndim!=1):
        raise ValueError('slip row schema')
    types=np.asarray(w['efc_type'])
    if types.shape!=efc.shape or types.dtype.kind not in 'iu':raise ValueError('slip constraint type inventory')
    frame=arr('frame',(count,3,3));arr('point',(count,3))
    J=arr('pyramid_J',(count,4,35));aref=arr('pyramid_aref',(count,4));acc=arr('qacc',(35,))
    residual=arr('pyramid_residual',(count,4));velocity=arr('pyramid_velocity',(count,4))
    normal_v=arr('normal_velocity',(2,count));row_mean=arr('row_mean_velocity',(count,))
    mean_bound=np.sum(np.abs(velocity),axis=-1)*4*np.finfo(np.float32).eps
    if np.any(np.abs(np.mean(velocity,axis=-1)-row_mean)>mean_bound):raise ValueError('slip row mean arithmetic')
    if w['valid'] is not True or type(w['reset_valid']) is not bool:raise ValueError('slip validity')
    bw=float(arr('body_weight',()))
    if bw<=0 or abs(bw-model['mass']*abs(model['gravity'][2]))>limits['force_abs']:
        raise ValueError('slip body weight')
    # Standard Float32 dot-product forward error bound (not a new physics
    # tolerance): independent sign checks below still use exact zero.
    eps=np.finfo(np.float32).eps
    def dot_check(j,x,offset,observed):
        exact=j@x-offset
        bound=(j.__abs__()@np.abs(x)+np.abs(offset))*(2*(j.shape[1]+2)*eps)
        if np.any(np.abs(exact-observed)>bound):raise ValueError('slip row arithmetic')
        return exact
    used=set()
    for a,d in zip(addresses,dims):
        a,d=int(a),int(d)
        if d not in (1,3,4,6):raise ValueError('slip contact dimension')
        count_rows=1 if d==1 else 2*(d-1)
        if 0<=a and a+count_rows<=len(efc):
            indices=set(range(a,a+count_rows))
            if used&indices:raise ValueError('slip overlapping rows')
            used|=indices
    costs=[];loads=[];states=[];counts=[];proof_counts=[];approach_counts=[]
    for i,foot in enumerate(('left_foot','right_foot')):
        expected=np.asarray([d<m and tuple(sorted(map(int,g)))==tuple(sorted((ids[foot],ids['floor']))) for g,d,m in zip(geom,dist,margin)])
        if not np.array_equal(active[i],expected):raise ValueError('slip contact inventory')
        weights=[];speeds=[];proven=[];approaching=[]
        for j in range(count):
            if not expected[j]:
                if load[i,j]!=0 or proof[i,j] or approach[i,j]:raise ValueError('inactive load/proof')
                continue
            a=int(addresses[j])
            if dims[j]!=3 or a<0 or a+4>len(efc):raise ValueError('slip solver row')
            rows=efc[a:a+4];weight=float(np.sum(rows))
            norm=float(np.linalg.norm(n[i,j]));sign=1 if geom[j,0]==ids['floor'] else -1
            if (np.any(types[a:a+4]!=6) or np.any(rows<0) or load[i,j]<0 or (weight>0)!=(load[i,j]>0)
                    or abs(weight-load[i,j])>limits['force_abs'] or abs(norm-1)>1e-4
                    or not np.array_equal(n[i,j],frame[j,0]) or sign*frame[j,0,2]<=.99
                    or np.max(np.abs(frame[j]@frame[j].T-np.eye(3)))>=1e-4):
                raise ValueError('slip solver load/normal')
            unit=n[i,j]/norm;rel=f[i,j]-s[i,j]
            normal=float(sign*np.dot(rel,n[i,j]))
            if abs(normal-normal_v[i,j])>limits['contact_tangent']:raise ValueError('slip normal velocity')
            rr=dot_check(J[j],acc,aref[j],residual[j])
            rv=dot_check(J[j],v,np.zeros(4),velocity[j])
            if abs(float(np.mean(rv))-normal)>limits['contact_tangent']:raise ValueError('slip row/point velocity')
            # Exact zero force and independently verified nonnegative signs.
            raw_proof=bool(np.all(rows==0) and np.all(residual[j]>=0) and row_mean[j]>=0 and normal_v[i,j]>=0)
            if bool(proof[i,j])!=raw_proof:raise ValueError('slip unloaded proof identity')
            raw_approach=bool(np.all(rows==0) and np.all(residual[j]>=0) and row_mean[j]<0 and normal_v[i,j]<0)
            if bool(approach[i,j])!=raw_approach:raise ValueError('slip approaching proof identity')
            proven.append(raw_proof and bool(np.all(rr>=0)) and float(np.mean(rv))>=0 and normal>=0)
            approaching.append(raw_approach and bool(np.all(rr>=0)) and float(np.mean(rv))<0 and normal<0)
            weights.append(weight);speeds.append(float(np.linalg.norm(rel-np.dot(rel,unit)*unit)))
        total=sum(weights)
        if weights and total==0 and not all(a or b for a,b in zip(proven,approaching)):raise ValueError('unproven unloaded slip')
        states.append(0 if not weights else 1 if total>0 else 4 if any(approaching) else 2)
        counts.append(len(weights));proof_counts.append(int(np.sum(proof[i])));approach_counts.append(int(np.sum(approach[i])))
        costs.append(sum(a*b for a,b in zip(weights,speeds))/total if total else 0.)
        loads.append(total/bw)
    for k,expected in (('contact_state',states),('active_count',counts),('proof_count',proof_counts)):
        a=w[k]
        if type(a) is not list or any(type(x) is not int for x in a) or a!=expected:
            raise ValueError('slip classification '+k)
    for k,values in (('min_normal_velocity',normal_v),('min_row_velocity',np.broadcast_to(row_mean,(2,count))),
                     ('min_residual',np.broadcast_to(np.min(residual,axis=-1),(2,count)))):
        expected=np.array([float(np.min(values[i,active[i]])) if np.any(active[i]) else 0. for i in range(2)])
        actual=arr(k,(2,))
        # These compact minima are diagnostics, not alternate gate tolerances.
        if not np.all(np.abs(expected-actual)<=np.maximum(np.abs(expected),1.)*8*np.finfo(np.float32).eps):
            raise ValueError('slip diagnostic minimum '+k)
    if w['reset_valid']!=(2 not in states and 4 not in states):raise ValueError('slip strict reset identity')
    if 'approach_count' in w or 4 in states:
        a=w.get('approach_count')
        if type(a) is not list or any(type(x) is not int for x in a) or a!=approach_counts:raise ValueError('slip approaching count')
    for k,a in (('lf0_contact_active_count',counts),('lf0_contact_proof_count',proof_counts),('lf0_contact_approach_count',approach_counts)):
        if k in ex and ex[k]!=a:raise ValueError('slip compact certificate identity '+k)
    if 'lf0_contact_state' in ex and ex['lf0_contact_state']!=states:raise ValueError('slip compact class identity')
    for actual in (w['slip_by_foot'],ex['lf0_slip_by_foot']):
        if len(actual)!=2 or any(not math.isfinite(a) or abs(a-b)>limits['contact_tangent'] for a,b in zip(actual,costs)):
            raise ValueError('slip aggregation')
    for actual in (w['load_bw'],ex['lf0_load_bw']):
        if len(actual)!=2 or any(not math.isfinite(a) or abs(a-b)>limits['contact_load_bw'] or (a>0)!=(k==1) for a,b,k in zip(actual,loads,states)):
            raise ValueError('slip load aggregation')
    for actual in (w['slip'],ex['lf0_reward_raw']['feet_slip']):
        if not math.isfinite(actual) or abs(sum(costs)-actual)>limits['contact_tangent']:
            raise ValueError('slip reward binding')
    return dict(slip_by_foot=costs,load_bw=loads,contact_state=states)


def validate_scientific_limits(limits):
    """Strict prospective LF1–LF3 gate schema, distinct from LF0 technical GO."""
    keys={'max_no_support_ticks','max_slip_distance_per_foot_m','max_target_rate_rad_s',
          'min_touchdowns_per_foot','min_single_support_ticks','min_double_support_ticks'}
    if type(limits) is not dict or set(limits)!={'stand','motion','retention_max_quality_drop_count',
          'retention_max_gait_drop_count','stagnation_min_quality_gain_count','sustained_tracking_window',
          'max_settle_ticks','min_gait_quality_trials','min_complete_trials','min_consecutive_rounds'}:
        raise ValueError('scientific contract schema')
    if any(type(limits[k]) is not int or limits[k]!=v for k,v in (('sustained_tracking_window',10),('min_gait_quality_trials',29),('min_complete_trials',31),('min_consecutive_rounds',2))):
        raise ValueError('frozen screen gates')
    for name in ('stand','motion'):
        row=limits[name]
        if type(row) is not dict or set(row)!=keys:raise ValueError('gait profile')
        for k,v in row.items():
            if k.endswith('_ticks') or k=='min_touchdowns_per_foot':
                if type(v) is not int or not 0<=v<=500:raise ValueError('gait count')
            elif type(v) not in (int,float) or not math.isfinite(v) or v<0:raise ValueError('gait scalar')
    if limits['stand']['min_touchdowns_per_foot']!=0 or limits['stand']['min_single_support_ticks']!=0 or limits['motion']['min_touchdowns_per_foot']<=0 or limits['motion']['min_single_support_ticks']<=0:
        raise ValueError('stand/motion distinction')
    for k in ('retention_max_quality_drop_count','retention_max_gait_drop_count'):
        if type(limits[k]) is not int or not 0<=limits[k]<=32:raise ValueError('retention threshold')
    if type(limits['stagnation_min_quality_gain_count']) is not int or not 1<=limits['stagnation_min_quality_gain_count']<=32 or type(limits['max_settle_ticks']) is not int or not 0<=limits['max_settle_ticks']<=165:
        raise ValueError('stagnation/settling threshold')
    return limits


def scientific_stage_screen(stage,tier,seeds,steady,transitions,gait,limits):
    """Recompute all gates from trial rows; never issue progression authority.

    Steady/transition raw native attribution remains a separate future binding.
    """
    from .foundation_contract import tracking_ok,transition_numerator
    validate_scientific_limits(limits)
    seeds=tuple(seeds)
    result=integrated_screen(stage,tier,seeds,steady,transitions,gait)
    quality={};gait_quality={};settling={}
    for command in cells(stage,tier):
        profile=limits['stand' if command==(0,0,0) else 'motion']
        nq=ng=0
        for seed in seeds:
            key=(command,seed)
            if key not in steady:continue
            status,hard,n=steady_trial(command,steady[key])
            if status!='complete' or hard or n<36:continue
            nq+=1
            if key not in result['gait']:continue
            g=result['gait'][key];a,b,c,d=g['support_ticks']
            if (a<=profile['max_no_support_ticks'] and b+c>=profile['min_single_support_ticks']
                and d>=profile['min_double_support_ticks'] and min(g['touchdowns'])>=profile['min_touchdowns_per_foot']
                and max(g['loaded_slip_distance'])<=profile['max_slip_distance_per_foot_m']
                and g['target_rate_rms']<=profile['max_target_rate_rad_s']):
                ng+=1
        quality[command]=nq;gait_quality[command]=ng
    # First sustained tracking/safety window, not an isolated first entry.
    for case in transition_cases(stage,tier):
        good_trials=0
        for seed in seeds:
            key=(case,seed)
            if key not in transitions:continue
            rows=transitions[key]; trial=result['transition'][key]
            if trial['status']!='complete' or trial['hard'] or min(trial['strict_windows'])<9:continue
            entries=[]
            for start,end,command in ((125,300,case[1]),(325,500,case[2])):
                good=[]
                for t in range(start,end):
                    row=rows[t]
                    good.append(row[3] and row[4] and not any(row[5:11]) and row[11] and row[12]<=15
                                and row[1]==transition_numerator(case,t) and tracking_ok(command,row[2]))
                n=limits['sustained_tracking_window']
                first=next((i for i in range(len(good)-n+1) if all(good[i:i+n])),None)
                entries.append(first)
            if all(x is not None and x<=limits['max_settle_ticks'] for x in entries):good_trials+=1
        settling[case]=good_trials
    complete_valid=(not result['transition_missing'] and result['gait_missing']==0
                    and all(len(steady.get((c,s),()))>0 for c in cells(stage,tier) for s in seeds)
                    and all('INVALID_OR_CENSORED' not in x for x in result['steady']['reasons'].values())
                    and not any(t['status'] in ('invalid','censored') for t in result['transition'].values()))
    passed=(complete_valid and result['steady']['screen_pass'] and result['mirror_screen_proposed']
            and all(v['screen_pass'] for v in result['transition_screen_proposed'].values())
            and all(v>=29 for v in gait_quality.values()) and all(v>=29 for v in settling.values()))
    return dict(technical_inventory_valid=complete_valid,screen_pass=passed,quality=quality,gait_quality=gait_quality,
                sustained_settling_quality=settling,actual_next=None,numerical_approved=False)


def scientific_retention(previous,current,limits):
    """Paired motion inventory, disjoint seeds may only support count contrasts."""
    validate_scientific_limits(limits)
    old=set(previous['quality'])
    if not old or not old<=set(current['quality']) or not old<=set(current['gait_quality']):
        raise ValueError('retained motion inventory')
    if previous['screen_pass'] is not True or current['technical_inventory_valid'] is not True:
        raise ValueError('invalid retention reference/current')
    if set(previous['gait_quality'])!=old:raise ValueError('retained gait inventory')
    drops={c:(previous['quality'][c]-current['quality'][c],previous['gait_quality'][c]-current['gait_quality'][c]) for c in old}
    return dict(drops=drops,retention_pass=all(a<=limits['retention_max_quality_drop_count'] and b<=limits['retention_max_gait_drop_count'] for a,b in drops.values()),actual_next=None)


def stagnation_review(blocks,limits):
    """Three consecutive valid screens with same motion set; no auto-retry."""
    validate_scientific_limits(limits)
    if len(blocks)!=3 or any(type(b) is not int for b,_ in blocks) or [b for b,_ in blocks]!=list(range(blocks[0][0],blocks[0][0]+3)):
        raise ValueError('stagnation block order')
    if any(x['technical_inventory_valid'] is not True for _,x in blocks):
        return dict(status='INVALID_EVIDENCE_STOP',actual_next=None)
    tables=[x['quality'] for _,x in blocks]
    if not tables[0] or any(set(t)!=set(tables[0]) for t in tables[1:]):raise ValueError('stagnation motion inventory')
    scores=[min(t.values()) for t in tables]
    gain=max(scores[1:])-scores[0]
    return dict(status='STAGNATION_REVIEW_STOP' if gain<limits['stagnation_min_quality_gain_count'] else 'PROGRESS_MEASURED',
                worst_motion_quality=scores,gain=gain,actual_next=None)


def scientific_consecutive_screens(stage,tier,rounds,limits):
    """Recompute two exact adjacent screens from raw inputs; no promotion."""
    from .foundation_contract import MAX_BLOCKS
    validate_scientific_limits(limits)
    if len(rounds)!=2:raise ValueError('two integrated rounds')
    blocks=[];snapshots=[];seed_sets=[];results=[]
    for row in rounds:
        if type(row) is not dict or set(row)!={'block','snapshot','seeds','steady','transitions','gait'}:
            raise ValueError('round evidence schema')
        b,h=row['block'],row['snapshot']
        if type(b) is not int or not 2<=b<=MAX_BLOCKS[stage] or type(h) is not str or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):
            raise ValueError('round block/snapshot')
        seeds=tuple(row['seeds'])
        results.append(scientific_stage_screen(stage,tier,seeds,row['steady'],row['transitions'],row['gait'],limits))
        blocks.append(b);snapshots.append(h);seed_sets.append(set(seeds))
    if blocks[1]!=blocks[0]+1 or snapshots[0]==snapshots[1] or seed_sets[0]&seed_sets[1]:
        raise ValueError('round continuity or reused seeds')
    return dict(two_rounds_pass=all(r['screen_pass'] for r in results),rounds=results,
                actual_next=None,numerical_approved=False)
