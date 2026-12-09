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


def replay_substeps(evidence):
    """Rebuild compact counts/maxima from all ten persisted solver rows.

    Coverage and arithmetic only, not a physical PASS. Model/force formulas
    and contact-pair parity require independent native witnesses.
    """
    names=('ctrl_excess','joint_excess','requested_force_excess',
           'applied_force_excess','joint_applied_excess','transmission_force_excess')
    raw_vectors=('qpos','qvel','ctrl','requested_force','actuator_force',
                 'joint_applied_force','transmission_force')
    fields=set(names+raw_vectors+('foot_foot_contact','non_foot_floor_contacts'))
    if type(evidence) is not dict or set(evidence)!={'count','finite','maxima','positive_counts','foot_foot_ticks','other_contact_ticks','trace'}:
        raise ValueError('substep evidence schema')
    if type(evidence['count']) is not int or evidence['count']!=10 or evidence['finite'] is not True:
        raise ValueError('substep coverage/validity')
    trace=evidence['trace']
    if type(trace) is not dict or set(trace)!=fields:
        raise ValueError('substep trace schema')
    for k in names+raw_vectors:
        rows=trace[k]
        if type(rows) is not list or len(rows)!=10 or any(type(row) is not list or len(row)!=29 or any(type(v) not in (int,float) or not math.isfinite(v) or (k in names and v<0) for v in row) for row in rows):
            raise ValueError('substep vector '+k)
    feet=trace['foot_foot_contact']
    other=trace['non_foot_floor_contacts']
    if type(feet) is not list or len(feet)!=10 or any(type(v) is not bool for v in feet):
        raise ValueError('substep foot contact')
    if type(other) is not list or len(other)!=10 or any(type(v) is not int or v<0 for v in other):
        raise ValueError('substep other contact')
    maxima={k:[max(trace[k][t][i] for t in range(10)) for i in range(29)] for k in names}
    counts={k:[sum(trace[k][t][i]>0 for t in range(10)) for i in range(29)] for k in names}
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
    return dict(count=10,maxima=maxima,positive_counts=counts,foot_foot_ticks=sum(feet),
                other_contact_ticks=sum(v>0 for v in other),physical_pass=None)


def replay_reward_terms(terms,reward,expected_terms,*,tolerance=None):
    """Recompute delivered per-control-tick reward from scaled source terms."""
    if (type(expected_terms) is not tuple or not expected_terms or len(set(expected_terms))!=len(expected_terms)
        or type(terms) is not dict or set(terms)!=set(expected_terms)
        or any(type(v) not in (float,int) or not math.isfinite(v) for v in terms.values())
        or type(reward) not in (float,int) or not math.isfinite(reward)):
        raise ValueError('reward inventory')
    if tolerance is not None and (type(tolerance) not in (int,float) or not math.isfinite(tolerance) or tolerance<0):
        raise ValueError('reward tolerance')
    expected=.02*math.fsum(terms[k] for k in expected_terms)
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
              'lf0_valid')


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
        for k in ('foot_foot_ticks','other_contact_ticks'):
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
        if type(row['contacts']) is not dict or set(row['contacts'])!={'foot_foot_ticks','other_contact_ticks'}:
            raise ValueError('compact contact inventory')
        for v in row['contacts'].values(): integer(v,0,10*lanes)
    n=lanes*unroll
    return dict(rows=n,initial_resets=lanes,fresh_resets=resets,physics_integrations=10*n,
                logical_forwards=11*n+lanes+resets,compact_schema_pass=True,
                independent_physical_replay=False,integrated_pass=None,numerical_approved=False,
                runtime_authorized=False)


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
    acc1=np.asarray(cpu['qacc']); acc2=np.asarray(device['qacc'])
    if acc1.shape!=(35,) or acc2.shape!=(35,) or not np.isfinite(acc1).all() or not np.isfinite(acc2).all():
        raise ValueError('reset acceleration shape')
    if not np.all(np.abs(acc1-acc2)<=limits['reset_qacc_abs']+limits['reset_qacc_rel']*np.maximum(np.abs(acc1),np.abs(acc2))):
        raise ValueError('reset acceleration parity')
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
    loads=[0.,0.]
    allowed={tuple(sorted((model['geom_ids']['floor'],model['geom_ids'][k]))) for k in ('left_foot','right_foot')}
    for a,j in zip(left,solutions[0]):
        b=right[j]
        if pair(a) not in allowed: raise ValueError('reset non-foot contact')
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
    return dict(matched=len(left),tilt_deg=tilt,root_height=float(q[2]),loaded_bw=loads,
                qacc_max_error=float(np.max(np.abs(acc1-acc2))))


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
