"""Independent host qualification composition and fullstate artifact integrity."""
import hashlib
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
