"""Held fixed-policy experience continuation; no runtime dispatch or fit.

Diagnostic chronology is not a committed PPO rollout or resumable fullstate.
The original production projection, counters, D01-D04 and gates stay frozen.
"""
import numpy as np

BLOCKS = 7
TICKS = 32
LANES = 8192
SCOPE = dict(blocks=BLOCKS, ticks=BLOCKS*TICKS, native_steps_max=BLOCKS*TICKS*LANES,
             reset_lanes=LANES, actual_resets=1, optimizer_updates=0,
             normalizer_updates=0, production_committed_rollouts=0, fit_steps=0)


def require(ok, key):
    if not bool(ok):
        raise ValueError('CAP1_R6B6_'+key)


def frozen_witness(xp, env_steps, adam, norm, head, head_adam, blocks):
    """Bind diagnostic clock separately; never forge advancement of M30."""
    from .rollout_binding import continuation_witness
    return ((blocks>=0)&(blocks<BLOCKS)&
            continuation_witness(xp,env_steps,adam,norm,head,head_adam,xp.zeros_like(blocks)))


def _support_precheck(old):
    """Only replace production counter predicates in an isolated projection."""
    counter='continuation_witness('
    replacement='_r6b6_frozen_witness('
    anchor='    return dict(valid=valid,lc_valid=lc_valid,wrapper_ok=wrapper_ok,identity_ok=identity_ok,\n'
    addition=('    following=sidecar._replace(scale=new_scale,rollouts=sidecar.rollouts+1,\n'
              '        census=c1,sparse_seen=seen_candidate)\n'
              '    return dict(diagnostic_sidecar=following,valid=valid,lc_valid=lc_valid,wrapper_ok=wrapper_ok,identity_ok=identity_ok,\n')
    require(old.count(counter)==2 and replacement not in old and old.count(anchor)==1,
            'PRECHECK_ANCHORS')
    out=old.replace(counter,replacement).replace(anchor,addition,1)
    require(out.replace(addition,anchor,1).replace(replacement,counter)==old,'PRECHECK_REVERSE')
    compile(out,'<R6B6 held support precheck>','exec')
    return out


def project_support_precheck(raw):
    from . import r5g2_scan as g, r6b5_qualification as previous
    previous.pin(g,previous.R5G2_BLOB)
    return _support_precheck(g.project_precheck(raw))


def _support_scan(old):
    cut='    return result\n'
    extra=('    result["diagnostic_next_env"]=state\n'
           '    result["diagnostic_next_key"]=new_key\n')
    require(old.count(cut)==1 and extra not in old,'SCAN_ANCHORS')
    out=old.replace(cut,extra+cut,1)
    require(out.replace(extra,'',1)==old,'SCAN_REVERSE')
    compile(out,'<R6B6 held support scan>','exec')
    return out


def project_support_scan(source):
    from . import r5g2_scan as g, r6b5_qualification as previous
    previous.pin(g,previous.R5G2_BLOB)
    return _support_scan(g.project_scan(source))


def replay_block(arrays, block, state):
    """Existing V4 reader ABI, diagnostic ONLY. No production receipt is written.

    Caller must pin each original block artifact and its own descriptor before
    this function. Block clock is 1..7, continuous across physical resets of
    individual episodes, without optimizer updates or host epoch resets.
    """
    from . import experience_store as store
    require(type(block) is int and 1<=block<=BLOCKS,'BLOCK')
    return store.replay(arrays,dict(committed_rollouts=1,sidecar_rollouts=block),state)


def support_summary(support):
    """Report existing per-split support floors, NEVER substitute for full D01."""
    from .core import lane_plan
    plan=lane_plan(); allowed=set(plan['sparse']); used=set(); counts={}
    groups=('train','validation','test')
    for split in groups:
        counts[split]={'ordinary':0,'recovery':0}
    for split,stratum,epoch,lane,episode,motion in support:
        require(split in groups and stratum in (0,1) and epoch==1 and lane in allowed
                and plan['split'][lane]==split and episode>=0 and 0<=motion<6,'SUPPORT_ID')
        key=(lane,stratum)
        require(key not in used,'SUPPORT_DUPLICATE')
        used.add(key);counts[split][('ordinary','recovery')[stratum]]+=1
    floors=all(x['ordinary']>=256 and x['recovery']>=32 for x in counts.values())
    return dict(counts=counts,support_floors_met=floors,D01=False,diagnostic_only=True,
                fit_authorized=False,production_release_ready=False)


def credit_summary(tag, valid, selected, kind, age):
    """Read-only actual LC tag and selected recovery support, not advantage/skill."""
    shape=tag.shape
    require(len(shape)==2 and shape[1]==32 and tag.dtype==kind.dtype==age.dtype==np.int32
            and kind.shape==age.shape==valid.shape==shape and valid.dtype==np.bool_
            and selected.shape==(shape[0],) and selected.dtype==np.bool_, 'CREDIT_SCHEMA')
    require(np.all((tag>=0)&(tag<=4095)) and np.all((kind>=0)&(kind<=2))
            and np.all((age>=0)&(age<=100)), 'CREDIT_RANGE')
    eligible=(tag&1)!=0;safe=(tag&2)!=0
    positive=(tag&(8|32|128|256|1024))!=0
    unsafe=eligible&~safe
    require(not np.any(positive&~(eligible&safe)),'UNSAFE_POSITIVE_CREDIT')
    chosen=valid&selected[:,None]; rec=valid&(kind>0)&(age>=1)&(age<=100)
    n=lambda a:int(a.sum())
    return dict(eligible=n(eligible),safe=n(eligible&safe),unsafe=n(unsafe),positive=n(positive),
                selected_valid=n(chosen),selected_recovery=n(chosen&rec),
                selected_recovery_lanes=n(selected&rec.any(axis=1)),
                selected_positive=n(chosen&positive),selected_unsafe=n(chosen&unsafe),
                transfer_positive=n((tag&128)!=0),final_positive=n((tag&256)!=0),
                confirm_safe=n((tag&512)!=0),learning_verified=False)


def runtime(*args, **kwargs):
    raise RuntimeError('CAP1_R6B6_EXECUTION_HOLD')
