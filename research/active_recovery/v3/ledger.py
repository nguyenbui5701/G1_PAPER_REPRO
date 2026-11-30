"""Committed-row reduction and versioned exposure contract (86 gates).
No native execution. V1 and M30 decisions remain immutable."""
import math
from . import config as c
TAIL_AGES=(1,10,25,30,35,50,100)
PHASES=range(6) # none, sole seek, swing, touch, transfer, settled/resume shadow
CELLS=tuple((m,k) for m in range(6) for k in (1,2))
EXTRA_COUNTS=('pred_available','pred_only_open','pred_condition','pred_clipped','pred_unavailable',
    'cycle_starts','cycle_safe','cycle_unsafe','cycle_aborts','cycle_cancels','cycle_cross_rollout',
    'cycle_progress_marginal_pos','cycle_reserve_marginal_pos','cycle_overlap_m1','cycle_overlap_m2',
    'cycle_overlap_final','cycle_pending_rows','progress_cap_rows','reserve_cap_rows',
    'pred_streak2','pred_shadow_streak2','root_endpoint_exempt','abort_overlap_m1','abort_overlap_m2','abort_overlap_final')
EXTRA_SUMS=('cycle_pending_delta','q1_sum','target_factor_sum','cycle_c0_sum','cycle_q0_sum','cycle_cend_sum',
    'cycle_qend_sum','cycle_share_sum','cycle_new_load_sum','ordinary_s_sum','ordinary_b_sum',
    'cycle_progress_sum','cycle_reserve_sum','abort_risk_change_sum','abort_reserve_change_sum',
    'ordinary_s_pos_sum','ordinary_s_neg_sum','ordinary_b_pos_sum','ordinary_b_neg_sum')
SHADOWS=('foot_dist_pre','foot_dist_post','foot_dist_change','foot_rel_speed','pre_root_z','post_root_z',
    'pre_root_ang_norm','post_root_ang_norm')
def shadow_groups():
    return ('all',*(f'motion_{m}' for m in range(6)),*(f'phase_{m}' for m in PHASES), 'unsafe','confirm')
def extra_names():
    z=set(EXTRA_COUNTS+EXTRA_SUMS)
    z.update(f'cycle_code_{j}' for j in range(10))
    z.update(f'cycle_elapsed_{j}' for j in range(1,31))
    z.update(f'phase_{j}' for j in PHASES)
    z.update(f'pred_unavailable_reason_{j}' for j in range(1,6))
    z.update(f'pred_shadow_{m}_{j}' for m in range(6) for j in range(2))
    for m,k in CELLS:
        z.add(f'tail_started_{m}_{k}')
        z.update(f'tail_{kind}_{m}_{k}_{a}' for kind in ('observed','censored','pending_delta') for a in TAIL_AGES)
    for m in range(6):
        for k in range(3):
            for key in ('pred_available','pred_condition','pred_only_open'):
                z.add(f'{key}_{m}_{k}')
    for mode in range(4):
        for key in ('pred_available','pred_condition'):
            z.add(f'{key}_mode_{mode}')
    for g in shadow_groups():
        z.add(f'shadow_{g}_n')
        for key in SHADOWS:
            z.update((f'shadow_{g}_{key}_value_sum',f'shadow_{g}_{key}_min',f'shadow_{g}_{key}_max'))
    return z

def metric_names():
    keys={'eligible','net','bad','forbidden','committed','rejected','rejected_bad_rows',
          'open','open_noevent','close','pending_delta','confirmed','positive_transfer',
          'complete','milestone1_attain','milestone2_attain','final_credit_early','final_credit_late',
          'final_phase_full','final_reserve_ok','unsafe_eligible','joint_excess','ctrl_excess','force_excess','foot_foot',
          'base_sum','base_abs_sum','final_sum','final_abs_sum','delta_sum','delta_abs_sum','quality_sum',
          'shadow_nominal','shadow_non_nominal','shadow_unassociated','m1_good','m2_good'}
    for k in c.COMPONENTS:
        for label in ('desired','marginal'):
            keys.update(k+'_'+label+'_'+z for z in ('pos','neg','sum','pos_sum','neg_sum'))
    for key,vals in (('open_reason',range(1,5)),('close_reason',range(1,9)),('block',range(1,3)),
                     ('mode',range(4)),('risk',range(4)),('reserve_bin',range(4)),
                     ('assoc',range(3)),('event_side',range(1,7)),('motion',range(6)),
                     ('fmask',range(64)),('streak',range(11)),('close_max',range(11)),
                     ('interrupt',range(1,10)),('step',range(1,9)),('funnel',range(1,8)),
                     ('predicate',range(1,7)),('chain_age',(1,10,25,50,100,150))):
        keys.update(key+'_'+str(j) for j in vals)
    keys.update('step_'+str(j)+'_elapsed_sum' for j in range(1,9))
    for m in range(6):
        keys.update((f'shadow_motion_{m}',f'open_motion_{m}',f'close_motion_{m}'))
        for k in range(3):
            keys.update((f'cell_{m}_{k}',f'net_{m}_{k}'))
            if k:
                keys.update(f'tail_{m}_{k}_{a}' for a in (1,10,25,30,35,50,100))
    keys.update(extra_names())
    return {c.PREFIX+k for k in keys}

def reduce_v3(xp,reward,x,bad,valid,o,values,old):
    f=xp.float32;i=xp.int32
    v=lambda k:o[k] if k in o else values[k]
    count=lambda mask:xp.where(valid,xp.sum(mask.astype(f)),f(0))
    total=lambda value:xp.where(valid,xp.sum(value,dtype=f),f(0))
    E=v('eligible')==1;opened=v('open_reason')>0;closed=v('close_reason')>0
    base=x['ptr_clear_delivered'];delta=reward-base;net=delta!=0
    event=x['m463_event']==1;nom=x['m463_no_push']==1
    safe=v('safe')==1;motion=x['h4_motion']
    assoc=v('event_kind');assoc_motion=xp.where(assoc>0,v('event_motion'),motion)
    trace=v('completion_trace');mask=trace%i(64);streak=(trace//i(64))%i(16);closemax=(trace//i(1024))%i(16)
    interrupt=(trace//i(16384))%i(16);step=v('step_trace')//i(256);elapsed=v('step_trace')%i(256)
    complete=(v('attain')&i(4))!=0;hfinal=v('marginal_final')>0
    out=dict(eligible=count(E),net=count(net),bad=count(bad),forbidden=count(net&(~E|event|opened|nom)),
             committed=valid.astype(f),rejected=(~valid).astype(f),
             rejected_bad_rows=xp.where(valid,f(0),xp.sum(bad.astype(f))),
             open=count(opened),open_noevent=count(opened&~event),close=count(closed),
             pending_delta=total(v('active')[:,-1]-v('before_active')[:,0]),
             confirmed=count(v('confirmed')==1),positive_transfer=count((v('marginal_placement')>0)&(v('marginal_transfer')>0)),
             complete=count(complete),milestone1_attain=count((v('attain')&i(1))!=0),
             milestone2_attain=count((v('attain')&i(2))!=0),final_credit_early=count(hfinal&(v('row_age')<=100)),
             final_credit_late=count(hfinal&(v('row_age')>100)),final_phase_full=count(complete&(v('phase')==3)),
             final_reserve_ok=count(complete&(v('reserve_post')<=f(.65))),
             unsafe_eligible=count(E&~safe),joint_excess=count(E&(x['r12_joint_excess']>0)),
             ctrl_excess=count(E&(x['r12_ctrl_excess']>0)),force_excess=count(E&(x['r12_force_excess']>0)),
             foot_foot=count(E&(x['r12_foot_foot']>0)),base_sum=total(base),base_abs_sum=total(xp.abs(base)),
             final_sum=total(reward),final_abs_sum=total(xp.abs(reward)),delta_sum=total(delta),delta_abs_sum=total(xp.abs(delta)),
             quality_sum=total(v('quality')),shadow_nominal=count((v('shadow_hazard')>0)&nom),
             shadow_non_nominal=count((v('shadow_hazard')>0)&~nom),
             shadow_unassociated=count((v('shadow_hazard')>0)&(assoc==0)),
             m1_good=count(((trace//i(262144))%i(2))==1),m2_good=count(((trace//i(524288))%i(2))==1))
    for k in c.COMPONENTS:
        for label,a in (('desired',v(k)),('marginal',v('marginal_'+k))):
            p=k+'_'+label+'_'
            out.update({p+'pos':count(a>0),p+'neg':count(a<0),p+'sum':total(a),
                        p+'pos_sum':total(xp.maximum(a,f(0))),p+'neg_sum':total(xp.minimum(a,f(0)))})
    groups=(('open_reason',v('open_reason'),opened,range(1,5)),('close_reason',v('close_reason'),closed,range(1,9)),
            ('block',v('open_block'),v('open_block')>0,range(1,3)),
            ('mode',v('mode'),E,range(4)),('risk',xp.minimum(i(3),xp.floor(v('risk_post')*f(4))),E,range(4)),
            ('reserve_bin',xp.minimum(i(3),xp.floor(v('reserve_post')*f(4))),E,range(4)),
            ('assoc',assoc,E,range(3)),('event_side',v('event_side'),E&(assoc>0),range(1,7)),
            ('motion',motion,E,range(6)),('fmask',mask,E,range(64)),('streak',streak,E,range(11)),
            ('close_max',closemax,closed,range(11)),('interrupt',interrupt,interrupt>0,range(1,10)),
            ('step',step,step>0,range(1,9)),('chain_age',v('row_age'),E,(1,10,25,50,100,150)))
    for name,value,eligible,ids in groups:
        for j in ids:out[name+'_'+str(j)]=count(eligible&(value==j))
    for j in range(1,9):out[f'step_{j}_elapsed_sum']=total(xp.where(step==j,elapsed,i(0)))
    for j in range(1,7):
        out[f'predicate_{j}']=count(E&((mask&i(1<<(j-1)))!=0))
        out[f'funnel_{j}']=count(E&((mask&i((1<<j)-1))==i((1<<j)-1)))
    out['funnel_7']=count(E&(mask==63)&(streak>=10))
    for m in range(6):
        out[f'shadow_motion_{m}']=count((v('shadow_hazard')>0)&(motion==m))
        out[f'open_motion_{m}']=count(opened&(motion==m))
        out[f'close_motion_{m}']=count(closed&(motion==m))
        for k in range(3):
            cell=E&(assoc_motion==m)&(assoc==k)
            out[f'cell_{m}_{k}']=count(cell);out[f'net_{m}_{k}']=count(cell&net)
            if k:
                for a in (1,10,25,30,35,50,100):out[f'tail_{m}_{k}_{a}']=count(cell&(v('event_age')==a))
    start=v('cycle_start');sc=v('cycle_confirm_safe');uc=v('cycle_confirm_unsafe')
    abort=v('cycle_abort');cancel=v('cycle_cancel');pending=v('cycle_before')|start
    conf=sc|uc;ended=conf|abort|cancel
    actual_pred=v('pred_available')&E
    pred_only=opened&(v('open_reason')==4)&~event
    out.update(pred_available=count(actual_pred),pred_only_open=count(pred_only),
        pred_condition=count(E&v('pred_condition')),pred_clipped=count(E&v('pred_clipped')),
        pred_unavailable=count(E&~v('pred_available')),cycle_starts=count(start),
        cycle_safe=count(sc),cycle_unsafe=count(uc),cycle_aborts=count(abort&~uc),cycle_cancels=count(cancel),
        cycle_cross_rollout=count(conf&(v('cycle_elapsed')>xp.arange(c.SHAPE[1])[None,:]+1)),
        cycle_progress_marginal_pos=count(sc&(v('marginal_progress')>0)),
        cycle_reserve_marginal_pos=count(sc&(v('marginal_reserve')>0)),
        cycle_overlap_m1=count(pending&((v('attain')&i(1))!=0)),
        cycle_overlap_m2=count(pending&((v('attain')&i(2))!=0)),
        cycle_overlap_final=count(pending&complete),cycle_pending_rows=count(E&pending),
        progress_cap_rows=count(E&(v('positive_used')>=f(.05))),reserve_cap_rows=count(E&(v('reserve_used')>=f(.03))),
        cycle_pending_delta=total(v('cycle_after')[:,-1].astype(i)-v('cycle_before')[:,0].astype(i)),
        pred_streak2=count(E&((v('pred_trace')&i(4))!=0)),pred_shadow_streak2=count((v('pred_trace')&i(8))!=0),
        root_endpoint_exempt=count(v('root_endpoint_exempt')),
        abort_overlap_m1=count(abort&((v('attain')&i(1))!=0)),abort_overlap_m2=count(abort&((v('attain')&i(2))!=0)),
        abort_overlap_final=count(abort&complete))
    for key,val,mask in (
        ('q1_sum',v('q1'),conf),('target_factor_sum',v('target_factor'),conf),
        ('cycle_c0_sum',v('cycle_c0'),conf),('cycle_q0_sum',v('cycle_q0'),conf),
        ('cycle_cend_sum',v('cycle_cend'),conf),('cycle_qend_sum',v('cycle_qend'),conf),
        ('cycle_share_sum',v('load_share'),conf),('cycle_new_load_sum',v('new_load'),conf),
        ('ordinary_s_sum',v('ordinary_s'),E&pending),('ordinary_b_sum',v('ordinary_b'),E&pending),
        ('ordinary_s_pos_sum',xp.maximum(v('ordinary_s'),f(0)),E&pending),('ordinary_s_neg_sum',xp.minimum(v('ordinary_s'),f(0)),E&pending),
        ('ordinary_b_pos_sum',xp.maximum(v('ordinary_b'),f(0)),E&pending),('ordinary_b_neg_sum',xp.minimum(v('ordinary_b'),f(0)),E&pending),
        ('cycle_progress_sum',v('marginal_progress'),sc),('cycle_reserve_sum',v('marginal_reserve'),sc),
        ('abort_risk_change_sum',v('risk_post')-v('cycle_c0'),abort&~uc),
        ('abort_reserve_change_sum',v('reserve_post')-v('cycle_q0'),abort&~uc)):
        out[key]=total(xp.where(mask,val,f(0)))
    for j in range(10):out[f'cycle_code_{j}']=count(v('cycle_code')==j)
    for j in range(1,31):out[f'cycle_elapsed_{j}']=count(ended&(v('cycle_elapsed')==j))
    for j in PHASES:out[f'phase_{j}']=count(E&(v('step_phase')==j))
    for j in range(1,6):out[f'pred_unavailable_reason_{j}']=count(E&(v('pred_reason')==j))
    for m in range(6):
        for j in range(2):out[f'pred_shadow_{m}_{j}']=count(((v('pred_trace')&i(8))!=0)&(motion==m)&(nom==bool(j)))
    # Passive event tail censoring: old actual association is replaced or closed.
    # Count only thresholds not yet observed before a physical/event interruption.
    oldkind=old['event_kind'];oldmotion=old['event_motion'];oldage=old['event_age']
    ended_assoc=(oldkind>0)&((assoc==0)|event)
    # Full passive association accounting independent of E. The existing
    # eligible tail gates are unchanged and are a subset of observed ages.
    for m,k in CELLS:
        cell=(assoc==k)&(v('event_motion')==m)
        oldcell=(oldkind==k)&(oldmotion==m)
        out[f'tail_started_{m}_{k}']=count(event&cell&(v('event_age')==0))
        for a in TAIL_AGES:
            out[f'tail_observed_{m}_{k}_{a}']=count(cell&(v('event_age')==a))
            out[f'tail_censored_{m}_{k}_{a}']=count(ended_assoc&oldcell&(oldage<a))
            newpending=cell[:,-1]&(v('event_age')[:,-1]<a)
            oldpending=oldcell[:,0]&(oldage[:,0]<a)
            out[f'tail_pending_delta_{m}_{k}_{a}']=total(newpending.astype(i)-oldpending.astype(i))
    for m in range(6):
        for k in range(3):
            cell=(assoc_motion==m)&(assoc==k)
            for key,mask in (('pred_available',actual_pred),('pred_condition',E&v('pred_condition')),('pred_only_open',pred_only)):
                out[f'{key}_{m}_{k}']=count(mask&cell)
    for j in range(4):
        for key,mask in (('pred_available',actual_pred),('pred_condition',E&v('pred_condition'))):
            out[f'{key}_mode_{j}']=count(mask&(v('pre_mode')==j))
    groups=[('all',E),*((f'motion_{m}',E&(motion==m)) for m in range(6)),
            *((f'phase_{m}',E&(v('step_phase')==m)) for m in PHASES),('unsafe',E&~safe),('confirm',conf)]
    for name,mask in groups:
        out[f'shadow_{name}_n']=count(mask)
        for key in SHADOWS:
            val=v('foot_dist_post')-v('foot_dist_pre') if key=='foot_dist_change' else v(key)
            pre=f'shadow_{name}_{key}_'
            out[pre+'value_sum']=total(xp.where(mask,val,f(0)))
            out[pre+'min']=xp.where(valid&xp.any(mask),xp.min(xp.where(mask,val,f(xp.inf))),f(0))
            out[pre+'max']=xp.where(valid&xp.any(mask),xp.max(xp.where(mask,val,f(-xp.inf))),f(0))
    result={c.PREFIX+k:v for k,v in out.items()}
    if set(result)!=metric_names():raise RuntimeError('IARL3_LEDGER_SCHEMA')
    return result

def req(ok,label):
    if not bool(ok):raise RuntimeError('IARL3_'+label)

def epoch_closure(xp,carry):
    """Read-only counts at actual epoch reset; no credited reward."""
    active=carry['active']==1
    pending=(carry['stage']>0)|(carry['sole']>0)
    return {'iarl3_cycle_closed':xp.sum(pending.astype(xp.int32)),'iarl3_closed':xp.sum(active.astype(xp.int32)),
            **{f'iarl3_epoch_tail_censored_{m}_{k}_{a}':xp.sum(((carry['event_kind']==k)&(carry['event_motion']==m)&(carry['event_age']<a)).astype(xp.int32)) for m,k in CELLS for a in TAIL_AGES},
            **{f'iarl3_epoch_max_streak_{j}':xp.sum((active&(carry['maxf']==j)).astype(xp.int32)) for j in range(10)},
            **{f'iarl3_epoch_age_{j}':xp.sum((active&(carry['age']>=j)).astype(xp.int32)) for j in (1,10,25,30,35,50,100)}}

def extrema_key(k):
    return k.startswith(c.PREFIX+'shadow_') and k.endswith(('_min','_max'))

def signed_key(k):
    return k in ('iarl3_pending_delta','iarl3_cycle_pending_delta') or k.startswith('iarl3_tail_pending_delta_')

def aggregate_metrics(seq):
    """Aggregate committed rollout/chunk maps with exact nonadditive extrema.
    Empty groups have zero extrema; never take min with an empty-group zero.
    """
    seq=tuple(seq);req(bool(seq),'EMPTY_AGGREGATE')
    names=metric_names()
    for z in seq:
        req(set(z)==names and all(math.isfinite(float(x)) for x in z.values()),'AGGREGATE_SCHEMA')
    out={k:sum(float(z[k]) for z in seq) for k in names if not extrema_key(k)}
    for g in shadow_groups():
        den=c.PREFIX+f'shadow_{g}_n'
        present=[z for z in seq if z[den]>0]
        for key in SHADOWS:
            pre=c.PREFIX+f'shadow_{g}_{key}_'
            out[pre+'min']=min((float(z[pre+'min']) for z in present),default=0.)
            out[pre+'max']=max((float(z[pre+'max']) for z in present),default=0.)
    req(set(out)==names,'AGGREGATE_KEYS')
    return out

def check_chunk(row):
    z=row['iarl3'];v=lambda k:z[c.PREFIX+k]
    idx=row['index'];req(type(idx) is int and 1<=idx<=8,'CHUNK_INDEX')
    n=(5,5,5,4)[(idx-1)%4];cap=n*262144
    req(set(z)==metric_names() and all(type(a) in (int,float) and math.isfinite(a) for a in z.values()),'LEDGER_SCHEMA')
    req(all(a==int(a) and 0<=a<=cap for k,a in z.items() if not k.endswith('_sum') and not extrema_key(k) and not signed_key(k)),'LEDGER_COUNTS')
    req(all(a==int(a) and abs(a)<=8192 for k,a in z.items() if signed_key(k)),'SIGNED_DELTAS')
    req(v('root_endpoint_exempt')<=n*8192,'ENDPOINT_EXEMPT')
    req(v('committed')==n and v('rejected')==v('rejected_bad_rows')==v('bad')==v('forbidden')==0,'COMMITTED_BATCH')
    before,after=row['iarl3_before'],row['iarl3_after']
    req(type(before) is int and type(after) is int and 0<=before<=8192 and 0<=after<=8192 and after-before==v('pending_delta')==v('open')-v('close'),'CARRY')
    cb,ca=row['iarl3_cycle_before'],row['iarl3_cycle_after']
    req(type(cb) is int and type(ca) is int and 0<=cb<=before and 0<=ca<=after and
        ca-cb==v('cycle_pending_delta')==v('cycle_starts')-v('cycle_safe')-v('cycle_unsafe')-v('cycle_aborts')-v('cycle_cancels'),'CYCLE_CARRY')
    E=v('eligible')
    req(v('cycle_safe')+v('cycle_unsafe')==v('confirmed') and v('positive_transfer')<=v('cycle_safe') and
        v('cycle_cross_rollout')<=v('confirmed') and v('cycle_progress_marginal_pos')<=v('cycle_safe') and
        v('cycle_reserve_marginal_pos')<=v('cycle_safe'),'CYCLE_CREDIT')
    req(v('pred_available')+v('pred_unavailable')==E and v('pred_condition')<=v('pred_available') and
        v('pred_clipped')<=v('pred_available') and v('pred_only_open')<=v('open_reason_4'),'PREDICTOR')
    req(sum(v(f'cycle_code_{j}') for j in range(10))==cap and sum(v(f'phase_{j}') for j in PHASES)==E,'CYCLE_PARTITION')
    req(v('cycle_code_3')==v('cycle_safe') and v('cycle_code_4')==v('cycle_unsafe') and
        sum(v(f'cycle_code_{j}') for j in (5,6,7))==v('cycle_aborts') and
        sum(v(f'cycle_code_{j}') for j in (8,9))==v('cycle_cancels'),'CYCLE_REASON')
    req(v('abort_cost_desired_neg')==v('cycle_aborts')+v('cycle_unsafe'),'ABORT_COST')
    req(sum(v(f'cycle_elapsed_{j}') for j in range(1,31))==v('confirmed')+v('cycle_aborts')+v('cycle_cancels'),'CYCLE_ELAPSED')
    for key in ('pred_available','pred_condition','pred_only_open'):
        req(sum(v(f'{key}_{m}_{k}') for m in range(6) for k in range(3))==v(key),'PRED_CELL_'+key)
    for key in ('pred_available','pred_condition'):
        req(sum(v(f'{key}_mode_{j}') for j in range(4))==v(key),'PRED_MODE_'+key)
    req(sum(v(f'pred_unavailable_reason_{j}') for j in range(1,6))==v('pred_unavailable'),'PRED_REASON')
    req(v('pred_streak2')<=v('pred_condition') and v('pred_shadow_streak2')<=cap,'PRED_STREAK')
    for key in ('m1','m2','final'):
        req(v('abort_overlap_'+key)<=v('cycle_aborts')+v('cycle_unsafe'),'ABORT_OVERLAP')
    for m,k in CELLS:
        starts=v(f'tail_started_{m}_{k}')
        for a in TAIL_AGES:
            obs=v(f'tail_observed_{m}_{k}_{a}');cens=v(f'tail_censored_{m}_{k}_{a}')
            req(v(f'tail_{m}_{k}_{a}')<=obs and starts-obs-cens==v(f'tail_pending_delta_{m}_{k}_{a}'),'TAIL_CONSERVATION')
    req(v('shadow_all_n')==E and sum(v(f'shadow_motion_{j}_n') for j in range(6))==E and
        sum(v(f'shadow_phase_{j}_n') for j in PHASES)==E and v('shadow_confirm_n')==v('confirmed'),'SHADOW_PARTITION')
    for g in shadow_groups():
        for key in SHADOWS:
            pre=f'shadow_{g}_{key}_'
            nobs=v(f'shadow_{g}_n');lo,hi,total=v(pre+'min'),v(pre+'max'),v(pre+'value_sum')
            tol=5e-6*(1+abs(total)+nobs*max(abs(lo),abs(hi)))
            req(lo<=hi and (nobs>0 or total==lo==hi==0) and lo*nobs-tol<=total<=hi*nobs+tol,'SHADOW_RANGE')
    req(v('net')<=E<=cap and v('positive_transfer')<=v('confirmed')<=E and v('complete')<=E and v('open_noevent')<=v('open'),'DOSE')
    for name,ids,den in (('open_reason',range(1,5),v('open')),('close_reason',range(1,9),v('close')),
       ('mode',range(4),E),('risk',range(4),E),('reserve_bin',range(4),E),('assoc',range(3),E),
       ('event_side',range(1,7),v('assoc_1')+v('assoc_2')),('motion',range(6),E),
       ('fmask',range(64),E),('streak',range(11),E),('close_max',range(11),v('close')),
       ('open_motion',range(6),v('open')),('close_motion',range(6),v('close')),
       ('shadow_motion',range(6),v('shadow_nominal')+v('shadow_non_nominal'))):
        req(sum(v(name+'_'+str(j)) for j in ids)==den,'PARTITION_'+name)
    req(v('close_reason_2')==0,'INVALID_CLOSURE')
    req(v('shadow_unassociated')<=v('shadow_nominal')+v('shadow_non_nominal') and v('m1_good')<=E and v('m2_good')<=E,'SHADOW_MILESTONE')
    req(sum(v(f'interrupt_{j}') for j in range(1,10))<=cap and sum(v(f'step_{j}') for j in range(1,9))<=cap,'TRACE_DOSE')
    req(sum(v(f'cell_{m}_{k}') for m in range(6) for k in range(3))==E,'ASSOC_CELL')
    req(sum(v(f'net_{m}_{k}') for m in range(6) for k in range(3))==v('net'),'NET_CELL')
    for k in range(3):
        req(sum(v(f'cell_{m}_{k}') for m in range(6))==v(f'assoc_{k}'),'ASSOC_KIND')
    for m in range(6):
        for k in range(3):
            cell=v(f'cell_{m}_{k}')
            req(v(f'net_{m}_{k}')<=cell,'CELL_NET')
            if k:req(sum(v(f'tail_{m}_{k}_{a}') for a in (1,10,25,30,35,50,100))<=cell,'CELL_TAIL')
    req(sum(v(f'chain_age_{a}') for a in (1,10,25,50,100,150))<=E,'CHAIN_AGE')
    prev=E
    for j in range(1,8):
        q=v(f'funnel_{j}');req(q<=prev,'FUNNEL_ORDER');prev=q
        if j<7:
            req(v(f'predicate_{j}')==sum(v(f'fmask_{m}') for m in range(64) if m&(1<<(j-1))),'PREDICATE_MASK')
            req(q==sum(v(f'fmask_{m}') for m in range(64) if m&((1<<j)-1)==(1<<j)-1),'FUNNEL_MASK')
    req(v('funnel_7')==v('complete')==v('close_reason_7') and v('final_phase_full')<=v('complete') and v('final_reserve_ok')<=v('complete'),'COMPLETE')
    req(v('final_credit_early')+v('final_credit_late')==v('final_marginal_pos')<=v('complete'),'FINAL_CREDIT')
    req(v('milestone1_marginal_pos')<=v('milestone1_attain')<=E and v('milestone2_marginal_pos')<=v('milestone2_attain')<=E,'MILESTONES')
    req(v('unsafe_eligible')<=E and all(v(k)<=v('unsafe_eligible') for k in ('joint_excess','ctrl_excess','force_excess','foot_foot')),'SAFETY')
    req(v('step_6')==v('confirmed') and v('quality_sum')>=0 and v('quality_sum')<=v('confirmed')*(1+1e-6),'STEP')
    req(all(0<=v(f'step_{j}_elapsed_sum')<=150*v(f'step_{j}') for j in range(1,9)),'STEP_TIME')
    def near(a,b,scale):return abs(a-b)<=5e-6*(1+scale)
    for key in ('ordinary_s','ordinary_b'):
        pos,neg=v(key+'_pos_sum'),v(key+'_neg_sum')
        req(pos>=0 and neg<=0 and near(pos+neg,v(key+'_sum'),pos-neg),'ORDINARY_SHADOW_'+key)
    bounds=dict(progress=(.001,.001),unsafe_cost=(0,.002),placement=(.01,0),transfer=(.02,0),priority=(0,.0035),abort_cost=(0,.001),
                reserve=(.0005,.0005),milestone1=(.01,0),milestone2=(.01,0),final=(.04,0))
    for k,(p,n) in bounds.items():
        for label in ('desired','marginal'):
            pre=k+'_'+label+'_';pc,nc=v(pre+'pos'),v(pre+'neg')
            ps,ns=v(pre+'pos_sum'),v(pre+'neg_sum')
            req(pc+nc<=E and ps>=0 and ns<=0 and (ps==0)==(pc==0) and (ns==0)==(nc==0)
                and near(ps+ns,v(pre+'sum'),ps-ns),'COMPONENT_'+k)
            if label=='desired':req(ps<=p*pc*(1+1e-6) and -ns<=n*nc*(1+1e-6),'BOUND_'+k)
        req(v(k+'_marginal_pos')<=v(k+'_desired_pos') and v(k+'_marginal_neg')<=v(k+'_desired_neg'),'MARGINAL_'+k)
    req(v('unsafe_cost_desired_neg')==v('unsafe_eligible'),'UNSAFE_COST')
    req(v('positive_transfer')<=min(v('placement_marginal_pos'),v('transfer_marginal_pos')),'TRANSFER_CREDIT')
    ab,af=v('base_abs_sum'),v('final_abs_sum')
    req(ab>=0 and af>=0 and v('delta_abs_sum')>=0 and abs(v('base_sum'))<=ab+1e-5 and abs(v('final_sum'))<=af+1e-5,'ABS')
    req(near(v('base_sum'),row['clear']['delivered_sum'],ab+row['clear']['delivered_abs_sum']) and
        near(v('final_sum')-v('base_sum'),v('delta_sum'),ab+af),'BASE_FINAL')
    marginal=[v(k+'_marginal_sum') for k in c.COMPONENTS]
    req(near(sum(marginal),v('delta_sum'),sum(map(abs,marginal))),'MARGINAL_SUM')
    return True

def attach_chunk(row,rollouts,before,after,cycle_before,cycle_after):
    """Held callback interface; attach only already committed aggregate scalars.
    Production callback binding/receipt admission is a separate future task.
    """
    if any(k in row for k in ('iarl3','iarl3_before','iarl3_after','iarl3_cycle_before','iarl3_cycle_after')):raise RuntimeError('IARL3_CHUNK_REUSE')
    rollouts=tuple(rollouts)
    req(len(rollouts)==(5,5,5,4)[(row['index']-1)%4],'ROLLOUT_COUNT')
    for m in rollouts:
        req(m['iarl3_committed']==1 and all(m['iarl3_'+k]==0 for k in ('rejected','rejected_bad_rows','bad','forbidden')),'UNCOMMITTED_ROLLOUT')
    z=aggregate_metrics(({k:m[k] for k in metric_names()} for m in rollouts))
    out=dict(row,iarl3=z,iarl3_before=before,iarl3_after=after,iarl3_cycle_before=cycle_before,iarl3_cycle_after=cycle_after)
    check_chunk(out)
    return out

def attach_epoch(epoch,xp,carry):
    snapshot={k:int(v) for k,v in epoch_closure(xp,carry).items()}
    if set(epoch)&set(snapshot):raise RuntimeError('IARL3_EPOCH_REUSE')
    return dict(epoch,**snapshot)

HALF_NONZERO=('net','progress_desired_pos','progress_desired_neg','progress_marginal_pos','progress_marginal_neg',
              'priority_marginal_neg','positive_transfer','final_marginal_pos',
              'reserve_desired_pos','reserve_desired_neg','reserve_marginal_pos','reserve_marginal_neg',
              'milestone1_marginal_pos','milestone2_marginal_pos','open_noevent','tail_0_2_50','tail_3_1_50','pred_available','pred_only_open',
              'cycle_progress_marginal_pos','cycle_reserve_marginal_pos')
def added_check_names():
    return {'iarl3_nominal_floor','iarl3_eligible_total','iarl3_forbidden_zero'} | {
        f'iarl3_{k}_half_{h}' for h in (1,2) for k in ('eligible',*HALF_NONZERO)} | {
        f'iarl3_net_{m}_{k}' for m in (0,3) for k in (1,2)}

def validate_epochs(rows,epochs):
    req(len(rows)==8 and len(epochs)==2,'CHUNK_EPOCH_COUNT')
    pending=0;cycle_pending=0
    tails={(m,k,a):0 for m,k in CELLS for a in TAIL_AGES}
    for idx,row in enumerate(rows):
        req(row['index']==idx+1 and row['iarl3_before']==pending,'CHUNK_ORDER')
        req(row['iarl3_cycle_before']==cycle_pending,'CYCLE_CHUNK_ORDER')
        check_chunk(row);pending=row['iarl3_after'];cycle_pending=row['iarl3_cycle_after']
        for m,k,a in tails:
            tails[m,k,a]+=row['iarl3'][f'iarl3_tail_pending_delta_{m}_{k}_{a}']
            req(0<=tails[m,k,a]<=8192,'TAIL_PENDING_BOUNDS')
        for a in TAIL_AGES:req(sum(tails[m,k,a] for m,k in CELLS)<=8192,'TAIL_PENDING_TOTAL')
        for m,k in CELLS:req(all(tails[m,k,a]<=tails[m,k,b] for a,b in zip(TAIL_AGES,TAIL_AGES[1:])),'TAIL_PENDING_ORDER')
        if idx%4==3:
            ep=epochs[idx//4];req(ep['iarl3_closed']==pending and ep['iarl3_cycle_closed']==cycle_pending,'EPOCH_CLOSE')
            bins=[ep[f'iarl3_epoch_max_streak_{j}'] for j in range(10)]
            ages=[ep[f'iarl3_epoch_age_{j}'] for j in (1,10,25,30,35,50,100)]
            req(all(type(q) is int and 0<=q<=pending for q in bins+ages) and sum(bins)==pending and
                all(a>=b for a,b in zip(ages,ages[1:])),'EPOCH_CENSOR')
            for m,k,a in tails:
                v=ep[f'iarl3_epoch_tail_censored_{m}_{k}_{a}']
                req(type(v) is int and v==tails[m,k,a],'EPOCH_TAIL_CENSOR')
                tails[m,k,a]=0
            pending=0;cycle_pending=0
    sums=lambda seq:aggregate_metrics(r['iarl3'] for r in seq)
    total=sums(rows);halves=[sums(rows[:4]),sums(rows[4:])]
    req(total['iarl3_open']-total['iarl3_close']==sum(e['iarl3_closed'] for e in epochs),'FINAL_CARRY')
    req(total['iarl3_cycle_pending_delta']==sum(e['iarl3_cycle_closed'] for e in epochs),'FINAL_CYCLE_CARRY')
    for m,k in CELLS:
        for a in TAIL_AGES:
            cens=sum(e[f'iarl3_epoch_tail_censored_{m}_{k}_{a}'] for e in epochs)
            req(total[f'iarl3_tail_started_{m}_{k}']==total[f'iarl3_tail_observed_{m}_{k}_{a}']+total[f'iarl3_tail_censored_{m}_{k}_{a}']+cens,'FINAL_TAIL_CONSERVATION')
    return total,halves

def exposure(rows,epochs):
    from m463_push_ppo_train import ptr_clear_read_ledgers
    total,halves=validate_epochs(rows,epochs)
    report=ptr_clear_read_ledgers(rows,epochs)
    checks=report['checks'];req(len(checks)==35 and not set(checks)&added_check_names(),'CORE_GATE_INVENTORY')
    new={'iarl3_nominal_floor':report['totals']['broad']['m463_h4_class_0_steps_per_rollout']>=1977625,
         'iarl3_eligible_total':total['iarl3_eligible']>=10000,
         'iarl3_forbidden_zero':all(total['iarl3_'+k]==0 for k in ('bad','forbidden','rejected','rejected_bad_rows'))}
    for j,h in enumerate(halves,1):
        new[f'iarl3_eligible_half_{j}']=h['iarl3_eligible']>=1000
        for k in HALF_NONZERO:new[f'iarl3_{k}_half_{j}']=h['iarl3_'+k]>0
    for m in (0,3):
        for k in (1,2):new[f'iarl3_net_{m}_{k}']=total[f'iarl3_net_{m}_{k}']>0
    req(set(new)==added_check_names() and len(new)==51,'NEW_GATE_INVENTORY')
    checks.update(new);req(len(checks)==86,'TOTAL_GATE_INVENTORY')
    report.update(iarl3=total,iarl3_halves=halves,decision='EXPOSURE_PASS' if all(checks.values()) else 'EXPOSURE_INCONCLUSIVE')
    return report
