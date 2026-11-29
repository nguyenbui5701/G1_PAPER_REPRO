"""Committed-row reduction and versioned exposure contract (78 gates).
No native execution. V1 and M30 decisions remain immutable."""
import math
from . import config as c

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
    for key,vals in (('open_reason',range(1,4)),('close_reason',range(1,9)),('block',range(1,3)),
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
                keys.update(f'tail_{m}_{k}_{a}' for a in (1,10,25,50,100))
    return {c.PREFIX+k for k in keys}

def reduce_v2(xp,reward,x,bad,valid):
    f=xp.float32;i=xp.int32
    v=lambda k:x[c.PREFIX+k]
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
    groups=(('open_reason',v('open_reason'),opened,range(1,4)),('close_reason',v('close_reason'),closed,range(1,9)),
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
                for a in (1,10,25,50,100):out[f'tail_{m}_{k}_{a}']=count(cell&(v('event_age')==a))
    result={c.PREFIX+k:v for k,v in out.items()}
    if set(result)!=metric_names():raise RuntimeError('IARL2_LEDGER_SCHEMA')
    return result

def req(ok,label):
    if not bool(ok):raise RuntimeError('IARL2_'+label)

def epoch_closure(xp,carry):
    """Read-only counts at actual epoch reset; no credited reward."""
    active=carry['active']==1
    return {'iarl2_closed':xp.sum(active.astype(xp.int32)),
            **{f'iarl2_epoch_max_streak_{j}':xp.sum((active&(carry['maxf']==j)).astype(xp.int32)) for j in range(10)},
            **{f'iarl2_epoch_age_{j}':xp.sum((active&(carry['age']>=j)).astype(xp.int32)) for j in (1,10,25,50,100)}}

def check_chunk(row):
    z=row['iarl2'];v=lambda k:z[c.PREFIX+k]
    idx=row['index'];req(type(idx) is int and 1<=idx<=8,'CHUNK_INDEX')
    n=(5,5,5,4)[(idx-1)%4];cap=n*262144
    req(set(z)==metric_names() and all(type(a) in (int,float) and math.isfinite(a) for a in z.values()),'LEDGER_SCHEMA')
    req(all(a==int(a) and 0<=a<=cap for k,a in z.items() if not k.endswith('_sum') and k!='iarl2_pending_delta'),'LEDGER_COUNTS')
    req(v('committed')==n and v('rejected')==v('rejected_bad_rows')==v('bad')==v('forbidden')==0,'COMMITTED_BATCH')
    before,after=row['iarl2_before'],row['iarl2_after']
    req(type(before) is int and type(after) is int and 0<=before<=8192 and 0<=after<=8192 and after-before==v('pending_delta')==v('open')-v('close'),'CARRY')
    E=v('eligible');req(v('net')<=E<=cap and v('positive_transfer')<=v('confirmed')<=E and v('complete')<=E and v('open_noevent')<=v('open'),'DOSE')
    for name,ids,den in (('open_reason',range(1,4),v('open')),('close_reason',range(1,9),v('close')),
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
            if k:req(sum(v(f'tail_{m}_{k}_{a}') for a in (1,10,25,50,100))<=cell,'CELL_TAIL')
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
    bounds=dict(progress=(.001,.001),unsafe_cost=(0,.002),placement=(.01,0),transfer=(.02,0),priority=(0,.007),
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

def attach_chunk(row,metrics,before,after):
    """Held callback interface; attach only already committed aggregate scalars.
    Production callback binding/receipt admission is a separate future task.
    """
    if any(k in row for k in ('iarl2','iarl2_before','iarl2_after')):raise RuntimeError('IARL2_CHUNK_REUSE')
    z={k:float(metrics[k]) for k in metric_names()}
    out=dict(row,iarl2=z,iarl2_before=before,iarl2_after=after)
    check_chunk(out)
    return out

def attach_epoch(epoch,xp,carry):
    snapshot={k:int(v) for k,v in epoch_closure(xp,carry).items()}
    if set(epoch)&set(snapshot):raise RuntimeError('IARL2_EPOCH_REUSE')
    return dict(epoch,**snapshot)

HALF_NONZERO=('net','progress_desired_pos','progress_desired_neg','progress_marginal_pos','progress_marginal_neg',
              'priority_marginal_neg','positive_transfer','final_marginal_pos',
              'reserve_desired_pos','reserve_desired_neg','reserve_marginal_pos','reserve_marginal_neg',
              'milestone1_marginal_pos','milestone2_marginal_pos','open_noevent','tail_0_2_50','tail_3_1_50')
def added_check_names():
    return {'iarl2_nominal_floor','iarl2_eligible_total','iarl2_forbidden_zero'} | {
        f'iarl2_{k}_half_{h}' for h in (1,2) for k in ('eligible',*HALF_NONZERO)} | {
        f'iarl2_net_{m}_{k}' for m in (0,3) for k in (1,2)}

def exposure(rows,epochs):
    from m463_push_ppo_train import ptr_clear_read_ledgers
    req(len(rows)==8 and len(epochs)==2,'CHUNK_EPOCH_COUNT')
    pending=0
    for idx,row in enumerate(rows):
        req(row['index']==idx+1 and row['iarl2_before']==pending,'CHUNK_ORDER')
        check_chunk(row);pending=row['iarl2_after']
        if idx%4==3:
            ep=epochs[idx//4];req(ep['iarl2_closed']==pending,'EPOCH_CLOSE')
            bins=[ep[f'iarl2_epoch_max_streak_{j}'] for j in range(10)]
            ages=[ep[f'iarl2_epoch_age_{j}'] for j in (1,10,25,50,100)]
            req(all(type(q) is int and 0<=q<=pending for q in bins+ages) and sum(bins)==pending and
                all(a>=b for a,b in zip(ages,ages[1:])),'EPOCH_CENSOR')
            pending=0
    report=ptr_clear_read_ledgers(rows,epochs)
    checks=report['checks'];req(len(checks)==35 and not set(checks)&added_check_names(),'CORE_GATE_INVENTORY')
    sums=lambda seq:{k:sum(r['iarl2'][k] for r in seq) for k in metric_names()}
    total=sums(rows);halves=[sums(rows[:4]),sums(rows[4:])]
    new={'iarl2_nominal_floor':report['totals']['broad']['m463_h4_class_0_steps_per_rollout']>=1977625,
         'iarl2_eligible_total':total['iarl2_eligible']>=10000,
         'iarl2_forbidden_zero':all(total['iarl2_'+k]==0 for k in ('bad','forbidden','rejected','rejected_bad_rows'))}
    for j,h in enumerate(halves,1):
        new[f'iarl2_eligible_half_{j}']=h['iarl2_eligible']>=1000
        for k in HALF_NONZERO:new[f'iarl2_{k}_half_{j}']=h['iarl2_'+k]>0
    for m in (0,3):
        for k in (1,2):new[f'iarl2_net_{m}_{k}']=total[f'iarl2_net_{m}_{k}']>0
    req(set(new)==added_check_names() and len(new)==43,'NEW_GATE_INVENTORY')
    req(total['iarl2_open']-total['iarl2_close']==sum(e['iarl2_closed'] for e in epochs),'FINAL_CARRY')
    checks.update(new);req(len(checks)==78,'TOTAL_GATE_INVENTORY')
    report.update(iarl2=total,iarl2_halves=halves,decision='EXPOSURE_PASS' if all(checks.values()) else 'EXPOSURE_INCONCLUSIVE')
    return report
