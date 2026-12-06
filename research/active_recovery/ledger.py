"""Production exposure telemetry; preserves accepted core reducer and M30 checker."""
import math
from . import config as c
from .instrumentation import reduce as core_reduce
from .train import exposure as core_exposure
from .acceptance import req

def names():
    keys={'eligible','net','delta_sum','bad','forbidden','open','close','restart','committed','rejected','pending_delta',
          'chain_150','timeout','fallback','repeat_fallback','unsafe_eligible','confirm','complete','positive_transfer','completion_credit',
          'base_sum','base_abs_sum','final_sum','final_abs_sum'}
    for k in c.COMPONENTS:
        keys.update(k+'_'+s for s in ('pos','neg','desired_pos','desired_neg','desired_sum','marginal_sum',
                                      'desired_pos_sum','desired_neg_sum','marginal_pos_sum','marginal_neg_sum'))
    for m in range(6):
        for k in (1,2):
            keys.update((f'net_motion_{m}_kind_{k}',f'eligible_motion_{m}_kind_{k}'))
            keys.update(f'tail_{m}_{k}_{a}' for a in (1,10,25,50,100))
            keys.add(f'chain150_{m}_{k}')
            for dim,ids in (('side',range(1,7)),('mode',range(4)),('risk',range(4))):
                keys.update(f'cell_{m}_{k}_{dim}_{j}' for j in ids)
    for dim,ids in (('side',range(1,7)),('mode',range(4)),('risk',range(4))):
        keys.update(f'{dim}_{j}' for j in ids)
    return {'iarl_'+k for k in keys}

def extra_reduce(xp,reward,x,valid):
    f=xp.float32
    v=lambda k:x['iarl_'+k]
    count=lambda mask:xp.where(valid,xp.sum(mask.astype(f)),f(0))
    total=lambda a:xp.where(valid,xp.sum(a),f(0))
    E=v('eligible')==1;motion=v('origin_motion');kind=v('origin_kind')
    risk=xp.minimum(3,xp.floor(v('risk_post')*4));side=v('origin_side');mode=v('mode')
    base=x['ptr_clear_delivered']
    out=dict(iarl_base_sum=total(base),iarl_base_abs_sum=total(xp.abs(base)),
             iarl_final_sum=total(reward),iarl_final_abs_sum=total(xp.abs(reward)))
    for k in c.COMPONENTS:
        for label,a in (('desired',v(k)),('marginal',v('marginal_'+k))):
            out[f'iarl_{k}_{label}_pos_sum']=total(xp.maximum(a,f(0)))
            out[f'iarl_{k}_{label}_neg_sum']=total(xp.minimum(a,f(0)))
    for m in range(6):
        for k in (1,2):
            cell=E&(motion==m)&(kind==k)
            out[f'iarl_chain150_{m}_{k}']=count(cell&(v('chain_age')==150))
            for dim,a,ids in (('side',side,range(1,7)),('mode',mode,range(4)),('risk',risk,range(4))):
                for j in ids:out[f'iarl_cell_{m}_{k}_{dim}_{j}']=count(cell&(a==j))
    return out

def reduce(xp,reward,x,bad,valid):
    out=core_reduce(xp,reward,x,bad,valid)
    extra=extra_reduce(xp,reward,x,valid)
    req(not set(out)&set(extra),'REDUCER_DUPLICATE')
    out.update(extra)
    req({k for k in out if k.startswith('iarl_')}==names(),'REDUCER_KEYS')
    return out

def check_chunk(row):
    import m463_push_ppo_train as t
    j=row['index'];n=t.ptr_clear_chunk_size(j);cap=n*262144
    z=row['iarl'];v=lambda k:z['iarl_'+k]
    req(set(z)==names() and all(type(a) in (int,float) and math.isfinite(a) for a in z.values()),'LEDGER_SCHEMA')
    req(all(0<=a<=cap and a==int(a) for k,a in z.items() if not k.endswith('_sum') and k!='iarl_pending_delta'),'LEDGER_COUNT')
    req(v('committed')==n and v('rejected')==v('bad')==v('forbidden')==0,'LEDGER_BATCH')
    b,a=row['iarl_before'],row['iarl_after']
    req(type(b) is int and type(a) is int and 0<=b<=8192 and 0<=a<=8192 and a-b==v('pending_delta')==v('open')-v('close'),'LEDGER_CARRY')
    E=v('eligible')
    req(v('net')<=E<=min(cap,100*(b+v('open')+v('restart')))
        and v('positive_transfer')<=v('confirm')<=E and v('completion_credit')<=v('complete')<=E
        and v('unsafe_eligible')<=E,'LEDGER_DOSE')
    broad=row['broad'];req(v('open')+v('restart')<=broad['m463_h4_first_events_per_rollout']+broad['m463_h4_repeat_events_per_rollout'],'LEDGER_EVENT_BIND')
    for metric,group in (('eligible','eligible'),('net','net')):
        req(sum(v(f'{group}_motion_{m}_kind_{k}') for m in range(6) for k in (1,2))==v(metric),'LEDGER_ORIGIN')
    req(sum(v(f'chain150_{m}_{k}') for m in range(6) for k in (1,2))==v('chain_150'),'LEDGER_CHAIN150')
    for dim,ids in (('side',range(1,7)),('mode',range(4)),('risk',range(4))):
        req(sum(v(f'{dim}_{i}') for i in ids)==E,'LEDGER_PARTITION '+dim)
        for i in ids:
            req(sum(v(f'cell_{m}_{k}_{dim}_{i}') for m in range(6) for k in (1,2))==v(f'{dim}_{i}'),'LEDGER_JOINT '+dim)
        for m in range(6):
            for k in (1,2):
                e=v(f'eligible_motion_{m}_kind_{k}')
                req(sum(v(f'cell_{m}_{k}_{dim}_{i}') for i in ids)==e,'LEDGER_CELL '+dim)
                req(v(f'net_motion_{m}_kind_{k}')<=e and all(v(f'tail_{m}_{k}_{age}')<=e for age in (1,10,25,50,100))
                    and v(f'chain150_{m}_{k}')<=e,'LEDGER_CELL_DOSE')
    def near(a,b,scale):return abs(a-b)<=5e-6*(1+scale)
    absbase=v('base_abs_sum');absfinal=v('final_abs_sum')
    req(min(absbase,absfinal)>=0 and abs(v('base_sum'))<=absbase+1e-5 and abs(v('final_sum'))<=absfinal+1e-5,'LEDGER_ABS')
    req(near(v('base_sum'),row['clear']['delivered_sum'],absbase+row['clear']['delivered_abs_sum'])
        and near(v('final_sum')-v('base_sum'),v('delta_sum'),absbase+absfinal),'LEDGER_BASE_FINAL')
    bounds={'stability':(.001,.001),'placement':(.01,0),'transfer':(.02,0),'priority':(0,.00175),'completion':(.04,0)}
    for k,(p,n) in bounds.items():
        for label in ('desired','marginal'):
            pos,neg=v(f'{k}_{label}_pos_sum'),v(f'{k}_{label}_neg_sum')
            pc,nc=(v(f'{k}_desired_pos'),v(f'{k}_desired_neg')) if label=='desired' else (v(f'{k}_pos'),v(f'{k}_neg'))
            req(pos>=0 and neg<=0 and pc+nc<=E and (pos==0)==(pc==0) and (neg==0)==(nc==0)
                and near(pos+neg,v(f'{k}_{label}_sum'),pos-neg),'LEDGER_COMPONENT '+k)
            if label=='desired':req(pos<=p*pc*(1+1e-6) and -neg<=n*nc*(1+1e-6),'LEDGER_DESIRED_BOUND '+k)
        req(v(k+'_pos')<=v(k+'_desired_pos') and v(k+'_neg')<=v(k+'_desired_neg'),'LEDGER_MARGINAL_COUNT '+k)
    req(v('positive_transfer')<=min(v('placement_pos'),v('transfer_pos')) and v('completion_credit')==v('completion_pos'),'LEDGER_CREDIT')
    req(near(sum(v(k+'_marginal_sum') for k in c.COMPONENTS),v('delta_sum'),sum(abs(v(k+'_marginal_sum')) for k in c.COMPONENTS)),'LEDGER_MARGINAL')
    return True

def exposure(rows,epochs):
    for row in rows:check_chunk(row)
    r=core_exposure(rows,epochs)
    z=r['iarl']
    req(z['iarl_open']-z['iarl_close']==sum(e['iarl_closed'] for e in epochs),'LEDGER_FINAL_CARRY')
    return r


def extension_names():
    names={'eligible','safe','unsafe','rap_rows','rec_rows','desired_rows','actual_rows','zero_actual',
           'rap_sum','rec_sum','desired_sum','actual_sum','withheld_sum','rounding_sum','final_sum'}
    names.update(f'{k}_{m}_{t}' for k in ('eligible','safe','actual') for m in range(6) for t in (1,2))
    return {'iarlex_'+k for k in names}

def extension_check_chunk(row):
    """Reconcile the successor ledger without changing the accepted V1 gates."""
    check_chunk(row)
    z=row['iarlex'];v=lambda k:z['iarlex_'+k]
    req(set(z)==extension_names() and all(type(x) in (int,float) and math.isfinite(x) for x in z.values()),
        'EXT_LEDGER_SCHEMA')
    cap=row['iarl']['iarl_committed']*c.SHAPE[0]*c.SHAPE[1]
    req(all(0<=x<=cap and int(x)==x for k,x in z.items() if not k.endswith('_sum')),
        'EXT_LEDGER_COUNTS')
    req(v('eligible')<=row['iarl']['iarl_eligible'] and v('safe')+v('unsafe')==v('eligible')
        and max(v('rap_rows'),v('rec_rows'),v('desired_rows'))<=v('safe')
        and v('actual_rows')+v('zero_actual')==v('desired_rows'),'EXT_LEDGER_DOSE')
    for name,count in (('eligible','eligible'),('safe','safe'),('actual','actual_rows')):
        req(sum(v(f'{name}_{m}_{t}') for m in range(6) for t in (1,2))==v(count),
            'EXT_LEDGER_ORIGIN')
    for m in range(6):
        for t in (1,2):
            req(v(f'actual_{m}_{t}')<=v(f'safe_{m}_{t}')<=v(f'eligible_{m}_{t}'),'EXT_LEDGER_CELL')
    near=lambda a,b,s:abs(a-b)<=5e-6*(1+s)
    r,b,d,w,a,e=(v(k+'_sum') for k in ('rap','rec','desired','withheld','actual','rounding'))
    req(min(r,b,d,a)>=0 and w>=-5e-6*(1+r+b)
        and near(r+b,d+w,r+b) and near(a,d+e,abs(a)+abs(d))
        and near(v('final_sum'),row['iarl']['iarl_final_sum']+a,
                 row['iarl']['iarl_final_abs_sum']+abs(a)), 'EXT_LEDGER_CONSERVATION')
    return True

def extension_exposure(rows,epochs):
    # Preserve the original independent report and its exact 64 checks.
    for row in rows:extension_check_chunk(row)
    report=exposure(rows,epochs)
    keys=extension_names()
    sums=lambda xs:{k:sum(row['iarlex'][k] for row in xs) for k in sorted(keys)}
    report.update(iarlex=sums(rows),iarlex_halves=[sums(rows[:4]),sums(rows[4:])],
                  extension_scientific_status='UNPROVEN',extension_promotion_authorized=False)
    return report

# Candidate telemetry must not be interpreted as original V1 completion credit.
def uhp_check_chunk(row):
    check_chunk(row)
    z=row['uhp'];v=row['iarl'];get=lambda k:z['uhp_'+k]
    counts={'early','finish','unsafe','forbidden','delta_pos','delta_neg','early_marginal','finish_marginal','net'}
    cells={f'net_motion_{m}_{k}' for m in range(6) for k in (1,2)}
    sums={'credit_sum','delta_sum','delta_abs_sum','final_sum','final_abs_sum'}
    req(set(z)=={'uhp_'+k for k in counts|cells|sums},'UHP_LEDGER_KEYS')
    req(all(type(a) in (int,float) and math.isfinite(a) for a in z.values()),'UHP_LEDGER_FINITE')
    E=v['iarl_eligible'];safe=E-v['iarl_unsafe_eligible']
    req(all(0<=get(k)<=E and get(k)==int(get(k)) for k in counts|cells),'UHP_LEDGER_COUNT')
    req(get('unsafe')==get('forbidden')==0 and get('early')+get('finish')<=safe,'UHP_LEDGER_SAFE')
    req(get('finish')==v['iarl_completion_desired_pos'] and get('early_marginal')<=get('early')
        and get('finish_marginal')<=get('finish') and get('delta_pos')<=get('early')
        and get('delta_neg')<=get('finish'),'UHP_LEDGER_CREDIT')
    req(sum(get(k) for k in cells)==get('net') and all(
        get(f'net_motion_{m}_{k}')<=v[f'iarl_eligible_motion_{m}_kind_{k}']
        for m in range(6) for k in (1,2)), 'UHP_LEDGER_ORIGIN')
    near=lambda a,b,s:abs(a-b)<=5e-6*(1+s)
    credit=.001*get('early')+.031*get('finish')
    req(near(get('credit_sum'),credit,credit),'UHP_LEDGER_BUDGET')
    req(min(get('credit_sum'),get('delta_abs_sum'),get('final_abs_sum'))>=0
        and abs(get('delta_sum'))<=get('delta_abs_sum')+1e-5
        and abs(get('final_sum'))<=get('final_abs_sum')+1e-5,'UHP_LEDGER_ABS')
    req(near(get('final_sum')-v['iarl_final_sum'],get('delta_sum'),get('final_abs_sum')+v['iarl_final_abs_sum']),
        'UHP_LEDGER_FINAL')
    return True


def uhp_exposure(rows,epochs):
    """Map only affected V1 exposure predicates to actually delivered candidate H."""
    for row in rows:uhp_check_chunk(row)
    report=exposure(rows,epochs);report['v1_shadow_checks']=dict(report['checks'])
    ledgers=[r['uhp'] for r in rows]
    sums=lambda zz:{k:sum(z[k] for z in zz) for k in ledgers[0]}
    total=sums(ledgers);halves=[sums(ledgers[:4]),sums(ledgers[4:])]
    mapped={}
    for j,h in enumerate(halves,1):
        mapped[f'iarl_net_half_{j}']=h['uhp_net']>0
        mapped[f'iarl_completion_credit_half_{j}']=h['uhp_finish_marginal']>0
    for m in (0,3):
        for k in (1,2):mapped[f'iarl_net_{m}_{k}']=total[f'uhp_net_motion_{m}_{k}']>0
    req(set(mapped)<=set(report['checks']),'UHP_EXPOSURE_MAP')
    report['checks'].update(mapped)
    report.update(uhp=total,uhp_halves=halves,uhp_mapped_checks=sorted(mapped),
                  decision='EXPOSURE_PASS' if all(report['checks'].values()) else 'EXPOSURE_INCONCLUSIVE')
    return report
