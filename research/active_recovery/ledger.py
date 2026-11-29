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
