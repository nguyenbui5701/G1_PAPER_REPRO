"""Prospective RAC1 gates, integer arithmetic on committed half totals only."""
import math
from .core import ROWS,N
BASELINES = (
    dict(eligible=1835595,unsafe=1175720,ctrl_only=1151532,starts=25849,confirmed=13566,first_ctrl=24183),
    dict(eligible=1835764,unsafe=1137711,ctrl_only=1114396,starts=25580,confirmed=13624,first_ctrl=23908),
)
KEYS = ('eligible','unsafe','ctrl_only','starts','confirmed','first_ctrl','safe','transfer','negative','forbidden')


GROUPS=('all','eligible','nominal','noneligible','pending','first','not_pending',
        *('phase_'+str(k) for k in range(6)),*('motion_'+str(k) for k in range(6)),
        *('assoc_'+str(k) for k in range(3)))
GROUP_COUNTS=('rows','violations','saturated',*('actuator_'+str(k) for k in range(N)))
SHADOW_SUMS=('lc_raw_sum','lc_normalized_sum','raw_difference_sum','normalized_difference_sum')
SCALAR_COUNTS=('negative_rows','desired_negative_rows','forbidden_rows','net_pos_rows','net_neg_rows','net_zero_rows')
NEG_LOSS_COUNTS=('negative_visits','negative_positive','negative_clipped')
NEG_LOSS_SUMS=('negative_raw_sum','negative_normalized_sum')


def metric_schema():
    from ..lc.integration import GROUPS as LC_GROUPS
    keys={'rac_'+k for k in (*SCALAR_COUNTS,'desired_sum','delivered_sum')}
    for g in GROUPS:
        keys.update('rac_'+g+'_'+k for k in (*GROUP_COUNTS,'z_sum'))
    keys.add('rac_loss_shadow_nonfinite_visits')
    keys.update('rac_loss_'+k for k in (*NEG_LOSS_COUNTS,*NEG_LOSS_SUMS))
    for g in LC_GROUPS:
        keys.update('rac_loss_'+g+'_'+k for k in (*SHADOW_SUMS,'normalized_positive_switch'))
    return keys


def validate_rac(r,v,c,n):
    """Independent count and finite/bounds reconciliation; not raw replay."""
    from ..lc.integration import GROUPS as LC_GROUPS
    def req(ok,name):
        if not bool(ok):
            raise RuntimeError('RAC_METRIC_'+name)
    req(type(n) is int and 1<=n<=5 and set(r)==metric_schema(),'SCHEMA')
    req(all(isinstance(a,(float,int)) and not isinstance(a,bool) and math.isfinite(a)
            for a in r.values()),'FINITE')
    a=lambda k:r['rac_'+k]
    cap=ROWS*n
    for k,x in r.items():
        if not k.endswith('_sum'):
            req(x==int(x) and 0<=x<=cap*(5 if k.startswith('rac_loss_') else 1),'COUNT '+k)
    for g in GROUPS:
        f=lambda k:a(g+'_'+k)
        rows=f('rows');viol=f('violations');sat=f('saturated')
        bits=[f('actuator_'+str(k)) for k in range(N)]
        req(sat<=viol<=rows<=cap and all(b<=viol for b in bits)
            and viol<=sum(bits)<=N*viol,'MASK '+g)
        req(sat<=f('z_sum')<=viol,'SEVERITY '+g)
    first=sum(c['lc_safety_first_'+str(k)] for k in range(16))
    req(a('all_rows')==cap and a('eligible_rows')==v['iarl3_eligible']
        and a('pending_rows')==c['lc_tag_pending_rows'] and a('first_rows')==first
        and a('eligible_violations')==c['lc_native_eligible_1_count']
        and a('first_violations')==c['lc_native_first_1_count'],'LC_CROSS')
    for j in range(6):
        req(a('phase_'+str(j)+'_rows')==sum(c[f'lc_safety_phase_{j}_{k}'] for k in range(16)),
            'LC_PHASE')
        req(a('phase_'+str(j)+'_violations')==sum(c[f'lc_safety_phase_{j}_{k}'] for k in range(16) if k&2),
            'LC_PHASE_CTRL')
    for k in GROUP_COUNTS:
        f=lambda g:a(g+'_'+k)
        req(f('all')==f('eligible')+f('noneligible')
            and f('eligible')==f('pending')+f('not_pending')
            and f('nominal')<=f('noneligible') and f('first')<=f('pending'),'PARTITION '+k)
        for g,nn in (('phase',6),('motion',6),('assoc',3)):
            req(sum(f(g+'_'+str(j)) for j in range(nn))==f('eligible'),'STRATA '+g+' '+k)
    # Severity sums are float32 reductions; allow only a documented sum tolerance,
    # never relax binary flag, count, reward or scientific gates.
    near=lambda x,y:abs(x-y)<=2e-6*(1+abs(x)+abs(y))
    for g,nn in (('phase',6),('motion',6),('assoc',3)):
        req(near(sum(a(g+'_'+str(j)+'_z_sum') for j in range(nn)),a('eligible_z_sum')),
            'SEVERITY_STRATA '+g)
    req(near(a('all_z_sum'),a('eligible_z_sum')+a('noneligible_z_sum'))
        and near(a('eligible_z_sum'),a('pending_z_sum')+a('not_pending_z_sum')),
        'SEVERITY_PARTITION')
    req(near(a('desired_sum'),-.002*a('eligible_z_sum')),'DESIRED_SUM')
    req(a('forbidden_rows')==0 and a('negative_rows')<=a('desired_negative_rows')<=a('eligible_violations')
        and a('desired_sum')<=0 and a('delivered_sum')<=0,'FEEDBACK')
    req((a('desired_negative_rows')!=0 or a('desired_sum')==0)
        and (a('negative_rows')!=0 or a('delivered_sum')==0),'EMPTY_FEEDBACK')
    req(a('net_pos_rows')+a('net_neg_rows')+a('net_zero_rows')==a('eligible_rows')
        and a('net_pos_rows')<=c['lc_tag_net_pos_rows']
        and a('net_neg_rows')>=c['lc_tag_net_neg_rows'],'NET_PARTITION')
    req(a('loss_shadow_nonfinite_visits')==0 and a('loss_negative_visits')==5*a('negative_rows')
        and a('loss_negative_positive')<=a('loss_negative_visits')
        and a('loss_negative_clipped')<=a('loss_negative_visits'),'LOSS_NEGATIVE')
    if a('loss_negative_visits')==0:
        req(all(a('loss_'+k)==0 for k in (*NEG_LOSS_COUNTS,*NEG_LOSS_SUMS)),'LOSS_EMPTY_NEGATIVE')
    for g in LC_GROUPS:
        visits=c['lc_loss_'+g+'_visits']
        req(a('loss_'+g+'_normalized_positive_switch')<=visits,'LOSS_SWITCH '+g)
        if visits==0:
            req(all(a('loss_'+g+'_'+k)==0 for k in SHADOW_SUMS),'LOSS_EMPTY '+g)
    return True


def attach_rac_chunk(row,rollouts):
    """Called only after unchanged V3/LC accounting; sum each committed rollout."""
    from ..lc.integration import lc_schema
    seq=tuple(rollouts)
    n=(5,5,5,4)[(row['index']-1)%4]
    if len(seq)!=n or 'rac' in row:
        raise RuntimeError('RAC_ATTACH_SCOPE')
    keys=metric_schema()
    for m in seq:
        validate_rac({k:m[k] for k in keys},m,{k:m[k] for k in lc_schema()},1)
    values={k:math.fsum(float(m[k]) for m in seq) if k.endswith('_sum')
            else sum(int(m[k]) for m in seq) for k in sorted(keys)}
    validate_rac(values,row['iarl3'],row['lc'],n)
    return dict(row,rac=values)


def checks(halves):
    """New research gates; old LC exposure and scientific gates stay separate."""
    if len(halves)!=2:
        raise RuntimeError('RAC_HALVES')
    out={}
    for i,(a,b) in enumerate(zip(halves,BASELINES),1):
        if (set(a)!=set(KEYS) or any(type(v) is not int or v<0 for v in a.values())
                or not 0<=a['ctrl_only']<=a['unsafe']<=a['eligible']<=ROWS*19
                or not 0<=a['transfer']<=a['safe']<=a['confirmed']<=a['eligible']
                or a['starts']>a['eligible'] or a['first_ctrl']>a['eligible']
                or a['negative']>a['unsafe'] or a['forbidden']>ROWS*19):
            raise RuntimeError('RAC_HALF_SCHEMA')
        for k in ('eligible','starts','confirmed'):
            out[f'rac_{k}_floor_half_{i}']=100*a[k]>=90*b[k]
        for k,den in (('unsafe','eligible'),('ctrl_only','eligible'),('first_ctrl','starts')):
            out[f'rac_{k}_rate_half_{i}']=(a[den]>0 and
                100*a[k]*b[den]<=95*b[k]*a[den])
        out[f'rac_safe_half_{i}']=a['safe']>=4
        out[f'rac_transfer_half_{i}']=a['transfer']>=2
        out[f'rac_negative_half_{i}']=a['negative']>0
        out[f'rac_forbidden_half_{i}']=a['forbidden']==0
    return out


def from_chunks(rows):
    """Extract independently reconciled LC and RAC metrics, never old averages."""
    if len(rows)!=8 or [r['index'] for r in rows]!=list(range(1,9)):
        raise RuntimeError('RAC_CHUNK_ORDER')
    halves=[]
    for i in range(2):
        a=dict.fromkeys(KEYS,0)
        for row in rows[4*i:4*i+4]:
            v,c,r=row['iarl3'],row['lc'],row['rac']
            validate_rac(r,v,c,(5,5,5,4)[(row['index']-1)%4])
            fields=dict(eligible=v['iarl3_eligible'],unsafe=v['iarl3_unsafe_eligible'],
                        ctrl_only=c['lc_safety_eligible_2'],starts=v['iarl3_cycle_starts'],
                        confirmed=v['iarl3_confirmed'],first_ctrl=c['lc_native_first_1_count'],
                        safe=v['iarl3_cycle_safe'],transfer=v['iarl3_positive_transfer'],
                        negative=r['rac_negative_rows'],forbidden=r['rac_forbidden_rows'])
            for k,val in fields.items():
                if isinstance(val,bool) or not isinstance(val,(int,float)) or not 0<=val<=ROWS*5 or int(val)!=val:
                    raise RuntimeError('RAC_CHUNK_COUNT '+k)
                a[k]+=int(val)
        halves.append(a)
    return halves


def exposure(rows,epochs):
    from ..lc.production import read_ledgers as original
    check_prefix({'clear_chunks':rows})
    if len(rows)!=8 or any(r['passed'] is not True for r in rows):
        raise RuntimeError('RAC_FULL_PREFIX')
    report=original(rows,epochs)
    old=report['checks']
    if len(old)!=90 or any(k.startswith('rac_') for k in old):
        raise RuntimeError('RAC_LC_GATE_INVENTORY')
    extra=checks(from_chunks(rows))
    if len(extra)!=20 or set(extra)&set(old):
        raise RuntimeError('RAC_GATE_INVENTORY')
    total=aggregate(rows); halves=[aggregate(rows[:4]),aggregate(rows[4:])]
    if any(total[k]!=sum(h[k] for h in halves) for k in total if not k.endswith('_sum')):
        raise RuntimeError('RAC_HALF_COUNT')
    report=dict(report,checks={**old,**extra},rac=total,rac_halves=halves,
                rac_research_halves=from_chunks(rows),iarl_rac_schema='RAC1')
    report['decision']='EXPOSURE_PASS' if all(report['checks'].values()) else 'EXPOSURE_INCONCLUSIVE'
    return report


def aggregate(rows):
    keys=sorted(metric_schema())
    if any(set(row['rac'])!=set(keys) for row in rows):
        raise RuntimeError('RAC_AGGREGATE_SCHEMA')
    return {k:math.fsum(float(r['rac'][k]) for r in rows) if k.endswith('_sum')
            else sum(int(r['rac'][k]) for r in rows) for k in keys}


def check_prefix(report):
    """Validate only persisted prefix, even on STOP; never infer full exposure."""
    from ..lc.production import check_prefix as original
    rows=original(report)
    for i,row in enumerate(rows):
        if type(row['passed']) is not bool or (i<len(rows)-1 and not row['passed']):
            raise RuntimeError('RAC_PREFIX_STATUS')
        validate_rac(row['rac'],row['iarl3'],row['lc'],(5,5,5,4)[i%4])
    return rows
