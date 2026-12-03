"""Prospective RAC1 gates, integer arithmetic on committed half totals only."""
from .core import ROWS
BASELINES = (
    dict(eligible=1835595,unsafe=1175720,ctrl_only=1151532,starts=25849,confirmed=13566,first_ctrl=24183),
    dict(eligible=1835764,unsafe=1137711,ctrl_only=1114396,starts=25580,confirmed=13624,first_ctrl=23908),
)
KEYS = ('eligible','unsafe','ctrl_only','starts','confirmed','first_ctrl','safe','transfer','negative','forbidden')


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
    from ..lc.integration import exposure as original
    report=original(rows,epochs)
    old=report['checks']
    if len(old)!=90 or any(k.startswith('rac_') for k in old):
        raise RuntimeError('RAC_LC_GATE_INVENTORY')
    extra=checks(from_chunks(rows))
    if len(extra)!=20 or set(extra)&set(old):
        raise RuntimeError('RAC_GATE_INVENTORY')
    report=dict(report,checks={**old,**extra},rac_halves=from_chunks(rows))
    report['decision']='EXPOSURE_PASS' if all(report['checks'].values()) else 'EXPOSURE_INCONCLUSIVE'
    return report
