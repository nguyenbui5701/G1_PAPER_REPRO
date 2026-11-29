"""M38-R2 immutable numerical and witness contract."""
from .. import config as v1
BASE='4b4b0c2392b2e8d897417067fb1bcb9beea1c190'
PARENT_SHA=v1.PARENT_SHA
SHAPE=v1.SHAPE
PREFIX='iarl2_'
DT=v1.DT
OMEGA2=v1.OMEGA2
MAX_AGE=150
MAX_OPEN=2
ARM=10
HIGH=.80
PERSIST=.50
TREND_RISK=.35
TREND=.10
LOW=.20
TRACK_REDUCTION=.20
RESERVE_DV=.35
RESERVE_WEIGHT=.002
RESERVE_CAP=.03
UNSAFE_COST=.002
MILESTONE=.01
FINAL=v1.COMPLETE
COMPONENTS=('progress','unsafe_cost','placement','transfer','priority','reserve','milestone1','milestone2','final')
STEP=('stage','role','sole','touch','transfer_n','unsafe','anchor')
INTS=('active','age','armed','low','high','opens','m1','m2','s1','s2','sf','maxf',
      'paid1','paid2','paidf','used','stage','role','sole','touch','transfer_n','unsafe',
      'event_kind','event_motion','event_side','event_age','shadow_high','step_start')
FLOATS=('positive_used','reserve_used','trend','shadow_trend')
CARRY=INTS+FLOATS+('anchor',)
WITNESS=dict(v1.WITNESS)
INT_WITNESS=v1.INT_WITNESS
INT_OUTPUT=('eligible','bad','open_reason','close_reason','before_active','row_age',
            'hazard','open_block','shadow_hazard','confirmed','phase',
            'attain','mode','completion_trace','step_trace')
OUTPUT={k:() for k in (*INT_OUTPUT,'risk_pre','risk_post','reserve_pre','reserve_post','quality','delivered',
                       *COMPONENTS,*('marginal_'+k for k in COMPONENTS))}
FIELDS=tuple(PREFIX+k for k in (*WITNESS,*OUTPUT,*CARRY))
def tail(k):
    return WITNESS.get(k,(8,) if k=='anchor' else ())
def dtype(xp,k):
    return xp.int32 if k in INTS+INT_WITNESS+INT_OUTPUT else xp.float32
def scalar_equivalents():
    return sum(1 if not tail(k) else tail(k)[0] for k in (*WITNESS,*OUTPUT,*CARRY))
# Four byte scalar x 262144 rows = one MiB.
assert len(FIELDS)==len(set(FIELDS)) and scalar_equivalents()<=128
