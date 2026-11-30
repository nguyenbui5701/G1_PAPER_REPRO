"""M39-R2 immutable held schema."""
from ..v2 import config as v2
BASE='8d871b3f1338151ecd350297a6e009b0e78db03d'
PARENT_SHA=v2.PARENT_SHA
SHAPE=v2.SHAPE
PREFIX='iarl3_'
DT=v2.DT
MAX_AGE=v2.MAX_AGE
MAX_OPEN=v2.MAX_OPEN
ARM=v2.ARM
HIGH=v2.HIGH
PERSIST=v2.PERSIST
TREND_RISK=v2.TREND_RISK
TREND=v2.TREND
LOW=v2.LOW
FINAL=v2.FINAL
MILESTONE=v2.MILESTONE
UNSAFE_COST=v2.UNSAFE_COST
RESERVE_WEIGHT=v2.RESERVE_WEIGHT
RESERVE_CAP=v2.RESERVE_CAP
STEP=v2.STEP
TRACK_REDUCTION=.10
PRED_TICKS=6
PRED_CAP=.10
PRED_CURRENT=.35
PRED_RISK=.65
STEP_MAX=30
TARGET_SCALE=.30
ABORT_COST=.001
COMPONENTS=('progress','unsafe_cost','placement','transfer','priority','reserve','abort_cost','milestone1','milestone2','final')
WITNESS=dict(v2.WITNESS,pre_foot_z=(2,),post_foot_z=(2,),pre_root_z=(),post_root_z=(),pre_root_ang_norm=(),post_root_ang_norm=())
INT_WITNESS=v2.INT_WITNESS
INTS=v2.INTS+('prev_valid','prev_clock','pred_high','shadow_pred_high','cycle_unsafe')
FLOATS=v2.FLOATS+('cycle_c0','cycle_q0')
VECTORS=dict(anchor=(8,),prev_pre_xi=(2,),prev_cmd=(3,),cycle_shift=(2,),cycle_probe=(2,),cycle_target=(2,))
CARRY=INTS+FLOATS+tuple(VECTORS)
INT_OUTPUT=('eligible','bad','open_reason','close_reason','cycle_code','step_trace','completion_trace','pred_trace')
OUTPUT={k:() for k in (*INT_OUTPUT,'delivered')}
FIELDS=tuple(PREFIX+k for k in (*WITNESS,*OUTPUT,*CARRY))
def tail(k):return WITNESS.get(k,VECTORS.get(k,()))
def dtype(xp,k):return xp.int32 if k in INTS+INT_WITNESS+INT_OUTPUT else xp.float32
def scalar_equivalents():return sum(tail(k)[0] if tail(k) else 1 for k in (*WITNESS,*OUTPUT,*CARRY))
assert len(FIELDS)==len(set(FIELDS)) and scalar_equivalents()==124
