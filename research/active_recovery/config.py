"""Owner-approved M37-R1 numerical constants; no mutable runtime knobs."""
from typing import NamedTuple

DT=.02
HEIGHT=.70
OMEGA2=9.81/.70
LOAD=.05
ACCEPT_LOAD=.20
ACCEPT_SHARE=.25
SLIP=.005
STABILITY_WEIGHT=.004
STEP_WEIGHT=.01
TRANSFER_WEIGHT=.02
COMPLETE=.04
POS_CAP=.05
CREDIT_CAP=2
WINDOW=100
CHAIN=150
CONFIRM=3
STABLE=10
TRACK_REDUCTION=.05
PARENT_SHA='1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'
BASE='c183a40f6d30c71b02e6dd409d7edbe81c2304cb'
SHAPE=(8192,32)
PREFIX='iarl_'
COMPONENTS=('stability','placement','transfer','priority','completion')
# carry: scalars plus one frozen rectangle. Int32 flags/counters.
INTS=('active','age','chain','kind','motion','side','used','completed','stage',
      'role','sole','touch','transfer_n','unsafe','stable')
FLOATS=('positive_used',)
CARRY=INTS+FLOATS+('anchor',)
# actual Transition witnesses, sample arrays are flattened [loads,rectangles,xi].
WITNESS={'pre_sample':(20,), 'post_sample':(20,), 'quat':(4,),
         'pre_valid':(), 'post_valid':(), 'safe':(), 'track_l':(), 'track_a':()}
OUTPUT={'eligible':(), 'bad':(), 'opened':(), 'closed':(), 'confirmed':(),
        'complete_event':(), 'restarted':(), 'before_active':(), 'origin_motion':(), 'origin_kind':(), 'origin_side':(), 'latest_age':(), 'chain_age':(), 'risk_pre':(), 'risk_post':(), 'mode':(),
        'quality':(), 'base':(), 'delivered':(), 'delta':(),
        **{k:() for k in COMPONENTS}, **{'marginal_'+k:() for k in COMPONENTS}}
INT_WITNESS=('pre_valid','post_valid','safe')
INT_OUTPUT=('eligible','bad','opened','closed','confirmed','complete_event','restarted','before_active','origin_motion','origin_kind','origin_side','latest_age','chain_age','mode')
FIELDS=tuple(PREFIX+k for k in (*WITNESS,*OUTPUT,*CARRY))
