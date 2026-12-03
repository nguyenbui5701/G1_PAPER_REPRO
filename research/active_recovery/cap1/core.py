"""M42 CAP1 held primitives. No runtime, environment or optimizer dispatch."""
from hashlib import sha256
from collections import Counter
import math

NAMESPACE = 'M42-CAP1-v1'
BASELINES = ((1835595, 1175720, 1151532, 25849, 13566, 24183),
             (1835764, 1137711, 1114396, 25580, 13624, 23908))


def lane_plan():
    def rank(tag, ids):
        return sorted(ids, key=lambda i: (sha256(f'{NAMESPACE}:{tag}:{i}'.encode()).digest(), i))
    lanes = tuple(range(8192))
    learning = set(rank('role', lanes)[:512])
    split = {i: ('train', 'validation', 'test')[0 if (n := int.from_bytes(sha256(f'{NAMESPACE}:{i}'.encode()).digest()[:8], 'big') % 8) < 6 else 1 if n == 6 else 2] for i in lanes}
    def choose(tag, role, s, n):
        pool = [i for i in lanes if (i in learning) == role and split[i] == s]
        if len(pool) < n:
            raise ValueError('CAP1_LANE_SUPPORT')
        return rank(tag, pool)[:n]
    online = choose('online', False, 'train', 64) + choose('online', True, 'train', 64)
    sparse = sum((choose('sparse', role, s, n if role else 15*n)
                  for s, n in [('train',64), ('validation',32), ('test',32)] for role in (False, True)), [])
    # Explicit proposed split balance: 32/16/16 per role, no outcome selection.
    dense = sum((choose('dense', role, s, n) for role in (False,True)
                 for s,n in [('train',32),('validation',16),('test',16)]), [])
    groups = {i: j % 2 for j,i in enumerate(rank('mastery', [i for i in learning if split[i]=='train']))}
    return dict(learning=tuple(sorted(learning)), split=split, online=tuple(online), sparse=tuple(sparse), dense=tuple(dense), groups=groups)


def scheduler_choices(xp, learning, boundary, tier, base_target, early_target, base_mag, learning_mag, base_repeat):
    """Pure selections; caller draws native and folded keys independently.

    tier must be fixed at reset, and learning_mag drawn from its exact range.
    Inputs must be source-bound before dispatch. No modification to state/action.
    """
    target = xp.where(learning & boundary, early_target, base_target)
    mag = xp.where(learning, learning_mag, base_mag)
    repeat = xp.where(learning, False, base_repeat)
    ok = (~learning) | (((tier == 1) | (tier == 2)) &
         ((~boundary) | ((early_target >= 12) & (early_target <= 96))) &
         (learning_mag >= xp.where(tier == 1, .20, .30)) &
         (learning_mag < xp.where(tier == 1, .30, .40)))
    return target, mag, repeat, ok


def residual(xp, latent, action, params, stop_gradient):
    """Actual nonlinear 93->64->67 head; use detached bounded action."""
    w1,b1,w2,b2 = params
    if (latent.shape[-1] != 64 or action.shape[-1] != 29 or latent.shape[:-1] != action.shape[:-1]
            or (w1.shape,b1.shape,w2.shape,b2.shape) != ((93,64),(64,),(64,67),(67,))):
        raise ValueError('CAP1_HEAD_SHAPE')
    x = xp.concatenate((latent, stop_gradient(action)), axis=-1)
    return xp.tanh(x @ w1 + b1) @ w2 + b2


def masked_huber(xp, latent, action, target, valid, params, stop_gradient):
    """Mask BEFORE forward arithmetic; caller rejects invalid provenance."""
    if target.shape != latent.shape[:-1]+(67,) or valid.shape != latent.shape[:-1] or valid.dtype != xp.bool_:
        raise ValueError('CAP1_MASK_SHAPE')
    m = valid[...,None]
    pred = residual(xp, xp.where(m,latent,0), xp.where(m,action,0), params, stop_gradient)
    err = pred-stop_gradient(xp.where(m,target,0))
    ae = xp.abs(err)
    # Avoid evaluating quadratic at arbitrarily large residuals.
    q = xp.minimum(ae,1)
    loss = .5*q*q+(ae-q)
    n = xp.sum(valid)
    finite = xp.all(xp.isfinite(xp.where(m,latent,0))) & xp.all(xp.isfinite(xp.where(m,action,0))) & xp.all(xp.isfinite(xp.where(m,target,0)))
    for p in params:
        finite = finite & xp.all(xp.isfinite(p))
    result = xp.sum(xp.where(m,loss,0))/xp.maximum(n*67,1)
    return result, n, finite & xp.isfinite(result)


def physical_gates(half, i):
    """Same 8 physical checks as RAC per half, no fictitious RAC counters."""
    if type(i) is not int or i not in (1,2):
        raise ValueError('CAP1_HALF')
    fields = ('eligible','unsafe','ctrl_only','starts','confirmed','first_ctrl','safe','transfer')
    if set(half) != set(fields) or any(type(v) is not int or v<0 for v in half.values()):
        raise ValueError('CAP1_COUNTS')
    e,u,c,s,k,f,q,t = (half[v] for v in fields)
    if not (0<=c<=u<=e<=262144*19 and s<=e and f<=e and t<=q<=k<=e):
        raise ValueError('CAP1_PARTITION')
    be,bu,bc,bs,bk,bf = BASELINES[i-1]
    rate = lambda n,d,bn,bd: d>0 and 100*n*bd<=95*bn*d
    out = dict(eligible_floor=100*e>=90*be,starts_floor=100*s>=90*bs,confirmed_floor=100*k>=90*bk,
               unsafe_rate=rate(u,e,bu,be),ctrl_only_rate=rate(c,e,bc,be),first_ctrl_rate=rate(f,s,bf,bs),safe=q>=4,transfer=t>=2)
    return {f'rac_{key}_half_{i}':val for key,val in out.items()}


def runtime(*args, **kwargs):
    raise RuntimeError('CAP1_EXECUTION_HOLD')


def target_delta(xp, before, after, scale, stop_gradient):
    """Pinned G1 state: noisy velocity/gyro/gravity and joint pos/vel.

    Exclude command [9:12], previous action [70:99], and phase [99:103].
    Source endpoint validity and finite scale are separate admission checks.
    """
    if before.shape != after.shape or before.shape[-1] != 103 or scale.shape != (67,):
        raise ValueError('CAP1_TARGET_SHAPE')
    d = after-before
    selected = xp.concatenate((d[..., :9], d[..., 12:70]), axis=-1)
    ok = xp.all(xp.isfinite(scale)) & xp.all(scale >= 1e-6)
    return stop_gradient(selected/xp.where(ok,scale,xp.ones_like(scale))), ok
