"""R6B.3 held distribution adapter. No runtime admission or optimizer dispatch."""
from hashlib import sha256
from typing import NamedTuple
import numpy as np


class Calibration(NamedTuple):
    lower: np.ndarray
    upper: np.ndarray
    lower_knot: np.ndarray
    upper_knot: np.ndarray
    lower_slope: np.ndarray
    upper_slope: np.ndarray
    band: np.float32
    digest: str


def calibrate(pose, scale, bounds, limited, *, band):
    """Compile immutable float32 support from an independently verified layout.

    Guard constrained endpoints against float32 multiply/add and FMA rounding.
    Actual native/XLA endpoint and DR witnesses are still required.
    """
    q, s, b, m = map(np.asarray, (pose, scale, bounds, limited))
    if (q.shape != (29,) or s.shape != () or b.shape != (29, 2)
            or m.shape != (29,) or any(v.dtype != np.float32 for v in (q,s,b))
            or not all(np.isfinite(v).all() for v in (q,s,b))
            or not np.all((m == 0) | (m == 1)) or s != np.float32(.5)
            or np.any(b[m != 0,0] >= b[m != 0,1])):
        raise ValueError('CAP1_FEASIBLE_LAYOUT')
    band = np.float32(band)
    if band.shape != () or not np.isfinite(band) or not 0 < band < 1:
        raise ValueError('CAP1_FEASIBLE_BAND')
    q64,b64,s64 = q.astype(np.float64),b.astype(np.float64),float(s)
    # Conservative rounding guard in target units; preserve full original support
    # only where both endpoints are strictly inside the guard (or unlimited).
    guard = 8*np.finfo(np.float32).eps*np.maximum(1.,np.maximum(np.abs(q64)+s64,np.max(np.abs(b64),axis=1)))
    lo = np.where(m != 0,np.maximum(-1.,(b64[:,0]+guard-q64)/s64),-1.).astype(np.float32)
    hi = np.where(m != 0,np.minimum(1.,(b64[:,1]-guard-q64)/s64),1.).astype(np.float32)
    lo = np.where(lo > -1,np.nextafter(lo,np.float32(1)),lo).astype(np.float32)
    hi = np.where(hi < 1,np.nextafter(hi,np.float32(-1)),hi).astype(np.float32)
    kl = np.where(lo > -1,lo+band,-1.).astype(np.float32)
    ku = np.where(hi < 1,hi-band,1.).astype(np.float32)
    if np.any(lo >= hi) or np.any(kl >= ku) or np.any((lo > -1)&(kl <= lo)) or np.any((hi < 1)&(ku >= hi)):
        raise ValueError('CAP1_FEASIBLE_SUPPORT')
    # Use actual rounded knot differences, not the nominal band, for slopes.
    sl = np.where(lo > -1,(kl-lo)/np.where(kl > -1,kl+1,1),1).astype(np.float32)
    su = np.where(hi < 1,(hi-ku)/np.where(ku < 1,1-ku,1),1).astype(np.float32)
    if np.any(sl <= 0) or np.any(su <= 0) or np.any(sl > 1) or np.any(su > 1):
        raise ValueError('CAP1_FEASIBLE_SLOPE')
    for a in (lo,hi):
        sep = q+s*a
        fused = (q64+s64*a.astype(np.float64)).astype(np.float32)
        if any(np.any((m!=0)&((v<b[:,0])|(v>b[:,1]))) for v in (sep,fused)):
            raise ValueError('CAP1_FEASIBLE_ENDPOINT')
    arrays = tuple(np.array(a,copy=True) for a in (lo,hi,kl,ku,sl,su))
    for a in arrays:
        a.setflags(write=False)
    payload = b'CAP1-R6B3-v1\0'+b''.join(a.astype('<f4').tobytes() for a in (q,s,b,*arrays,band))+m.astype('<i4').tobytes()
    return Calibration(*arrays,band,sha256(payload).hexdigest())


class Transport:
    """Composable postprocessor for pinned Brax ParametricDistribution.

    Base is the exact pinned TanhBijector. Likelihood is evaluated on stored
    latent z, never inverse of a rounded or saturated output.
    """
    def __init__(self, xp, base, calibration):
        self._xp, self._base, self._cal = xp,base,calibration
        self._lo,self._hi,self._kl,self._ku,self._sl,self._su = (xp.asarray(a) for a in calibration[:6])

    def _check(self,x):
        if x.ndim < 1 or x.shape[-1] != 29 or x.dtype != self._xp.float32:
            raise ValueError('CAP1_FEASIBLE_ACTION_SCHEMA')

    def forward(self,z):
        self._check(z)
        t = self._base.forward(z); x = self._xp
        # Endpoint-relative formulas avoid overshoot from cancellation.
        y = x.where(t<self._kl,self._lo+self._sl*(t+1),
                    x.where(t>self._ku,self._hi-self._su*(1-t),t))
        return y

    def forward_log_det_jacobian(self,z):
        self._check(z)
        t = self._base.forward(z); x = self._xp
        slope = x.where(t<self._kl,self._sl,x.where(t>self._ku,self._su,x.ones_like(t)))
        return self._base.forward_log_det_jacobian(z)+x.log(slope)

    def inverse(self,y):
        self._check(y); x = self._xp
        # Open support only. Rounded/saturated endpoints have no finite inverse.
        t = x.where(y<self._kl,-1+(y-self._lo)/self._sl,
                    x.where(y>self._ku,1-(self._hi-y)/self._su,y))
        ok = (y>self._lo)&(y<self._hi)&(t>-1)&(t<1)
        return self._base.inverse(x.where(ok,t,x.full_like(t,x.nan)))


def bind_held(network, distribution, ppo_networks, xp, calibration):
    """Return a NEW PPONetworks; never mutate the admitted legacy instance.

    Called only by a future separately admitted qualification, not production.
    No actor/critic parameter, optimizer or network change here.
    """
    from .actor import verify_source
    verify_source(distribution); verify_source(ppo_networks)
    old = network.parametric_action_distribution
    if (type(network) is not ppo_networks.PPONetworks or type(old) is not distribution.NormalTanhDistribution
            or old.param_size != 58 or old._event_ndims != 1 or old._min_std != .001
            or old._var_scale != 1 or type(old._postprocessor) is not distribution.TanhBijector):
        raise ValueError('CAP1_FEASIBLE_ORIGINAL_DISTRIBUTION')
    new = distribution.NormalTanhDistribution(29,min_std=.001,var_scale=1)
    new._postprocessor = Transport(xp,new._postprocessor,calibration)
    result = network.replace(parametric_action_distribution=new)
    if (result.policy_network is not network.policy_network or result.value_network is not network.value_network
            or result.parametric_action_distribution is not new or type(old._postprocessor) is not distribution.TanhBijector):
        raise ValueError('CAP1_FEASIBLE_BINDING')
    return result
