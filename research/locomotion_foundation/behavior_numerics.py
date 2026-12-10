"""LF0 scoped float32 behavior numerics; no imports or dispatch at module load.

The parameter schema, normalizer, mathematical MLP, NormalTanh sampling,
distribution constants and PPO objective remain unchanged. Only arithmetic
evaluation of the Actor and log density changes. No global JAX configuration.
"""
from dataclasses import replace

ACTOR_SIZES=(103,512,256,64,58)
DOT_BLOCK=4
ROW_BLOCK=2048


def actor_apply(jax,jp,normalize):
    """Bounded, compensated FP32 forward; exact affine mathematical JVP."""
    def check_f32(x,shape=None):
        if x.dtype!=jp.float32 or (shape is not None and x.shape!=shape):
            raise ValueError('LF0 Actor float32 shape')

    @jax.custom_jvp
    def dense(x,w,b):
        n,k=w.shape
        pad=(-n)%DOT_BLOCK
        xx=jp.pad(x,((0,0),(0,pad)))
        ww=jp.pad(w,((0,pad),(0,0)))
        def add(i,carry):
            acc,comp=carry
            a=jax.lax.dynamic_slice_in_dim(xx,i*DOT_BLOCK,DOT_BLOCK,axis=1)
            v=jax.lax.dynamic_slice_in_dim(ww,i*DOT_BLOCK,DOT_BLOCK,axis=0)
            prod=jp.matmul(a,v,precision=jax.lax.Precision.HIGHEST)
            y=prod-comp
            s=acc+y
            return s,(s-acc)-y
        zero=jp.zeros((x.shape[0],k),dtype=jp.float32)
        acc,comp=jax.lax.fori_loop(0,(n+pad)//DOT_BLOCK,add,(zero,zero))
        return (acc-comp)+b

    @dense.defjvp
    def dense_jvp(primals,tangents):
        x,w,b=primals
        dx,dw,db=tangents
        # Differentiate the same affine map, not the rounding compensation.
        # Avoid retaining all block accumulator states during reverse mode.
        tangent=(jp.matmul(dx,w,precision=jax.lax.Precision.HIGHEST)
                 +jp.matmul(x,dw,precision=jax.lax.Precision.HIGHEST)+db)
        return dense(x,w,b),tangent

    def apply(normalizer,params,obs):
        if set(params)!={'params'} or set(params['params'])!={'hidden_'+str(i) for i in range(4)}:
            raise ValueError('LF0 Actor parameter inventory')
        x=normalize(obs,normalizer)['state']
        check_f32(x)
        if x.ndim<1 or x.shape[-1]!=103:
            raise ValueError('LF0 Actor observation shape')
        layers=[]
        for i,(n,k) in enumerate(zip(ACTOR_SIZES,ACTOR_SIZES[1:])):
            layer=params['params']['hidden_'+str(i)]
            if set(layer)!={'kernel','bias'}:
                raise ValueError('LF0 Actor layer inventory')
            check_f32(layer['kernel'],(n,k))
            check_f32(layer['bias'],(k,))
            layers.append((layer['kernel'],layer['bias']))

        def run(y):
            for i,(w,b) in enumerate(layers):
                y=dense(y,w,b)
                if i!=3:
                    y=y*jp.exp(-jax.nn.softplus(-y))
            return y

        flat=x.reshape((-1,103))
        rows=flat.shape[0]
        if rows==0:
            raise ValueError('LF0 Actor empty observation')
        if rows<=ROW_BLOCK:
            result=run(flat)
        else:
            pad=(-rows)%ROW_BLOCK
            blocks=jp.pad(flat,((0,pad),(0,0))).reshape((-1,ROW_BLOCK,103))
            result=jax.lax.map(jax.checkpoint(run),blocks).reshape((-1,58))[:rows]
        return result.reshape(x.shape[:-1]+(58,))

    return jax.jit(apply)


class StableDensity:
    """Instance-local adapter; all sampling/postprocessing/entropy delegated."""
    def __init__(self,jax,jp,base):
        if (type(base).__name__!='NormalTanhDistribution' or base.param_size!=58
            or base._event_ndims!=1 or base._min_std!=.001 or base._var_scale!=1
            or type(base._postprocessor).__name__!='TanhBijector'):
            raise ValueError('LF0 NormalTanh binding')
        self._base=base
        def log_prob(parameters,raw):
            if (parameters.dtype!=jp.float32 or raw.dtype!=jp.float32
                or raw.shape[-1:]!=(29,) or parameters.shape!=raw.shape[:-1]+(58,)):
                raise ValueError('LF0 NormalTanh float32 shape')
            dist=base.create_dist(parameters)
            residual=(raw-dist.loc)/dist.scale
            # Algebraically identical Normal density; avoid two large quotients.
            return jp.sum(-.5*residual*residual-.5*jp.log(2*jp.pi)-jp.log(dist.scale)
                          -base._postprocessor.forward_log_det_jacobian(raw),axis=-1)
        self.log_prob=jax.jit(log_prob)

    def __getattr__(self,name):
        return getattr(self._base,name)


def bind_behavior_numerics(jax,jp,network,normalize):
    """One shared Actor/density for inference, audit and the pinned PPO loss."""
    policy=replace(network.policy_network,apply=actor_apply(jax,jp,normalize))
    return replace(network,policy_network=policy,
                   parametric_action_distribution=StableDensity(jax,jp,network.parametric_action_distribution))


def capture_inference(network,make_inference_fn,captured):
    """Observe the pinned inference's actual logits without another Actor call."""
    apply=network.policy_network.apply
    def capture(*args):
        result=apply(*args)
        captured.append(result)
        return result
    scoped=replace(network,policy_network=replace(network.policy_network,apply=capture))
    return make_inference_fn(scoped)
