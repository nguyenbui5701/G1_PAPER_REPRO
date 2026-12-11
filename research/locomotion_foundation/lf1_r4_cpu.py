"""Owner-approved CPU-only archive forward qualification for held R4 Actor."""
import json,os
from pathlib import Path
from collections import namedtuple
from .lf1_r4_candidate import bind_candidate_network,density_reference,need
from .lf1_r3_archive import R2Archive,P,SLOT,sha

def read_pinned_shim(root):
    """Pure file identity check, no execution or import-table modification."""
    from .native_qualification import NVCC_REL,NVCC_SHA
    shim=Path(root).resolve().parent/NVCC_REL
    need(shim.is_file() and not shim.is_symlink(),'R4 NVCC shim file')
    raw=shim.read_bytes()
    need(sha(raw)==NVCC_SHA,'R4 NVCC shim exact digest')
    return shim,raw


def bootstrap_cpu(root):
    """Bind the exact historical process-local NVCC metadata shim before JAX.
    Fresh forward process is not the integrated unittest process.
    No package file changes or native dispatch.
    """
    import sys
    from types import ModuleType
    from .native_qualification import NVCC_SHA
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'LF0_NATIVE_ROLE' not in os.environ,'R4 CPU bootstrap environment')
    need(not any(k.split('.')[0] in ('jax','jaxlib') for k in sys.modules),'R4 fresh JAX process')
    shim,raw=read_pinned_shim(root)
    module=ModuleType('lf1_r4_pinned_nvcc_compat')
    module.__file__=str(shim)
    exec(compile(raw,str(shim),'exec'),module.__dict__)
    receipt=module.apply()
    need(type(receipt) is dict and receipt.get('process_memory_only') is True,'R4 process-local shim receipt')
    print('LF1_R4_NVCC_COMPAT '+json.dumps(dict(shim_sha256=NVCC_SHA,receipt=receipt),sort_keys=True,allow_nan=False),flush=True)
    import jax
    import jaxlib
    import jax.numpy as jp
    need(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu'
         and all(d.platform=='cpu' for d in jax.devices()),'R4 pinned CPU identity')
    print('LF1_R4_CPU_PIN_PASS '+json.dumps(dict(jax=jax.__version__,jaxlib=jaxlib.__version__,devices=[str(d) for d in jax.devices()]),sort_keys=True),flush=True)
    return jax,jp

def run(root):
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'LF0_NATIVE_ROLE' not in os.environ,'R4 CPU-only environment')
    # Source/bootstrap/seed preflight before importing JAX.
    from .lf1_r3_research import preflight,actor_candidate
    preflight(root)
    jax,jp=bootstrap_cpu(root)
    import numpy as np
    from jax.experimental import enable_x64
    from brax.training.agents.ppo import networks
    from brax.training.acme import running_statistics as stats
    from .lf1_p1_learner import make_production_network
    from .lf1_p1 import packet_decode,exact_limits
    from .fullstate import decode_leaf_packet
    from . import native_qualification as nq
    from .lf1_rollout_supervisor import model_check
    need(jax.default_backend()=='cpu','R4 CPU backend')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()));exact_limits(c['limits'])
    old_x64=jax.config.x64_enabled
    peak=0.;density_peak=0.;round_peak=0.;violations=0;round_violations=0;count=0;failed=None
    with R2Archive(root) as arc:
        verified=arc.verify()
        model=json.loads(arc.get('slot/model.json'));model_check(root,model['model'],model['identity'])
        original=json.loads(arc.get(P+'report.json'))
        need(original['pre_sgd_measurements_pass'] is False and original['behavior']['invalid_flat_ids']==[65606],'R4 original STOP')
        manifest=json.loads(arc.get(P+'manifest.json'))
        receipts=manifest['artifacts']
        _,w=decode_leaf_packet(np,arc.get(P+'weights.leaf',receipts['weights.leaf']))
        b=packet_decode(np,arc.get(P+'behavior.leaf',receipts['behavior.leaf']),receipts['behavior.leaf'])
        obs=b['obs'].reshape(-1,103);raw=b['raw'].reshape(-1,29)
        need(len(obs)==len(raw)==262144 and obs.dtype==raw.dtype==np.float32,'R4 archived row coverage')
        mean=w["['normalizer'].mean['state']"];std=w["['normalizer'].std['state']"]
        need(mean.dtype==std.dtype==np.float32 and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std>0),'R4 normalizer')
        # Scope x64 around candidate construction, tracing, dispatch, and device_get.
        # Never change global precision or execute a native simulator.
        with enable_x64():
            norm=namedtuple('R4Norm','mean std')({'state':jp.asarray(mean)},{'state':jp.asarray(std)})
            params={'params':{}}
            for i in range(4):
                prefix="['params'].policy['params']['hidden_%d']"%i
                params['params']['hidden_'+str(i)]={k:jp.asarray(w[prefix+"['"+k+"']"]) for k in ('kernel','bias')}
            base=make_production_network(jax,jp,networks,stats)
            network=bind_candidate_network(jax,jp,base)
            fn=network.policy_network.apply;dist=network.parametric_action_distribution
            for i in range(0,len(obs),8192):
                sl=slice(i,i+8192)
                z=jp.asarray(raw[sl]);o={'state':jp.asarray(obs[sl])}
                logits=fn(norm,params,o)
                delivered=dist.log_prob(logits,z)
                post=dist.postprocess(z)
                lp,l,a=map(np.asarray,jax.device_get((delivered,logits,post)))
                need(l.dtype==lp.dtype==a.dtype==np.float32 and lp.shape==(len(obs[sl]),) and l.shape==(len(obs[sl]),58)
                     and np.isfinite(l).all() and np.isfinite(lp).all() and np.isfinite(a).all(),'R4 actual CPU dtype/finite')
                expected=np.tanh(raw[sl].astype(np.float64))
                need(float(np.max(abs(a-expected)))<=c['limits']['action_abs'],'R4 raw action postprocess identity')
                ref=density_reference(np,raw[sl],actor_candidate(np,w,obs[sl],round_layers=False))
                rnd=density_reference(np,raw[sl],actor_candidate(np,w,obs[sl],round_layers=True))
                own=density_reference(np,raw[sl],l)
                err=abs(lp-ref);peak=max(peak,float(err.max()));density_peak=max(density_peak,float(abs(lp-own).max()))
                rd=abs(own-rnd);round_peak=max(round_peak,float(rd.max()))
                violations+=int((err>c['limits']['logprob_abs']).sum())
                round_violations+=int((rd>c['limits']['logprob_abs']).sum())
                count+=len(lp)
                if i<=65606<i+len(lp):
                    k=65606-i;failed=dict(actual=float(lp[k]),reference=float(ref[k]),absolute_error=float(err[k]))
            # Synthetic density gradient against independent analytic derivative.
            p=jp.asarray(np.tile(np.array([.1]*29+[-.5]*29,np.float32),(2,1)))
            z=jp.asarray(np.full((2,29),.3,np.float32))
            grad=np.asarray(jax.device_get(jax.grad(lambda x:jp.sum(dist.log_prob(x,z)))(p)))
            mu,s=np.split(np.asarray(p,np.float64),2,axis=-1);sig=np.logaddexp(0.,s)+.001
            d=np.asarray(z,np.float64)-mu
            ref_grad=np.concatenate((d/sig**2,(d*d/sig**3-1/sig)/(1+np.exp(-s))),axis=-1)
            need(np.isfinite(grad).all() and grad.dtype==np.float32,'R4 density synthetic AD finite')
            grad_error=float(abs(grad-ref_grad).max())
    need(jax.config.x64_enabled==old_x64 and count==262144 and failed is not None,'R4 CPU scope/coverage')
    report=dict(schema='LF1_R4_CPU_FORWARD_1',archive_sha256=verified['archive_sha256'],rows=count,failed_row=failed,
                max_logprob_error=peak,max_density_delta=density_peak,max_rounded_reference_delta=round_peak,
                violations=violations,rounded_reference_violations=round_violations,synthetic_density_gradient_max_abs=grad_error,
                backend='cpu',jax_version=jax.__version__,x64_scope_restored=True,original_r2_stop_preserved=True,
                actual_cpu_forward_pass=violations==0 and round_violations==0,gradient_numerically_approved=False,
                native_verified=False,physical_safety_qualified=False,scientific_acceptance=False,production_admission=False,
                zero_native=True,zero_fit=True,zero_ppo_sgd=True,runtime_authorized=False)
    print('LF1_R4_CPU_REPORT '+json.dumps(report,sort_keys=True,allow_nan=False),flush=True)
    need(report['actual_cpu_forward_pass'],'R4 CPU numerical gate')
    return report

def static(root):
    """Historical integrated host suite with archive-aware seed bridge.
    Not a new static seal or production admission.
    """
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'LF0_NATIVE_ROLE' not in os.environ,'R4 CPU-only environment')
    from .lf1_r3_research import preflight
    from .lf1_seed_scope import _r15_function,verify_lf1_seeds
    from . import native_qualification as nq
    preflight(root)
    with R2Archive(root) as a:
        a.verify();extra=a.seed_metadata()
        def verify(path,c):return verify_lf1_seeds(path,c,extra=extra)
        _r15_function(nq.static_admission,verify_seeds=verify)(root)

if __name__=='__main__':
    import sys
    root=Path(__file__).resolve().parents[2]
    if sys.argv[1:]==['forward']:run(root)
    elif sys.argv[1:]==['static']:static(root)
    else:raise ValueError('R4 CPU forward/static only')
