"""M41 R5B focused CUDA numerical / compiled model qualification.
No trainer dispatch, environment reset/step, checkpoint mutation or physical rollout.
R5A and historical LC fixtures are pinned; runtime remains hard held.
"""
import argparse
import copy
import hashlib
import json
import os
import subprocess
import types
from pathlib import Path
from importlib.machinery import PathFinder
from . import production as p, core, integration
from ..lc import held as h, production as lc, qualify as old

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'m463_runs/m470_h4_m41_rac_r5b_qual.json'
R5A_HEAD='9a8bf1352d83b2a5275219a37a62e0198bc685fc'
R5A_GENERATED='17692cab3c6812c192fed1953d588db826070c426879dceb65140283def121f3'
R5A_SOURCE='36f6a8a9d7bbf477c6869d39721cd88dc5d480bd4f3d42474292b18edd1e13bc'
STEM='m470_h4_m41_rac_r5a_qual'
PINS={'.json':'c26e9036cef788d61075a287fadd3e85a3cb9bdf4643d3a07cead021a6717889',
      '_outer.log':'1f3839bc0e2ca18531cce9b8532a680d1b786374fa95b5e81680fd0d022beeb5',
      '_outer.receipt.json':'1f6a855754e3527988895ec26b0ebaf3855b1dffa4c848d3dbc60993ba501e2f'}
LAUNCHER='m463_iarl_rac_r5b_launcher.sh'
def req(ok,name):
    if not bool(ok):raise RuntimeError('RAC_R5B_'+name)

def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],timeout=45).strip().decode()

def prior():
    evidence=ROOT/'docs/research_rules/evidence/M41_R5A'
    raw={}
    for s,sha in PINS.items():
        f=evidence/(STEM+s)
        req(f.is_file() and not f.is_symlink(),'EVIDENCE_PATH')
        raw[s]=f.read_bytes()
        req(lc.sha(raw[s])==sha,'EVIDENCE_PIN '+s)
    q=json.loads(raw['.json']);r=json.loads(raw['_outer.receipt.json']);log=raw['_outer.log'].splitlines()
    req(q['status']=='RAC_R5A_SOURCE_QUALIFICATION_PASS' and
        r['status']=='CAPTURE_COMPLETE' and q['source_head']==r['source_head']==R5A_HEAD and
        r['outer_rc']==r['tee_rc']==0 and r['stored_log_bytes']==len(raw['_outer.log']) and
        r['host_report_sha256']==PINS['.json'] and r['outer_log_sha256']==PINS['_outer.log'] and
        q['generated_sha256']==R5A_GENERATED and
        q['source_sha256']==lc.sha(lc.canonical(q['source']).encode())==R5A_SOURCE and
        log.count(('RAC_R5A_SOURCE_QUALIFICATION_PASS '+PINS['.json']).encode())==1 and
        log[-1:]==[b'RAC_R5A_HOST_EXIT_OK'],'PRIOR')
    cb=q['callback_reader']
    req(cb['chunks']==8 and cb['epochs']==2 and cb['metric_keys']==810 and
        cb['exposure_checks']==110 and cb['callback_mutations']==3 and cb['reader_mutations']==4 and
        cb['prefix_lengths']==9 and cb['fixture_only'] is True and
        q['hold_rejections']==8 and q['raw_extra_bytes']==127*1024**2 and
        q['runtime_held'] is True and q['training_authorized'] is False,'PRIOR_SCOPE')
    pins=p.source_identity(ROOT)
    req(set(pins)==set(q['source'])|{'research/active_recovery/rac/qualify.py'} and
        all(pins[k]==v for k,v in q['source'].items()),'R5A_SOURCE_UNCHANGED')
    for name in (LAUNCHER,):
        f=ROOT/name
        req(f.is_file() and not f.is_symlink() and
            h.git_blob(f.read_bytes())==git('rev-parse','HEAD:'+name),'LAUNCHER_PIN')
        pins[name]=lc.sha(f.read_bytes())
    for suffix,sha in PINS.items():
        name=str((evidence/(STEM+suffix)).relative_to(ROOT))
        req(h.git_blob(raw[suffix])==git('rev-parse','HEAD:'+name),'TRACKED_EVIDENCE')
        pins[name]=sha
    return dict(sorted(pins.items()))

def loss_fixture():
    """Exact reversible projection of the qualified LC fixture, on RAC reward."""
    pairs=(
        ("    sys.path.insert(0,str(ROOT.parent/'G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1'))\n"
         "    from nvcc_compat import apply\n"
         "    print('LC_NVCC_COMPAT',apply(),flush=True)\n",
         "    # Bootstrap already completed by exact check_source_and_config.\n"),
        ("    data=types.Transition(observation=obs,action=dist.postprocess(action),reward=base+delta,discount=discount,\n",
         "    negative=jp.broadcast_to(jp.arange(T)%4==1,(B,T))\n"
         "    tag=jp.where(negative,jp.int32(h.BITS['eligible']),tag)\n"
         "    lc_reward=jp.where(negative,base,base+delta)\n"
         "    reward,desired=rac_core.apply(jp,lc_reward,jp.ones_like(lc_reward),jp.ones_like(negative),negative.astype(jp.float32)*.5)\n"
         "    data=types.Transition(observation=obs,action=dist.postprocess(action),reward=reward,discount=discount,\n"),
        ("'ptr_clear_delivered':base,h.CREDIT_KEY:tag",
         "'ptr_clear_delivered':base,'iarl3_delivered':lc_reward,h.CREDIT_KEY:tag"),
        ("    shadow=lc.build_shadow_loss()\n","    shadow=rac_integration.build_shadow_loss()\n"),
        ("**d.extras['state_extras'],h.CREDIT_KEY:",
         "**d.extras['state_extras'],'iarl3_delivered':base,h.CREDIT_KEY:"),
        ("        old=functools.partial(losses.compute_ppo_loss,**kw)\n",
         "        old=functools.partial(lc.build_shadow_loss(),**kw)\n"),
        ("        if zero:\n            req(all(float(v)==0",
         "        req(int(mn['rac_loss_shadow_nonfinite_visits'])==0 and int(mn['rac_loss_negative_visits'])==(0 if zero else B*T//4),'RAC_VISITS')\n"
         "        req(all(np.isfinite(np.asarray(jax.device_get(v))).all() for v in mn.values()),'RAC_FINITE')\n"
         "        if not zero:\n"
         "            lc_data=d._replace(reward=d.extras['state_extras']['iarl3_delivered'])\n"
         "            (lv,lm),lg=old_grad(params,norm,lc_data,keys[5])\n"
         "            req(float(mn['rac_loss_all_raw_difference_sum'])!=0,'RAC_MATERIAL_SHADOW')\n"
         "            req(any(np.asarray(jax.device_get(a)).tobytes()!=np.asarray(jax.device_get(b)).tobytes() for a,b in zip(jax.tree_util.tree_leaves(go),jax.tree_util.tree_leaves(lg))),'RAC_ACTUAL_GRADIENT_EFFECT')\n"
         "        if zero:\n            req(all(float(v)==0"),
        ("print('LC_LOSS_CASE_PASS',label,flush=True)","print('RAC_LOSS_CASE_PASS',label,flush=True)"),
    )
    fn=h._build(old,'loss_qualification','e6d988683267883ae0de353ca664b2b560ba0b79',pairs,
                {'rac_core':core,'rac_integration':integration})
    result=fn()
    req(result['bitwise'] is True and result['disposable_update_pairs']==6 and
        [x['case'] for x in result['cases']]==['normalized','zero_delta','unnormalized'],'LOSS')
    return result

def compiled_layout_fixture(api,parent):
    """Exact constructor code with private fixture-only context, not runtime admission."""
    import jax
    import jax.numpy as jp
    import numpy as np
    import mujoco
    import m463_coverage_env as legacy
    from importlib.metadata import version
    req(version('mujoco')=='3.2.7' and version('mujoco-mjx')=='3.2.7','MUJOCO_VERSION')
    cfg=copy.deepcopy(api['source_cfg']);cfg.push_config.enable=False
    req(cfg.to_dict()['reward_config']==parent['reward'],'MODEL_REWARD')
    ctx=dict(root=ROOT,config=cfg,environment=None,env_type=None)
    ns=dict(vars(p),require_context=lambda:ctx)
    ns['constructor_admission']=types.FunctionType(p.constructor_admission.__code__,ns)
    initialize=types.FunctionType(p.initialize.__code__,ns)
    factory=h._build(integration,'make_environment',p.INTEGRATION_BLOB,(
        ("            raise RuntimeError('RAC_CONSTRUCTOR_HOLD')\n",
         "            initialize_rac(self,config)\n"),),{'initialize_rac':initialize})
    cls=factory(legacy.PTRClearHeldCoverageJoystick,jp,legacy.r11_sample)
    ctx['env_type']=cls
    env=cls(config=cfg)
    req(ctx['environment'] is env and env.action_size==29 and float(env.dt)==.02,'CONSTRUCTOR')
    # Real pinned randomizer on small synthetic key batch, not a reset or rollout.
    rng=jax.random.split(jax.random.PRNGKey(8401),8)
    model,axes=api['randomizer'](env.mjx_model,rng)
    fields=integration.check_dr_layout(env,model,axes)
    req(len(fields)==17,'DR_FIELDS')
    from types import SimpleNamespace as S
    # Same audited fields, one changed DR axis; no mutation of actual model.
    probe=S(**{k:getattr(axes,k) for k in fields},opt=axes.opt)
    probe.actuator_ctrlrange=0
    p.qual_reject(lambda:integration.check_dr_layout(env,model,probe),'RAC_DR_FIELD actuator_ctrlrange')
    pose,scale,bounds,limited=map(jp.asarray,env._rac_layout)
    # Independent compiled JAX request reconstruction, not actual native step ctrl.
    a=jp.stack([jp.zeros(29,jp.float32),jp.ones(29,jp.float32),
                -jp.ones(29,jp.float32),jp.full((29,),.5,jp.float32)])
    u=jax.jit(lambda action:pose+action*scale)(a)
    mask,z,ok=jax.jit(lambda x:core.envelope(jp,x,bounds,limited))(u)
    rm,rz,valid=jax.jit(lambda x:core.from_action(jp,x,pose,scale,bounds,limited))(a)
    req(bool(jp.all(ok&valid)) and bool(jp.all(mask==rm)) and bool(jp.all(core.exact(jp,z,rz))),'ACTION_RECONSTRUCT')
    e=jp.ones((4,),jp.int32);base=jp.zeros((4,),jp.float32)
    actual,_=core.apply(jp,base,e,valid,z)
    flag=(mask!=0).astype(jp.int32)
    audit=jax.jit(lambda m,v,r:core.audit(jp,r,base,base,e,jp.zeros_like(e,dtype=bool),flag,m,v,(rm,rz,valid))[0])
    req(not bool(jp.any(audit(mask,z,actual))),'AUDIT_POSITIVE')
    for m,v,r in ((mask.at[0].set(-1),z,actual),(mask,z.at[0].set(jp.nan),actual),
                  (mask,z,actual.at[0].add(jp.float32(.001)))):
        req(bool(audit(m,v,r)[0]),'AUDIT_MUTATION')
    return dict(compiled_model=True,private_constructor=True,actuators=29,dr_fields=len(fields),
                dr_lanes=8,dr_negative=1,action_fixture_rows=4,audit_mutations=3,
                native_step_witness_verified=False,physical_transitions=0)

def main():
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser();parser.add_argument('--expected-head',required=True);args=parser.parse_args()
    req(git('rev-parse','HEAD')==args.expected_head and git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
        and not git('status','--porcelain','--untracked-files=no') and
        git('rev-parse','HEAD:G1_RESEARCH_RULES.md')==p.QUAL_ROOT_BLOB and
        t.ssrpc_static_no_native() and not OUT.exists() and not OUT.is_symlink() and
        not (ROOT/p.OUT).exists() and not (ROOT/p.OUT).is_symlink(),'HEAD_HOLD')
    pins=prior()
    prior_lc=lc.qualification(ROOT)
    brax=PathFinder.find_spec('brax')
    req(brax is not None and brax.origin is not None,'BRAX')
    b=Path(brax.origin).resolve().parent
    for rel,blob in prior_lc['dependency_blobs'].items():
        req(h.git_blob((b/rel).read_bytes())==blob,'DEPENDENCY '+rel)
    source,_=p.generated_source((b/'training/agents/ppo/train.py').read_bytes())
    req(lc.sha(source.encode())==R5A_GENERATED,'GENERATED')
    from ..v3.admission import parent_evidence
    parent=parent_evidence(ROOT)
    req(parent['parent_pins'][t.PTR_CLEAR_FULL]==p.PARENT,'PARENT')
    req(t.ssrpc_static_no_native(),'PREFLIGHT_NATIVE')
    from m462_ppo_warmstart_run import check_source_and_config,GPUMonitor
    with GPUMonitor() as monitor:
        api=check_source_and_config('A')
        layout=compiled_layout_fixture(api,parent)
        print('RAC_R5B_LAYOUT_PASS '+lc.canonical(layout),flush=True)
        loss=loss_fixture()
    gpu=monitor.snapshot()
    req(gpu['total_mib']==12288 and gpu['peak_used_mib'] is not None and
        0<gpu['peak_used_mib']<.95*12288 and not gpu['sampler_errors'],'GPU')
    req(git('rev-parse','HEAD')==args.expected_head and not git('status','--porcelain','--untracked-files=no'),'FINAL_HEAD')
    for fn in (p.authorization,p.runtime_main,p.generated_guard,p.prepare_environment,p.require_context):
        p.qual_reject(fn,'RAC_PRODUCTION_RUNTIME_HELD')
    report=dict(status='RAC_R5B_NUMERICAL_MODEL_QUALIFICATION_PASS',source_head=args.expected_head,
        source=pins,source_sha256=lc.sha(lc.canonical(pins).encode()),r5a_report_sha256=PINS['.json'],
        generated_sha256=R5A_GENERATED,parent_sha256=p.PARENT,layout=layout,loss=loss,gpu=gpu,
        raw_extra_bytes=core.RAW_EXTRA_BYTES,runtime_held=True,training_authorized=False,
        zero_native_execution=False,zero_physical_transitions=True,zero_training_optimizer_updates=True,
        actual_sticky_execution_verified=False,typed_restore_verified=False,
        full_rollout_peak_vram_verified=False,final_artifact_reader_verified=False,
        full_r5_complete=False,promotion_authorized=False)
    payload=(lc.canonical(report)+'\n').encode()
    req(len(payload)<=65536,'REPORT_CAP')
    with OUT.open('xb') as f:
        f.write(payload);f.flush();os.fsync(f.fileno())
    print('RAC_R5B_NUMERICAL_MODEL_QUALIFICATION_PASS '+lc.sha(payload),flush=True)

if __name__=='__main__':main()
