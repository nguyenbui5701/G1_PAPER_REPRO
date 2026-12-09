"""NDC3 read-only preflight; preserves NDC1 receipt shape for exact graph replay."""
import json, os, shutil, subprocess, sys
from . import scphc_r4_ndc2_authority as old_authority
from pathlib import Path
from .scphc_r4_ndc_preflight import req, pinned, verify_l1, verify_ndc1_stop, L1_HEAD, L1_OUT, L1_PINS, NDC1_HEAD, BOOT, BUDGET

NDC2_HEAD='98e66da3e5010cff6af9d1ed29974cd6bd50fc59'
NDC2_OUT='m463_runs/m470_h4_iarl_v1_scphc_r4_ndc2'
NDC2_SEAL_SHA='a3c8c8fb25da252c7e6825fc877a2380298f7311fbb76d9e2afcde5d0a0c52ab'
NDC2_PINS={
    'attempt.json':(1136,'dc696b3bb66e8bb2cd5afe0a3d7de5467d639b87df3dd06c86864ae2d54d88ea'),
    'focused.log':(1363,'58447d398ee0966e5bb9c8761fcf21494ceb1d6f7ed4b8c4cc85b1720c2811c6'),
    'supervisor.failed.json':(192,'abd88fb94621e982e8027a4b4159e4498b22beca9d325a845734edd659882e6a')}
NDC2_OUTER={
    '_outer.log':(1426,'0d240d2c46879873f2b8413add0081d27e30bea092fc1b0a58c1b69c459af413'),
    '_outer.receipt.json':(282,'2751975da896fae858ecb5e578d2df99529827f90273ef3908fbb5f8b624e2a5')}

def verify_ndc2_stop(root):
    """Bind all five supplied durable STOP files; no producer or checkpoint."""
    root=Path(root).resolve();out=root/NDC2_OUT
    req(out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'NDC2_PATH')
    req({p.name for p in out.iterdir()}==set(NDC2_PINS),'NDC2_INVENTORY')
    for n,(size,digest) in NDC2_PINS.items():
        p=out/n;pinned(p,digest,size);req(p.stat().st_size==size,'NDC2_SIZE_'+n)
    for suffix,(size,digest) in NDC2_OUTER.items():
        p=Path(str(out)+suffix);pinned(p,digest,size);req(p.stat().st_size==size,'NDC2_OUTER_SIZE')
    root_bytes=old_authority.git(root,'show',NDC2_HEAD+':'+old_authority.ROOT)
    lines=[x for x in root_bytes.splitlines() if x.startswith((old_authority.MARKER+': ').encode())]
    req(len(lines)==1,'NDC2_MARKER')
    old_auth=json.loads(lines[0].split(b': ',1)[1])
    attempt=json.loads((out/'attempt.json').read_bytes())
    req(set(attempt)=={'authorization','authorization_head','parent_pid'} and attempt['authorization']==old_auth
        and attempt['authorization_head']==NDC2_HEAD and type(attempt['parent_pid']) is int and attempt['parent_pid']>1,'NDC2_ATTEMPT')
    req(json.loads((out/'supervisor.failed.json').read_bytes())==dict(error="ValueError('NDC2_RUNTIME_CHILD_RC_1')",
        partial=dict(credited_chunks=None,promotion_authorized=False,status='STOP_BEFORE_ADMISSION'),
        promotion_authorized=False,status='STOP'),'NDC2_STOP')
    req(json.loads(Path(str(out)+'_outer.receipt.json').read_bytes())==dict(authorization_head=NDC2_HEAD,
        error="ValueError('NDC2_RUNTIME_CHILD_RC_1')",outer_log_sha256=NDC2_OUTER['_outer.log'][1],
        outer_rc=1,promotion_authorized=False,status='STOP',stored_log_bytes=1426),'NDC2_RECEIPT')
    req('NDC2_RUNTIME_FOCUSED_INVENTORY' in (out/'focused.log').read_text(),'NDC2_FAILURE')
    pinned(root/old_authority.SEAL,NDC2_SEAL_SHA,65536)
    return dict(status='EXACT_NDC2_STOP_VERIFIED',authorization_head=NDC2_HEAD,
                artifacts=5,producer_started=False,promotion_authorized=False)

def run(root, expected_head, *, runtime_auth=None):
    from importlib.machinery import PathFinder
    from importlib import metadata
    from . import scphc_r4_repair_admission as admission
    from . import hard30 as h, scphc_r3_binding as rb, scphc_r4_l1_dispatch as historical
    import m463_push_ppo_train as trainer
    root=Path(root).resolve()
    def git(*args):return subprocess.check_output(['git','-C',str(root),*args],timeout=30)
    req(Path.cwd().resolve()==root and Path(__file__).resolve()==root/'research/active_recovery/scphc_r4_ndc3_preflight.py','ROOT')
    req(git('rev-parse','HEAD').decode().strip()==expected_head and not git('status','--porcelain','--untracked-files=no'),'HEAD_OR_DIRTY')
    req(admission.no_native() and trainer.ssrpc_static_no_native(),'PREIMPORT')
    allowed=set()
    if runtime_auth is None:
        req(git('show','HEAD:G1_RESEARCH_RULES.md')==git('show',NDC2_HEAD+':G1_RESEARCH_RULES.md'),'ROOT_MARKER_CHANGED')
    else:
        from . import scphc_r4_ndc3_authority as authority, scphc_r4_ndc3_live_sources as live
        req(authority.authorize(root)==runtime_auth,'RUNTIME_AUTH')
        allowed={live.ROLE,live.BOOT_ROLE}
        if live.ROLE in os.environ or live.BOOT_ROLE in os.environ:
            req(os.environ.get(live.ROLE) in ('producer','reader') and os.environ.get(live.BOOT_ROLE)==BOOT,'RUNTIME_ROLE')
    req(not any(k.startswith(('IARL_V1_SCPHC_','IARL_SCPHC_','R4_L1_')) and k not in allowed for k in os.environ),'STALE_ROLE')
    req(historical.CAP==rb.numerical_contract()['budget']==BUDGET,'INHERITED_BUDGET')
    q=rb.numerical_contract()
    req(q['rollouts']==[5,5,5,4]*6 and q['lanes']==8192 and q['unroll']==32 and sum(q['exposure_inventory'])+q['additional_dose_floors']==392 and q['scientific_gates']==14,'INHERITED_GATES')
    req(shutil.disk_usage(root/'m463_runs').free>=2*1024**3+512*1024**2+64*1024**2,'DISK_RESERVE')
    verify_ndc1_stop(root)
    verify_ndc2_stop(root)
    l1=verify_l1(root)
    historical.verify_prior(root) # evidence-only, never authorize/reserve/main
    parent=h.parent_evidence(root)
    trainer.ptr_clear_bootstrap(historical.args_for(root))
    req(trainer.ssrpc_bootstrap_identity(root)==BOOT,'BOOTSTRAP')
    versions={k:metadata.version(k) for k in ('jax','jaxlib','jax-cuda12-plugin','jax-cuda12-pjrt','mujoco','mujoco-mjx')}
    req(all(versions[k]=='0.4.35' for k in ('jax','jaxlib','jax-cuda12-plugin','jax-cuda12-pjrt')) and versions['mujoco']==versions['mujoco-mjx']=='3.2.7','PACKAGE_VERSIONS')
    pg=PathFinder.find_spec('mujoco_playground',sys.path);br=PathFinder.find_spec('brax',sys.path)
    req(pg is not None and pg.origin and br is not None and br.origin,'PACKAGE_PATH')
    js=Path(pg.origin).resolve().parent/'_src/locomotion/g1/joystick.py'
    train=Path(br.origin).resolve().parent/'training/agents/ppo/train.py'
    result=admission.static_admission(root,js,train,expected_head=expected_head,nominal_treatment=True)
    req(result['status']=='R4_REPAIR_STATIC_ADMISSION_HELD_PASS' and result['nominal_treatment'] is True and
        result['numerical_approved'] is False and result['production_authorized'] is False and
        admission.no_native() and trainer.ssrpc_static_no_native(),'POSTIMPORT')
    req(git('rev-parse','HEAD').decode().strip()==expected_head and not git('status','--porcelain','--untracked-files=no'),'POST_HEAD')
    return dict(status='R4_NDC_TARGET_STATIC_HELD_PASS',head=expected_head,bootstrap_sha256=BOOT,
                historical_l1=l1,parent_pins=parent['pins'],versions=versions,admission=result,
                b8_closed=False,numerical_approved=False,marker_issued=False,native_authorized=False,production_authorized=False,promotion_authorized=False)

