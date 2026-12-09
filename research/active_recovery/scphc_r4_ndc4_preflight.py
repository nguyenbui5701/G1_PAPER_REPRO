"""NDC4 inherited exact preflight; immutable NDC1/2/3 STOP evidence."""
import os, shutil, subprocess, sys
from pathlib import Path
from .scphc_r4_ndc3_preflight import req, pinned, verify_l1, verify_ndc1_stop, verify_ndc2_stop, L1_HEAD, L1_OUT, L1_PINS, NDC1_HEAD, BOOT, BUDGET
from .scphc_r4_ndc4_static import verify_stop, NDC3_HEAD

def run(root, expected_head, *, runtime_auth=None):
    from importlib.machinery import PathFinder
    from importlib import metadata
    from . import scphc_r4_repair_admission as admission
    from . import hard30 as h, scphc_r3_binding as rb, scphc_r4_l1_dispatch as historical
    import m463_push_ppo_train as trainer
    root=Path(root).resolve()
    def git(*args):return subprocess.check_output(['git','-C',str(root),*args],timeout=30)
    req(Path.cwd().resolve()==root and Path(__file__).resolve()==root/'research/active_recovery/scphc_r4_ndc4_preflight.py','ROOT')
    req(git('rev-parse','HEAD').decode().strip()==expected_head and not git('status','--porcelain','--untracked-files=no'),'HEAD_OR_DIRTY')
    req(admission.no_native() and trainer.ssrpc_static_no_native(),'PREIMPORT')
    allowed=set()
    if runtime_auth is None:
        req(git('show','HEAD:G1_RESEARCH_RULES.md')==git('show',NDC3_HEAD+':G1_RESEARCH_RULES.md'),'ROOT_MARKER_CHANGED')
    else:
        from . import scphc_r4_ndc4_authority as authority, scphc_r4_ndc4_live_sources as live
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
    verify_stop(root)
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

