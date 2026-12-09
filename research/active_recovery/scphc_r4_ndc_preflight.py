"""Read-only target admission for the NDC1 review route; never runs PPO.
The historical L1 authorization is consumed. This module cannot authorize or
reserve an attempt. It is also intended as a callable preflight for a future
separately authorized launcher.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

L1_HEAD = '4465675b1529c2caf63e0bf95289a53211070dbf'
L1_OUT = 'm463_runs/m470_h4_iarl_v1_scphc_r4_l1'
L1_PINS = {'report.json': '226682347735e314e181188604f51219d51ea705547d19aa53ce51911a00a819',
           'producer.log': '3ee67aeb3161b3b535468202cfeed906ba72a4bf1efe60df6a7078665476e294',
           'supervisor.failed.json': '04d839a73204245347f962c23df8e1ee917492150ae519c00649b2505654fe9b'}
L1_LOG = '9efff58908e1a0524e06c059596bdc425ded5ba6f883e0c062c880b9a6f635c1'
BOOT = 'afd9a7f1f1cc82040267b9099112b3fbb015e401ecc8677db1f03ccbfdf9d7c1'
BUDGET = dict(training=29884416, optimizer=4560, evaluation=12000,
              train_reset_lanes=65536, eval_reset_lanes=12)


def req(ok, label):
    if not ok: raise ValueError('R4_NDC_TARGET_'+label)


def pinned(path, expected, cap):
    path=Path(path)
    req(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=cap,'EVIDENCE_FILE_'+path.name)
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    req(h.hexdigest()==expected,'EVIDENCE_PIN_'+path.name)
    return expected


def verify_l1(root):
    """Bind the supplied historical STOP to the durable prefix; no reuse."""
    out=Path(root)/L1_OUT
    req(out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'L1_PATH')
    for name,pin in L1_PINS.items():pinned(out/name,pin,128*1024**2 if name=='report.json' else 65536)
    log=Path(str(out)+'_outer.log');pinned(log,L1_LOG,16*1024**2)
    receipt=Path(str(out)+'_outer.receipt.json')
    req(receipt.is_file() and not receipt.is_symlink() and 0<receipt.stat().st_size<=65536,'L1_RECEIPT_FILE')
    r=json.loads(receipt.read_bytes())
    req(r==dict(authorization_head=L1_HEAD,outer_log_sha256=L1_LOG,outer_rc=1,
                promotion_authorized=False,status='STOP',stored_log_bytes=9660,tee_rc=0)
        and type(r['outer_rc']) is int and type(r['tee_rc']) is int and log.stat().st_size==9660,'L1_OUTER')
    raw=json.loads((out/'supervisor.failed.json').read_bytes());p=raw['partial'];link=p['r4_prefix']
    req(raw['status']=='STOP' and p['status']=='STOP_PARTIAL' and
        link['audited_chunks']==link['receipt_count']==link['learning']['receipt_count']==20 and
        p['budget']['recorded']['training']==24903680 and p['budget']['recorded']['optimizer']==3800 and
        raw['promotion_authorized'] is False,'L1_PREFIX')
    req('M470_H4X_STORAGE_CAP' in (out/'producer.log').read_text(),'L1_FAILURE')
    return dict(authorization_head=L1_HEAD,committed_chunks=20,training=24903680,optimizer=3800,
                status='STOP',report_sha256=L1_PINS['report.json'],promotion_authorized=False)



NDC1_HEAD='1a1b6ca10ac0a5516bd6e6cf0933cbbdb222a31c'
NDC1_OUT='m463_runs/m470_h4_iarl_v1_scphc_r4_ndc1'
NDC1_PINS={
    'attempt.json':(1014,'477d2725d65e7fc6affdd1c2b14b0b739e82299b2a775bd6d187a2389f3a8cf9'),
    'focused.log':(13317,'d61be107c73d5204885d3f4ea722d4862561d0e4e29155ccf5cb9d3411dcdc4e'),
    'admission.json':(1128,'5b8f09c4dfd79274bb9c7f62609e79f8d5e4c7218a475a5355f111fa4c1f7630'),
    'producer.log':(2783,'ef1f7c5593121e0ece4e594bfeabaf5c00da68e2a61f766581f12c38ff3338cd'),
    'dispatch.sources.json':(1128,'5b8f09c4dfd79274bb9c7f62609e79f8d5e4c7218a475a5355f111fa4c1f7630'),
    'worker.started.json':(943,'fc66c5302dae748ccd271bf73683f4a68b675df18205b321685c529bb8668542'),
    'm463_brax_ppo_instrumented.py':(50352,'74720d9e23d7f262a270d068d66ef6fc873179edb32f913bbcc43cf5bc055b56'),
    'report.json':(11298,'a8dac622181a3641901caf27bbd8a7a2aa6ffe97b32276d1abe431f6fde6180a'),
    'dispatch.started.json':(2166,'8698e974344492717929126d17981198bc9ed34db81f0b2da5f04db6823bfa9d'),
    'supervisor.failed.json':(218,'7c7ac759d5270f718c0168c7a38fdfff89e9bbac4a56524bec96ca2be6d67a9a')}
NDC1_OUTER={
    '_outer.log':(1456,'b12e140f5d9d7d8c6f26bb071e284919c36c31ac5918a6c91973fee99b851ee7'),
    '_outer.receipt.json':(282,'78e9b536549dabc7ca0e1da13f41bfcfdb591e517da81bfe620995abed16d663')}


def verify_ndc1_stop(root):
    """Exact uploaded STOP inventory; never claims a candidate or opens authority."""
    out=Path(root)/NDC1_OUT
    req(out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'NDC1_PATH')
    req({p.name for p in out.iterdir()}==set(NDC1_PINS),'NDC1_INVENTORY')
    for name,(size,pin) in NDC1_PINS.items():
        p=out/name
        pinned(p,pin,size)
        req(p.stat().st_size==size,'NDC1_SIZE_'+name)
    for suffix,(size,pin) in NDC1_OUTER.items():
        p=Path(str(out)+suffix)
        pinned(p,pin,size)
        req(p.stat().st_size==size,'NDC1_OUTER_SIZE')
    r=json.loads((out/'report.json').read_bytes())
    b=r['budget']
    req(r['status']=='STOP' and b['attempted']==dict(training=0,optimizer=0,evaluation=0,train_reset_lanes=8192,eval_reset_lanes=0)
        and b['recorded']==dict.fromkeys(BUDGET,0) and b['complete'] is False and not r['artifacts'] and not r['r4_records']
        and not r['r4_learning_records'],'NDC1_STOP_BUDGET')
    return dict(status='EXACT_NDC1_STOP_VERIFIED',authorization_head=NDC1_HEAD,
                artifacts=len(NDC1_PINS)+len(NDC1_OUTER),recorded=b['recorded'],production_authorized=False,promotion_authorized=False)


def run(root, expected_head, *, runtime_auth=None):
    from importlib.machinery import PathFinder
    from importlib import metadata
    from . import scphc_r4_repair_admission as admission
    from . import hard30 as h, scphc_r3_binding as rb, scphc_r4_l1_dispatch as historical
    import m463_push_ppo_train as trainer
    root=Path(root).resolve()
    def git(*args):return subprocess.check_output(['git','-C',str(root),*args],timeout=30)
    req(Path.cwd().resolve()==root and Path(__file__).resolve()==root/'research/active_recovery/scphc_r4_ndc_preflight.py','ROOT')
    req(git('rev-parse','HEAD').decode().strip()==expected_head and not git('status','--porcelain','--untracked-files=no'),'HEAD_OR_DIRTY')
    req(admission.no_native() and trainer.ssrpc_static_no_native(),'PREIMPORT')
    allowed=set()
    if runtime_auth is None:
        req(git('show','HEAD:G1_RESEARCH_RULES.md')==git('show',L1_HEAD+':G1_RESEARCH_RULES.md'),'ROOT_MARKER_CHANGED')
    else:
        from . import scphc_r4_ndc_authority as authority, scphc_r4_ndc_live_sources as live
        req(authority.authorize(root)==runtime_auth,'RUNTIME_AUTH')
        allowed={live.ROLE,live.BOOT_ROLE}
        if live.ROLE in os.environ or live.BOOT_ROLE in os.environ:
            req(os.environ.get(live.ROLE) in ('producer','reader') and os.environ.get(live.BOOT_ROLE)==BOOT,'RUNTIME_ROLE')
    req(not any(k.startswith(('IARL_V1_SCPHC_','IARL_SCPHC_','R4_L1_')) and k not in allowed for k in os.environ),'STALE_ROLE')
    req(historical.CAP==rb.numerical_contract()['budget']==BUDGET,'INHERITED_BUDGET')
    q=rb.numerical_contract()
    req(q['rollouts']==[5,5,5,4]*6 and q['lanes']==8192 and q['unroll']==32 and sum(q['exposure_inventory'])+q['additional_dose_floors']==392 and q['scientific_gates']==14,'INHERITED_GATES')
    req(shutil.disk_usage(root/'m463_runs').free>=2*1024**3+512*1024**2+64*1024**2,'DISK_RESERVE')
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


if __name__=='__main__':
    req(len(sys.argv)==2 and len(sys.argv[1])==40 and all(k in '0123456789abcdef' for k in sys.argv[1]),'HEAD_ARG')
    print(json.dumps(run(Path.cwd(),sys.argv[1]),sort_keys=True,separators=(',',':')),flush=True)
