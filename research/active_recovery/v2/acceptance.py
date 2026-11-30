"""M38 immutable R4 evidence and separate R5B authorization. R5A remains held."""
import re
from pathlib import Path
from ..acceptance import req,sha,canon,git,pin,read,LEGACY_TRAIN_SHA
from . import config as c
ROOT=Path(__file__).resolve().parents[3]
R4_HEAD='b4713d6b06da83f8e2c39862049eab8908876f13'
R4_REPORT='m470_h4_m38_iarl_v2_host_v1.json'
R4_PINS={
 R4_REPORT:'c55e58b2509c1edea6b5ff42e7f2a7e0519d24fb4d5056a66dc38873830502f5',
 'm470_h4_m38_iarl_v2_host_v1_outer.log':'7b05306c6653fd3a0c65a33c5dbd433c90cc799a685b120e09589bc284a7a5a3',
 'm470_h4_m38_iarl_v2_host_v1_outer.receipt.json':'8674aa6243e0e690466319c28cabf9697536c8574287ee8ee630afe1ea6fda22'}
HELD_SHA='9664c8bec55a015f88b483aa4d1eb4d816312170a2bca0ca1a9bf92d9efc96b3'
R4_SOURCE='150c4fb259fe6fee3ce5f1bbd195095e67283799c4f746d4517cd7da46acaedf'
OUT=Path('m463_runs/m470_h4_m38_iarl_v2')
QUAL=Path('m463_runs/m470_h4_m38_iarl_v2_binding_v1.json')
LAUNCHER='m463_iarl_v2_runtime_launcher.sh'
QUAL_LAUNCHER='m463_iarl_v2_binding_host_launcher.sh'
MARKER='H4IARL_V2_GO'
ID='H4-M38-IARL-V2'
ROLE='IARL_V2_CHILD_ROLE'
BOOT='IARL_V2_BOOTSTRAP_SHA256'
# Only a subsequent explicit Owner acceptance may replace this line.
BINDING_ACCEPTANCE={'source_head': '996fec756aec67450c3499cfb09572fca2474d57', 'source_sha256': '8ea3fc6845151d1c1ea6359a1b3079fde77bde9bc3c72dc8c43bca070296641a', 'report_sha256': 'd3dfaf582998f129e4de12da8bcaa43955b7fbbe2ef6cfc84517efc335339df9', 'log_sha256': '2b76ea814b8e6cfabdb2818e53c220ada803449c726417cb37aedb735255e077', 'receipt_sha256': '7dcc16c52c0e100f1e4ad0aa00729f0b126ca3f1103be7ad20784ddbce503594', 'generated_sha256': '3e7a61d6b6207babb733b3d3f431710e151821efb52f109eabcbe0c8405b9155', 'adapter_sha256': '16f125cff2ab51581ef864a4fe97f54d35e1298a03e3c0d23cbb3f2704323f8a'}
NEW_MODULES=('acceptance','runtime','binding','qualify')
ADMISSION='research/active_recovery/v2/admission.py'

def reverse_admission(raw):
    for old,new in (
        (b"    from .runtime import constructor_admission as claim\n    return claim(environment,config)\n",b"    raise RuntimeError('IARL_V2_RUNTIME_HELD')\n"),
        (b"    from .runtime import require_runtime_context as check\n    return check()\n",b"    raise RuntimeError('IARL_V2_RUNTIME_HELD')\n")):
        req(raw.count(old)==1,'IARL2_ADMISSION_ANCHOR')
        raw=raw.replace(old,new,1)
    return raw

def r4_evidence(root):
    from .host import SCALAR_CASES
    from .ledger import added_check_names,metric_names
    root=Path(root).resolve();runs=root/'m463_runs'
    req(runs.is_dir() and not runs.is_symlink(),'IARL2_R4_DIR')
    for name,h in R4_PINS.items():pin(runs/name,h)
    r=read(runs/R4_REPORT);log=runs/'m470_h4_m38_iarl_v2_host_v1_outer.log'
    o=read(runs/'m470_h4_m38_iarl_v2_host_v1_outer.receipt.json')
    req(o==dict(status='CAPTURE_COMPLETE',source_head=R4_HEAD,outer_rc=0,tee_rc=0,stored_log_bytes=843,
        outer_log_sha256=R4_PINS[log.name],host_report_sha256=R4_PINS[R4_REPORT],zero_native_execution=True,promotion_authorized=False)
        and log.stat().st_size==843 and (runs/R4_REPORT).stat().st_size==6961
        and log.read_bytes().splitlines().count(('IARL_V2_FOCUSED_HOST_PASS '+R4_PINS[R4_REPORT]).encode())==1
        and log.read_bytes().splitlines().count(b'IARL_V2_HOST_EXIT_OK')==1,'IARL2_R4_RECEIPT')
    geometry=[f'central_{m}_{j}' for m in range(4) for j in range(3)]+['rotate_1','mirror_1','rotate_3','mirror_3','invalid_rect','invalid_sample']
    batches=[dict(motion=m,rows=262144,field_mutations=80,additional_mutations=4,dtype_mutations=1,
                  ledger_mutations=4,final_credit=8192,positive_transfer=8192,legacy_projection=True,rejected_reducer=True) for m in (0,3)]
    req(r['status']=='FOCUSED_HOST_PASS' and r['source_head']==R4_HEAD and r['source_sha256']==R4_SOURCE
        and sha(canon(r['sources']).encode())==R4_SOURCE and len(r['sources'])==11 and len(r['legacy'])==21
        and r['held_generated_sha256']==HELD_SHA and r['parent_sha256']==c.PARENT_SHA and r['parent_byte_evidence'] is True
        and r['geometry_cases']==geometry and r['scalar_cases']==list(SCALAR_CASES) and r['batches']==batches
        and r['constructor_fixture']==dict(projected=True,held_cases=2,fake_native_calls=0)
        and r['metric_key_count']==len(metric_names())==411 and r['new_exposure_checks']==sorted(added_check_names())
        and r['scalar_equivalents']==r['raw_extra_mib']==128 and c.scalar_equivalents()==128
        and all(r[k] is True for k in ('zero_native_execution','zero_optimizer_updates','runtime_held'))
        and r['typed_runtime_restore_verified'] is False and r['promotion_authorized'] is False,'IARL2_R4_REPORT')
    for name,h in {**r['sources'],**r['legacy']}.items():
        old=git(root,'show',R4_HEAD+':'+name);p=root/name
        req(sha(old)==h and p.is_file() and not p.is_symlink(),'IARL2_R4_HISTORICAL '+name)
        now=p.read_bytes()
        req(now==git(root,'show','HEAD:'+name),'IARL2_R4_TRACKED '+name)
        if name==ADMISSION:now=reverse_admission(now)
        req(now==old,'IARL2_R4_PROJECTION '+name)
    return r

def source_identity(root):
    r=r4_evidence(root)
    import m463_push_ppo_train as t
    names=set(r['sources'])|set(r['legacy'])|set(t.PTR_SOURCE_NAMES)|{t.PTR_CLEAR_LAUNCHER,LAUNCHER,QUAL_LAUNCHER}|{
        'research/active_recovery/v2/'+m+'.py' for m in NEW_MODULES}
    result={}
    for n in sorted(names):
        p=root/n
        req(p.is_file() and not p.is_symlink(),'IARL2_SOURCE_PATH '+n)
        raw=p.read_bytes()
        req(raw==git(root,'show','HEAD:'+n),'IARL2_SOURCE_TRACKED '+n)
        result[n]=sha(raw)
    return result

def binding_acceptance(root):
    a=BINDING_ACCEPTANCE
    req(type(a) is dict,'IARL2_R5A_RUNTIME_HELD')
    req(set(a)=={'source_head','source_sha256','report_sha256','log_sha256','receipt_sha256','generated_sha256','adapter_sha256'},'IARL2_ACCEPT_SCHEMA')
    p=root/QUAL;log=p.with_name(p.stem+'_outer.log');receipt=p.with_name(p.stem+'_outer.receipt.json')
    for path,key in ((p,'report_sha256'),(log,'log_sha256'),(receipt,'receipt_sha256')):pin(path,a[key])
    r=read(p);o=read(receipt)
    req(r['status']=='FOCUSED_BINDING_PASS' and all(r[k]==a[k] for k in ('source_head','source_sha256','generated_sha256','adapter_sha256'))
        and r['core_report_sha256']==R4_PINS[R4_REPORT] and r['held_generated_sha256']==HELD_SHA and r['parent_sha256']==c.PARENT_SHA
        and sha(canon(r['sources']).encode())==r['source_sha256'] and sha(canon(r['adapter']).encode())==r['adapter_sha256']
        and len(r['adapter'])==6 and r['runtime_held'] is True and r['zero_native_execution'] is True
        and r['typed_runtime_restore_verified'] is False and r['cuda_resource_verified'] is False and r['promotion_authorized'] is False
        and r['callback']['chunks']==8 and r['callback']['epochs']==2 and r['callback']['exposure_checks']==78
        and r['callback']['metric_keys']==411 and r['constructor']['positive']==1 and r['constructor']['negative']==6
        and r['callback']['zero_exposure_decision']=='EXPOSURE_INCONCLUSIVE','IARL2_BINDING_REPORT')
    req(o['status']=='CAPTURE_COMPLETE' and o['source_head']==a['source_head'] and o['outer_rc']==o['tee_rc']==0
        and o['stored_log_bytes']==log.stat().st_size and o['outer_log_sha256']==a['log_sha256'] and o['host_report_sha256']==a['report_sha256']
        and o['zero_native_execution'] is True and o['promotion_authorized'] is False,'IARL2_BINDING_RECEIPT')
    req(log.read_bytes().splitlines().count(('IARL_V2_FOCUSED_BINDING_PASS '+a['report_sha256']).encode())==1
        and log.read_bytes().splitlines().count(b'IARL_V2_BINDING_HOST_EXIT_OK')==1,'IARL2_BINDING_LOG')
    pins=source_identity(root);req(set(pins)==set(r['sources']),'IARL2_BINDING_SOURCE_KEYS')
    for name,h in r['sources'].items():
        old=git(root,'show',a['source_head']+':'+name);now=(root/name).read_bytes()
        req(sha(old)==h,'IARL2_BINDING_HISTORICAL '+name)
        if name=='research/active_recovery/v2/acceptance.py':
            line=('BINDING_ACCEPTANCE='+repr(a)+'\n').encode()
            req(now.count(line)==old.count(b'BINDING_ACCEPTANCE=None\n')==1,'IARL2_BINDING_ACCEPT_LINE')
            now=now.replace(line,b'BINDING_ACCEPTANCE=None\n',1)
        req(now==old,'IARL2_BINDING_PROJECTION '+name)
    return r,pins

def authorization(root):
    # Absolute hold until a new Owner-approved acceptance and root-only GO.
    req(BINDING_ACCEPTANCE is not None,'IARL2_R5A_RUNTIME_HELD')
    import m463_push_ppo_train as t
    root=Path(root).resolve()
    a=t.ptr_clear_root_marker(root,MARKER)
    fields={'id','arm','output','source_head','source_sha256','generated_sha256','parent_sha256','launcher_sha256','static_sha256'}
    req(set(a)==fields and all(type(v) is str for v in a.values()) and a['id']==ID and a['arm']=='cand' and a['output']==str(OUT)
        and re.fullmatch('[0-9a-f]{40}',a['source_head']) is not None
        and all(re.fullmatch('[0-9a-f]{64}',a[k]) is not None for k in fields-{'id','arm','output','source_head'})
        and a['parent_sha256']==c.PARENT_SHA and a['generated_sha256']==BINDING_ACCEPTANCE['generated_sha256']
        and a['static_sha256']==BINDING_ACCEPTANCE['report_sha256'],'IARL2_AUTH_SCHEMA')
    r,pins=binding_acceptance(root)
    req(a['source_sha256']==sha(canon(pins).encode()) and a['launcher_sha256']==pins[LAUNCHER],'IARL2_AUTH_SOURCE')
    return a
