"""Immutable host evidence and future distinct runtime marker admission."""
import hashlib,json,subprocess,re
from pathlib import Path
from . import config as c

ROOT=Path(__file__).resolve().parents[2]
R2A_HEAD='1515e52e30e6585e09f36eae66460e2543671e9d'
R2A_PINS={
 'm470_h4_m37_iarl_host_v1_outer.log':'5439b21f81f7b327773fc696d48091392a0e8f5795733963a694e61f45d66599',
 'm470_h4_m37_iarl_host_v1_outer.receipt.json':'15239e96575cff7f6a25b7de6dd220bad975927b5ba0ef445bcab61a8ef14bf3',
 'm470_h4_m37_iarl_host_v1_r1.json':'0419011a2d5c876ba4b13b9148dcdd2c50389d111ca2ab03391fb474ce2b5116',
 'm470_h4_m37_iarl_host_v1_r1_outer.log':'3f91016fe422bbf9fb51b7989ac6987056d1605c5dd0b64a9c872c0913b81f58',
 'm470_h4_m37_iarl_host_v1_r1_outer.receipt.json':'32e9f2c05143a887fd77bee216ecba2aae63527369c7161c70f5513ba0e9bf04'}
HELD_SHA='5668706bf6e58461d894b8fe459a6b692557d814a6ae8d40b28f6b10ee8976f4'
LEGACY_TRAIN_SHA='659564173135d35f4e2f11f7dfab4170cdb1bfb1e65db3a6bf74e27fb2769398'
OUT=Path('m463_runs/m470_h4_m37_iarl_v1')
QUAL=Path('m463_runs/m470_h4_m37_iarl_binding_v1.json')
LAUNCHER='m463_iarl_runtime_launcher.sh'
MARKER='H4IARL_V1_GO'
ID='H4-M37-IARL-V1'
ROLE='IARL_V1_CHILD_ROLE'
BOOT='IARL_V1_BOOTSTRAP_SHA256'
# Only a later Owner-approved acceptance commit can fill this line.
R2B_ACCEPTANCE={'report_sha256': '240404051bbd03ba59a7c548b3f2f8799500ad6bff3f21f42dfe50522529ad3e', 'log_sha256': 'd6fb6b9026c05fb49c799e1be5ea80e40f56b9a2b88e08ab69ff05e722d83a08', 'receipt_sha256': '2adcc171277333919ee496f7cdee495056ceae044c2a8eed7a87c99ee6832cf2', 'source_head': '9a89a2a5ffd5be6f63b780f07941051a61d47926', 'source_sha256': 'b66b55375192952d5716365007f6bf4fd9e35f70e3c0a7d4a8897db176d1bd37', 'generated_sha256': '20ff6283d8f898284db4fe5d69aaf065648a235da45ddf4d37a1bcfb0e7c4da0', 'adapter_sha256': '16c79341fbc4c8f5e5ffc4ab180a2ca17f005336134aa5516de10a2abfa42fe8'}
MODULES=('__init__','config','state','stability','stepping','reward','env','instrumentation',
         'train','host','acceptance','ledger','runtime','binding','qualify')

def req(ok,label):
    if not ok:raise RuntimeError('IARL_'+label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def git(root,*args):return subprocess.check_output(['git',*args],cwd=root,timeout=45)
def pin(path,h):
    req(path.is_file() and not path.is_symlink() and sha(path.read_bytes())==h,'PIN '+str(path))
def read(path):
    req(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=65536,'JSON '+str(path))
    return json.loads(path.read_bytes())

def core_evidence(root,*,source_ref=None):
    root=Path(root).resolve()
    for name,h in R2A_PINS.items():pin(root/'m463_runs'/name,h)
    r=read(root/'m463_runs/m470_h4_m37_iarl_host_v1_r1.json')
    receipt=read(root/'m463_runs/m470_h4_m37_iarl_host_v1_r1_outer.receipt.json')
    req(r['status']=='FOCUSED_HOST_PASS' and r['source_head']==R2A_HEAD and r['parent_sha256']==c.PARENT_SHA
        and r['held_generated_sha256']==HELD_SHA and r['zero_native_execution'] is True
        and r['runtime_held'] is True and r['promotion_authorized'] is False
        and len(r['scalar_cases'])==37 and len(r['mode_dtype_cases'])==8
        and [(b['motion'],b['rows'],b['mutations_rejected'],b['dtype_mutations_rejected'],b['legacy_projection']) for b in r['batches']]
        ==[(0,262144,11,1,True),(3,262144,11,1,True)],'CORE_REPORT')
    req(receipt['source_head']==R2A_HEAD and receipt['status']=='CAPTURE_COMPLETE' and receipt['outer_rc']==receipt['tee_rc']==0
        and receipt['host_report_sha256']==R2A_PINS['m470_h4_m37_iarl_host_v1_r1.json']
        and receipt['outer_log_sha256']==R2A_PINS['m470_h4_m37_iarl_host_v1_r1_outer.log'],'CORE_RECEIPT')
    req(sha(canon(r['sources']).encode())==r['source_sha256'],'CORE_AGGREGATE')
    for name,h in {**r['sources'],**r['legacy']}.items():
        old=git(root,'show',R2A_HEAD+':'+name)
        req(sha(old)==h,'CORE_HISTORICAL '+name)
        p=root/name;req(p.is_file() and not p.is_symlink(),'CORE_PATH')
        now=p.read_bytes() if source_ref is None else git(root,'show',source_ref+':'+name)
        if name=='research/active_recovery/env.py':
            a=b'from .runtime import constructor_admission\n';b=b'from .train import constructor_admission\n'
            req(now.count(a)==old.count(b)==1,'CORE_ENV_ADAPTER')
            now=now.replace(a,b,1)
        req(now==old,'CORE_PROJECTION '+name)
    return r

def source_identity(root):
    import m463_push_ppo_train as t
    names=tuple(dict.fromkeys((*t.PTR_SOURCE_NAMES,t.PTR_CLEAR_LAUNCHER,'m463_iarl_host_launcher.sh',LAUNCHER,
        *('research/active_recovery/'+m+'.py' for m in MODULES))))
    pins={}
    for name in names:
        p=root/name
        req(p.is_file() and not p.is_symlink(),'SOURCE_PATH '+name)
        raw=p.read_bytes();req(raw==git(root,'show','HEAD:'+name),'SOURCE_TRACKED '+name)
        pins[name]=sha(raw)
    req(pins['m463_push_ppo_train.py']==LEGACY_TRAIN_SHA,'WORKER_SOURCE')
    return pins

def binding_acceptance(root,*,source_ref=None):
    req(type(R2B_ACCEPTANCE) is dict,'R2B_RUNTIME_HELD')
    a=R2B_ACCEPTANCE
    req(set(a)=={'report_sha256','log_sha256','receipt_sha256','source_head','source_sha256','generated_sha256','adapter_sha256'},'R2B_PIN_SCHEMA')
    pin(root/QUAL,a['report_sha256'])
    log=(root/QUAL).with_name(QUAL.stem+'_outer.log')
    receipt=(root/QUAL).with_name(QUAL.stem+'_outer.receipt.json')
    pin(log,a['log_sha256']);pin(receipt,a['receipt_sha256'])
    r=read(root/QUAL);o=read(receipt)
    req(r['status']=='FOCUSED_BINDING_PASS' and r['zero_native_execution'] is True and r['promotion_authorized'] is False
        and all(r[k]==a[k] for k in ('source_head','source_sha256','generated_sha256','adapter_sha256'))
        and o['status']=='CAPTURE_COMPLETE' and o['outer_rc']==o['tee_rc']==0 and o['source_head']==a['source_head']
        and o['host_report_sha256']==a['report_sha256'] and o['outer_log_sha256']==a['log_sha256']
        and o['stored_log_bytes']==log.stat().st_size,'R2B_RECEIPT')
    req(sha(canon(r['sources']).encode())==a['source_sha256']
        and sha(canon(r['adapter']).encode())==a['adapter_sha256'] and len(r['adapter'])==6
        and r['held_generated_sha256']==HELD_SHA and r['parent_sha256']==c.PARENT_SHA
        and r['core_report_sha256']==R2A_PINS['m470_h4_m37_iarl_host_v1_r1.json']
        and r['hold_cases']==['authorization_held','constructor_held']
        and r['runtime_held'] is True and r['typed_runtime_restore_verified'] is False
        and r['cuda_resource_verified'] is False,'R2B_AGGREGATE')
    reducer=r['reducer'];callback=r['callback']
    req(reducer['rows']==262144 and reducer['legacy_projection'] is True
        and reducer['material'] is True and reducer['rejected_zero'] is True
        and reducer['mutations']==['missing_key','rejected','forbidden','carry','origin','joint','reward','credit','bound','bad']
        and callback['chunks']==8 and callback['epochs']==2 and callback['legacy_checks']==35
        and callback['exposure_checks']==64 and callback['legacy_totals_exact'] is True
        and callback['zero_iarl_decision']=='EXPOSURE_INCONCLUSIVE' and callback['projection_calls']==8
        and callback['mutation']=='epoch_reset','R2B_TEST_INVENTORY')
    current=source_identity(root)
    req(set(current)==set(r['sources']),'R2B_SOURCE_KEYS')
    for name,h in r['sources'].items():
        old=git(root,'show',a['source_head']+':'+name)
        now=(root/name).read_bytes() if source_ref is None else git(root,'show',source_ref+':'+name)
        req(sha(old)==h,'R2B_HISTORICAL '+name)
        if name=='research/active_recovery/acceptance.py':
            line=('R2B_ACCEPTANCE='+repr(a)+'\n').encode();held=b'R2B_ACCEPTANCE=None\n'
            req(now.count(line)==old.count(held)==1,'R2B_ACCEPT_LINE')
            now=now.replace(line,held,1)
        req(now==old,'R2B_PROJECTION '+name)
    return r

def authorization(root):
    raise RuntimeError('IARL_R3_R1_RUNTIME_HELD')

def historical_authorization(root):
    # Historical reader retained for audit only; never used by runtime.
    import m463_push_ppo_train as t
    root=Path(root).resolve()
    r=binding_acceptance(root);core_evidence(root)
    a=t.ptr_clear_root_marker(root,MARKER)
    fields={'id','arm','output','source_head','source_sha256','generated_sha256','parent_sha256','launcher_sha256','static_sha256'}
    req(set(a)==fields and all(type(v) is str for v in a.values()) and a['id']==ID and a['arm']=='cand'
        and a['output']==str(OUT) and re.fullmatch('[0-9a-f]{40}',a['source_head']) is not None
        and all(re.fullmatch('[0-9a-f]{64}',a[k]) is not None for k in fields-{'id','arm','output','source_head'})
        and a['parent_sha256']==c.PARENT_SHA and a['generated_sha256']==r['generated_sha256']
        and a['static_sha256']==R2B_ACCEPTANCE['report_sha256'],'AUTH_SCHEMA')
    pins=source_identity(root)
    req(a['source_sha256']==sha(canon(pins).encode()) and a['launcher_sha256']==pins[LAUNCHER],'AUTH_SOURCE')
    return a
