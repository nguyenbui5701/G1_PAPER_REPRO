"""R4/R4B immutable evidence and separate root-only runtime admission."""
import re
from pathlib import Path
from ..acceptance import req,sha,canon,git,pin,read,LEGACY_TRAIN_SHA
from . import config as c
ROOT=Path(__file__).resolve().parents[3]
R4_HEAD='7b65fd4e2e444cd7939c9271aedbbc0d2803519f'
R4B_HEAD='7c5a4cc6db5b07baf04e81d5809edc47fd564d8a'
R4A_HEAD='05e9c3c29441ff8233c1412e980ad767589f95d0'
R4_MANIFEST='b221edd34f8d61da353cf237c66fe387b98a3bee83da90d9fa71ab981981de32'
HELD_SHA='374ac8e86746e44f0f7d51687465e7bfa8e754e2fdf550e757448ba42812866d'
OUT=Path('m463_runs/m470_h4_m39_iarl_v3_r1')
QUAL=Path('m463_runs/m470_h4_m39_iarl_v3_r5b_r1_scope.json')
PREVIOUS_LAUNCHER='m463_iarl_v3_runtime_launcher.sh'
LAUNCHER='m463_iarl_v3_runtime_r1_launcher.sh'
PREVIOUS_QUAL_LAUNCHER='m463_iarl_v3_binding_host_r1_launcher.sh'
QUAL_LAUNCHER='m463_iarl_v3_scope_r1_launcher.sh'
ORIGINAL_QUAL_LAUNCHER='m463_iarl_v3_binding_host_launcher.sh'
R5A_STOP_PINS={
 'docs/research_rules/evidence/M39_R5A/m470_h4_m39_iarl_v3_binding_v1_outer.log':'b3303c5f1a38fc4cd987c145c0fcd3318b88bae541f8322abee9c5acad9fbc68',
 'docs/research_rules/evidence/M39_R5A/m470_h4_m39_iarl_v3_binding_v1_outer.receipt.json':'dc862e3c3539a1c0d5a36fc8155511c59cd275adaf80e2cb958c359c420064db'}
MARKER='H4IARL_V3_R1_GO'
ID='H4-M39-IARL-V3-R1'
ROLE='IARL_V3_R1_CHILD_ROLE'
BOOT='IARL_V3_R1_BOOTSTRAP_SHA256'
PREVIOUS_BINDING_ACCEPTANCE={'report_sha256': '2879c1fdf3dbd4bb297d1b8dbb61ad3c6cee760fbcc6cf1c9ef345865007533b', 'log_sha256': 'edb358984dd23c97afe50ee85706300e21fe6e5b1980f4f351018671f34e481b', 'receipt_sha256': '75998e8e1814ff9743430517858908a3cdce221361bd684487eec56f6814ced0', 'source_head': 'bb8c5d8d9ea5c8d43142cc82956e47e6c91afdd9', 'source_sha256': 'ec5632a6b012afdfa0fe27eaafe90f6005dc7201f7926fed11a7e03c731a0001', 'generated_sha256': '1843207896823c1e82fae41b73b31c3096f80616a3e2a6973055a141f23e8e13', 'adapter_sha256': '8359d465c96c9c3d3cb8e739a481047207412a387f7dc89a4db48aee37ee1435'}
BINDING_ACCEPTANCE={'report_sha256': '21ef53dd650b2542277844d07f2a7a12018d035ea9da4bb803c571d5d7d0568e', 'log_sha256': 'e8f6cd01fe8a2f2227c847d255b9718b6bb501973b8c24e50a68e13f23ed60b4', 'receipt_sha256': '1ee91ecdc0619f10498bee125bfc0ef7b55a3be8e77685c02f5255c4933728d2', 'source_head': '89919b07bb5f4843b70f13222c81601d50dd319a', 'source_sha256': 'ecb6323d94aa43571dfaaef3bc0f0bbf350728c20f4c112df37552998a010b19', 'generated_sha256': 'ee18db4c1059b9b87ddc8e40c4d9ffca9c49aace5ac684d4546d871cdcfa8753', 'adapter_sha256': '8359d465c96c9c3d3cb8e739a481047207412a387f7dc89a4db48aee37ee1435'}
EVIDENCE='docs/research_rules/evidence/'
PINS={
 'M39_R4/m470_h4_m39_iarl_v3_host_v1.json':'5f07189c9b970952049e153e529e8ba3b5d62a8ddbc0cfa6846beb005ea5e6a4',
 'M39_R4/m470_h4_m39_iarl_v3_host_v1_outer.log':'2d265cb4c0c8dfffef9b282199dc68f0ef0f3762a6c1ba1991c9524924f68985',
 'M39_R4/m470_h4_m39_iarl_v3_host_v1_outer.receipt.json':'34bed5309677f6ef41c69d86c1a6ad10202a73ba7e8ec266cf5681786c8ffa00',
 'M39_R4B/m470_h4_m39_iarl_v3_r4b_upstream_outer.log':'50bb0fc20f4e3c37b7db2bff9afad431a9c9e7a6d9899c824883823736bbdf8a',
 'M39_R4B/m470_h4_m39_iarl_v3_r4b_upstream_outer.receipt.json':'35875dc0e12a56b2c1f4037df4c281d343a149eee45a0d1569124ed5c29aa055'}
def expected_checks(originals,helper,upstream):
    def identity(p):return [s+p for s in ('REGULAR_','BYTES_','GIT_')]
    return ['HEAD','CLEAN_ROOT','ROOT_HOLD','DISK_RESERVE','R4_MANIFEST','UPSTREAM_PIN',
        *[k for x in originals for k in identity(x['path'])],'ORIGINAL_STOP_PRESERVED','HELPER_PIN',
        *identity(helper['path']),'HELPER_AST','UPSTREAM_DIRECTORY','UPSTREAM_CLEAN_PIN',
        *[k for x in upstream for k in identity(x['path'])],'R4_JOYSTICK_LINK',
        *['UPSTREAM_'+x['path'] for x in upstream],'XML_INCLUDE','XML_FLOOR','XML_BODY','XML_JOINTS',
        'XML_FOOT_left_foot','XML_FOOT_right_foot','XML_KEYFRAME','XML_KEYFRAME','XML_JOYSTICK_BIND',
        'STATIC_MODEL_SCHEMA','FLAT_TERRAIN_MAPPING','KEYFRAMES_NONEMPTY','UPSTREAM_UNCHANGED','ORIGINAL_UNCHANGED','NO_RUNTIME_IMPORTS']
def r4_evidence(root):
    import json,hashlib
    from .ledger import added_check_names
    root=Path(root);manifest=root/'docs/research_rules/M39_IARL_V3_R4_SOURCE_MANIFEST.json';pin(manifest,R4_MANIFEST);m=read(manifest)
    paths=[root/EVIDENCE/n for n in PINS]
    for path,digest in zip(paths,PINS.values()):pin(path,digest)
    report,receipt=read(paths[0]),read(paths[2]);outer=read(paths[4]);log=paths[3].read_bytes()
    req(receipt['status']=='STOP' and receipt['validation_error']=="KeyError: 'rewards'" and receipt['outer_rc']==receipt['tee_rc']==0
        and receipt['host_report_sha256']==sha(paths[0].read_bytes()) and receipt['outer_log_sha256']==sha(paths[1].read_bytes()),'R4_STOP')
    req(outer['status']=='STOP' and outer['validation_error']=='ValueError: duplicate_checks' and outer['outer_rc']==outer['tee_rc']==0
        and outer['source_head']==R4B_HEAD and outer['supplemental_result'] is None and outer['stored_log_bytes']==len(log)==5207
        and outer['outer_log_sha256']==sha(log),'R4B_STOP')
    lines=log.splitlines();prefix=b'IARL3_R4B_RESULT '
    req(len(lines)==4 and lines[0]==b'===== IARL-V3 R4B READ-ONLY UPSTREAM PREFLIGHT =====' and lines[1]==('EXPECTED_HEAD='+R4B_HEAD).encode()
        and lines[2].startswith(prefix) and lines[3]==b'IARL3_R4B_EXIT_OK','R4B_LOG')
    q=json.loads(lines[2][len(prefix):])
    originals=[]
    for path in paths[:3]:
        raw=path.read_bytes(); originals.append(dict(path=str(path.relative_to(root)),bytes=len(raw),sha256=sha(raw),
            blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()))
    helper=next(x for x in m['new_sources'] if x['path'].endswith('/fixtures.py'))
    want=expected_checks(originals,helper,m['upstream_sources'])
    req(len(want)==55 and len(set(want))==54 and q['checks']==want,'R4B_ORDERED_MULTIPLICITY')
    req(q['schema']=='H4-M39-R4B-v1' and q['status']=='SUPPLEMENTAL_PROVENANCE_PASS_PENDING_SA_REVIEW' and q['source_head']==R4B_HEAD
        and q['accepted_r4a_head']==R4A_HEAD and q['original_r4_head']==R4_HEAD and q['original_receipt_status']=='STOP'
        and q['source_manifest_sha256']==R4_MANIFEST and q['original_artifacts']==originals and q['helper_source']==helper
        and q['upstream_head']==m['upstream_head'] and q['upstream_files']==m['upstream_sources']
        and q['upstream_static_model']==dict(source_pins=4,freejoint=1,hinges=29,nq_expected=36,nv_expected=35,root='pelvis',native_compiled_model_verified=False)
        and q['historical_full_upstream_execution_verified'] is False and all(q[k] is True for k in ('zero_fixture_execution','zero_native_execution','zero_optimizer_updates','runtime_held')),'R4B_RESULT')
    inv=m['fixture_inventory']
    req(report['source_head']==R4_HEAD and report['source_manifest_sha256']==R4_MANIFEST and report['status']=='FOCUSED_HOST_PASS_PENDING_SA_REVIEW'
        and report['held_generated_sha256']==HELD_SHA and report['joystick_sha256']==q['upstream_files'][0]['sha256']
        and report['sources']=={x['path']:x['sha256'] for x in m['new_sources']} and report['dependency_count']==25
        and report['geometry']==inv['geometry'] and report['prediction']==inv['prediction'] and report['cycles']==inv['cycle'] and report['reward']==inv['reward']
        and sorted(report['additional'])==sorted(inv['additional']) and len(report['batches'])==2
        and [x['motion'] for x in report['batches']]==[0,3] and all(x['rows']==262144 and x['field_mutations']==x['dtype_mutations']==x['ledger_mutations']==68 and x['additional_lane_mutations']==10 and x['legacy_projection'] and x['rejected_reducer'] for x in report['batches'])
        and report['metric_key_count']==1254 and report['scalar_equivalents']==124 and report['total_exposure_gate_count']==86
        and report['exposure_checks']==sorted(added_check_names()) and all(report[k] is True for k in ('runtime_held','zero_native_execution','zero_optimizer_updates')),'R4_REPORT')
    for row in m['new_sources']+m['immutable_dependencies']:
        rel=row['path']
        raw=git(root,'show',R4_HEAD+':'+rel)
        req(len(raw)==row['bytes'] and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==row['blob'],'R4_BLOB '+rel)
        if rel!='G1_RESEARCH_RULES.md':req((root/rel).read_bytes()==raw,'R4_UNCHANGED '+rel)
        if 'sha256' in row:req(sha(raw)==row['sha256'],'R4_SHA '+rel)
    return report,q

def previous_binding(root):
    root=Path(root)
    p=root/EVIDENCE/'M39_R5A_R1/m470_h4_m39_iarl_v3_binding_r1.json'
    log=p.with_name(p.stem+'_outer.log');receipt=p.with_name(p.stem+'_outer.receipt.json')
    b=PREVIOUS_BINDING_ACCEPTANCE
    for path,key in ((p,'report_sha256'),(log,'log_sha256'),(receipt,'receipt_sha256')):pin(path,b[key])
    r=read(p);o=read(receipt)
    req(r['status']=='FOCUSED_BINDING_PASS' and all(r[k]==b[k] for k in ('source_head','source_sha256','generated_sha256','adapter_sha256'))
        and sha(canon(r['sources']).encode())==b['source_sha256'] and sha(canon(r['adapter']).encode())==b['adapter_sha256']
        and r['held_generated_sha256']==HELD_SHA and r['parent_sha256']==c.PARENT_SHA
        and r['callback']['chunks']==8 and r['callback']['epochs']==2 and r['callback']['metric_keys']==1254
        and r['callback']['exposure_checks']==86 and r['constructor']['positive']==1 and r['constructor']['negative']==6
        and r['runtime_held'] is True and r['zero_native_execution'] is True and r['zero_optimizer_updates'] is True,'PREVIOUS_BINDING')
    req(o['status']=='CAPTURE_COMPLETE' and o['source_head']==b['source_head'] and o['outer_rc']==o['tee_rc']==0
        and o['outer_log_sha256']==b['log_sha256'] and o['host_report_sha256']==b['report_sha256']
        and log.read_bytes().splitlines().count(('IARL_V3_FOCUSED_BINDING_PASS '+b['report_sha256']).encode())==1
        and log.read_bytes().splitlines().count(b'IARL_V3_BINDING_HOST_EXIT_OK')==1,'PREVIOUS_RECEIPT')
    changed={'research/active_recovery/v3/'+n+'.py' for n in ('runtime','acceptance','qualify')}
    for n,digest in r['sources'].items():
        if n not in changed:pin(root/n,digest)
    return r

R5B_STOP_PINS={
 'docs/research_rules/evidence/M39_R5B/m470_h4_m39_iarl_v3_outer.log':'aaa99b0f6b48ef9c0d9a8625fe78bdeee869157a3c2b7af087eb32ede5cfa7fd',
 'docs/research_rules/evidence/M39_R5B/m470_h4_m39_iarl_v3_outer.receipt.json':'76f89d67c0773cd2fdbb0d4f2a840069266d33273fa53eb96c61b6b7ae669032'}
SCOPE_REGRESSION=dict(original_late_import_rejected=True,corrected={'replay':1,'reduce_replay':1,'root_endpoint':2},material_mutations=2)

def source_identity(root):
    import m463_push_ppo_train as t
    root=Path(root);r4_evidence(root);prior=previous_binding(root)
    m=read(root/'docs/research_rules/M39_IARL_V3_R4_SOURCE_MANIFEST.json')
    names=set(t.PTR_SOURCE_NAMES)|{t.PTR_CLEAR_LAUNCHER,LAUNCHER,QUAL_LAUNCHER,
        'research/active_recovery/acceptance.py','research/active_recovery/binding.py',
        'research/active_recovery/v2/acceptance.py','research/active_recovery/v2/binding.py',
        'docs/research_rules/M39_IARL_V3_R4_SOURCE_MANIFEST.json'}
    names.update(x['path'] for x in m['new_sources']+m['immutable_dependencies'] if x['path']!='G1_RESEARCH_RULES.md')
    names.update('research/active_recovery/v3/'+k+'.py' for k in ('acceptance','admission','binding','runtime','qualify'))
    names.update(EVIDENCE+n for n in PINS)
    names.update((ORIGINAL_QUAL_LAUNCHER,PREVIOUS_LAUNCHER,PREVIOUS_QUAL_LAUNCHER))
    names.update(prior['sources'])
    for suffix in ('.json','_outer.log','_outer.receipt.json'):
        names.add(EVIDENCE+'M39_R5A_R1/m470_h4_m39_iarl_v3_binding_r1'+suffix)
    for n,digest in R5B_STOP_PINS.items():
        pin(root/n,digest);names.add(n)
    for n,digest in R5A_STOP_PINS.items():
        pin(root/n,digest)
        names.add(n)
    result={}
    for n in sorted(names):
        p=root/n;req(p.is_file() and not p.is_symlink(),'SOURCE_PATH '+n)
        raw=p.read_bytes();req(raw==git(root,'show','HEAD:'+n),'SOURCE_TRACKED '+n)
        if n=='research/active_recovery/v3/acceptance.py' and BINDING_ACCEPTANCE is not None:
            line=('BINDING_ACCEPTANCE='+repr(BINDING_ACCEPTANCE)+'\n').encode()
            req(raw.count(line)==1,'ACCEPT_LINE');raw=raw.replace(line,b'BINDING_ACCEPTANCE=None\n',1)
        result[n]=sha(raw)
    return result

def binding_acceptance(root):
    b=BINDING_ACCEPTANCE;req(type(b) is dict,'IARL3_R5A_RUNTIME_HELD')
    p=root/QUAL;log=p.with_name(p.stem+'_outer.log');receipt=p.with_name(p.stem+'_outer.receipt.json')
    for path,key in ((p,'report_sha256'),(log,'log_sha256'),(receipt,'receipt_sha256')):pin(path,b[key])
    r=read(p);o=read(receipt);pins=source_identity(root);prior=previous_binding(root)
    req(r['scope_regression']==SCOPE_REGRESSION and r['reused_binding_report_sha256']==PREVIOUS_BINDING_ACCEPTANCE['report_sha256']
        and r['constructor']==prior['constructor'] and r['callback']==prior['callback'] and r['adapter']==prior['adapter'], 'SCOPE_REPAIR_REPORT')
    req(r['status']=='FOCUSED_BINDING_PASS' and all(r[k]==b[k] for k in ('source_head','source_sha256','generated_sha256','adapter_sha256'))
        and r['sources']==pins and sha(canon(pins).encode())==r['source_sha256'] and sha(canon(r['adapter']).encode())==r['adapter_sha256']
        and r['parent_sha256']==c.PARENT_SHA and r['held_generated_sha256']==HELD_SHA and r['callback']['chunks']==8 and r['callback']['epochs']==2
        and r['callback']['exposure_checks']==86 and r['callback']['metric_keys']==1254 and r['constructor']['positive']==1 and r['runtime_held'] is True
        and r['zero_native_execution'] is True and r['zero_optimizer_updates'] is True,'BINDING_REPORT')
    req(o['status']=='CAPTURE_COMPLETE' and o['source_head']==b['source_head'] and o['outer_rc']==o['tee_rc']==0
        and o['outer_log_sha256']==b['log_sha256'] and o['host_report_sha256']==b['report_sha256'],'BINDING_RECEIPT')
    req(log.read_bytes().splitlines().count(('IARL_V3_FOCUSED_BINDING_PASS '+b['report_sha256']).encode())==1
        and log.read_bytes().splitlines().count(b'IARL_V3_BINDING_HOST_EXIT_OK')==1,'BINDING_LOG')
    return r,pins

def authorization(root):
    req(BINDING_ACCEPTANCE is not None,'IARL3_R5A_RUNTIME_HELD')
    import m463_push_ppo_train as t
    root=Path(root).resolve();a=t.ptr_clear_root_marker(root,MARKER)
    fields={'id','arm','output','source_head','source_sha256','generated_sha256','parent_sha256','launcher_sha256','static_sha256'}
    req(set(a)==fields and all(type(v) is str for v in a.values()) and a['id']==ID and a['arm']=='cand' and a['output']==str(OUT)
        and re.fullmatch('[0-9a-f]{40}',a['source_head']) is not None and all(re.fullmatch('[0-9a-f]{64}',a[k]) is not None for k in fields-{'id','arm','output','source_head'})
        and a['parent_sha256']==c.PARENT_SHA and a['generated_sha256']==BINDING_ACCEPTANCE['generated_sha256']
        and a['static_sha256']==BINDING_ACCEPTANCE['report_sha256'],'AUTH_SCHEMA')
    r,pins=binding_acceptance(root)
    req(a['source_sha256']==sha(canon(pins).encode()) and a['launcher_sha256']==pins[LAUNCHER],'AUTH_SOURCE')
    return a
