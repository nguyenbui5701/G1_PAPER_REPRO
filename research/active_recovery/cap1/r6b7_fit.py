"""One-use held R6B7 diagnostic fit orchestration; no PPO dispatch."""
import argparse
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import zipfile

import numpy as np
from . import probe, r6b7_predictor as pred, r6b6_qualification as prev

BASE = '962b1514789a706cc8618aad143e20c120dd2cc9'
ROOT = 'G1_RESEARCH_RULES.md'
ROOT_BLOB = '7bff86ec1918c6f962c4410f5d3c135acc349890'
OLD = b'H4IARL_CAP1_R6B6_SUPPORT_GO: '
CLOSED = b'H4IARL_CAP1_R6B6_SUPPORT_CONSUMED: '
ID = 'H4IARL_CAP1_R6B7_FIT_GO'
MARKER = ID.encode() + b': '
OUT = 'm463_runs/m470_h4_m42_cap_r6b7_fit'
LAUNCHER = 'm463_iarl_cap1_r6b7_fit_launcher.sh'
PREFIX = 'research/active_recovery/cap1/'
FILES = {PREFIX+'r6b7_fit.py', PREFIX+'test_r6b7_fit.py', LAUNCHER}
DOCS = {'docs/research_rules/'+k+'.md' for k in
        ('CURRENT_STATE','ACTIVE_EXPERIMENT','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX','M41_IARL_RAC')}
SCOPE = dict(constructor_calls=1, abstract_reset_traces=1, actual_resets=0,
             physical_transitions=0, fit_steps_per_probe=200, probe_optimizer_updates=400,
             ppo_optimizer_updates=0, normalizer_updates=0, production_committed_rollouts=0,
             watchdog_seconds=3600)
DENIALS = dict(training_authorized=False, promotion_authorized=False, fit_authorized=False,
               learning_verified=False, production_release_ready=False)
PRIOR_RELEASE = 'd3f66ed0874bb6ab53da0a3a4bc8f872bccf1f84'
PRIOR_LOG = '208fd6da87c90697c22e7304768eee3b74726b29091acec66e1ec25efe7cee3d'
PRIOR_RECEIPT = '284bc3f63988621d4b6a15296486ce9a1f802519e21a876df9da12cbd88b3dc6'
MIB = 1024**2
ARTIFACT_CAP = 2*MIB
EXPECTED_DATA_PINS = {
    'meta': dict(dtype='<i4',sha256='3ba159cb2290b67741e2b24648e195a376c5d64b7068171c76ac65e47ccbb4ff',shape=[3105,12]),
    'raw': dict(dtype='<f4',sha256='97644877822150c6e77538e59b8bfc2e0210bd5ef3f7824b6fb8ccda0d4cd579',shape=[3105,235]),
    'role': dict(dtype='|b1',sha256='3197c402311ff7d89153d8811e2ea6ffbd080cd76717b4ee1e1dc69a823ea967',shape=[3105]),
    'scale': dict(dtype='<f4',sha256='e9b884f9a0c30d4d73c85fe437e1bc9a5855c8827de465f9e6e94a671415e02e',shape=[67]),
    'split': dict(dtype='<U10',sha256='1214bd17090385ad8371c9136981080b5bb2d6141453277df1de6e430e5a71d5',shape=[3105]),
    'target': dict(dtype='<f4',sha256='a5cc44068e29b8665b5e27a732df826961e240072bae4024ba207a2609c39012',shape=[3105,67]),
}


def require(ok, key):
    if not bool(ok):
        raise ValueError('CAP1_R6B7_'+key)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob(raw):
    return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()


def marker_payload(source_head, launcher_sha):
    require(re.fullmatch('[0-9a-f]{40}', source_head) and
            re.fullmatch('[0-9a-f]{64}', launcher_sha), 'MARKER_PIN')
    return dict(id=ID, source_head=source_head, launcher_sha256=launcher_sha,
                output=OUT, scope=SCOPE.copy(), parent_sha256=prev.PARENT,
                prior_report_sha256=pred.REPORT_SHA, numeric=dict(band=.02,sha256=prev.NUMERIC),
                fit_authorized=True, training_authorized=False, promotion_authorized=False)


def release_marker(old, new, source_head, launcher_sha):
    from .qualification_admission import canonical
    require(git_blob(old)==ROOT_BLOB, 'ROOT_PIN')
    active=lambda raw: re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(OLD) and CLOSED not in old and
            MARKER not in old and old.endswith(b'\n'), 'OLD_MARKER')
    auth=marker_payload(source_head,launcher_sha)
    expected=old.replace(prior[0],CLOSED+prior[0][len(OLD):],1)+MARKER+canonical(auth)
    require(new==expected and active(new)==[(MARKER+canonical(auth)).rstrip(b'\n')], 'ROOT_DELTA')
    return auth


def admit(root, head, *, held):
    from .qualification_admission import git
    from . import production, qualification
    root=Path(root).resolve()
    require(re.fullmatch('[0-9a-f]{40}',head) and git(root,'rev-parse','HEAD').decode().strip()==head
            and git(root,'symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
            and not git(root,'status','--porcelain','--untracked-files=no')
            and not git(root,'ls-files','--others','--exclude-standard','--','research/active_recovery'), 'HEAD')
    source=head
    auth=None
    if not held:
        production.r5f_r2e_flag(os.environ)
        parents=git(root,'rev-list','--parents','-n','1',head).decode().split()
        require(len(parents)==2 and parents[0]==head,'RELEASE_PARENT')
        source=parents[1]
        require(git(root,'diff','--name-only',source,head).decode().splitlines()==[ROOT],'ROOT_ONLY')
        auth=release_marker(git(root,'show',source+':'+ROOT),(root/ROOT).read_bytes(),
                            source,prev.file_digest(root/LAUNCHER))
    require(git(root,'merge-base',BASE,source).decode().strip()==BASE and
            git(root,'rev-parse',source+':'+ROOT).decode().strip()==ROOT_BLOB,'SOURCE_BASE')
    changes={}
    for line in git(root,'diff','--name-status','--no-renames',BASE,source).decode().splitlines():
        parts=line.split('\t')
        require(len(parts)==2 and parts[0] in ('A','M') and parts[1] in FILES|DOCS,'SOURCE_DELTA')
        changes[parts[1]]=parts[0]
    require(FILES<=set(changes) and all(changes[k]=='A' for k in FILES),'SOURCE_INVENTORY')
    for name in FILES|{ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==git(root,'show',head+':'+name),'SOURCE_BYTES')
        if name.endswith('.py'): compile(path.read_bytes(),name,'exec')
    for name,pin in (('r6b7_predictor.py','5cf47fb1554dcef8d426e6bb9891ab3f023837a8'),
                     ('probe.py','b1677522065203a1db5885222499cce8cbc6dcd7'),
                     ('qualification.py','10e3c4905912b6d6d427b50d05039742e832f22a'),
                     ('r6b6_qualification.py','b9e82b122f0019ea331e1a8f9c304c565eea92da')):
        require(git_blob((root/PREFIX/name).read_bytes())==pin,'DEPENDENCY_'+name)
    raw=production.production_dependency_source(root)
    projected=qualification.template_source(raw)
    return auth,dict(source_head=source,source_delta=sorted(changes),
                     template_source_sha256=digest(projected.encode()),
                     train_source_blob=git_blob(raw))


def prior_inputs(root):
    """Read only the consumed original R6B6 output, never a fabricated replay."""
    out=Path(root)/prev.OUT
    log=Path(str(out)+'_outer.log')
    receipt=Path(str(out)+'_outer.receipt.json')
    for path,pin,cap in ((log,PRIOR_LOG,16*MIB),(receipt,PRIOR_RECEIPT,65536)):
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                0<path.stat().st_size<=cap and prev.file_digest(path)==pin,'PRIOR_OUTER')
    r=json.loads(receipt.read_bytes())
    require(r['release_head']==PRIOR_RELEASE and r['status']=='CAPTURE_COMPLETE' and
            r['outer_rc']==r['tee_rc']==0 and r['outer_log_sha256']==PRIOR_LOG and
            r['files']['report.json']==pred.REPORT_SHA and r['files']['stop.json'] is None and
            r['training_authorized'] is r['promotion_authorized'] is r['fit_authorized'] is False,
            'PRIOR_RECEIPT')
    expected={k for k,v in r['files'].items() if v is not None}
    require(out.is_dir() and not out.is_symlink() and len(expected)==31 and
            {p.name for p in out.iterdir()}==expected,'PRIOR_INVENTORY')
    for name in sorted(expected):
        require(Path(name).name==name,'PRIOR_NAME')
        path=out/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                0<path.stat().st_size<=48*MIB and prev.file_digest(path)==r['files'][name],
                'PRIOR_ARTIFACT '+name)
    data=pred.prepare(out)
    require(data_pins(data)==EXPECTED_DATA_PINS,'INDEPENDENT_DATA_PINS')
    return data


def array_pin(a):
    require(isinstance(a,np.ndarray) and not a.dtype.hasobject,'ARRAY')
    return dict(shape=list(a.shape),dtype=a.dtype.str,sha256=digest(a.tobytes(order='C')))


def data_pins(data):
    require(len(data)==6,'DATA')
    return {k:array_pin(a) for k,a in zip(('raw','meta','split','role','scale','target'),data)}


def fit_arrays(state, action, z):
    """Validate both independently fitted heads and their complete update traces."""
    arrays={'latent':z}
    require(z.shape==(3105,64) and z.dtype==np.float32 and np.isfinite(z).all(),'LATENT')
    for name,result in (('state',state),('action',action)):
        head,trace=result
        probe.check_head(head)
        require(trace.shape==(200,) and trace.dtype==np.float32 and
                np.isfinite(trace).all() and np.all(trace>=0),'FIT_TRACE')
        arrays.update({name+'_'+str(i):v for i,v in enumerate(head)})
        arrays[name+'_trace']=trace
    return arrays


def unpack_arrays(arrays):
    expected={'latent'}|{name+'_'+str(i) for name in ('state','action') for i in range(4)}|{'state_trace','action_trace'}
    require(set(arrays)==expected,'FIT_ARRAY_INVENTORY')
    pair=tuple((tuple(arrays[name+'_'+str(i)] for i in range(4)),arrays[name+'_trace'])
               for name in ('state','action'))
    fit_arrays(*pair,arrays['latent'])
    return pair


def read_artifact(path, pin):
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=ARTIFACT_CAP and
            prev.file_digest(path)==pin,'FIT_ARTIFACT_PIN')
    with zipfile.ZipFile(path) as z:
        info=z.infolist()
        require(len(info)==11 and len({v.filename for v in info})==11 and
                all(v.compress_type==zipfile.ZIP_STORED for v in info) and
                sum(v.file_size for v in info)<=ARTIFACT_CAP,'FIT_ARTIFACT_ZIP')
    with np.load(path,allow_pickle=False) as f:
        arrays={k:f[k] for k in f.files}
    require(prev.file_digest(path)==pin,'FIT_ARTIFACT_CHANGED')
    unpack_arrays(arrays)
    return arrays


def build_template(root,args,ctx,source):
    """Exact original initializer with abstract reset only; no env.step or reset call."""
    from . import production, qualification
    require(production.r5f_require_context(root) is ctx and ctx['authorization']['id']==ID and
            ctx['template_attempted'] is False and ctx['reset_attempted'] is False,'TEMPLATE_CONTEXT')
    ctx['template_attempted']=True
    api,cfg,env=qualification.native_environment_bootstrap(root,args,ctx)
    ppo=api['ppo']
    raw=Path(inspect.getfile(ppo.train)).read_bytes()
    projected=qualification.template_source(raw)
    require(digest(projected.encode())==source['template_source_sha256'],'TEMPLATE_PIN')
    scope=dict(vars(ppo))
    exec(compile(projected,'<R6B7 typed M30 abstract template>','exec'),scope)
    original=env._mjx_model
    try:
        template,abstract=scope['native_template'](env,functools.partial(api['networks'].make_ppo_networks,
            **cfg['network_factory']),api['randomizer'],api['wrapper'].wrap_for_brax_training,
            cfg['learning_rate'],cfg.get('max_grad_norm'),cfg['normalize_observations'],
            cfg['episode_length'],cfg['action_repeat'])
    finally:
        env._mjx_model=original
    require(qualification.validate_reset_schema(abstract)=={'state':103,'privileged_state':216} and
            ctx['constructor_attempted'] is True and ctx['reset_attempted'] is False and
            template['key_envs'].shape==(1,8192,2) and
            template['local_key'].shape==template['eval_key'].shape==(2,) and
            all(str(template[k].dtype)=='uint32' for k in ('key_envs','local_key','eval_key')),
            'TEMPLATE_SCHEMA')
    return template,api


def read_final(root,out,auth,head,source):
    """Host-only result replay: no fit, JAX, actor mutation or new physical data."""
    out=Path(out)
    require(out.is_dir() and not out.is_symlink() and
            {p.name for p in out.iterdir()}=={'attempt.json','heads.npz','report.json'},'FINAL_INVENTORY')
    a,ap=prev.read_json(out/'attempt.json',65536)
    r,rp=prev.read_json(out/'report.json')
    require(a['authorization']==r['authorization']==auth and a['release_head']==r['release_head']==head and
            r['attempt_sha256']==ap and r['source']==source and r['scope']==SCOPE and
            all(r[k]==v for k,v in DENIALS.items()) and r['typed_parent_verified'] is True and
            r['parent_sha256']==prev.PARENT and r['parent_unchanged'] is True and
            r['fit_steps_per_probe']==200 and r['probe_optimizer_updates']==400 and
            r['ppo_optimizer_updates']==r['physical_transitions']==r['actual_resets']==
            r['normalizer_updates']==r['production_committed_rollouts']==0 and
            r['constructor_calls']==r['abstract_reset_traces']==1,'FINAL_SCOPE')
    arrays=read_artifact(out/'heads.npz',r['artifact_sha256'])
    require(r['array_pins']=={k:array_pin(v) for k,v in arrays.items()} and
            r['latent_witness']['latent_sha256']==digest(arrays['latent'].tobytes()) and
            r['latent_witness']['parent_sha256']==prev.PARENT and
            r['latent_witness']['typed_parent_verified'] is True,'FINAL_ARRAYS')
    data=prior_inputs(root)
    require(data_pins(data)==r['data_pins'],'FINAL_DATA')
    raw,meta,split,role,scale,target=data
    state,action=unpack_arrays(arrays)
    result=pred.score_pair(raw,meta,split,role,arrays['latent'],scale,state[0],action[0])
    require(result==r['comparison'] and r['status']==
            ('DIAGNOSTIC_PAIR_USEFUL' if all(result['diagnostic_pair'].values()) else 'DIAGNOSTIC_PAIR_HOLD'),
            'FINAL_SCORE')
    gpu=r['gpu']['sampled']
    require(gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors'] and
            0<=gpu['peak_used_mib']<.95*12288,'FINAL_GPU')
    return rp


def main(argv=None):
    from . import production as p,qualification_admission as qa,edge_admission
    import m463_push_ppo_train as legacy
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    parser.add_argument('--source-preflight',action='store_true')
    for name in ('checkpoint','restore-report','reward-report'):
        parser.add_argument('--'+name,type=Path)
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[3]
    require(Path.cwd().resolve()==root and all(x is None for x in
            (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT)) and
            legacy.ssrpc_static_no_native(),'ENTRY')
    auth,source=admit(root,args.expected_head,held=args.source_preflight)
    data=prior_inputs(root)
    pins=data_pins(data)
    require(legacy.ssrpc_static_no_native(),'PREFLIGHT_NATIVE')
    if args.source_preflight:
        print('CAP1_R6B7_SOURCE_PREFLIGHT '+json.dumps(dict(source=source,data_pins=pins,
              counts=pred.COUNTS,train_rows=1562,physical_transitions=0,probe_optimizer_updates=0,
              ppo_optimizer_updates=0,constructor_calls=0,abstract_reset_traces=0,**DENIALS),
              sort_keys=True),flush=True)
        return
    require(auth is not None and all(getattr(args,k) is not None for k in
            ('checkpoint','restore_report','reward_report')),'RUNTIME_INPUTS')
    out=root/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and
            not out.is_symlink() and shutil.disk_usage(out.parent).free>=2*1024**3+20*MIB,'RESERVATION')
    out.mkdir(exist_ok=False)
    ap=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid()))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
             attempt_sha256=ap,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',
             training_authorized=False,run_attempted=False,constructor_attempted=False,
             reset_attempted=False,template_attempted=False,r5f_attempted=False,
             r5f_scope=SCOPE.copy(),r5f_revision='G1',environment=None,env_type=None,config=None)
    p._R5F_CONTEXT=ctx
    fit_attempted=False
    try:
        from m462_ppo_warmstart_run import GPUMonitor,sample_gpu
        before=p.r5f_check_gpu(sample_gpu())
        with GPUMonitor() as monitor:
            template,api=build_template(root,args,ctx,source)
            import jax
            import optax
            from flax import serialization,linen
            from brax.training import networks
            from brax.training.acme import running_statistics as rs
            raw,meta,split,role,scale,target=data
            z,witness=pred.typed_latent_from_template(root,template,raw,jax=jax,optax=optax,
                    serialization=serialization,networks=networks,ppo_networks=api['networks'],
                    statistics=rs,linen=linen)
            train=pred.train_inputs(raw,split,z,target)
            require(p.r5f_require_context(root) is ctx and not fit_attempted and
                    data_pins(data)==pins and ctx['reset_attempted'] is False,'FIT_ADMISSION')
            fit_attempted=True
            state,action=probe._fit_train_pair(*train)
            arrays=fit_arrays(state,action,z)
            result=pred.score_pair(raw,meta,split,role,z,scale,state[0],action[0])
            require(data_pins(data)==pins and witness['latent_sha256']==digest(z.tobytes()) and
                    p.r5f_require_context(root) is ctx and ctx['reset_attempted'] is False,'FIT_MUTATION')
            parent=root/legacy.PTR_CLEAR_LAT_PARENT/legacy.PTR_CLEAR_FULL
            require(prev.file_digest(parent)==prev.PARENT,'PARENT_MUTATION')
            after=p.r5f_check_gpu(sample_gpu())
        gpu=monitor.snapshot()
        require(gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors'] and
                0<=gpu['peak_used_mib']<.95*12288,'GPU')
        path=out/'heads.npz'
        with path.open('xb') as f:
            np.savez(f,**arrays)
            f.flush()
            os.fsync(f.fileno())
        require(path.stat().st_size<=ARTIFACT_CAP,'FIT_ARTIFACT_CAP')
        report=dict(status='DIAGNOSTIC_PAIR_USEFUL' if all(result['diagnostic_pair'].values()) else
                    'DIAGNOSTIC_PAIR_HOLD',authorization=auth,release_head=args.expected_head,
                    attempt_sha256=ap,source=source,scope=SCOPE.copy(),parent_sha256=prev.PARENT,
                    typed_parent_verified=True,parent_unchanged=True,latent_witness=witness,
                    data_pins=pins,array_pins={k:array_pin(v) for k,v in arrays.items()},
                    artifact_sha256=prev.file_digest(path),comparison=result,
                    constructor_calls=1,abstract_reset_traces=1,actual_resets=0,physical_transitions=0,
                    fit_steps_per_probe=200,probe_optimizer_updates=400,ppo_optimizer_updates=0,
                    normalizer_updates=0,production_committed_rollouts=0,
                    gpu=dict(before=before,after=after,sampled=gpu),**DENIALS)
        pin=qa.write_once(out/'report.json',report)
        require(read_final(root,out,auth,args.expected_head,source)==pin,'FINAL_REPLAY')
        print('CAP1_R6B7_FIT_RESULT '+pin,flush=True)
    except BaseException as exc:
        qa.write_once(out/'stop.json',dict(status='STOP',release_head=args.expected_head,
            attempt_sha256=ap,fit_attempted=fit_attempted,probe_updates_upper_bound=400 if fit_attempted else 0,
            error=repr(exc)[:2048],**DENIALS))
        raise
    finally:
        p._R5F_CONTEXT=None


if __name__=='__main__':
    main()
