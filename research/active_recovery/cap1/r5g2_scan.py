"""R5G.2 one-rollout generated collection qualification, never PPO training."""
import ast
import builtins
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import symtable
import textwrap

from . import r5g2_admission as evidence

BASE = '3a403b31dfc4b9b8edac96c404b32f13fbe6b3c2'
ROOT = 'G1_RESEARCH_RULES.md'
ROOT_BLOB = '39b3fa5e07b6d2a3f31cd3349ea444cc93c23142'
OUT = Path('m463_runs/m470_h4_m42_cap1_r5g2')
LAUNCHER = 'm463_iarl_cap1_r5g2_launcher.sh'
ID = 'H4-M42-CAP1-R5G2'
OLD = b'H4IARL_CAP1_R5G1_GO: '
CLOSED = b'H4IARL_CAP1_R5G1_CONSUMED: '
MARKER = b'H4IARL_CAP1_R5G2_GO: '
GENERATED_SHA = '2fc9b2f33a80e9f30f15ded388f443d1a43129cd26a6963bcae9ea43257aadcb'
SCOPE = dict(reset_lanes=8192, ticks=32, native_steps=262144, optimizer_updates=0,
             protected_lanes=7680, learning_lanes=512, online_lanes=128)
PREFIX = 'research/active_recovery/cap1/'
DOCS = {'docs/research_rules/'+n+'.md' for n in
        ('CURRENT_STATE','ACTIVE_EXPERIMENT','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX','M41_IARL_RAC','M42_CAP1_R5G2')}
CHANGED = DOCS | {PREFIX+'production.py', PREFIX+'r5g2_scan.py',
                  PREFIX+'test_r5g2_scan.py', LAUNCHER}


def require(ok, label):
    if not bool(ok):
        raise RuntimeError('CAP1_R5G2_' + label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def marker(old, new, source, launcher):
    from .qualification_admission import canonical
    from .checkpoint import PARENT_SHA
    from .qualification import blob
    require(blob(old)==ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source)
            and re.fullmatch('[0-9a-f]{64}',launcher),'MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(OLD) and CLOSED not in old
            and MARKER not in old and old.endswith(b'\n'),'OLD_MARKER')
    auth=dict(id=ID,source_head=source,launcher_sha256=launcher,parent_sha256=PARENT_SHA,
              output=str(OUT),scope=SCOPE.copy(),training_authorized=False)
    expected=old.replace(prior[0],CLOSED+prior[0][len(OLD):],1)+MARKER+canonical(auth)
    require(new==expected and active(new)==[(MARKER+canonical(auth)).rstrip(b'\n')],'ROOT_DELTA')
    return auth


def admission(root, head):
    from .qualification_admission import git
    from . import production as p
    p.r5f_r2e_flag(os.environ)
    root=Path(root).resolve()
    g=lambda *a:git(root,*a)
    v=lambda *a:g(*a).decode().strip()
    require(re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head
        and v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
        and not g('status','--porcelain','--untracked-files=no')
        and not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,BASE]
        and v('rev-parse',source+':'+ROOT)==ROOT_BLOB
        and v('diff','--name-only','--no-renames',source,head)==ROOT
        and set(v('diff','--name-only','--no-renames',BASE,source).splitlines())==CHANGED
        and not v('diff','--name-only','--no-renames','--diff-filter=D',BASE,source),'LINEAGE')
    for name in CHANGED|{ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
            and path.read_bytes()==g('show',(head if name==ROOT else source)+':'+name),'SOURCE '+name)
    auth=marker(g('show',source+':'+ROOT),(root/ROOT).read_bytes(),source,sha((root/LAUNCHER).read_bytes()))
    accepted=evidence.prepare_generated(root)
    require(accepted['generated_sha256']==GENERATED_SHA,'GENERATED_PIN')
    return auth,accepted


def _extract(source, function, anchor):
    """Exact original statements before the unique top-level cut; no tail."""
    tree=ast.parse(source)
    trains=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train']
    require(len(trains)==1,'TRAIN_AST')
    funcs=[n for n in trains[0].body if isinstance(n,ast.FunctionDef) and n.name==function]
    require(len(funcs)==1,'STEP_AST')
    step=funcs[0]
    cut=[n for n in step.body if isinstance(n,ast.Assign)
         and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id==anchor]
    require(len(cut)==1,'STEP_CUT')
    lines=source.splitlines(keepends=True)
    prefix=''.join(lines[step.body[0].lineno-1:cut[0].lineno-1])
    require('acting.generate_unroll(' in prefix and 'jax.lax.scan(' in prefix
        and 'r12_valid' in prefix and 'iarl_derived' in prefix,'COLLECTION_ANCHORS')
    require(all(x not in prefix for x in ('transaction.stage_rollout(', 'sgd_step(', 'optimizer.update(', 'cap1_stage(')),
        'NO_UPDATE')
    return prefix


def project_scan(source):
    require(type(source) is str and sha(source.encode())==GENERATED_SHA,'SCAN_SOURCE_PIN')
    prefix=_extract(source,'training_step','cap1_stage')
    out='def cap1_collect_only(carry, unused_t):\n'+prefix+(
        '    return cap1_precheck(training_state,cap_before_env,key,cap_sidecar,data=data,derived=iarl_derived,\n'
        '        next_env=state,key_sgd=key_sgd,next_key=new_key,env_step_increment=env_step_per_training_step,\n'
        '        lc_valid=r12_valid,normalize=None,minibatch=None,source_witness=True,action_postprocess=cap1_postprocess)\n')
    compile(out,'<CAP1 generated collection only>','exec')
    return out


def project_precheck(raw):
    """Retain the exact production stage validation prefix; no transaction."""
    cut='    before=transaction.Snapshot('
    require(raw.count(cut)==1 and raw.startswith('def stage('),'PRECHECK_CUT')
    head=raw[:raw.index(cut)]
    require('continuation_witness(' in head and 'experience.collect_online(' in head
            and 'online_action_witness(' in head and 'wrapped_transition_witness(' in head
            and 'transaction.stage_rollout(' not in head,'PRECHECK_ANCHORS')
    out=head+'''    bits=pack_online_witness(jnp,data,mask,ids)
    events=data.extras['state_extras']['m463_event']==1
    return dict(valid=valid,lc_valid=lc_valid,wrapper_ok=wrapper_ok,identity_ok=identity_ok,
        protected_rows=protected_rows,learning_rows=jnp.sum(learning,dtype=jnp.int32)*32,
        protected_events=jnp.sum(events&~learning[:,None],dtype=jnp.int32),
        learning_events=jnp.sum(events&learning[:,None],dtype=jnp.int32),
        bits=bits,payload=experience_payload,seen=seen_candidate,scale=new_scale,
        valid_rows=jnp.sum(mask[ids],dtype=jnp.int32))
'''
    compile(out,'<CAP1 stage precheck only>','exec')
    return out


def bind(source, scope, name):
    """Fail before GPU collection if a generated closure name is missing."""
    def walk(t):
        return {s.get_name() for s in t.get_symbols() if s.is_global() and s.is_referenced()} | set().union(*(walk(c) for c in t.get_children()))
    missing=walk(symtable.symtable(source,'<CAP1 binding>','exec'))-set(scope)-set(vars(builtins))
    require(not missing,'UNBOUND '+str(sorted(missing)))
    ns=dict(scope)
    exec(compile(source,'<CAP1 binding>','exec'),ns)
    return ns[name]


def _diagnostic_row(payload, seen, bits, out, pin):
    """Use V4 compact/replay/persist for diagnostic rows, never a PPO receipt."""
    import numpy as np
    from . import experience_store as store, receipt
    from .core import lane_plan
    require(set(payload)==set(store.FIELDS)|set(store.ONLINE_FIELDS),'PAYLOAD')
    # The V4 writer's first chunk has 5 slots. Four empty slots are padding;
    # this local descriptor is NOT a production chunk or optimizer receipt.
    padded={k:np.concatenate((v[None],np.zeros((4,)+v.shape,v.dtype)),axis=0) for k,v in payload.items()}
    descriptor=dict(index=1,committed_rollouts=1,sidecar_rollouts=1,sha256=pin)
    state=store._empty_state()
    compact=store.compact(padded,descriptor,state[0],seen)
    _,report=store.replay(compact,descriptor,state)
    online,meta,raw_action,flags=store.online_rows(compact,0)
    plan=lane_plan()
    require(len(set(plan['online']))==128 and all(plan['split'][i]=='train' for i in plan['online'])
        and len(set(plan['online'])&set(plan['learning']))==64,'ONLINE_PLAN')
    mask=receipt.online_masks(bits)
    require(np.array_equal(mask,store._flag(meta,'valid')),'V4_MASK')
    planes=[flags[...,0]==1,np.all(online[...,9:12]==online[...,141:144],axis=-1)]
    planes.extend(flags[...,i]==0 for i in range(1,9))
    planes.append(mask)
    packed=np.stack([np.sum(p.astype(np.uint32)*np.left_shift(np.uint32(1),np.arange(32,dtype=np.uint32)),axis=1,dtype=np.uint32) for p in planes]).view(np.int32)
    require(np.array_equal(packed,bits) and np.isfinite(raw_action).all(),'V4_PREDICATES')
    _,saved=store.persist(out,descriptor,padded,state,seen)
    disk=store._read_file(store._path(out,1),pin)
    _,again=store.replay(disk,descriptor,state)
    require(again==report and all(np.array_equal(disk[k],compact[k]) for k in compact),'V4_READBACK')
    return dict(saved,online_rows=4096,valid_rows=int(mask.sum()),online_lanes=128,
                diagnostic_only=True,production_committed_rollouts=0)


def run(root,ctx,source,ppo,net,payload,wrapped,initial,cfg):
    """Called only by authenticated R5G.2 route of the shared native bootstrap."""
    from . import production as p
    require(p.r5f_require_context(root) is ctx and ctx['authorization']['id']==ID
        and ctx['authorization']['scope']==SCOPE and ctx['r5g2_scan'] is run
        and ctx['r5f_attempted'] is False and ctx['r5f_typed_parent_verified'] is True,'CONTEXT')
    ctx['r5f_attempted']=True
    import jax
    import jax.numpy as jp
    import numpy as np
    import optax
    from brax.training.agents.ppo import networks as ppo_networks
    from . import rollout_binding as rb, epoch_binding, storage
    import m463_push_ppo_train as t
    require(jax.default_backend()=='gpu' and jax.local_device_count()==1 and
        cfg['num_envs']==8192 and cfg['unroll_length']==32 and cfg['batch_size']*cfg['num_minibatches']==8192,'SHAPE')
    rb.validate_training_wrapper(wrapped,ctx['environment'],__import__('mujoco_playground',fromlist=['wrapper']).wrapper.wrap_for_brax_training,
        lambda _:None,cfg['episode_length'],cfg['action_repeat'],8192)
    # Exact production actor factory, original checkpoint seed stream and first epoch key.
    make_policy=ppo_networks.make_inference_fn(net)
    head_opt=optax.adam(1e-4,b1=.9,b2=.999,eps=1e-8)
    side=rb.initial(head_opt)
    device=jax.local_devices()[:1]
    rep=lambda x:jax.device_put_replicated(x,device)
    state,side,_=epoch_binding.enter_epoch(rep(initial),side,lambda _:False)
    ts=payload['training_state']
    epoch_key,_=jax.random.split(payload['local_key'])
    key=jax.random.split(epoch_key,1)
    pre=project_precheck(inspect.getsource(rb.stage))
    precheck=bind(pre,vars(rb),'stage')
    projected=project_scan(source)
    scope=dict(vars(ppo),env=wrapped,make_policy=make_policy,unroll_length=32,
        batch_size=cfg['batch_size'],num_minibatches=cfg['num_minibatches'],num_envs=8192,
        env_step_per_training_step=262144,cap1_precheck=precheck,
        cap1_postprocess=net.parametric_action_distribution.postprocess)
    collect=bind(projected,scope,'cap1_collect_only')
    # No train(), optimizer dispatch, callback to a production writer, or update branch.
    execute=jax.pmap(lambda carry:collect(carry,None),axis_name=ppo._PMAP_AXIS_NAME)
    print('CAP1_R5G2_SCAN_BEGIN',flush=True)
    got=p.r5f_model_call(jax,ctx['environment'],wrapped.env.env,
        lambda:jax.block_until_ready(execute((rep(ts),state,key,rep(side)))),'G2 generated scan')
    print('CAP1_R5G2_SCAN_SYNC_DONE',flush=True)
    host=jax.tree_util.tree_map(lambda a:np.asarray(jax.device_get(a))[0],got)
    require(all(bool(host[k]) for k in ('valid','lc_valid','wrapper_ok','identity_ok')) and
        int(host['protected_rows'])==245760 and int(host['learning_rows'])==16384,'ACTUAL_PRECHECK')
    out=ctx['out']
    summary=dict(status='DIAGNOSTIC_RAW_DESCRIPTOR',attempt_sha256=ctx['attempt_sha256'],
        generated_sha256=sha(source.encode()),projection_sha256=sha(projected.encode()),
        precheck_sha256=sha(pre.encode()),native_steps=262144,optimizer_updates=0,
        training_authorized=False,production_committed_rollouts=0)
    from .qualification_admission import write_once
    pin=write_once(out/'diagnostic_raw_descriptor.json',summary)
    saved=_diagnostic_row(host['payload'],host['seen'],host['bits'],out,pin)
    require(saved['valid_rows']==int(host['valid_rows']),'VALID_ROWS')
    storage.check(out,t.H4X_SPEC,extended=True)
    print('CAP1_R5G2_V4_READBACK_OK',flush=True)
    events=dict(protected=int(host['protected_events']),learning=int(host['learning_events']))
    status='GENERATED_COLLECTION_PASS' if all(v>0 for v in events.values()) and saved['valid_rows']>0 else 'GENERATED_COLLECTION_COVERAGE_HOLD'
    return dict(status=status,scope=SCOPE.copy(),generated_scan_executed=True,
        production_scan_executed=False,production_native_scheduler_verified=False,
        production_peak_vram_verified=False,actual_transition_provenance_verified=True,
        production_optimizer_updates=0,production_committed_rollouts=0,physical_transitions=262144,
        source_projection_sha256=summary['projection_sha256'],precheck_sha256=summary['precheck_sha256'],
        generated_sha256=summary['generated_sha256'],raw_descriptor_sha256=pin,
        raw=saved,events=events,protected_rows=245760,learning_rows=16384,
        training_authorized=False,promotion_authorized=False)


def main(argv=None):
    import argparse
    from . import production as p, qualification_admission as qa, edge_admission
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    for k in ('checkpoint','restore-report','reward-report'):parser.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[3]
    require(Path.cwd().resolve()==root and all(x is None for x in
        (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT))
        and p.PRODUCTION_RELEASE_READY is False and t.ssrpc_static_no_native(),'ENTRY')
    auth,accepted=admission(root,args.expected_head)
    p.production_static_compile(root)
    out=root/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink()
        and not (root/p.OUT).exists() and not (root/p.OUT).is_symlink()
        and shutil.disk_usage(out.parent).free>=2*1024**3+(848+17)*1024**2,'RESERVATION')
    out.mkdir(exist_ok=False)
    pin=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid()))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=pin,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',training_authorized=False,
        run_attempted=False,constructor_attempted=False,reset_attempted=False,r5f_attempted=False,
        r5f_scope=SCOPE.copy(),r5f_revision='G1',r5g2_scan=run,r5f_typed_parent_verified=False,
        environment=None,env_type=None,config=None)
    p._R5F_CONTEXT=ctx
    try:
        result=p.r5f_run(root,args,ctx,accepted)
        require(result['status'] in ('GENERATED_COLLECTION_PASS','GENERATED_COLLECTION_COVERAGE_HOLD')
            and result['scope']==SCOPE and result['training_authorized'] is False
            and result['production_optimizer_updates']==0 and p.PRODUCTION_RELEASE_READY is False,'RESULT')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin)
        digest=qa.write_once(out/'report.json',result)
        print('CAP1_R5G2_RESULT '+digest,flush=True)
    except BaseException as exc:
        qa.write_once(out/'stop.json',dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,
            error=repr(exc)[:2048],training_authorized=False))
        raise
    finally:p._R5F_CONTEXT=None
