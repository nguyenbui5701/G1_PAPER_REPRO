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

BASE = '9a652715f2090cdd3d6b4da2a44a3e92e82935b9'
ROOT = 'G1_RESEARCH_RULES.md'
ROOT_BLOB = 'c4ee41d1ddf8b4e87e3171710e2031f0d92244cc'
OUT = Path('m463_runs/m470_h4_m42_cap1_r5g2_r3')
LAUNCHER = 'm463_iarl_cap1_r5g2_r3_launcher.sh'
ID = 'H4-M42-CAP1-R5G2-R3'
OLD = b'H4IARL_CAP1_R5G2_R2_GO: '
CLOSED = b'H4IARL_CAP1_R5G2_R2_CONSUMED: '
MARKER = b'H4IARL_CAP1_R5G2_R3_GO: '
GENERATED_SHA = '2fc9b2f33a80e9f30f15ded388f443d1a43129cd26a6963bcae9ea43257aadcb'
SCOPE = dict(reset_lanes=8192, ticks=32, native_steps=262144, optimizer_updates=0,
             protected_lanes=7680, learning_lanes=512, online_lanes=128)
PREFIX = 'research/active_recovery/cap1/'
DOCS = {'docs/research_rules/'+n+'.md' for n in
        ('CURRENT_STATE','ACTIVE_EXPERIMENT','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX','M42_CAP1_R5G2')}
CHANGED = DOCS | {PREFIX+'r5g2_scan.py',
                  PREFIX+'test_r5g2_scan.py', PREFIX+'rollout_binding.py', PREFIX+'gates.py',
                  PREFIX+'test_binding.py', PREFIX+'test_gates.py', LAUNCHER}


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


def review_stop(root):
    """Rehash the consumed R5G2 attempt before distinct native dispatch."""
    old=Path(root)/'m463_runs/m470_h4_m42_cap1_r5g2'
    pins={
        '/attempt.json':'fb2023065e9c4b4d8cdac1d4d8a1b1fa47cdaf58ea786f6addb8d8c33a28c64f',
        '/stop.json':'7b0a359b38cce34d2dc853da189b8a3324e430972bbb17c20792e4ce1ed74b9d',
        '_outer.log':'a03b87a801b677b65c9965adc7f3eaf41bd9652d196de2be5c0c50a2f38451d5',
        '_outer.receipt.json':'873c84a245594a412789551da2072e3122a585b9a0d4ae6e57c0788ad3a1bc9b',
    }
    for suffix,pin in pins.items():
        path=Path(str(old)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and 0<path.stat().st_size<=256*1024,'PRIOR_STOP_FILE '+suffix)
        require(sha(path.read_bytes())==pin,'PRIOR_STOP_PIN '+suffix)
    require(not (old/'report.json').exists() and not (old/'report.json').is_symlink(),
            'PRIOR_STOP_REPORT')
    prior=dict(status='CONSUMED_STOP_ACCEPTED',release_head='2d1576446a8feee6f561c4acc0c51576b930058b',pins=pins)
    old=Path(root)/'m463_runs/m470_h4_m42_cap1_r5g2_r1'
    pins={
        '/attempt.json':'cf8a4622b375a0cc4c35b9c3ed7a15cec6bf1a4526bcba1346dc264f47be4eaf',
        '/stop.json':'59a9a0fd4de9af069637ad2a5db70b4ff309521b8e8270830fa35674267ff4ab',
        '_outer.log':'fd3c4b6215f9e6da5495af38589edf61ad3d3bc33851bb1bcc4ffa8e37a584b2',
        '_outer.receipt.json':'a0ec183a0c8ec5358df3b535e81c990752e94846ccad3aa10d33e8bf7be081fe',
    }
    for suffix,pin in pins.items():
        path=Path(str(old)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and 0<path.stat().st_size<=256*1024,'R1_STOP_FILE '+suffix)
        require(sha(path.read_bytes())==pin,'R1_STOP_PIN '+suffix)
    require(not (old/'report.json').exists() and not (old/'report.json').is_symlink(),'R1_STOP_REPORT')
    prior=dict(status='CONSUMED_STOP_ACCEPTED',
        release_head='bb2ac876bdd33b898792b56d6b5f83e73e0b7737',pins=pins,previous=prior)
    old=Path(root)/'m463_runs/m470_h4_m42_cap1_r5g2_r2'
    pins={
        '/attempt.json':'353371315129ab160157eae20e77f6ad355fbea5016be0a1f64e619722d09001',
        '/stop.json':'6d9723e9f616be65477bf77b9e3d1fdaca9f298eacdc4b698865881541fd237c',
        '/actual_precheck.json':'6f22ab261e5fb9b43a6217dd05717af854f5f62e8491dd2609ff7bf5e2934580',
        '_outer.log':'acee037ceeedc65bcf55b8fb10b0f1f7fe75d641c47d9832f52e987475c90726',
        '_outer.receipt.json':'ce6c4d86534382d191e8226f00fbf2f0099bed99b682578f2219456e06a147d4',
    }
    raw={}
    for suffix,pin in pins.items():
        path=Path(str(old)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and 0<path.stat().st_size<=256*1024,'R2_STOP_FILE '+suffix)
        raw[suffix]=path.read_bytes()
        require(sha(raw[suffix])==pin,'R2_STOP_PIN '+suffix)
    require(not (old/'report.json').exists() and not (old/'report.json').is_symlink(),'R2_STOP_REPORT')
    w=json.loads(raw['/actual_precheck.json'])
    a=json.loads(raw['/attempt.json'])
    q=json.loads(raw['_outer.receipt.json'])
    stop=json.loads(raw['/stop.json'])
    require(a['release_head']==w['release_head']==q['release_head']==stop['release_head']==BASE
        and a['authorization']['id']=='H4-M42-CAP1-R5G2-R2'
        and a['authorization']['scope']==SCOPE
        and w['attempt_sha256']==q['attempt_sha256']==stop['attempt_sha256']==pins['/attempt.json']
        and q['actual_precheck_sha256']==stop['actual_precheck_sha256']==pins['/actual_precheck.json']
        and q['outer_log_sha256']==pins['_outer.log'] and q['stop_sha256']==pins['/stop.json']
        and q['status']==stop['status']=='STOP' and q['outer_rc']==1 and q['tee_rc']==0
        and q['report_sha256'] is None and w['valid'] is False
        and all(x['training_authorized'] is False for x in (w,q,stop,a['authorization']))
        and w['optimizer_updates']==w['production_committed_rollouts']==0
        and len(w['checks'])==15 and {k for k,v in w['checks'].items() if v is not True}=={'continuation_ok'}
        and len(w['details'])==181 and all(v==0 for v in w['details'].values())
        and w['counters']==dict(adam=3920,env_steps=25690112,epoch_started=1,head=0,
            head_adam=0,normalizer=426770432.0,rollouts=0),'R2_STOP_RECONCILE')
    return dict(status='CONSUMED_STOP_ACCEPTED',release_head=BASE,pins=pins,previous=prior)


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
    prior_stop=review_stop(root)
    accepted=evidence.prepare_generated(root)
    accepted['prior_stop']=prior_stop
    require(accepted['generated_sha256']==GENERATED_SHA,'GENERATED_PIN')
    generated,_=p.production_generated_source(p.production_dependency_source(root))
    accepted['static_collection']=static_preflight(root,generated)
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
        '    result=cap1_precheck(training_state,cap_before_env,key,cap_sidecar,data=data,derived=iarl_derived,\n'
        '        next_env=state,key_sgd=key_sgd,next_key=new_key,env_step_increment=env_step_per_training_step,\n'
        '        lc_valid=r12_valid,normalize=None,minibatch=None,source_witness=True,action_postprocess=cap1_postprocess)\n'
        '    result["lc_bad_rows"]=jnp.sum(lc_bad,dtype=jnp.int32)\n'
        '    result["replay_bad_rows"]=jnp.sum(r12_bad,dtype=jnp.int32)\n'
        '    return result\n')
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
    out=head+'''    checks=dict(lc_valid=lc_valid,flags_ok=flags_ok,wrapper_ok=wrapper_ok,
        scale_ok=scale_ok,source_ok=source_ok,identity_ok=identity_ok,
        protected_ok=protected_ok,experience_ok=experience_ok,census_ok=~c1.bad,
        epoch_ok=sidecar.epoch_started==epoch,rollout_ok=(sidecar.rollouts>=0)&(sidecar.rollouts<38),
        online_ok=online_ok,action_ok=online_action_witness(jnp,data,ids,action_postprocess),
        increment_ok=jnp.asarray(env_step_increment==262144),
        continuation_ok=continuation_witness(jnp,before_training.env_steps,
            adam_count(before_training.optimizer_state,optax.ScaleByAdamState),
            before_training.normalizer_params.count,sidecar.head.count,
            adam_count(sidecar.head.optimizer,optax.ScaleByAdamState),sidecar.rollouts))
    details=cap1_details(data,derived,before_env,next_env,learning,ids,learn_ids,mask,sidecar,epoch,c0,rows)
    a=data.action[ids];raw=data.extras['policy_extras']['raw_action'][ids];expected_action=action_postprocess(raw)
    count=lambda q:jnp.sum(q,dtype=jnp.int32)
    details.update(action_numeric_mismatch=count(expected_action!=a),
        action_nonfinite=count(~jnp.isfinite(a)|~jnp.isfinite(raw)|~jnp.isfinite(expected_action)),
        action_out_of_range=count(jnp.abs(a)>1),
        identity_epoch_boundary_bad=count(boundary&(before_env.info['cap1_episode']!=-1)),
        identity_initial_checked_bad=count(before_env.info['cap1_checked']!=jnp.where(learning,0,32*(sidecar.rollouts%19))),
        scale_nonfinite=count(~jnp.isfinite(new_scale)))
    counters=dict(env_steps=before_training.env_steps,
        adam=adam_count(before_training.optimizer_state,optax.ScaleByAdamState),
        normalizer=before_training.normalizer_params.count,head=sidecar.head.count,
        head_adam=adam_count(sidecar.head.optimizer,optax.ScaleByAdamState),
        rollouts=sidecar.rollouts,epoch_started=sidecar.epoch_started)
    bits=pack_online_witness(jnp,data,mask,ids)
    events=data.extras['state_extras']['m463_event']==1
    return dict(valid=valid,lc_valid=lc_valid,wrapper_ok=wrapper_ok,identity_ok=identity_ok,
        checks=checks,details=details,counters=counters,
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


DETAIL_TARGETS=(('rollout_binding','wrapped_transition_witness','ok',False),
    ('rollout_binding','protected_row_witness','ok',False),('rollout_binding','row_mask','ok',False),
    ('census','lane_witness','ok',False),('census','project','ok',False),
    ('experience','_meta','ok',False),('census','tick','bad',True))


def predicate_projection(raw,name,accumulator,bad=False):
    """Preserve the original predicate and additionally count each constituent."""
    tree=ast.parse(textwrap.dedent(raw))
    require(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
            and tree.body[0].name==name,'DETAIL_AST '+name)
    fn=tree.body[0];op=ast.BitOr if bad else ast.BitAnd
    class Rewrite(ast.NodeTransformer):
        def __init__(self):self.n=0
        def term(self,node):
            if isinstance(node,ast.BinOp) and isinstance(node.op,op):
                node.left=self.term(node.left);node.right=self.term(node.right)
                return node
            if isinstance(node,ast.Name) and node.id==accumulator:return node
            self.n+=1
            label=f'{name}_L{node.lineno}_{self.n}'
            return ast.copy_location(ast.Call(func=ast.Name(id='_cap1_note',ctx=ast.Load()),
                args=[node,ast.Constant(label)],keywords=[]),node)
        def visit_FunctionDef(self,node):return node
        def visit_Assign(self,node):
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id==accumulator:
                node.value=self.term(node.value)
            return node
        def visit_Return(self,node):
            node.value=ast.Tuple(elts=[node.value,ast.Name(id='_cap1_counts',ctx=ast.Load())],ctx=ast.Load())
            return node
    rw=Rewrite();fn.body=[rw.visit(n) for n in fn.body]
    require(rw.n>0,'DETAIL_TERMS '+name)
    helper=ast.parse("""_cap1_counts={}
def _cap1_note(v,label):
    q=jnp.asarray(v)
    _cap1_counts[label+'_'+str(len(_cap1_counts))]=jnp.sum(q if CAP1_BAD else ~q,dtype=jnp.int32)
    return v
""".replace('CAP1_BAD',str(bool(bad)))).body
    fn.body=helper+fn.body;ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def detail_source(raw,name,acc,bad):
    nodes=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==name]
    require(len(nodes)==1,'DETAIL_SOURCE '+name)
    projected=predicate_projection(ast.get_source_segment(raw,nodes[0]),name,acc,bad)
    compile(projected,'<CAP1 detail '+name+'>','exec')
    return projected


def make_details(expected):
    from . import rollout_binding as rb,census,experience
    jax,jnp=rb.jax,rb.jnp
    modules=dict(rollout_binding=rb,census=census,experience=experience)
    f={}
    for module,name,acc,bad in DETAIL_TARGETS:
        m=modules[module];projected=detail_source(inspect.getsource(m),name,acc,bad)
        require(sha(projected.encode())==expected[module+'.'+name],'DETAIL_RUNTIME_PIN '+name)
        f[name]=bind(projected,dict(vars(m),jnp=jnp),name)
    def details(data,derived,before,after,learning,ids,learn_ids,mask,side,epoch,c0,rows):
        from .core import lane_plan
        result={}
        def put(label,counts):result.update({label+'_'+k:v for k,v in counts.items()})
        _,c=f['wrapped_transition_witness'](jnp,data,before,after);put('wrapper',c)
        _,c=f['protected_row_witness'](jnp,before,after,learning);put('protected',c)
        _,c=f['row_mask'](data);put('mask',c)
        _,c=f['lane_witness'](before,after,data,learn_ids,learning,epoch,side.tiers);put('lane',c)
        _,c=f['project'](data,derived,learn_ids);put('source',c)
        plan=lane_plan();dense=set(plan['dense'])
        for label,group in (('dense',plan['dense']),('sparse',plan['sparse']),
                ('online_missing',tuple(i for i in plan['online'] if i not in dense))):
            _,c=f['_meta'](jnp,data,derived,before,jnp.asarray(group,jnp.int32),side.rollouts,mask)
            put(label,c)
        def tick_scan(state,row):
            (following,_),counts=f['tick'](state,row)
            return following,counts
        _,counts=jax.lax.scan(tick_scan,c0,rows)
        put('census',{k:jnp.sum(v,dtype=jnp.int32) for k,v in counts.items()})
        return result
    return details


def precheck_evidence(host,ctx,source_pin,projection_pin,precheck_pin):
    import numpy as np
    def scalar(v):
        a=np.asarray(v)
        require(a.shape==() and a.dtype.kind in 'bifu','EVIDENCE_SCALAR')
        value=a.item()
        return str(value) if a.dtype.kind=='f' and not np.isfinite(a) else value
    fields=('valid','lc_valid','wrapper_ok','identity_ok','protected_rows','learning_rows',
        'protected_events','learning_events','valid_rows','lc_bad_rows','replay_bad_rows')
    return dict(status='ACTUAL_PRECHECK_CAPTURE',release_head=ctx['release_head'],
        attempt_sha256=ctx['attempt_sha256'],generated_sha256=source_pin,
        source_projection_sha256=projection_pin,precheck_sha256=precheck_pin,
        optimizer_updates=0,production_committed_rollouts=0,training_authorized=False,
        **{k:scalar(host[k]) for k in fields},
        **{k:{n:scalar(v) for n,v in host[k].items()} for k in ('checks','details','counters')})


def static_preflight(root,generated):
    import subprocess
    from .qualification_admission import git
    paths=sorted(n for n in git(root,'ls-files',PREFIX).decode().splitlines() if n.endswith('.py'))
    prior=sorted(n for n in git(root,'ls-tree','-r','--name-only',BASE,'--',PREFIX).decode().splitlines() if n.endswith('.py'))
    require(len(prior)==45 and len(paths)==45 and paths==prior,'COMPILE_INVENTORY')
    for name in paths:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path,'COMPILE_PATH')
        compile(path.read_bytes(),name,'exec')
    subprocess.run(['bash','-n',str(root/LAUNCHER)],check=True,timeout=45)
    raw=(root/(PREFIX+'rollout_binding.py')).read_text()
    stage=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='stage']
    require(len(stage)==1,'STATIC_STAGE')
    pre=project_precheck(ast.get_source_segment(raw,stage[0]))
    projected=project_scan(generated)
    detail_pins={}
    for module,name,acc,bad in DETAIL_TARGETS:
        raw=(root/(PREFIX+module+'.py')).read_text()
        detail_pins[module+'.'+name]=sha(detail_source(raw,name,acc,bad).encode())
    return dict(compiled_modules=len(paths),projection_sha256=sha(projected.encode()),
                precheck_sha256=sha(pre.encode()),detail_pins=detail_pins,native_execution=False)


def read_diagnostic(out,pin):
    """Replay persisted native predicate planes and raw V4 rows without JAX."""
    import numpy as np
    from . import experience_store as store, receipt
    out=Path(out)
    desc=out/'diagnostic_raw_descriptor.json'
    require(desc.is_file() and not desc.is_symlink() and 0<desc.stat().st_size<=256*1024,'DESCRIPTOR')
    raw=desc.read_bytes()
    require(sha(raw)==pin,'DESCRIPTOR_PIN')
    d=json.loads(raw)
    require(d['status']=='DIAGNOSTIC_RAW_DESCRIPTOR' and d['training_authorized'] is False
        and d['production_committed_rollouts']==d['optimizer_updates']==0
        and d['native_steps']==262144 and d['generated_sha256']==GENERATED_SHA,'DESCRIPTOR_SCHEMA')
    bits=np.asarray(d['online_bits'])
    require(bits.shape==(11,128) and bits.dtype.kind=='i' and np.all(bits>=-2**31) and np.all(bits<2**31),'DESCRIPTOR_BITS')
    bits=bits.astype(np.int32)
    descriptor=dict(index=1,committed_rollouts=1,sidecar_rollouts=1,sha256=pin)
    arrays=store._read_file(store._path(out,1),pin)
    _,report=store.replay(arrays,descriptor,store._empty_state())
    online,meta,raw_action,flags=store.online_rows(arrays,0)
    mask=receipt.online_masks(bits)
    require(np.array_equal(mask,store._flag(meta,'valid')),'DISK_MASK')
    planes=[flags[...,0]==1,np.all(online[...,9:12]==online[...,141:144],axis=-1)]
    planes.extend(flags[...,i]==0 for i in range(1,9))
    planes.append(mask)
    packed=np.stack([np.sum(p.astype(np.uint32)*np.left_shift(np.uint32(1),np.arange(32,dtype=np.uint32)),axis=1,dtype=np.uint32) for p in planes]).view(np.int32)
    require(np.array_equal(packed,bits) and np.isfinite(raw_action).all() and int(mask.sum())==d['valid_rows'],'DISK_PREDICATES')
    support=report.pop('support')
    return dict(report,sha256=store._sha_file(store._path(out,1)),online_rows=4096,
        valid_rows=int(mask.sum()),online_lanes=128,support_rows=len(support),diagnostic_only=True,
        production_committed_rollouts=0)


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
    independent=read_diagnostic(out,pin)
    require(independent['sha256']==saved['sha256'] and independent['valid_rows']==int(mask.sum()),'V4_INDEPENDENT')
    return independent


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
    from mujoco_playground._src import wrapper
    from mujoco_playground import registry
    from paper_config import ENV
    rb.validate_training_wrapper(wrapped,ctx['environment'],wrapper.wrap_for_brax_training,
        registry.get_domain_randomizer(ENV),cfg['episode_length'],cfg['action_repeat'],8192)
    # Exact production actor factory, original checkpoint seed stream and first epoch key.
    make_policy=ppo_networks.make_inference_fn(net)
    head_opt=optax.adam(1e-4,b1=.9,b2=.999,eps=1e-8)
    side=rb.initial(head_opt)
    device=jax.local_devices()[:1]
    rep=lambda x:jax.device_put_replicated(x,device)
    state,side,_=epoch_binding.enter_epoch(rep(initial),side,lambda _:False)
    ts=payload['training_state']
    # Exact restored counters checked before generated native collection; no rebasing/reset.
    scalar=lambda v:np.asarray(jax.device_get(v))
    require(rb.continuation_witness(np,scalar(ts.env_steps),
        scalar(rb.adam_count(ts.optimizer_state,optax.ScaleByAdamState)),
        scalar(ts.normalizer_params.count),scalar(side.head.count),
        scalar(rb.adam_count(side.head.optimizer,optax.ScaleByAdamState)),
        scalar(side.rollouts)),'RESTORED_CONTINUATION')
    epoch_key,_=jax.random.split(payload['local_key'])
    key=jax.random.split(epoch_key,1)
    pre=project_precheck(inspect.getsource(rb.stage))
    precheck=bind(pre,dict(vars(rb),cap1_details=make_details(ctx['static_collection']['detail_pins'])),'stage')
    projected=project_scan(source)
    static=ctx['static_collection']
    require(sha(projected.encode())==static['projection_sha256'] and sha(pre.encode())==static['precheck_sha256'],'PROJECTION_RUNTIME_PIN')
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
    out=ctx['out']
    from .qualification_admission import write_once
    witness=precheck_evidence(host,ctx,sha(source.encode()),sha(projected.encode()),sha(pre.encode()))
    witness_pin=write_once(out/'actual_precheck.json',witness)
    ctx['actual_precheck_sha256']=witness_pin
    print('CAP1_R5G2_ACTUAL_PRECHECK '+witness_pin+' '+json.dumps(witness['checks'],sort_keys=True),flush=True)
    require(witness['valid']==all(v for k,v in witness['checks'].items() if k!='protected_ok'),'ACTUAL_PRECHECK_RECONCILE')
    require(all(witness['checks'].values()) and
        all(bool(host[k]) for k in ('valid','lc_valid','wrapper_ok','identity_ok')) and
        int(host['protected_rows'])==245760 and int(host['learning_rows'])==16384,'ACTUAL_PRECHECK')
    summary=dict(status='DIAGNOSTIC_RAW_DESCRIPTOR',attempt_sha256=ctx['attempt_sha256'],
        generated_sha256=sha(source.encode()),projection_sha256=sha(projected.encode()),
        precheck_sha256=sha(pre.encode()),native_steps=262144,optimizer_updates=0,
        training_authorized=False,production_committed_rollouts=0,
        online_bits=host['bits'].tolist(),valid_rows=int(host['valid_rows']))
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
        generated_sha256=summary['generated_sha256'],raw_descriptor_sha256=pin,actual_precheck_sha256=witness_pin,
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
    require(t.ssrpc_static_no_native(),'PREFLIGHT_NATIVE')
    out=root/OUT
    from .storage import check as storage_check
    storage_check(out,t.H4X_SPEC,initial=True,extended=True)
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
        environment=None,env_type=None,config=None,static_collection=accepted['static_collection'])
    p._R5F_CONTEXT=ctx
    try:
        result=p.r5f_run(root,args,ctx,accepted)
        require(result['status'] in ('GENERATED_COLLECTION_PASS','GENERATED_COLLECTION_COVERAGE_HOLD')
            and result['scope']==SCOPE and result['training_authorized'] is False
            and result['production_optimizer_updates']==0 and p.PRODUCTION_RELEASE_READY is False,'RESULT')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin)
        storage_check(out,t.H4X_SPEC,extra=len(qa.canonical(result)),extended=True)
        digest=qa.write_once(out/'report.json',result)
        print('CAP1_R5G2_RESULT '+digest,flush=True)
    except BaseException as exc:
        qa.write_once(out/'stop.json',dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,
            error=repr(exc)[:2048],actual_precheck_sha256=ctx.get('actual_precheck_sha256'),training_authorized=False))
        raise
    finally:p._R5F_CONTEXT=None
