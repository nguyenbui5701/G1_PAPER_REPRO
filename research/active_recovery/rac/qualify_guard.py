"""R5C: execute exact held generated pre-SGD and sticky scan blocks with inert data.
No invocation of generated train, native step/reset, real SGD or checkpoint write.
"""
import argparse
import ast
import collections
import functools
import json
import os
import types
from pathlib import Path
from importlib.machinery import PathFinder
from . import production as p, qualify as b, core
from ..lc import production as lc, held as h
from ..v3 import binding as v3b

ROOT=b.ROOT
OUT=ROOT/'m463_runs/m470_h4_m41_rac_r5c_qual.json'
HEAD='d0dfa4fd5707952a46544277f150e964d1b153c4'
STEM='m470_h4_m41_rac_r5b_qual'
PINS={'.json':'07989743ea2cfd138b9dc9d2e5f20a6798c4ba305eb82dd37f4b16ff053d4d31',
      '_outer.log':'2ebe6e97501a790013ea443413ad4c9805ee0124dbb2da56edff960d8a2361c0',
      '_outer.receipt.json':'b08c6c9bf30b4518b2eb93bd9cfdb7c6739dbbd8a6166d30233605a32d66db61'}
def req(ok,label):
    if not bool(ok):raise RuntimeError('RAC_R5C_'+label)

def accepted():
    evidence=ROOT/'docs/research_rules/evidence/M41_R5B'
    raw={}
    for suffix,sha in PINS.items():
        f=evidence/(STEM+suffix)
        req(f.is_file() and not f.is_symlink(),'EVIDENCE')
        raw[suffix]=f.read_bytes()
        req(lc.sha(raw[suffix])==sha and h.git_blob(raw[suffix])==b.git('rev-parse','HEAD:'+str(f.relative_to(ROOT))),'EVIDENCE_PIN')
    q=json.loads(raw['.json']);r=json.loads(raw['_outer.receipt.json'])
    req(q['source_head']==r['source_head']==HEAD and
        q['status']=='RAC_R5B_NUMERICAL_MODEL_QUALIFICATION_PASS' and
        r['status']=='CAPTURE_COMPLETE' and r['outer_rc']==r['tee_rc']==0 and
        r['host_report_sha256']==PINS['.json'] and r['outer_log_sha256']==PINS['_outer.log'] and
        r['stored_log_bytes']==len(raw['_outer.log']) and
        raw['_outer.log'].splitlines()[-1]==b'RAC_R5B_HOST_EXIT_OK' and
        q['source_sha256']==lc.sha(lc.canonical(q['source']).encode()) and
        q['generated_sha256']==b.R5A_GENERATED and q['loss']['bitwise'] is True and
        q['loss']['disposable_update_pairs']==6 and q['layout']['dr_fields']==17 and
        q['layout']['compiled_model'] is True and q['zero_physical_transitions'] is True and
        q['zero_training_optimizer_updates'] is True and q['runtime_held'] is True,'PRIOR')
    pins=p.source_identity(ROOT)
    for name,sha in q['source'].items():
        f=ROOT/name
        req(f.is_file() and not f.is_symlink() and lc.sha(f.read_bytes())==sha and
            h.git_blob(f.read_bytes())==b.git('rev-parse','HEAD:'+name),'PRIOR_SOURCE '+name)
        pins[name]=sha
    for suffix,sha in PINS.items():pins[str((evidence/(STEM+suffix)).relative_to(ROOT))]=sha
    name='m463_iarl_rac_r5c_launcher.sh';raw=(ROOT/name).read_bytes()
    req(h.git_blob(raw)==b.git('rev-parse','HEAD:'+name),'LAUNCHER')
    pins[name]=lc.sha(raw)
    return dict(sorted(pins.items()))

def find_function(node,name):
    result=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name]
    req(len(result)==1,'FUNCTION '+name)
    return result[0]

def projected_guard(source,jax,jnp):
    """Exact AST slice, never compile the enclosing trainer for execution."""
    train=find_function(ast.parse(source),'train')
    step=find_function(train,'training_step')
    chunk=find_function(train,'h4_chunk')
    lines=source.splitlines(keepends=True)
    def segment(node):return ''.join(lines[node.lineno-1:node.end_lineno])
    start=[i for i,n in enumerate(step.body) if isinstance(n,ast.Assign) and
           any(isinstance(t,ast.Name) and t.id=='r12_valid' for t in n.targets)]
    end=[i for i,n in enumerate(step.body) if isinstance(n,ast.Assign) and
         isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='jax.lax.cond' and
         len(n.value.args)==4 and ast.unparse(n.value.args[0])=='r12_valid']
    req(bool(start) and len(end)==1 and start[0]<end[0],'GUARD_SLICE')
    block=''.join(segment(n) for n in step.body[start[0]:end[0]+1])
    req('r12_update' in block and 'r12_reject' in block and 'pmin' in block,'GUARD_BLOCK')
    # Preserve original indentation (four spaces) inside the new top-level fn.
    guard='def guard(data,training_state,state,r12_bad,key_sgd):\n'+block+(
        '    return r12_valid,optimizer_state,params,normalizer_params,metrics\n')
    ts=collections.namedtuple('TrainingState','optimizer_state params normalizer_params')
    dt=collections.namedtuple('Data','observation')
    # These are deliberately counters, not PPO optimizer or native env callbacks.
    def sgd_step(carry,unused,*,data,normalizer_params):
        opt,params,key=carry
        return (opt+1,params+2,key),{'synthetic_updates':jnp.float32(1)}
    rs=types.SimpleNamespace(update=lambda n,obs,pmap_axis_name:n+1)
    scope=dict(jax=jax,jnp=jnp,functools=functools,running_statistics=rs,
               _remove_pixels=lambda x:x,sgd_step=sgd_step,num_updates_per_batch=5,
               _PMAP_AXIS_NAME='rac_fixture')
    exec(compile(guard,'<RAC exact pre-SGD slice>','exec'),scope)
    initial=ts(jnp.int32(0),jnp.int32(0),jnp.int32(0))
    def training_step(carry,unused):
        training_state,state,key=carry
        count,fail=state
        # Native audit failures are represented by an actual RAC core audit
        # of an invalid stored witness, using the same guard mask as replay.
        f=jnp.float32;i=jnp.int32
        invalid=count==fail
        base=jnp.asarray([0.],f);e=jnp.ones((1,),i)
        mask=jnp.zeros((1,),i);z=jnp.zeros((1,),f);ok=jnp.ones((1,),bool)
        stored=jnp.where(invalid,jnp.full((1,),-1,i),mask)
        bad,_,_=core.audit(jnp,base,base,base,e,~ok,mask,stored,z,(mask,z,ok))
        valid,opt,par,norm,met=scope['guard'](dt(jnp.ones((1,),f)),training_state,state,bad,key)
        # Match the actual guard contract: rejected batch no committed update.
        return (ts(opt,par,norm),(count+1,fail),key),{
            'r12_batch_rejected':(~valid).astype(f),
            'r12_batch_committed':valid.astype(f),
            'r12_batch_collected':f(1),
            'h4x_finite':f(1)}
    scope['training_step']=training_step
    # Reuse exact chunk function, with no production module or real rollout.
    import textwrap
    chunk_text=textwrap.dedent(segment(chunk))
    exec(compile(chunk_text,'<RAC exact sticky scan>','exec'),scope)
    mapped=jax.pmap(scope['h4_chunk'],axis_name='rac_fixture',static_broadcasted_argnums=(3,))
    replicate=lambda x:jax.device_put_replicated(x,jax.local_devices())
    cases=[]
    for length in (4,5):
        for fail in (-1,*range(length)):
            carry,met=mapped(replicate(initial),replicate((jnp.int32(0),jnp.int32(fail))),replicate(jnp.int32(0)),length)
            committed=length if fail<0 else fail
            collected=length if fail<0 else fail+1
            end_ts,state,_=carry
            req(int(state[0][0])==collected and int(end_ts.optimizer_state[0])==5*committed and
                int(end_ts.params[0])==10*committed and int(end_ts.normalizer_params[0])==committed and
                float(met['r12_chunk_failed'][0])==float(fail>=0),'STICKY')
            cases.append(dict(length=length,rejected_index=fail,committed=committed,collected=collected))
    return dict(cases=cases,exact_guard_block_sha256=lc.sha(block.encode()),
        exact_chunk_sha256=lc.sha(chunk_text.encode()),synthetic_counters_only=True,
        native_training_step_executed=False,physical_transitions=0)

def held_worker_projection(root):
    """Inspect exact worker/supervisor projection, but expose no runnable function."""
    import inspect
    # Existing V3 factory is pure host. Project the new worker identities and
    # audit binding, preserve all historical schedule/restore/checkpoint code.
    def adapter(name,src):
        req(lc.sha(src.encode())==lc.ADAPTER[name],'ADAPTER_PIN')
        pairs={
            'ptr_clear_lat_worker':(
                ("__name__=='research.active_recovery.v3.binding'","__name__=='research.active_recovery.rac.production'"),
                ("'m463_iarl3_v3_generated'","'m463_iarl_rac1_generated'"),
                ("    ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn)\n",
                 "    audit=rac_wrap_audit(env,audit)\n    ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn)\n"),
            ),
            'ptr_clear_lat_read_partial':(
                ("    r=ssrpc_read_json(p,H4X_SPEC['other_cap'])\n",
                 "    r=ssrpc_read_json(p,H4X_SPEC['other_cap'])\n    lc_check_prefix(r)\n"),
            ),
            'ptr_clear_lat_runtime_main':(
                ('from research.active_recovery.v3.runtime import runtime_main;', 'from research.active_recovery.rac.production import runtime_main;'),
                ("print('IARL_V3_INDEPENDENT_READER_PASS',flush=True)","print('IARL_RAC1_INDEPENDENT_READER_PASS',flush=True)"),
                ("b'IARL_V3_INDEPENDENT_READER_PASS'","b'IARL_RAC1_INDEPENDENT_READER_PASS'"),
                ("print('IARL_V3_SUPERVISOR_COMPLETE',flush=True)","print('IARL_RAC1_SUPERVISOR_COMPLETE',flush=True)"),
            ),
        }.get(name,())
        return h.project(src,pairs)
    factory=h._build(v3b,'build',p.V3_BINDING_BLOB,(
        ('        result=patch(src,pairs)\n','        result=rac_adapter(name,patch(src,pairs))\n'),
    ),{'rac_adapter':adapter})
    ns,sources=factory(root)
    req(set(sources)==set(lc.ADAPTER),'ADAPTER_INVENTORY')
    # Do not return namespace, workers, or supervisors. Actual context and
    # all real dispatch remain hard held in production.py.
    for name in ('ptr_clear_lat_worker','ptr_clear_lat_runtime_main'):
        req(callable(ns[name]),'ADAPTER_BUILD')
    del ns
    return sources

def main():
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser();parser.add_argument('--expected-head',required=True);args=parser.parse_args()
    req(b.git('rev-parse','HEAD')==args.expected_head and b.git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
        and not b.git('status','--porcelain','--untracked-files=no') and
        b.git('rev-parse','HEAD:G1_RESEARCH_RULES.md')==p.QUAL_ROOT_BLOB and
        t.ssrpc_static_no_native() and not OUT.exists() and not OUT.is_symlink() and
        not (ROOT/p.OUT).exists() and not (ROOT/p.OUT).is_symlink(),'HEAD_HOLD')
    pins=accepted()
    prior=lc.qualification(ROOT);brax=PathFinder.find_spec('brax')
    req(brax is not None and brax.origin is not None,'BRAX')
    base=Path(brax.origin).resolve().parent
    for rel,blob in prior['dependency_blobs'].items():
        req(h.git_blob((base/rel).read_bytes())==blob,'DEPENDENCY '+rel)
    source,_=p.generated_source((base/'training/agents/ppo/train.py').read_bytes())
    req(lc.sha(source.encode())==b.R5A_GENERATED,'GENERATED')
    adapters=held_worker_projection(ROOT)
    print('RAC_R5C_HELD_ADAPTER_PASS '+lc.sha(lc.canonical(adapters).encode()),flush=True)
    from ..v3.admission import parent_evidence
    parent=parent_evidence(ROOT)
    req(parent['parent_pins'][t.PTR_CLEAR_FULL]==p.PARENT and t.ssrpc_static_no_native(),'PARENT')
    from m462_ppo_warmstart_run import check_source_and_config,GPUMonitor
    with GPUMonitor() as monitor:
        api=check_source_and_config('A');jax=api['jax']
        import jax.numpy as jnp
        req(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and jax.local_device_count()==1,'CUDA')
        guard=projected_guard(source,jax,jnp)
        print('RAC_R5C_STICKY_FIXTURE_PASS '+str(len(guard['cases'])),flush=True)
    gpu=monitor.snapshot()
    req(gpu['total_mib']==12288 and gpu['peak_used_mib'] is not None and
        0<gpu['peak_used_mib']<.95*12288 and not gpu['sampler_errors'],'GPU')
    for fn in (p.authorization,p.runtime_main,p.generated_guard,p.prepare_environment,p.require_context):
        p.qual_reject(fn,'RAC_PRODUCTION_RUNTIME_HELD')
    req(b.git('rev-parse','HEAD')==args.expected_head and not b.git('status','--porcelain','--untracked-files=no'),'FINAL_HEAD')
    report=dict(status='RAC_R5C_GUARD_FIXTURE_PASS',source_head=args.expected_head,
        source=pins,source_sha256=lc.sha(lc.canonical(pins).encode()),r5b_report_sha256=PINS['.json'],
        generated_sha256=b.R5A_GENERATED,adapter=adapters,guard=guard,gpu=gpu,
        parent_sha256=p.PARENT,runtime_held=True,training_authorized=False,
        zero_native_execution=False,zero_physical_transitions=True,zero_training_optimizer_updates=True,
        native_step_witness_verified=False,typed_restore_verified=False,
        full_rollout_peak_vram_verified=False,final_artifact_reader_verified=False,
        full_r5_complete=False,promotion_authorized=False)
    raw=(lc.canonical(report)+'\n').encode();req(len(raw)<=65536,'REPORT_CAP')
    with OUT.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    print('RAC_R5C_GUARD_FIXTURE_PASS '+lc.sha(raw),flush=True)

if __name__=='__main__':main()
