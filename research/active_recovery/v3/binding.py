"""Exact pinned M31 worker/callback/reader/supervisor source projection.
Only function definitions are compiled into an isolated namespace; never mutate
the historical module, never import native code during qualification.
"""
import inspect
from . import acceptance as a, runtime as rt, ledger
from .admission import project_state,verify_typed_payload,parent_evidence
from ..binding import patch

def attach(row,metrics,carry,rows,np):
    j=row['index'];n=row['rollouts']
    a.req(set(metrics)==ledger.metric_names(),'ROLLOUT_KEYS')
    values=[{k:float(v[i]) for k,v in metrics.items()} for i in range(n)]
    ia=int(np.count_nonzero(carry['active']))
    ca=int(np.count_nonzero((carry['stage']>0)|(carry['sole']>0)))
    ib=rows[-1]['iarl3_after'] if j%4!=1 else 0
    cb=rows[-1]['iarl3_cycle_after'] if j%4!=1 else 0
    return ledger.attach_chunk(row,values,ib,ia,cb,ca)

def build(root):
    import m463_push_ppo_train as t
    a.req(a.sha((root/'m463_push_ppo_train.py').read_bytes())==a.LEGACY_TRAIN_SHA and t.ssrpc_static_no_native(),'ADAPTER_SOURCE')
    # The historical trainer's globals are copied, not modified. All changed
    # experiment interfaces are explicit below. Unchanged M31 utilities retain
    # their original globals (including parent, fullstate and counters).
    ns=dict(vars(t))
    ns.update(__name__=__name__,legacy_module=t,
        PTR_CLEAR_LAT_OUT=a.OUT,PTR_CLEAR_LAT_ROLE=a.ROLE,PTR_CLEAR_LAT_BOOT=a.BOOT,
        ptr_clear_lat_authorization=rt.authorization,ptr_clear_lat_validate_inputs=rt.validate_inputs,
        ptr_clear_lat_reservation=rt.reservation,ptr_clear_lat_prepare_environment=rt.prepare_environment,
        ptr_clear_lat_make_environment=rt.make_environment,ptr_clear_lat_bind_callbacks=rt.bind_callbacks,
        ptr_clear_lat_guarded_generated_source=rt.generated_source,ptr_clear_lat_project_state=project_state,
        ptr_clear_lat_read_ledgers=ledger.exposure,ptr_clear_lat_spec=rt.spec,iarl3_check_chunk=ledger.check_chunk,iarl3_attach=attach,
        ptr_clear_lat_parent_evidence=parent_evidence,ptr_clear_lat_verify_typed_payload=verify_typed_payload,
        iarl3_epoch_closure=ledger.epoch_closure,iarl3_carry_snapshot=rt.carry_snapshot)
    patches={
      'ptr_clear_lat_chunk_callback':(
        ('clear={};lat={}','clear={};iarl={}'),
        ("        for k,v in metrics.items():\n","        for k,v in metrics.items():\n            if k.startswith('iarl3_'):\n                a=np.asarray(jax.device_get(v))\n                if a.shape!=(n,) or not np.isfinite(a).all():raise RuntimeError('IARL3_ROLLOUT_METRIC '+k)\n                iarl[k]=a\n                continue\n"),
        ("            elif k.startswith('ptr_lat_'):lat[k[8:]]=float(a)\n","            elif k.startswith('ptr_lat_'):raise RuntimeError('IARL3_LEGACY_LAT')\n"),
        ("        row=dict(index=j,","        v3carry=iarl3_carry_snapshot(env_state,jax,np)\n        row=dict(index=j,"),
        ('clear=clear,lat=lat,','clear=clear,'),
        ('        rows.append(row);persist()','        row=iarl3_attach(row,iarl,v3carry,rows,np)\n        rows.append(row);persist()'),
        ('ptr_clear_lat_check_rows(j,clear,lat)','iarl3_check_chunk(row)'),
        ('dcr_closed=da,clear_closed=ca)','dcr_closed=da,clear_closed=ca,**{k:int(v) for k,v in iarl3_epoch_closure(np,v3carry).items()})')),
      'ptr_clear_lat_worker':(
        ("__name__=='m463_push_ppo_train'","__name__=='research.active_recovery.v3.binding'"),
        ("sys.modules.get('m463_push_ppo_train') is sys.modules[__name__]","sys.modules.get('m463_push_ppo_train') is legacy_module"),
        ("'m463_ptr_clear_lat_v1_generated'","'m463_iarl3_v3_generated'"),
        ("row['ptr_host_reset_closed']=r['clear_epochs'][-1]['clear_closed']","row['ptr_host_reset_closed']=r['clear_epochs'][-1]['clear_closed']\n                row['iarl3_host_reset_closed']=r['clear_epochs'][-1]['iarl3_closed']\n                row['iarl3_host_cycle_closed']=r['clear_epochs'][-1]['iarl3_cycle_closed']"),
        ("row.update(r12_host_reset_closed=0,ptr_host_reset_closed=0)","row.update(r12_host_reset_closed=0,ptr_host_reset_closed=0,iarl3_host_reset_closed=0,iarl3_host_cycle_closed=0)")),
      'ptr_clear_lat_read_complete':(
        ("    expected_steps=[30670848,35651584]","    if [v['iarl3_host_reset_closed'] for v in reset_after]!=[0,0]+[e['iarl3_closed'] for e in r['clear_epochs']]:raise RuntimeError('IARL_READER_RESET_CARRY')\n    if [v['iarl3_host_cycle_closed'] for v in reset_after]!=[0,0]+[e['iarl3_cycle_closed'] for e in r['clear_epochs']]:raise RuntimeError('IARL3_READER_CYCLE_CARRY')\n    expected_steps=[30670848,35651584]"),),
      'ptr_clear_lat_read_final':(),
      'ptr_clear_lat_read_partial':(),
      'ptr_clear_lat_runtime_main':(
        ("code='import sys;import m463_push_ppo_train as t;t.ptr_clear_lat_runtime_main(sys.argv[1:])'","code='import sys;from research.active_recovery.v3.runtime import runtime_main;runtime_main(sys.argv[1:])'"),
        ("PTR_CLEAR_LAT_INDEPENDENT_READER_PASS","IARL_V3_INDEPENDENT_READER_PASS"),
        ("PTR_CLEAR_LAT_SUPERVISOR_COMPLETE","IARL_V3_SUPERVISOR_COMPLETE"))}
    # Reader marker occurs twice (print and log assertion); patch each exact
    # syntactic location, not a global replacement.
    p=list(patches['ptr_clear_lat_runtime_main'])
    p[1:2]=[("print('PTR_CLEAR_LAT_INDEPENDENT_READER_PASS',flush=True)","print('IARL_V3_INDEPENDENT_READER_PASS',flush=True)"),
            ("b'PTR_CLEAR_LAT_INDEPENDENT_READER_PASS'","b'IARL_V3_INDEPENDENT_READER_PASS'")]
    patches['ptr_clear_lat_runtime_main']=tuple(p)
    import ast
    sources={}
    for name,pairs in patches.items():
        src=inspect.getsource(getattr(t,name))
        result=patch(src,pairs)
        tree=ast.parse(result)
        a.req(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef) and tree.body[0].name==name,'ADAPTER_AST')
        compile(result,'<IARL '+name+'>','exec')
        exec(compile(result,'<IARL '+name+'>','exec'),ns)
        sources[name]=a.sha(result.encode())
    a.req(t.ssrpc_static_no_native() and all(ns[n].__globals__ is ns for n in patches),'ADAPTER_NAMESPACE')
    return ns,sources
