"""Exact pinned M31 worker/callback/reader/supervisor source projection.
Only function definitions are compiled into an isolated namespace; never mutate
the historical module, never import native code during qualification.
"""
import inspect
from . import acceptance as a, runtime as rt, ledger
from .train import project_state

def patch(src,pairs):
    out=src
    for old,new in pairs:
        a.req(out.count(old)==1,'ADAPTER_ANCHOR '+old[:100]);out=out.replace(old,new,1)
    back=out
    for old,new in reversed(pairs):
        a.req(back.count(new)==1,'ADAPTER_INVERSE '+new[:100]);back=back.replace(new,old,1)
    a.req(back==src,'ADAPTER_REVERSE')
    return out

def build(root,*,extension=False,uhp_arm=None):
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
        ptr_clear_lat_read_ledgers=ledger.exposure,ptr_clear_lat_spec=rt.spec,iarl_check_chunk=ledger.check_chunk)
    patches={
      'ptr_clear_lat_chunk_callback':(
        ('clear={};lat={}','clear={};iarl={}'),
        ("elif k.startswith('ptr_lat_'):lat[k[8:]]=float(a)","elif k.startswith('iarl_'):iarl[k]=float(a)"),
        ("        row=dict(index=j,","        ia_raw=np.asarray(jax.device_get(env_state.info['iarl_active']))\n        if ia_raw.shape!=(1,8192) or ia_raw.dtype!=np.int32 or not np.isin(ia_raw,(0,1)).all():raise RuntimeError('IARL_PENDING')\n        ia=int(np.count_nonzero(ia_raw));ib=rows[-1]['iarl_after'] if j%4!=1 else 0\n        row=dict(index=j,"),
        ('clear=clear,lat=lat,','clear=clear,iarl=iarl,iarl_before=ib,iarl_after=ia,'),
        ('ptr_clear_lat_check_rows(j,clear,lat)','iarl_check_chunk(row)'),
        ('dcr_closed=da,clear_closed=ca)','dcr_closed=da,clear_closed=ca,iarl_closed=ia)')),
      'ptr_clear_lat_worker':(
        ("__name__=='m463_push_ppo_train'","__name__=='research.active_recovery.binding'"),
        ("sys.modules.get('m463_push_ppo_train') is sys.modules[__name__]","sys.modules.get('m463_push_ppo_train') is legacy_module"),
        ("'m463_ptr_clear_lat_v1_generated'","'m463_iarl_v1_generated'"),
        ("row['ptr_host_reset_closed']=r['clear_epochs'][-1]['clear_closed']","row['ptr_host_reset_closed']=r['clear_epochs'][-1]['clear_closed']\n                row['iarl_host_reset_closed']=r['clear_epochs'][-1]['iarl_closed']"),
        ("row.update(r12_host_reset_closed=0,ptr_host_reset_closed=0)","row.update(r12_host_reset_closed=0,ptr_host_reset_closed=0,iarl_host_reset_closed=0)"),
        ("k.startswith(('r12_','ptr_')) or k=='h4x_finite'","k.startswith(('r12_','ptr_','iarl_')) or k=='h4x_finite'")),
      'ptr_clear_lat_read_complete':(
        ("    expected_steps=[30670848,35651584]","    if [v['iarl_host_reset_closed'] for v in reset_after]!=[0,0]+[e['iarl_closed'] for e in r['clear_epochs']]:raise RuntimeError('IARL_READER_RESET_CARRY')\n    expected_steps=[30670848,35651584]"),),
      'ptr_clear_lat_read_final':(),
      'ptr_clear_lat_read_partial':(),
      'ptr_clear_lat_runtime_main':(
        ("code='import sys;import m463_push_ppo_train as t;t.ptr_clear_lat_runtime_main(sys.argv[1:])'","code='import sys;from research.active_recovery.runtime import runtime_main;runtime_main(sys.argv[1:])'"),
        ("PTR_CLEAR_LAT_INDEPENDENT_READER_PASS","IARL_V1_INDEPENDENT_READER_PASS"),
        ("PTR_CLEAR_LAT_SUPERVISOR_COMPLETE","IARL_V1_SUPERVISOR_COMPLETE"))}
    # Reader marker occurs twice (print and log assertion); patch each exact
    # syntactic location, not a global replacement.
    p=list(patches['ptr_clear_lat_runtime_main'])
    p[1:2]=[("print('PTR_CLEAR_LAT_INDEPENDENT_READER_PASS',flush=True)","print('IARL_V1_INDEPENDENT_READER_PASS',flush=True)"),
            ("b'PTR_CLEAR_LAT_INDEPENDENT_READER_PASS'","b'IARL_V1_INDEPENDENT_READER_PASS'")]
    patches['ptr_clear_lat_runtime_main']=tuple(p)
    if extension:
        from .train import extension_project_state
        # Project the held successor route, not a new authorization path.
        ns.update(PTR_CLEAR_LAT_OUT=rt.EXT_OUT,PTR_CLEAR_LAT_ROLE=rt.EXT_ROLE,
            PTR_CLEAR_LAT_BOOT=rt.EXT_BOOT,PTR_CLEAR_LAT_ID=rt.EXT_ID,
            ptr_clear_lat_authorization=rt.extension_authorization,
            ptr_clear_lat_validate_inputs=rt.extension_authorization,
            ptr_clear_lat_reservation=rt.extension_authorization,
            ptr_clear_lat_prepare_environment=rt.extension_authorization,
            ptr_clear_lat_make_environment=rt.extension_authorization,
            ptr_clear_lat_bind_callbacks=rt.extension_authorization,
            ptr_clear_lat_guarded_generated_source=rt.extension_generated_source,
            ptr_clear_lat_project_state=extension_project_state,
            ptr_clear_lat_read_ledgers=ledger.extension_exposure,
            ptr_clear_lat_spec=rt.extension_spec,iarl_check_chunk=ledger.extension_check_chunk)
        cp=[]
        for old,new in patches['ptr_clear_lat_chunk_callback']:
            if new=='clear={};iarl={}':new='clear={};iarl={};iarlex={}'
            elif new=="elif k.startswith('iarl_'):iarl[k]=float(a)":
                new+="\n            elif k.startswith('iarlex_'):iarlex[k]=float(a)"
            elif new=='clear=clear,iarl=iarl,iarl_before=ib,iarl_after=ia,':
                new='clear=clear,iarl=iarl,iarlex=iarlex,iarl_before=ib,iarl_after=ia,'
            cp.append((old,new))
        patches['ptr_clear_lat_chunk_callback']=tuple(cp)
        wp=[]
        for old,new in patches['ptr_clear_lat_worker']:
            new=new.replace('m463_iarl_v1_generated','m463_iarl_extension_held_generated')
            new=new.replace("('r12_','ptr_','iarl_')","('r12_','ptr_','iarl_','iarlex_')")
            wp.append((old,new))
        patches['ptr_clear_lat_worker']=tuple(wp)
        patches['ptr_clear_lat_runtime_main']=tuple((old,new.replace(
            'from research.active_recovery.runtime import runtime_main;runtime_main(sys.argv[1:])',
            'from research.active_recovery.runtime import extension_runtime_main;extension_runtime_main(sys.argv[1:])'))
            for old,new in patches['ptr_clear_lat_runtime_main'])
    if uhp_arm is not None:
        from functools import partial
        from .train import uhp_project_state,uhp_matched_contract
        a.req(not extension and uhp_arm in ('ctrl','cand'),'UHP_ADAPTER_ARM')
        cand=uhp_arm=='cand';contract=uhp_matched_contract()
        ns.update(PTR_CLEAR_LAT_OUT=rt.uhp_output(uhp_arm),
            PTR_CLEAR_LAT_ROLE=rt.uhp_role(uhp_arm),PTR_CLEAR_LAT_BOOT=rt.uhp_boot(uhp_arm),
            PTR_CLEAR_LAT_ID=contract['id']+'-'+uhp_arm.upper(),UHP_ARM=uhp_arm,
            ptr_clear_lat_authorization=partial(rt.uhp_authorization,arm=uhp_arm),
            ptr_clear_lat_validate_inputs=rt.uhp_validate_inputs,
            ptr_clear_lat_reservation=rt.uhp_reservation,
            ptr_clear_lat_prepare_environment=rt.uhp_prepare_environment,
            ptr_clear_lat_make_environment=partial(rt.uhp_make_environment,arm=uhp_arm),
            ptr_clear_lat_bind_callbacks=rt.uhp_bind_callbacks,
            ptr_clear_lat_guarded_generated_source=partial(rt.uhp_generated_source,arm=uhp_arm),
            ptr_clear_lat_project_state=uhp_project_state if cand else project_state,
            ptr_clear_lat_read_ledgers=ledger.uhp_exposure if cand else ledger.exposure,
            ptr_clear_lat_spec=partial(rt.uhp_spec,arm=uhp_arm),
            iarl_check_chunk=ledger.uhp_check_chunk if cand else ledger.check_chunk)
        if cand:
            cp=[]
            for old,new in patches['ptr_clear_lat_chunk_callback']:
                if new=='clear={};iarl={}':new='clear={};iarl={};uhp={}'
                elif new=="elif k.startswith('iarl_'):iarl[k]=float(a)":
                    new+="\n            elif k.startswith('uhp_'):uhp[k]=float(a)"
                elif new=='clear=clear,iarl=iarl,iarl_before=ib,iarl_after=ia,':
                    new='clear=clear,iarl=iarl,uhp=uhp,iarl_before=ib,iarl_after=ia,'
                cp.append((old,new))
            patches['ptr_clear_lat_chunk_callback']=tuple(cp)
        wp=[]
        for old,new in patches['ptr_clear_lat_worker']:
            new=new.replace('m463_iarl_v1_generated','m463_iarl_uhp_'+uhp_arm+'_generated')
            if cand:new=new.replace("('r12_','ptr_','iarl_')","('r12_','ptr_','iarl_','uhp_')")
            wp.append((old,new))
        wp.append(("h4m12_require(arm=='cand','CLEAR_ARM')","h4m12_require(arm==UHP_ARM,'CLEAR_ARM')"))
        patches['ptr_clear_lat_worker']=tuple(wp)
        sp=[]
        for old,new in patches['ptr_clear_lat_runtime_main']:
            new=new.replace('from research.active_recovery.runtime import runtime_main;runtime_main(sys.argv[1:])',
                'from research.active_recovery.runtime import uhp_runtime_main;uhp_runtime_main(['+repr(uhp_arm)+',*sys.argv[1:]])')
            # The child program is inside a single-quoted Python string.
            if 'uhp_runtime_main([' in new:
                new=new.replace(repr(uhp_arm),'"'+uhp_arm+'"')
            new=new.replace('IARL_V1_INDEPENDENT_READER_PASS','IARL_UHP_INDEPENDENT_READER_PASS')
            new=new.replace('IARL_V1_SUPERVISOR_COMPLETE','IARL_UHP_SUPERVISOR_COMPLETE')
            sp.append((old,new))
        sp.append(("h4m12_require(auth['arm']=='cand','CLEAR_ARM')","h4m12_require(auth['arm']==UHP_ARM,'CLEAR_ARM')"))
        patches['ptr_clear_lat_runtime_main']=tuple(sp)
        if cand:
            # Even partial evidence must retain actual candidate row validation.
            # Validate only passed rows: a failed row is retained as STOP evidence.
            patches['ptr_clear_lat_read_partial']=((
                "    return dict(status='STOP_PARTIAL',budget=budget.snapshot(),promotion_authorized=False)",
                "    for row in r.get('clear_chunks',[]):\n        if row.get('passed') is True:iarl_check_chunk(row)\n    return dict(status='STOP_PARTIAL',budget=budget.snapshot(),promotion_authorized=False)"),)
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
