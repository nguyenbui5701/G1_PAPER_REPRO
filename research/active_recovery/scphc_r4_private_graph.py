"""Private projected module graph for R4, with no native or dispatch authority."""
import ast
import hashlib
import types
from pathlib import Path

PACKAGE = 'research.active_recovery'
ORDER = ('scphc_r4_treatment', 'scphc_r4b73', 'scphc_r4_qualification',
         'scphc_r4q_r3_qualification', 'scphc_r4_variant', 'scphc_r4_learning')
# Old marker/qualification entry points must never be available through this graph.
BLOCK = {'scphc_r4_variant': {'held_approved_native_type', 'held_original_admission_manifest'},
         'scphc_r4_learning': {'held_learning_admission_manifest', 'controlled_route_draft'},
         **{n: {'authorization_held','authorization_draft','verify_root_authority',
                'qualification_reservation','qualification_validate_inputs','held_runtime_namespace',
                'held_admission'} for n in ORDER[2:4]}}


def require(ok, label):
    if not ok: raise ValueError('R4_PRIVATE_GRAPH_'+label)


class BindImports(ast.NodeTransformer):
    def __init__(self, names):
        self.names=set(names); self.edges=[]

    def assignment(self, target, module, attr=None):
        call=ast.Call(func=ast.Name(id='_r4_resolve',ctx=ast.Load()),args=[ast.Constant(module)],keywords=[])
        value=ast.Attribute(value=call,attr=attr,ctx=ast.Load()) if attr else call
        self.edges.append((module,attr))
        return ast.Assign(targets=[ast.Name(id=target,ctx=ast.Store())],value=value)

    def visit_ImportFrom(self,node):
        # Relative sibling modules, and the one absolute qualification FIELDS import.
        if (node.level==1 and node.module is None) or (node.level==0 and node.module==PACKAGE):
            result=[]
            for a in node.names:
                if a.name in self.names: result.append(self.assignment(a.asname or a.name,a.name))
                else: result.append(ast.ImportFrom(module=node.module,names=[a],level=node.level))
            return [ast.copy_location(x,node) for x in result]
        module=node.module or ''
        leaf=module.removeprefix(PACKAGE+'.') if node.level==0 else module
        if leaf in self.names:
            require((node.level==1 or module==PACKAGE+'.'+leaf) and all(a.name!='*' for a in node.names),'IMPORT_FROM')
            return [ast.copy_location(self.assignment(a.asname or a.name,leaf,a.name),node) for a in node.names]
        require(not any(n in module.split('.') for n in self.names),'UNHANDLED_FROM')
        return node

    def visit_Import(self,node):
        result=[]
        for a in node.names:
            if a.name in self.names: result.append(self.assignment(a.asname or a.name,a.name))
            elif a.name.startswith(PACKAGE+'.') and a.name.removeprefix(PACKAGE+'.') in self.names:
                require(a.asname is not None,'UNALIASED_ABSOLUTE')
                result.append(self.assignment(a.asname,a.name.removeprefix(PACKAGE+'.')))
            else:
                require(not any(n in a.name.split('.') for n in self.names),'UNHANDLED_IMPORT')
                result.append(ast.Import(names=[a]))
        return [ast.copy_location(x,node) for x in result]


def compile_bound(name, source, *, names=ORDER, blocked=None):
    tree=ast.parse(source); require(name in names,'MODULE')
    blocked=set(BLOCK.get(name,()) if blocked is None else blocked)
    found={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
    require(blocked<=found,'HOLD_INVENTORY')
    for n in tree.body:
        if isinstance(n,ast.FunctionDef) and n.name in blocked:
            n.body=[ast.Raise(exc=ast.Call(func=ast.Name(id='RuntimeError',ctx=ast.Load()),
                    args=[ast.Constant('SCPHC_R4_PRIVATE_EXECUTION_HELD:'+n.name)],keywords=[]),cause=None)]
    binder=BindImports(names); tree=binder.visit(tree);ast.fix_missing_locations(tree)
    # Source-pinned graph only: no explicit dynamic import to evade rewritten edges.
    for n in ast.walk(tree):
        if isinstance(n,ast.Call):
            f=n.func
            require(not (isinstance(f,ast.Name) and f.id=='__import__') and
                    not (isinstance(f,ast.Attribute) and f.attr=='import_module'),'DYNAMIC_IMPORT')
    return compile(tree,'<R4 private '+name+'>','exec'),tuple(binder.edges),ast.unparse(tree)


def bind_projected(projected, *, order=ORDER, blocked=None, nominal_module=None):
    """Build isolated globals; callers must supply only exact projected sources.
    Not a runtime admission. No sys.modules/parent package mutation.
    """
    require(set(projected)=={n+'.py' for n in order},'INVENTORY')
    modules={}; ready=set(); evidence={}
    for name in order:
        module=types.ModuleType(PACKAGE+'.'+name)
        module.__package__=PACKAGE
        modules[name]=module
    def resolve(name):
        require(name in ready,'EARLY_DEPENDENCY_'+name)
        return modules[name]
    for name in order:
        code,edges,source=compile_bound(name,projected[name+'.py'],names=order,
                    blocked=None if blocked is None else blocked.get(name,()))
        ns=modules[name].__dict__;ns['_r4_resolve']=resolve
        if nominal_module is not None and name in ('scphc_r4_variant','scphc_r4_learning'):
            ns['_r4_nominal']=nominal_module
        exec(code,ns);ready.add(name)
        evidence[name]=dict(edges=[list(x) for x in edges],bound_source_sha256=hashlib.sha256(source.encode()).hexdigest())
    return modules,evidence


def bind(root, *, nominal_treatment=False):
    from . import scphc_r4_bridge_projection as bridge
    require(type(nominal_treatment) is bool,'NOMINAL_MODE')
    sources=bridge.read_pinned_sources(Path(root))
    nominal=None
    if nominal_treatment:
        from . import scphc_r4_nominal as nominal
        require(Path(nominal.__file__).resolve()==Path(root).resolve()/'research/active_recovery/scphc_r4_nominal.py','NOMINAL_MODULE_PATH')
        sources=nominal.project(sources)
    modules,evidence=bind_projected(sources,nominal_module=nominal)
    tr=modules['scphc_r4_treatment']; v=modules['scphc_r4_variant']; l=modules['scphc_r4_learning']
    require(tr.RIGHT_EASY==15 and tr.DENOM==8 and 14 not in v.ACTUAL_MOTIONS and 15 in v.ACTUAL_MOTIONS,'IDENTITY')
    require(l.GROUPS[-1]==(3,7,15) and l.WINDOW_TARGETS[-1]==-.175,'LEARNING_IDENTITY')
    require(v.b is modules['scphc_r4b73'],'REFERENCE_IDENTITY')
    result=dict(status='PRIVATE_GRAPH_HELD',modules=evidence,native_authorized=False,production_authorized=False)
    if nominal_treatment:
        require(v._r4_nominal is l._r4_nominal is nominal,'NOMINAL_BINDING')
        result['nominal_treatment']=dict(status='PROPOSED_HELD',profile=0,cohort_denominator=16,
            cohort_slots=4,age_range=[0,500],motion_ids=[5,7],source_sha256=hashlib.sha256(Path(nominal.__file__).read_bytes()).hexdigest(),
            numerical_approved=False,production_authorized=False)
    return modules,result


def static_guard_evidence(variant, root, joystick_source):
    """Reinstate the original R4 guard/reducer/reader static binding inventory.

    Compile the actual projected sources and bind callables only; never invoke
    a guard on simulated data, construct an environment or call an optimizer.
    """
    steps,guards,life=variant.project_approved_identity_sources(root,joystick_source)
    require(type(steps) is dict and type(guards) is dict and
            {'native','coverage','ptr','state','reward','v1'}<=set(steps) and
            {'legacy_ptr_batch_contract','legacy_ptr_r12_actual_batch_contract',
             'legacy_ptr_clear_actual_batch_contract','iarl_actual_batch'}<=set(guards),
            'PHYSICAL_SOURCE_INVENTORY')
    sources={**{'step:'+k:v for k,v in steps.items()},
             **{'guard:'+k:v for k,v in guards.items()},'dose_lifecycle':life}
    for k,source in sources.items():
        require(type(source) is str and bool(source.strip()),'PHYSICAL_SOURCE_'+k)
        compile(source,'<R4 static '+k+'>','exec')
    physical=variant.bind_approved_identity_guard(root,joystick_source)
    reducer=variant.bind_approved_metric_reducer(root)
    ln,tn=variant.bind_approved_legacy_reader(root)
    require(all(callable(x) for x in (physical,reducer,ln['exposure'],ln['check_chunk'],
            tn['ptr_clear_check_rows'],tn['ptr_clear_epoch_audit'])),'PHYSICAL_BIND')
    return dict(source_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},
                physical_guard_bound=True,metric_reducer_bound=True,legacy_reader_bound=True,
                native_verified=False,production_authorized=False)


def held_repair_namespace(root, joystick_source, *, nominal_treatment=False):
    """Compose the candidate graph with existing reliability projections.

    Still no live worker, native constructor, reservation or marker authority.
    Full exact checkout and installed source are needed for this static test.
    """
    from . import scphc_r4_reliability_gate as reliability
    modules,evidence=bind(root,nominal_treatment=nominal_treatment)
    learning=modules['scphc_r4_learning']; variant=modules['scphc_r4_variant']
    evidence['guard_binding']=static_guard_evidence(variant,root,joystick_source)
    original_generator=variant.generated_approved_held_source
    def private_generator(raw):
        source,original=original_generator(raw)
        return bind_generated(source),original
    variant.generated_approved_held_source=private_generator
    ns,sources=reliability.held_namespace(root,joystick_source,learning_module=learning)
    sources=dict(sources)
    sources['ptr_clear_lat_worker']=bind_worker_load(sources['ptr_clear_lat_worker'])
    ns['r4_private_atomic_batch_carry']=modules['scphc_r4_treatment'].atomic_batch_carry
    exec(compile(sources['ptr_clear_lat_worker'],'<R4 private worker load HELD>','exec'),ns)
    require(ns['held_approved_callback_bundle'] is learning.held_learning_callback_bundle and
            ns['ptr_clear_lat_guarded_generated_source'] is variant.generated_approved_held_source and
            ns['mixed_cdf_from_report'] is variant.mixed_cdf_from_report,'WORKER_BINDINGS')
    context=ns['r4_constructor_context']
    require(context.environment is context.config is context.callbacks is None and
            context.native_type is None and not context.failed,'CONTEXT')
    require(context.type_factory.func is variant.held_approved_native_type,'NATIVE_HOLD_BINDING')
    require(ns['ptr_clear_lat_project_state'] is modules['scphc_r4q_r3_qualification'].strip_state_sidecars,
            'STATE_BINDING')
    for name in ('ptr_clear_lat_worker','ptr_clear_lat_runtime_main'):
        node=ast.parse(sources[name]).body[0]
        body=node.body[1:] if ast.get_docstring(node) is not None else node.body
        require(isinstance(body[0],ast.Raise) and 'EXECUTION_HELD' in ast.unparse(body[0]),
                'WORKER_ENTRY_HOLD')
        require(ns[name].__globals__ is ns,'WORKER_GLOBALS')
    # The historical path is never an output destination for this new graph.
    held_out=Path('m463_runs/m470_h4_iarl_v1_scphc_r4_nominal_repair_held' if nominal_treatment else
                  'm463_runs/m470_h4_iarl_v1_scphc_r4_repair_held')
    original_spec=ns['ptr_clear_lat_spec']
    def spec():
        result=dict(original_spec(),output=str(held_out))
        if nominal_treatment:result['id']='H4-IARL-V1-SCPHC-R4-NOMINAL-REPAIR-HELD'
        return result
    ns['ptr_clear_lat_spec']=spec
    ns['PTR_CLEAR_LAT_OUT']=held_out;context.out=Path(root).resolve()/held_out
    evidence['worker_source_sha256']={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}
    evidence['output']=str(held_out)
    evidence['status']='PRIVATE_REPAIR_NAMESPACE_HELD'
    return ns,sources,evidence


GEN_IMPORT = 'from research.active_recovery.scphc_r4_treatment import atomic_batch_carry'
GEN_BIND = 'atomic_batch_carry=_r4_private_atomic_batch_carry'
GEN_HOLD = "raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')"
WORKER_LOAD = '    modspec.loader.exec_module(mod)\n'
WORKER_BIND = '    mod._r4_private_atomic_batch_carry=r4_private_atomic_batch_carry\n'+WORKER_LOAD


def bind_generated(source):
    require(source.count(GEN_IMPORT)==source.count(GEN_HOLD)==1 and GEN_BIND not in source,'GENERATED_ANCHOR')
    projected=source.replace(GEN_IMPORT,GEN_BIND,1)
    require(projected.replace(GEN_BIND,GEN_IMPORT,1)==source,'GENERATED_REVERSE')
    tree=ast.parse(projected)
    owners=[n for n in tree.body if isinstance(n,ast.FunctionDef) and
            any(isinstance(x,ast.FunctionDef) and x.name=='training_step' for x in n.body)]
    require(len(owners)==1,'GENERATED_HOLD')
    owner=owners[0];body=owner.body[1:] if ast.get_docstring(owner) is not None else owner.body
    require(bool(body) and isinstance(body[0],ast.Raise) and ast.unparse(body[0])==GEN_HOLD,'GENERATED_HOLD')
    steps=[n for n in body if isinstance(n,ast.FunctionDef) and n.name=='training_step']
    require(len(steps)==1 and sum(isinstance(n,ast.Assign) and ast.unparse(n)=='atomic_batch_carry = _r4_private_atomic_batch_carry' for n in steps[0].body)==1,'GENERATED_CARRY_SCOPE')
    for n in ast.walk(tree):
        if isinstance(n,ast.ImportFrom):
            require(not any(k in (n.module or '').split('.') for k in ORDER) and
                    not any(k in a.name.split('.') for a in n.names for k in ORDER),'GENERATED_LEGACY_IMPORT')
        if isinstance(n,ast.Import):require(not any(k in a.name.split('.') for a in n.names for k in ORDER),'GENERATED_LEGACY_IMPORT')
        if isinstance(n,ast.Call):
            require(not (isinstance(n.func,ast.Name) and n.func.id=='__import__') and
                    not (isinstance(n.func,ast.Attribute) and n.func.attr=='import_module'),'GENERATED_DYNAMIC_IMPORT')
    compile(tree,'<R4 private generated HELD>','exec')
    return projected


def bind_worker_load(source):
    require(source.count(WORKER_LOAD)==1 and WORKER_BIND not in source,'WORKER_LOAD_ANCHOR')
    projected=source.replace(WORKER_LOAD,WORKER_BIND,1)
    require(projected.replace(WORKER_BIND,WORKER_LOAD,1)==source,'WORKER_LOAD_REVERSE')
    node=ast.parse(projected).body[0];body=node.body[1:] if ast.get_docstring(node) is not None else node.body
    require(isinstance(body[0],ast.Raise) and 'EXECUTION_HELD' in ast.unparse(body[0]),'WORKER_LOAD_HOLD')
    compile(projected,'<R4 private worker load HELD>','exec')
    return projected
