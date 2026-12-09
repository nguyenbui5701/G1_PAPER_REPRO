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


def bind_projected(projected, *, order=ORDER, blocked=None):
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
        exec(code,ns);ready.add(name)
        evidence[name]=dict(edges=[list(x) for x in edges],bound_source_sha256=hashlib.sha256(source.encode()).hexdigest())
    return modules,evidence


def bind(root):
    from . import scphc_r4_bridge_projection as bridge
    sources=bridge.read_pinned_sources(Path(root))
    modules,evidence=bind_projected(sources)
    tr=modules['scphc_r4_treatment']; v=modules['scphc_r4_variant']; l=modules['scphc_r4_learning']
    require(tr.RIGHT_EASY==15 and tr.DENOM==8 and 14 not in v.ACTUAL_MOTIONS and 15 in v.ACTUAL_MOTIONS,'IDENTITY')
    require(l.GROUPS[-1]==(3,7,15) and l.WINDOW_TARGETS[-1]==-.175,'LEARNING_IDENTITY')
    require(v.b is modules['scphc_r4b73'],'REFERENCE_IDENTITY')
    return modules,dict(status='PRIVATE_GRAPH_HELD',modules=evidence,native_authorized=False,production_authorized=False)


def held_repair_namespace(root, joystick_source):
    """Compose the candidate graph with existing reliability projections.

    Still no live worker, native constructor, reservation or marker authority.
    Full exact checkout and installed source are needed for this static test.
    """
    from . import scphc_r4_reliability_gate as reliability
    modules,evidence=bind(root)
    learning=modules['scphc_r4_learning']; variant=modules['scphc_r4_variant']
    ns,sources=reliability.held_namespace(root,joystick_source,learning_module=learning)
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
    held_out=Path('m463_runs/m470_h4_iarl_v1_scphc_r4_repair_held')
    original_spec=ns['ptr_clear_lat_spec']
    ns['ptr_clear_lat_spec']=lambda:dict(original_spec(),output=str(held_out))
    ns['PTR_CLEAR_LAT_OUT']=held_out;context.out=Path(root).resolve()/held_out
    evidence['worker_source_sha256']={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}
    evidence['output']=str(held_out)
    evidence['status']='PRIVATE_REPAIR_NAMESPACE_HELD'
    return ns,sources,evidence
