"""NDC4 private temporal repair. Historical R4-A and NDC3 stay immutable.
Source-only composition: no native environment, optimizer or dispatch authority.
"""
import ast
import hashlib
import sys
import types
from pathlib import Path

from . import scphc_r4_bridge_projection as bridge
from . import scphc_r4_private_graph as graph
from . import scphc_r4_nominal as nominal
from . import scphc_r4_ndc4_guard_evidence as guards

TEMPORAL_BLOB='d83abf837fab59366e4522625b8439fdc760dfc1'
GRAPH_BLOB='57413fc57ce4367955b88802831aacca26f8e288'
NOMINAL_BLOB='8702a429ec4fbb25c882af0c27fcf4c591800526'
TEMPORAL='scphc_r4a'
ORDER=(TEMPORAL,)+graph.ORDER
OLD='((variant==14)&(p==3)&(m==7))'
NEW='((variant==15)&(p==3)&(m==7))'
AFFECTED={'compact_eligible_batch','compact_partition_edge'}

def req(ok,why):
    if not ok: raise ValueError('NDC4_GRAPH_'+why)

def blob(raw):
    return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()

def project_temporal(raw):
    req(type(raw) is bytes and blob(raw)==TEMPORAL_BLOB,'TEMPORAL_PIN')
    s=raw.decode('utf-8')
    tree=ast.parse(s)
    hits=[n.name for n in tree.body if isinstance(n,ast.FunctionDef)
          and OLD in ast.get_source_segment(s,n)]
    req(len(hits)==2 and set(hits)==AFFECTED and s.count(OLD)==2 and NEW not in s,'TEMPORAL_ANCHORS')
    p=s.replace(OLD,NEW)
    req(p.replace(NEW,OLD)==s,'TEMPORAL_REVERSE')
    compile(p,'<NDC4 temporal HELD>','exec')
    return p

def bind(root,*,nominal_treatment=True):
    root=Path(root).resolve()
    req(nominal_treatment is True,'NOMINAL_REQUIRED')
    directory=root/'research/active_recovery'
    for mod,pin in ((graph,GRAPH_BLOB),(nominal,NOMINAL_BLOB)):
        path=directory/(mod.__name__.split('.')[-1]+'.py')
        req(Path(mod.__file__).resolve()==path and blob(path.read_bytes())==pin,'DEPENDENCY_PIN')
    source=nominal.project(bridge.read_pinned_sources(root))
    source[TEMPORAL+'.py']=project_temporal((directory/(TEMPORAL+'.py')).read_bytes())
    source['scphc_r4_variant.py']=guards.project_variant(source['scphc_r4_variant.py'])
    source['scphc_r4_learning.py']=guards.project_learning(source['scphc_r4_learning.py'])
    from . import scphc_r4a as historical
    req(Path(historical.__file__).resolve()==directory/(TEMPORAL+'.py') and sys.modules.get(graph.PACKAGE+'.'+TEMPORAL) is historical,'PUBLIC_TEMPORAL_PIN')
    modules,manifest=graph.bind_projected(source,order=ORDER,nominal_module=nominal)
    tr,v,l,a=(modules[n] for n in ('scphc_r4_treatment','scphc_r4_variant','scphc_r4_learning',TEMPORAL))
    req(v.a is a and v.b is modules['scphc_r4b73'] and a is not historical,'PRIVATE_TEMPORAL_BIND')
    req(sys.modules.get(graph.PACKAGE+'.'+TEMPORAL) is historical,'PUBLIC_MODULE_MUTATION')
    req(tr.RIGHT_EASY==15 and tr.DENOM==8 and 14 not in v.ACTUAL_MOTIONS and 15 in v.ACTUAL_MOTIONS,'IDENTITY')
    req(l.GROUPS[-1]==(3,7,15) and l.WINDOW_TARGETS[-1]==-.175 and v._r4_nominal is l._r4_nominal is nominal,'LEARNING_IDENTITY')
    req(v.bind_approved_collector.__globals__['a'] is a and a.compact_eligible_batch.__globals__ is a.__dict__
        and a.compact_partition_edge.__globals__ is a.__dict__,'COLLECTOR_TEMPORAL_BIND')
    return modules,dict(status='NDC4_PRIVATE_GRAPH_HELD',modules=manifest,
        source_sha256={k:hashlib.sha256(s.encode()).hexdigest() for k,s in source.items()},
        temporal_original_blob=TEMPORAL_BLOB,temporal_edits=2,native_authorized=False,production_authorized=False)

def held_repair_namespace(root,joystick_source):
    # Reuse the exact frozen composer in isolated globals; never monkey-patch its module.
    req(blob(Path(graph.__file__).read_bytes())==GRAPH_BLOB,'COMPOSER_PIN')
    old=graph.held_repair_namespace
    copied=types.FunctionType(old.__code__,dict(old.__globals__,bind=bind),
                              old.__name__,old.__defaults__,old.__closure__)
    copied.__kwdefaults__=old.__kwdefaults__
    ns,sources,evidence=copied(root,joystick_source,nominal_treatment=True)
    req(graph.held_repair_namespace is old,'PUBLIC_COMPOSER_MUTATION')
    evidence['status']='NDC4_PRIVATE_REPAIR_NAMESPACE_HELD'
    return ns,sources,evidence
