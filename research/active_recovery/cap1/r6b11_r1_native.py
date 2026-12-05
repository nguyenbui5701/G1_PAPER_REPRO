"""R6B11-R1 held repair: authenticate before importing native actor modules."""
import inspect
from . import r6b11_native as base
from . import r6b11_curriculum as q

ID='H4IARL_CAP1_R6B11_R1_NATIVE_GO'
replace=base.replace
replay_capture=base.replay_capture
read_capture=base.read_capture

def project_callback(source):
    code=base.project_callback(source)
    line='    from . import actor, probe, r6b7_fit as fit\n'
    guard="    ctx['r5f_attempted']=True\n"
    q.require(code.count(line)==code.count(guard)==1 and code.index(line)<code.index(guard),'R1_IMPORT_ANCHOR')
    repaired=code.replace(line,'',1).replace(guard,guard+line,1)
    q.require(repaired.replace(guard+line,guard,1).replace('    from .qualification import blob\n',line+'    from .qualification import blob\n',1)==code,'R1_IMPORT_REVERSE')
    compile(repaired,'<R6B11 R1 callback>','exec')
    return repaired

def project_bootstrap(source):
    return replace(base.project_bootstrap(source),base.ID,ID)

def held_bindings():
    # Reuse exact previously admitted projections, never mutate their globals.
    scope=dict(vars(base),ID=ID,project_callback=project_callback,project_bootstrap=project_bootstrap)
    source=inspect.getsource(base.held_bindings)
    exec(compile(source,'<R6B11 R1 held bindings>','exec'),scope)
    return scope['held_bindings']()

def runtime(*args,**kwargs):
    q.runtime(*args,**kwargs)
