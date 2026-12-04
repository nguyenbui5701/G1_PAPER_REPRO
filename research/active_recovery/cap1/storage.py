"""CAP1-only proposed additive storage envelope; no runtime authority."""
from pathlib import Path
import re
import shutil

MIB=1024**2
CAP=160*MIB
LIMITS={'chunk':256*1024,'experience':24*MIB,'sidecar':512*1024}
EXTENDED_CAP=336*MIB
EXTENDED_LIMITS=dict(LIMITS,experience=48*MIB)
EXTENDED_PAYLOAD=320*MIB
PATTERN=re.compile(r'cap1_(chunk|experience|sidecar)_(0[1-8])\.(json|npz)')
LEGACY={'output_cap':512*MIB,'policy_cap':64*MIB,'fullstate_cap':128*MIB,
        'other_cap':128*MIB,'disk_reserve':2*1024**3,'external_log_reserve':16*MIB}


def require(ok,label):
    if not bool(ok):raise RuntimeError('CAP1_STORAGE_'+label)


def check(out,spec,extra=0,kind='other',initial=False,*,free=None,extended=False):
    """Preserve all legacy category caps; separately bound exact CAP1 files.

    Owner-approved disk extension is explicitly selected for future CAP1.
    This does not reserve an attempt, authorize dispatch, or modify H4X_SPEC.
    """
    require(all(spec[k]==v for k,v in LEGACY.items()),'LEGACY_PIN')
    require(type(extended) is bool,'EXTENDED_MODE')
    cap,limits=(EXTENDED_CAP,EXTENDED_LIMITS) if extended else (CAP,LIMITS)
    require(type(extra) is int and extra>=0 and kind in ('policy','fullstate','other') and type(initial) is bool,'SCHEMA')
    out=Path(out)
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.is_symlink(),'PATH')
    if free is None:free=shutil.disk_usage(out.parent if initial else out).free
    require(type(free) is int and free>=0,'FREE')
    if initial:
        require(extra==0 and not out.exists(),'INITIAL_PATH')
        require(free>=spec['disk_reserve']+spec['output_cap']+cap,'DISK_INITIAL')
        return dict(cap1=0,legacy=0)
    require(out.is_dir(),'DIRECTORY')
    sizes=dict(policy=0,fullstate=0,other=0,cap1=0)
    for p in out.rglob('*'):
        require(not p.is_symlink(),'SYMLINK')
        if p.is_dir():continue
        require(p.is_file(),'FILE')
        n=p.name;size=p.stat().st_size
        if n.startswith('cap1_') or n.startswith('.cap1_'):
            m=PATTERN.fullmatch(n)
            require(p.parent==out and m is not None,'CAP1_NAME')
            family=m.group(1)
            require(m.group(3)==('json' if family=='chunk' else 'npz') and size<=limits[family],'CAP1_FILE')
            k='cap1'
        else:
            k=('policy' if n.startswith('m463_easy_repeat_support_longtrain_step_') and p.suffix=='.msgpack' else
               'fullstate' if n.startswith('m470_fullstate_step_') and p.suffix=='.msgpack' else 'other')
            if k!='other':require(size<=spec[k+'_cap'],'ARTIFACT_SIZE')
        sizes[k]+=size
    sizes[kind]+=extra;sizes['other']+=spec['external_log_reserve']
    legacy=sum(sizes[k] for k in ('policy','fullstate','other'))
    require(extra<=spec[kind+'_cap'] and sizes['policy']<=2*spec['policy_cap'] and
            sizes['fullstate']<=2*spec['fullstate_cap'] and sizes['other']<=spec['other_cap'] and
            legacy<=spec['output_cap'] and sizes['cap1']<=cap and legacy+sizes['cap1']<=spec['output_cap']+cap,'CAP')
    # Preserve reserve plus remaining bounded CAP1 space before subsequent writes.
    require(free>=spec['disk_reserve']+extra+spec['external_log_reserve']+cap-sizes['cap1'],'DISK_RESERVE')
    return dict(cap1=sizes['cap1'],legacy=legacy)


def bind(namespace,*,extended=False):
    """Bind only the private projected worker/supervisor namespace.

    The legacy JSON writer's body stays byte-identical; its storage dependency
    is replaced in a copy of its globals, never on the historical module.
    """
    from types import FunctionType
    old=namespace['h4x_write_json'];spec=namespace['H4X_SPEC']
    require(all(spec[k]==v for k,v in LEGACY.items()),'LEGACY_PIN')
    def storage(out,extra=0,kind='other',initial=False):
        check(out,spec,extra,kind,initial,extended=extended)
    scope=dict(old.__globals__,h4x_storage=storage)
    writer=FunctionType(old.__code__,scope,old.__name__,old.__defaults__,old.__closure__)
    writer.__kwdefaults__=old.__kwdefaults__
    namespace.update(h4x_storage=storage,h4x_write_json=writer)
