"""Held R6B12 native capture projection; no native dispatch on import/build."""
from hashlib import sha256
from pathlib import Path
from io import BytesIO
import inspect
import zipfile
import numpy as np
from . import r6b11_native as base, r6b11_r1_native as r1
from . import r6b11_curriculum as q, r6b12_binding as binding

ID='H4IARL_CAP1_R6B12_NATIVE_GO'
ARTIFACT='r6b12_experience.npz'
FAILURE='r6b12_lc_failure.npz'


def project_callback(source):
    code=r1.project_callback(source)
    edits=(
        ("and ctx['authorization'].get('curriculum')==CURRICULUM", "and ctx['authorization'].get('curriculum')==CURRICULUM\n            and ctx['authorization'].get('event_chain_fields')==list(CHAIN_FIELDS)"),
        ('row,w,raw=d.project_tick(', 'row,w,raw=_r6b12_project_tick('),
        ("'r6b11_lc_failure.npz'",repr(FAILURE)),
        ('        return after,row\n', '        return after,row,{k:np.asarray(raw[k]).copy() for k in CHAIN_FIELDS}\n'),
        ('    rows=[]; samples=', '    rows=[]; sidecar=[]; samples='),
        ('        state,row=dispatch(state,a,t,0)\n        rows.append(row)\n', '        state,row,side=dispatch(state,a,t,0)\n        rows.append(row); sidecar.append(side)\n'),
        ("    require(charge==LANES*TICKS==SCOPE['native_steps_max']", "    arrays.update(pack_sidecar(sidecar))\n    require(charge==LANES*TICKS==SCOPE['native_steps_max']"),
        ("'r6b11_experience.npz'",repr(ARTIFACT)),
    )
    for old,new in edits:
        # Some replacement text contains the old token; reverse is still unique.
        binding.require(code.count(old)==1 and new not in code,'CALLBACK_ANCHOR')
        code=code.replace(old,new,1)
    restored=code
    for old,new in reversed(edits):
        binding.require(restored.count(new)==1,'CALLBACK_REVERSE')
        restored=restored.replace(new,old,1)
    binding.require(restored==r1.project_callback(source),'CALLBACK_REVERSE')
    compile(code,'<R6B12 callback>','exec')
    return code


def project_bootstrap(source):
    return base.replace(r1.project_bootstrap(source),r1.ID,ID)


def replay_capture(arrays):
    result=binding.integrated_replay(arrays,base.replay_capture)
    rows=result['event_chain_association']
    examples=binding.examples(arrays,rows)
    # Report a deterministic digest of the actual diagnostic example bytes.
    # No new stored actor features, fit, positive credit, or PPO transitions.
    h=sha256(); known=positive=0
    for e in examples:
        target=-1 if e['target'] is None else e['target']
        h.update(np.asarray([e['lane'],e['episode'],e['tick'],target,int(e['target_known'])],dtype='<i8').tobytes())
        for k in ('obs','action','next_obs'):h.update(e[k].astype('<f4',copy=False).tobytes())
        known+=int(e['target_known']);positive+=int(e['target_known'] and target==1)
    original={r['lane']:r for r in result['rows']}
    counts={}
    for r in rows:
        old=original[r['lane']]
        key=f"{old['tier']}:{old['group']}:{old['motion']}:{r['origin']}:{r['original_label']}"
        counts[key]=counts.get(key,0)+1
    result.update(chain_census=counts,diagnostic_example_count=len(examples),
                  diagnostic_known_targets=known,diagnostic_positive_targets=positive,
                  diagnostic_examples_sha256=h.hexdigest(),event_chain_learning_authorized=False)
    binding.require(positive<=sum(r['label']=='SAFE_SUCCESS' for r in result['rows']),'NO_RELABEL')
    return result


def read_capture(path,pin_sha):
    from .r6b9_admission import read_pin
    raw=read_pin(path,pin_sha,q.CAP)
    with zipfile.ZipFile(BytesIO(raw)) as z:
        names=z.infolist()
        binding.require(len(names)==len({v.filename for v in names}) and
            all(v.filename.endswith('.npy') and '/' not in v.filename for v in names)
            and sum(v.file_size for v in names)<=q.CAP and z.testzip() is None,'ZIP')
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        return replay_capture({k:f[k] for k in f.files})


def held_bindings():
    from . import r6b4_diagnostic as d
    base.pin(d)
    raw=inspect.getsource(d.project_tick)
    producer=binding.project_tick_source(raw)
    private=dict(vars(d))
    exec(compile(producer,'<R6B12 row projection>','exec'),private)
    scope=dict(vars(base),ID=ID,project_callback=project_callback,project_bootstrap=project_bootstrap,
               replay_capture=replay_capture,read_capture=read_capture,
               _r6b12_project_tick=private['project_tick'],CHAIN_FIELDS=binding.FIELDS,
               pack_sidecar=binding.pack_sidecar)
    source=inspect.getsource(base.held_bindings)
    old='CURRICULUM=q.CONTRACT,CAP=q.CAP,TICKS=q.TICKS,replay_capture=replay_capture,read_capture=read_capture)'
    new=old[:-1]+',\n        _r6b12_project_tick=_r6b12_project_tick,CHAIN_FIELDS=CHAIN_FIELDS,pack_sidecar=pack_sidecar)'
    source=base.replace(source,old,new)
    exec(compile(source,'<R6B12 bindings>','exec'),scope)
    boot,callback,pins=scope['held_bindings']()
    pins.update(project_tick=sha256(producer.encode()).hexdigest(),binding_factory=sha256(source.encode()).hexdigest())
    return boot,callback,pins


def runtime(*args,**kwargs):
    binding.runtime(*args,**kwargs)
