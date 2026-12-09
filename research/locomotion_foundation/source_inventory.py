"""Read-only target dependency inventory. No native imports, model or training."""
import hashlib
import json
import sys
from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path

# Historical pins are an identity reference, not LF0 admission or a restore path.
PINS = {
    'mujoco_playground': {
        '_src/locomotion/g1/joystick.py': '561a18948e3467ab924468eaf362150dadb9d4a6',
        '_src/locomotion/g1/base.py': 'fd59950822eb11c4d17d970cbca8fda9de7d2a6d',
        '_src/locomotion/g1/g1_constants.py': '59cce8046fd9995fc9d2d87bd0c0fa713ef13c69',
        '_src/locomotion/g1/xmls/scene_mjx_feetonly_flat_terrain.xml': '99b32be5b1a951d4ae148addcbe4ad0f4501fa25',
        '_src/locomotion/g1/xmls/g1_mjx_feetonly.xml': '4a7c00cdc92e245914d39b86b69b9329a26c35f5',
        '_src/wrapper.py': '62e2823b80b692befe29e4640d0b7a816e52271c',
        '_src/mjx_env.py': '916c2f412a7a12568283f68eeb755e5d94ad9c83', '_src/gait.py': 'c54d046f6406115a65a3fd08b7db744691e73a7d', '_src/collision.py': '089cde36e2c22aa653f2d6ae67b178dfd82724f4',
    },
    'brax': {
        'training/agents/ppo/train.py': 'e20613d42bf0868a13003e0312998816cc8d3593bb5ccaf9f1d070fd09c44bd7',
        'training/agents/ppo/networks.py': '1922bad3499988bc664c3024f9640332d66982d5',
        'training/agents/ppo/losses.py': '93d0b1e39a610d55a5a8ed5d5027fc8684945417',
        'training/acting.py': 'ec6f81d3e3c48e96a22f7df292fb1a98b63f938d',
        'training/gradients.py': '185419fb4ea35d232be50ebf3561e850f74ea692',
        'training/acme/running_statistics.py': '4361e185b49917543dfa759feb521be14aeaa487',
        'training/distribution.py': '971a4a9abd0a9145eecec387a203ab7be8261a98', 'envs/wrappers/training.py': '2c09c8268a29d14c832dd07050575e4541ee98af',
    },
}
VERSIONS = {k:'0.4.35' for k in ('jax','jaxlib','jax-cuda12-plugin','jax-cuda12-pjrt')}
VERSIONS.update({'mujoco':'3.2.7','mujoco-mjx':'3.2.7','brax':'0.12.1','mujoco-playground':None})


def file_witness(path, expected):
    try:
        raw=Path(path).read_bytes()
    except OSError as e:
        return dict(path=str(path),expected=expected,status='MISSING_OR_UNREADABLE',error=str(e))
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    sha=hashlib.sha256(raw).hexdigest()
    return dict(path=str(path),size=len(raw),blob=blob,sha256=sha,expected=expected,
                status='UNPINNED' if expected is None else 'MATCH' if expected in (blob,sha) else 'MISMATCH')


def inventory():
    forbidden={'jax','jaxlib','mujoco','mujoco_playground','brax','flax','optax'}
    if any(k.split('.')[0] in forbidden for k in sys.modules):
        raise RuntimeError('fresh interpreter required')
    packages={}; reasons=[]
    for pkg,paths in PINS.items():
        spec=PathFinder.find_spec(pkg,sys.path)
        if spec is None or not spec.origin:
            reasons.append('PACKAGE_MISSING:'+pkg); packages[pkg]=None; continue
        root=Path(spec.origin).resolve().parent
        packages[pkg]={rel:file_witness(root/rel,pin) for rel,pin in paths.items()}
        reasons.extend(f'{pkg}:{rel}:{row["status"]}' for rel,row in packages[pkg].items() if row['status'] != 'MATCH')
    versions={}
    for pkg,expected in VERSIONS.items():
        try: actual=metadata.version(pkg)
        except metadata.PackageNotFoundError: actual=None
        versions[pkg]=dict(actual=actual,expected=expected)
        if expected is not None and actual!=expected: reasons.append('VERSION:'+pkg)
    if any(k.split('.')[0] in forbidden for k in sys.modules):
        raise RuntimeError('unexpected native import')
    return dict(status='SOURCE_INVENTORY_ONLY' if not reasons else 'HOLD_SOURCE_IDENTITY',
                python=sys.version,executable=sys.executable,packages=packages,versions=versions,reasons=reasons,
                native_verified=False,numerical_approved=False,runtime_authorized=False)


if __name__=='__main__':
    report=inventory()
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
    sys.exit(bool(report['reasons']))
