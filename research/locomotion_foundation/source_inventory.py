"""Read-only target dependency inventory. No native imports, model or training."""
import hashlib
import json
import os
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
    'mujoco': {
        'mjx/_src/support.py': '57c9475bca1a8641f05525da15190c93102a085c',
        'mjx/_src/types.py': '16fa3a8142e35ca0353859b19bc3c0270d05730f',
        'mjx/_src/constraint.py': 'e778bcd8e5076aa3a9e49ae9b8f97819d74ea884',
        'mjx/_src/forward.py': '07f33a90c8ed68bc545ba47bfb78d4bfb8db1f52',
    },
    'brax': {
        'training/networks.py': 'ee63e0b5aa964ac9800b797d095a80a628eaf00e',
        'training/types.py': '19de3a7dab3bfc6b6232026fdf9823c77f3d113a',
        'training/acme/specs.py': '78c07e8285c545573f624b8ff3f928009f8a7652',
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



# Exact direct-file inventory in the four get_assets() groups, in load order.
# Playground 9bcbe736 and Menagerie 14ceccf5, GitHub content metadata.
ASSET_GROUPS = (
    ("_src/locomotion/g1/xmls", "*.xml", {
        "g1_mjx_feetonly_restricted.xml": ("70c963ecb8b1a877b009fe0ee4a8cf27fa9bc9f2", 33542),
        "g1_mjx_feetonly.xml": ("4a7c00cdc92e245914d39b86b69b9329a26c35f5", 33663),
        "scene_mjx_feetonly_flat_terrain.xml": ("99b32be5b1a951d4ae148addcbe4ad0f4501fa25", 1640),
        "scene_mjx_feetonly_rough_terrain.xml": ("e6e09ea8fa0afabc374614d394d2b0946df1b200", 1614),
        "scene_mjx_feetonly.xml": ("fd5f0c47247306898a4435465886b9445d01a635", 942),
    }),
    ("_src/locomotion/g1/xmls/assets", "*", {
        "hfield.png": ("62af27a2bcbd1d9ceb3ac6a8fcda9e28b437ffee", 169681),
        "rocky_texture.png": ("1456b3ff47440b380e9806f6dbb40a74218fca34", 1608904),
    }),
    ("external_deps/mujoco_menagerie/unitree_g1", "*.xml", {
        "g1_with_hands.xml": ("e8a1ad3802b8f5e9a06af5ed417e719cff3b6513", 35365),
        "g1.xml": ("80fa3121ab2c87d1371448d7f1e45843cc62fd4e", 23522),
        "scene_with_hands.xml": ("294f5d07af8d08c42cb0687133983d9a27304a74", 844),
        "scene.xml": ("549cc4420657986f59ebe9240a4e95b6ba517e44", 823),
    }),
    ("external_deps/mujoco_menagerie/unitree_g1/assets", "*", {
        "head_link.STL": ("2ee5fba15de3ccd4c31774bc7a66de7aeefab770", 932784),
        "left_ankle_pitch_link.STL": ("69de8490184afc698f633e34bb74e65351bd4689", 71184),
        "left_ankle_roll_link.STL": ("8864e9f98103190883d1ba027aba5469925f2bca", 653384),
        "left_elbow_link.STL": ("1a96d99ba469960173129084ab6dd3bf8a732a71", 88784),
        "left_hand_index_0_link.STL": ("8069369afd690192ef592cbe502082ebb889fd38", 475984),
        "left_hand_index_1_link.STL": ("89d231d7e896a8ca5955a692980aa7d4a83d8905", 1521784),
        "left_hand_middle_0_link.STL": ("8069369afd690192ef592cbe502082ebb889fd38", 475984),
        "left_hand_middle_1_link.STL": ("89d231d7e896a8ca5955a692980aa7d4a83d8905", 1521784),
        "left_hand_palm_link.STL": ("7d595ed8fb2f20363c4b20eeb9e5b8f564c52191", 2140184),
        "left_hand_thumb_0_link.STL": ("3028bb4d6e1ae3d30d2504259c08e4106bbacf63", 8884),
        "left_hand_thumb_1_link.STL": ("d1c080c86e1d11fb0c8e7e58afc57863acc78280", 475984),
        "left_hand_thumb_2_link.STL": ("8b32e966348f646fe4e39fe929a10c6d2c766579", 1521784),
        "left_hip_pitch_link.STL": ("5b751c767ecf03b29c707b19f1faf5367e8d33d2", 181684),
        "left_hip_roll_link.STL": ("778437ffe61731915fa4cb7cf2390e9cbe738c43", 192184),
        "left_hip_yaw_link.STL": ("383093ab96ed3a099ab79f5d6ed144fc0b7067a9", 296284),
        "left_knee_link.STL": ("f2e98e54e8f1980eb62ad25c7a838044c23bbadf", 854884),
        "left_rubber_hand.STL": ("c44830f1fd519ee28750cad04d7d0adb209c265f", 2287484),
        "left_shoulder_pitch_link.STL": ("e698311fb12d3f22f018b668c40dab667c39b8d3", 176784),
        "left_shoulder_roll_link.STL": ("80bca84aca41137f8270fb35e263dcc5d9658e43", 400284),
        "left_shoulder_yaw_link.STL": ("281e699055ffafe094f52a440547eb4b64f83bfa", 249184),
        "left_wrist_pitch_link.STL": ("82cc224a8e41251d879502f9809e31d0988ec7f9", 85984),
        "left_wrist_roll_link.STL": ("f3c263a7ab3fc1e902bf2513064d4bc666c6b59f", 356184),
        "left_wrist_yaw_link.STL": ("31be4fd45fa18987b35b3386fdce2ce98c798774", 318684),
        "logo_link.STL": ("e9792098504b64b359fbffa983373e5e6fa1b50a", 243384),
        "pelvis_contour_link.STL": ("42434339abf5a0a3816f890389e3e61af3b1e03c", 1805184),
        "pelvis.STL": ("691a779b9c9f4c97f48eaa9edf9eb336ca3b4411", 1060884),
        "right_ankle_pitch_link.STL": ("e77d8a2fe1e5d56fac049833d254d6ffa4f6b350", 71184),
        "right_ankle_roll_link.STL": ("d4261dd7ccf39dd9c54cad37c1982f1d50e6fccc", 653784),
        "right_elbow_link.STL": ("f259e3812efb9985d6463c04d3e8a4b53793a699", 88784),
        "right_hand_index_0_link.STL": ("f87ad3212b5d52b40d8017e5cf7fc3caf78e51e4", 475984),
        "right_hand_index_1_link.STL": ("6dea51ad93c8a64ec9951f4914fa16f749ea176c", 1521784),
        "right_hand_middle_0_link.STL": ("f87ad3212b5d52b40d8017e5cf7fc3caf78e51e4", 475984),
        "right_hand_middle_1_link.STL": ("6dea51ad93c8a64ec9951f4914fa16f749ea176c", 1521784),
        "right_hand_palm_link.STL": ("5ae00a783df3e5744ebce98ab13f9f3591848e7a", 2140184),
        "right_hand_thumb_0_link.STL": ("1cae7f18e16605cb9d6b1d1a0cf6e5c5c360a344", 8884),
        "right_hand_thumb_1_link.STL": ("c141fbf5a61744444b4a6b70d5b8fe947ff167ae", 475984),
        "right_hand_thumb_2_link.STL": ("e942923c50993a56cfeb29040066b1da1f9d5770", 1521784),
        "right_hip_pitch_link.STL": ("998a0a0f5c248b217cf82c5088d6d365d9654ecd", 181284),
        "right_hip_roll_link.STL": ("47b2eebdd36c7289679eebb9583c65a15514e194", 192684),
        "right_hip_yaw_link.STL": ("371856427c7cc31ae7463c83f00ef6652c72d672", 296284),
        "right_knee_link.STL": ("76d21a3d81e4e34520c5d6b3f28d7e43c1874364", 852284),
        "right_rubber_hand.STL": ("0aacffbb8168f0bb588f8cba3f37f9e2c6e0421a", 2192684),
        "right_shoulder_pitch_link.STL": ("3f5b4ed47ade68e83f617ef3fd65cb810e9b0e07", 176784),
        "right_shoulder_roll_link.STL": ("179d61753d48b3a55165b81ded2c14e84deb81c2", 401884),
        "right_shoulder_yaw_link.STL": ("2ba6076a8853edac5e3e17cffd2c256318e88d92", 249984),
        "right_wrist_pitch_link.STL": ("da194543c40df9d492abb0553c06cc614a78caae", 79584),
        "right_wrist_roll_link.STL": ("26868d2282b7e38c2ba40e00968d2c92c421fbd2", 356084),
        "right_wrist_yaw_link.STL": ("d788902867014c5984e6029fce822508579f73dc", 341484),
        "torso_link_rev_1_0.STL": ("8a759a709750ad97e1f372db0ebbff246daedcc1", 2570584),
        "waist_roll_link_rev_1_0.STL": ("a64f330c592582dc31cdf38f4d08cfff06681c5f", 85884),
        "waist_yaw_link_rev_1_0.STL": ("0fabb63d37627cb77f64c5d2a46cf25d4acc66fc", 619984),
    }),
)


def asset_inventory(package_root, groups=ASSET_GROUPS):
    """Read bytes only; mirror get_assets basename overwrite order, no import.

    Reject missing/extra/mutated files and ambiguous duplicate asset names.
    Git blob and byte size are pinned from upstream metadata; SHA256 is
    supplemental evidence. A match is not compiled model or runtime parity.
    """
    root = Path(package_root)
    reasons, rows, winners = [], [], {}
    for rel, pattern, expected in groups:
        directory = root / rel
        actual = {p.name:p for p in directory.glob(pattern) if p.is_file()}
        if not directory.is_dir():
            reasons.append('ASSET_DIR_MISSING:'+rel)
        for name in sorted(set(expected) | set(actual)):
            if name not in actual:
                reasons.append('ASSET_MISSING:'+rel+'/'+name)
                continue
            pin = expected.get(name)
            row = file_witness(actual[name], pin[0] if pin else None)
            row.update(group=rel, name=name, expected_size=pin[1] if pin else None)
            if pin is None:
                reasons.append('ASSET_EXTRA:'+rel+'/'+name)
            elif row['status'] != 'MATCH' or row.get('size') != pin[1]:
                reasons.append('ASSET_IDENTITY:'+rel+'/'+name)
            if name in winners:
                reasons.append('ASSET_SHADOW:'+name)
            winners[name] = rel
            rows.append(row)
    return dict(status='ASSET_SOURCE_MATCH' if not reasons else 'HOLD_ASSET_IDENTITY',
                expected_count=sum(len(g[2]) for g in groups), actual_count=len(rows),
                rows=rows, winners=winners, reasons=reasons, compiled_model_verified=False)

# Exact historical launcher paths, independently rechecked against
# m463_push_ppo_train.py ptr_clear_bootstrap; only root is the LF0 worktree.
HOST_VENV='G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327'
HOST_OVERLAYS=(
    'G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615',
    'G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924',
    'G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764',
    'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025',
)


def host_bootstrap_paths(root):
    root=Path(root).resolve()
    base=root.parent
    return base/HOST_VENV,tuple(base/p for p in HOST_OVERLAYS)+(root,)


def _bootstrap_identity(root,*,executable,prefix,environ,backend):
    """Pure path/environment preflight: no package/native import or dispatch."""
    venv,paths=host_bootstrap_paths(root)
    expected=venv/'bin/python3'
    reasons=[]
    # Do not resolve executable: venv Python can legitimately symlink to /usr/bin.
    if Path(os.path.abspath(executable))!=expected or Path(prefix).resolve()!=venv.resolve():
        reasons.append('PINNED_VENV_REQUIRED')
    actual=environ.get('PYTHONPATH','').split(os.pathsep)
    if (not all(actual) or [Path(p).resolve() for p in actual]!=[p.resolve() for p in paths]):
        reasons.append('EXACT_OVERLAY_ORDER_REQUIRED')
    for p in (venv,*paths):
        if not p.is_dir():
            reasons.append('MISSING_DIRECTORY:'+str(p))
    if not expected.is_file() or not os.access(expected,os.X_OK):
        reasons.append('MISSING_PINNED_PYTHON3')
    if environ.get('PYTHONNOUSERSITE')!='1':
        reasons.append('USER_SITE_NOT_DISABLED')
    if any(k in environ for k in ('PYTHONHOME','LD_LIBRARY_PATH')):
        reasons.append('INHERITED_BOOTSTRAP_OVERRIDE')
    if environ.get('JAX_PLATFORMS')!=backend:
        reasons.append('HOST_CPU_REQUIRED' if backend=='cpu' else 'NATIVE_CUDA_REQUIRED')
    if backend=='cuda':
        for k,v in (('JAX_DEFAULT_MATMUL_PRECISION','highest'),('XLA_PYTHON_CLIENT_PREALLOCATE','false')):
            if environ.get(k)!=v:
                reasons.append('NATIVE_BOOT_ENV:'+k)
    tag='HOST' if backend=='cpu' else 'NATIVE'
    return dict(status=tag+'_BOOTSTRAP_MATCH' if not reasons else 'HOLD_'+tag+'_BOOTSTRAP',
                executable=str(executable),prefix=str(prefix),expected_executable=str(expected),
                expected_prefix=str(venv),expected_pythonpath=[str(p) for p in paths],
                actual_pythonpath=actual,reasons=reasons,native_verified=False,runtime_authorized=False)


def host_bootstrap_identity(root,*,executable,prefix,environ):
    return _bootstrap_identity(root,executable=executable,prefix=prefix,environ=environ,backend='cpu')


def native_bootstrap_identity(root,*,executable,prefix,environ):
    """Read-only CUDA environment path check, not actual CUDA admission."""
    return _bootstrap_identity(root,executable=executable,prefix=prefix,environ=environ,backend='cuda')


def inventory():
    forbidden={'jax','jaxlib','mujoco','mujoco_playground','brax','flax','optax'}
    if any(k.split('.')[0] in forbidden for k in sys.modules):
        raise RuntimeError('fresh interpreter required')
    packages={}; reasons=[]; assets=None
    for pkg,paths in PINS.items():
        spec=PathFinder.find_spec(pkg,sys.path)
        if spec is None or not spec.origin:
            reasons.append('PACKAGE_MISSING:'+pkg); packages[pkg]=None; continue
        root=Path(spec.origin).resolve().parent
        packages[pkg]={rel:file_witness(root/rel,pin) for rel,pin in paths.items()}
        if pkg == 'mujoco_playground':
            assets=asset_inventory(root)
            reasons.extend(assets['reasons'])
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
                python=sys.version,executable=sys.executable,packages=packages,versions=versions,reasons=reasons,assets=assets,
                native_verified=False,numerical_approved=False,runtime_authorized=False)


if __name__=='__main__':
    if sys.argv[1:]==['--host-bootstrap']:
        report=host_bootstrap_identity(Path(__file__).resolve().parents[2],executable=sys.executable,
                                       prefix=sys.prefix,environ=os.environ)
    elif not sys.argv[1:]:
        report=inventory()
    else:
        raise SystemExit('LF0 source_inventory: unknown arguments')
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
    sys.exit(bool(report['reasons']))
