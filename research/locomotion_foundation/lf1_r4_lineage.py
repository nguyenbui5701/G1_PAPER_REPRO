"""Held exact chronology and historical Data inventory, no native restoration."""
import hashlib
import numpy as np
from .lf1_r4_solver_witness import STEPS, need, array, same

STRUCTURE = '780a3be1771a8c594ae19cea4f3e03761d420c0d445c839cdc831db927897f49'
INITIAL_SHA = 'f82cd549537626bcd6c3d4878c63d89a1c7ba340ddefef96b9463cd5a8e7845f'
DATA_PREFIX = "['environment']['state'].data"
LANES = (4, 5, 7)


def forward_relation(q, v, solved_q, solved_v):
    """Exact non-quaternion coordinates; quaternion residual is diagnostic only.

    FP64 normalization is not the pinned MJX FP32/XLA operation. No tolerance
    is invented and no native transform verification is claimed here.
    """
    need(same(q[..., :3], solved_q[..., :3]) and same(q[..., 7:], solved_q[..., 7:])
         and same(v, solved_v), 'forward non-quaternion identity')
    a = q[..., 3:7].astype(np.float64)
    b = solved_q[..., 3:7].astype(np.float64)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    need(np.all(n > 0) and np.all(np.linalg.norm(b, axis=-1) > 0)
         and np.all(np.sum(a*b, axis=-1) > 0), 'quaternion nonzero/orientation')
    return b - a/n


def validate_lineage(packet, lineage):
    """Keep actual input, solved, integrated and endpoint view separate."""
    need(type(lineage) is dict and set(lineage) == {'input_qpos','input_qvel','endpoint_qpos','endpoint_qvel'}, 'lineage inventory')
    q = array(lineage['input_qpos'], (STEPS,36), 'input qpos')
    v = array(lineage['input_qvel'], (STEPS,35), 'input qvel')
    eq = array(lineage['endpoint_qpos'], (36,), 'endpoint qpos')
    ev = array(lineage['endpoint_qvel'], (35,), 'endpoint qvel')
    t = packet['trace']
    for key, x in (('qpos',q),('qvel',v)):
        post = t['post_'+key]
        need(same(x[0],packet['start_'+key]) and same(x[1:],post[:-1]), 'input/integrated lineage '+key)
        need(same(post[-1],packet['terminal_'+key]), 'terminal integrated '+key)
        if not packet['closed']:
            need(same(post[-1],packet['successor_'+key]), 'live integrated successor '+key)
    sub = forward_relation(q,v,t['pre_qpos'],t['pre_qvel'])
    end = forward_relation(packet['terminal_qpos'],packet['terminal_qvel'],eq,ev)
    return dict(input_lineage_verified=True, quaternion_normalization_residual=sub,
                endpoint_quaternion_residual=end, quaternion_transform_verified=False,
                endpoint_view_not_carried=True)


def inventory(raw, decoder):
    """Exact initial packet and all Data leaf bytes; axis-0 candidates only."""
    need(type(raw) is bytes and len(raw)==7051706 and hashlib.sha256(raw).hexdigest()==INITIAL_SHA, 'initial receipt')
    header, arrays = decoder(np, raw)
    need(header['structure_sha256']==STRUCTURE and len(arrays)==393, 'initial full tree identity')
    leaves = {k[len(DATA_PREFIX):]:v for k,v in arrays.items() if k.startswith(DATA_PREFIX+'.')}
    need(len(leaves)==122 and all(v.ndim and v.shape[0]==16 for v in leaves.values()), 'Data inventory')
    for key, shape, dtype in (('.qpos',(16,36),np.float32),('.qvel',(16,35),np.float32),
        ('.qacc_warmstart',(16,35),np.float32),('.qM',(16,35,35),np.float32),
        ('.qLD',(16,35,35),np.float32),('.efc_J',(16,96,35),np.float32),
        ('.efc_type',(16,96),np.int32),('.contact.geom',(16,14,2),np.int32),
        ('.contact.dist',(16,14),np.float32)):
        array(leaves[key],shape,key,dtype)
    return {lane:extract_lane(leaves,lane) for lane in LANES}


def extract_lane(leaves, lane):
    """Canonical ndarray representation without rank promotion or dtype conversion."""
    need(type(lane) is int and 0<=lane<16,'candidate lane')
    out={}
    for key,value in leaves.items():
        need(isinstance(value,np.ndarray) and value.ndim>0 and value.shape[0]==16,'batched leaf '+key)
        item=value[lane]
        a=np.asarray(item).copy()
        need(a.shape==value.shape[1:] and a.dtype==value.dtype
             and a.tobytes(order='C')==item.tobytes(order='C'),'lane extraction '+key)
        out[key]=a
    return out


def compare_template_leaves(candidate, template):
    """Shape/dtype check against supplied actual flattened Data template only.

    No unflatten, device transfer, static auxiliary identity or restore grant.
    """
    need(type(candidate) is dict and type(template) is dict and set(candidate)==set(template) and len(candidate)==122, 'template leaf paths')
    for k, a in candidate.items():
        b = template[k]
        need(isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and a.shape==b.shape and a.dtype==b.dtype,
             'template shape/dtype '+k+' candidate='+str((type(a).__name__,getattr(a,'shape',None),str(getattr(a,'dtype',None))))+
             ' restored='+str((type(b).__name__,getattr(b,'shape',None),str(getattr(b,'dtype',None)))))
    return dict(template_leaf_schema_match=True, static_aux_identity_verified=False,
                axis0_semantics_verified=False, fullstate_restored=False, runtime_authorized=False)
