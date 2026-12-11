"""Read-only LF1 R4-R2 STOP forensics. No model, reset, forward, Actor or SGD."""
import os
from pathlib import Path
import numpy as np
from . import lf1_r4_diagnostic_binding as b, lf1_r4_diagnostic_runtime as r
from .lf1_r4_solver_witness import need, same
from .lf1_r4_euler_attribution import read_euler, historical_joint_identity
from .lf1_p1_chain import read_packet, directory
from .lf1_r3_archive import safe_path
from .qualification_reader import replay_physical_sample

SOURCE='bc02e8429e2f164a1ce0c639951a3da2bce91ca6'
SEAL='73b38def7463204d65fa62e6aa021c0bb815fbd5'
GRANT='c7c646a4b91dc434df3cf8acb6b10215a7cba42a'
ZIP_SHA='2fe24f2d473e686dd9698599982cf3898299db1ef60596e30d3556d4db9bbc9a'
STOP_SHA='203b01fce42c05f81a6c708fc43a5b167212b7298549ddbbb406e40ff88d8809'
SLOT='m463_runs/lf1_r4_historical_r2_c189598d9cefc374ffa3a90f85ebf7bdd8bedffc719890d441aa029ebcee3729'
OUTER='m463_runs/lf1_r4_native_capture_c7c646a4b91d_fUprKBRg'
STATIC='m463_runs/lf1_r4_diagnostic_static_bc02e8429e2f_GqioYoHC'
# Exact retained files from uploaded ZIP, not an authorization or seed waiver.
PINS={
 r.GRANT:(612,'a93885408dc92b1a1f336aadd40396788219904429bec5108e70917dbe397671'),
 r.SEAL:(912,'51ae34bb22e4818191b9c741bef29a5087e040c00de94a69a07e3c54dc423667'),
 OUTER+'/gpu_uuid.txt':(40,'bdb407eb93277aba6149089dceec9faf2c26d0eb9a6a604ecd93969baf3422ee'),
 OUTER+'/outer.log':(25109,'bfe669c65097ae165adb7840e3f844b939df0789dca31e79e7cbddeaa6313730'),
 OUTER+'/outer.receipt.txt':(422,'21243f9c17bb318e32d313ca1162c5846b4b601d2fbe56cbaa0f41c6aeec6585'),
 OUTER+'/quiescent.txt':(106,'0ea0e8c22ecd1ab253b2ed44c02a8e0f0b812750fc803a7bb9fef9390da58163'),
 OUTER+'/supervisor.log':(302,'705686edbef31bee39a7286d5c11f93912a80d05375021b2119f9def76c96c21'),
 OUTER+'/supervisor_status.txt':(4,'f4a8ae8e74ddfb896a256de4e3099911dcaa6a9302591713898069b0bcd6e3d7'),
 SLOT+'/binding.json':(32214,'0518619bde99a16696387ef7bd85d0032266ef20531f764b1fb4def8a8874a02'),
 SLOT+'/claim.json':(2020,'15f0a3c85140f10cecd11bf4ae3f14aef1ba471b9db035912f091331afca7c34'),
 SLOT+'/controls/00.begin':(383,'6254cd30fd7b043e95a389411f328a72f6508c2f358e80ccbddfb1fe64a1310b'),
 SLOT+'/controls/00.leaf':(300208,'1d546180d1fd717f547054809304eac382f2cdf7f7cf822d17c7103c1003b262'),
 SLOT+'/model.begin':(86,'814bb002ae46eab0966573b62d92dd237d59ddce91bb4f1f326970bfed673694'),
 SLOT+'/monitor/child_result.json':(434,'42036cde87b6536557fccd19bd9aecc9bbe6826d1ca67d63f02000564ffd9cda'),
 SLOT+'/monitor/dispatch.json':(162,'865e1730e166ef15badfbdfb11b7974d33b7d26fce67cf2c026223b97f7ee8dc'),
 SLOT+'/monitor/resource.jsonl':(1121,'f396412849404e58e2ab7e373081ac2a6323ddb669a0651d3517a0525f0a9910'),
 SLOT+'/monitor/worker.log':(3321,'db5c938fc09513b5db0e01a6c6944ffa4c1eb29d2f488b79e91c1b86a3e2324e'),
 SLOT+'/setup.begin':(44,'38d858c4927339c6e9851299e61322b845c6b3f0da41289fb90b5ce573c78b61'),
 SLOT+'/setup.json':(1213,'e1842e9fc39865a72c8c847eaba6a95232638190dbfa6a2196cf938307b3f656'),
 SLOT+'/stop.json':(2978,STOP_SHA),
 SLOT+'/worker_once.json':(93,'3b2289e3d6bcff3cba701c852c148138be082152d6e0d6b799a6518b6c4c0f77'),
 STATIC+'/seal_candidate.json':(912,'51ae34bb22e4818191b9c741bef29a5087e040c00de94a69a07e3c54dc423667'),
 STATIC+'/static.log':(89893,'c82573896211d8a35232f481b7f0ce375b9710ec053d47023aa087c037d18c8f'),
}

def reconcile_prefix(stop, child, prefix):
    """Compare exact canonical bytes, not Python tuple/list representation."""
    need(stop['child']==child and child['group_quiescent'] is True
         and stop['retry_allowed'] is False and stop['actual_completion'] is None
         and stop['prefix_error'] is None,'R2 STOP monitor')
    need(b.canon(stop['prefix'])==b.canon(prefix),'R2 STOP prefix mismatch')
    counts=prefix['counts']
    need(counts['reserved_controls']==1 and counts['completed_controls']==0
         and counts['reserved_integrations']==10 and counts['reserved_forwards']==11
         and counts['completed_integrations']==counts['completed_forwards']==0
         and list(counts['pending'])==[4,0] and counts['stopped'] is True
         and prefix['pending_packet']==dict(bytes=PINS[SLOT+'/controls/00.leaf'][0],
              sha256=PINS[SLOT+'/controls/00.leaf'][1],validated=False),'R2 pending accounting')
    return dict(prefix_reconciled=True,actual_completion=None,retry_allowed=False)

def difference(actual,historical):
    """Exact typed equality census; differences are evidence, never a tolerance."""
    need(isinstance(actual,np.ndarray) and actual.dtype.kind in 'fbiu'
         and np.isfinite(actual).all(),'actual array')
    raw=np.asarray(historical)
    need(raw.shape==actual.shape and np.isfinite(raw).all(),'reference shape/finite')
    if actual.dtype==np.float32:
        need(raw.dtype.kind in 'fiu','reference float type')
        with np.errstate(over='raise',invalid='raise'): ref=raw.astype(np.float32)
        need(np.array_equal(raw.astype(np.float64),ref.astype(np.float64)),'reference FP32 encoding')
        mask=actual.view(np.uint32)!=ref.view(np.uint32)
    else:
        need(actual.dtype.kind in 'biu' and (raw.dtype.kind==actual.dtype.kind
             or raw.dtype.kind in 'iu' and actual.dtype.kind in 'iu'),'reference discrete type')
        ref=raw.astype(actual.dtype)
        need(np.array_equal(raw,ref),'reference discrete range')
        mask=actual!=ref
    delta=actual.astype(np.float64)-ref.astype(np.float64)
    flat=np.flatnonzero(mask)
    first=None
    if flat.size:
        ix=np.unravel_index(int(flat[0]),actual.shape)
        first=dict(index=list(map(int,ix)),actual=actual[ix].item(),historical=ref[ix].item(),
                   actual_bytes=actual[ix].tobytes().hex(),historical_bytes=ref[ix].tobytes().hex())
    return dict(elements=int(actual.size),bitwise_mismatches=int(flat.size),
                max_abs=float(np.max(np.abs(delta))) if delta.size else 0.,first=first)

def compare_history(packet,aux,lineage,endpoint,row):
    ex=row['extras']
    need((row['lane'],row['index'])==(4,0) and ex['lf0_episode']==ex['lf0_tick']==0
         and ex['lf0_closed'] is False and packet['closed'] is False,'R2 historical lifecycle')
    # Initial qpos/qvel and held target remain mandatory exact gates.
    need(difference(packet['target'],ex['lf0_target'])['bitwise_mismatches']==0,'target identity')
    hist=ex['lf0_substeps']['trace']
    need(set(aux['physical'])==set(hist) and set(endpoint)==set(ex['lf0_physical']),'physical inventory')
    sub={k:difference(v,hist[k]) for k,v in aux['physical'].items()}
    end={k:difference(v,ex['lf0_physical'][k]) for k,v in endpoint.items()}
    successor={k:difference(packet['successor_'+k],ex['lf0_successor_'+k]) for k in ('qpos','qvel')}
    chronology=[]
    for i in range(10):
        chronology.append(dict(substep=i,fields={k:difference(np.asarray(v[i]),hist[k][i])
                         for k,v in aux['physical'].items()}))
    return dict(substeps=sub,endpoint=end,successor=successor,chronology=chronology,
                historical_identity=all(v['bitwise_mismatches']==0 for v in
                    list(sub.values())+list(end.values())+list(successor.values())),
                batch_context_cause_verified=False)

def review(root):
    from . import native_qualification as nq
    root=Path(root).resolve()
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'CPU only')
    need(Path.cwd()==root,'checkout')
    raw={name:read_packet(safe_path(root,name),dict(bytes=n,sha256=h),r.CAP)
         for name,(n,h) in PINS.items()}
    slot=directory(safe_path(root,SLOT))
    actual=set()
    for path in slot.rglob('*'):
        need(not path.is_symlink(),'R2 slot symlink')
        if path.is_file():actual.add(path.relative_to(root).as_posix())
        else:need(path.is_dir(),'R2 slot nonregular')
    need(actual=={k for k in PINS if k.startswith(SLOT+'/')},'R2 slot inventory')
    r.prior_stop_metadata(root)
    seal=nq.exact_json(raw[r.SEAL]);grant=nq.exact_json(raw[r.GRANT])
    git=lambda *a:nq.git(root,*a)
    r.verify_git_edge(git,SOURCE,SEAL,r.SEAL,seal)
    r.verify_git_edge(git,SEAL,GRANT,r.GRANT,grant)
    need(grant==r.grant_body(SEAL,seal),'R2 historical grant')
    stop=nq.exact_json(raw[SLOT+'/stop.json'])
    child=nq.exact_json(raw[SLOT+'/monitor/child_result.json'])
    prefix=r.read_stop_prefix(slot/'controls')
    accounting=reconcile_prefix(stop,child,prefix)
    inputs=b.prepare_inputs(root,None);r.historical_check(inputs)
    meta=nq.exact_json(raw[SLOT+'/setup.json'])
    r.inspect_binding(nq.exact_json(raw[SLOT+'/binding.json']),inputs)
    r.inspect_setup(meta,inputs)
    record=r._decode_control(raw[SLOT+'/controls/00.leaf'])
    endpoint=record.pop('endpoint_physical')
    packet,aux,lineage=b.assemble_control(**record)
    for key in ('qpos','qvel'):
        need(same(packet['start_'+key],inputs['candidates'][4]['.'+key]),'initial '+key)
    d=np.asarray(meta['damping'],np.float32)
    report=read_euler(packet,aux,constraint_rows=96,raw_mass=record['trace']['raw_mass'],
        sparse=False,parents=None,addresses=None,damping=d,eulerdamp_disabled=True,lineage=lineage)
    for k,v in (('qpos',lineage['endpoint_qpos'][7:]),('qvel',lineage['endpoint_qvel'][6:]),('ctrl',packet['target'])):
        need(same(endpoint[k],v),'endpoint view '+k)
    hist=compare_history(packet,aux,lineage,endpoint,inputs['selected_rows'][0])
    try:
        historical_joint_identity(packet,inputs['selected_rows'][0],4,0)
    except ValueError as exc:
        need(str(exc)=='R4 solver witness: historical identity qpos','unexpected strict gate')
    else:raise ValueError('R2 original historical STOP not reproduced')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    physical=[]
    for label,sample in [(str(i),{k:v[i].tolist() for k,v in aux['physical'].items()}) for i in range(10)]+[('endpoint',{k:v.tolist() for k,v in endpoint.items()})]:
        try:physical.append(dict(sample=label,valid=True,max_error=replay_physical_sample(np,sample,inputs['model'],c['limits'])))
        except ValueError as exc:physical.append(dict(sample=label,valid=False,error=str(exc)[:512]))
    parts=r.contact_attribution(packet['trace'],aux['physical'],record['trace']['contact'],
        {k:np.asarray(v,np.int32) for k,v in meta['layout'].items()},inputs['model']['geom_ids'])
    partition=r.velocity_partition(packet['trace'],aux['mass'],parts,d,True)
    dv=report['velocity_increment'][:,6:]
    sub,j=map(int,np.unravel_index(np.abs(dv).argmax(),dv.shape))
    return dict(schema='LF1_R4_R2_STOP_FORENSICS_1',zip_sha256=ZIP_SHA,stop_sha256=STOP_SHA,
        retained_files=len(raw),prior_reservation_consumed=True,accounting=accounting,
        original_stop_reproduced=True,historical=hist,physical_samples=physical,
        euler_residual_max=float(np.abs(report['euler_velocity_residual']).max()),
        constraint_residual_max=float(np.abs(parts['residual']).max()),
        dynamics_residual_max=float(np.abs(report['total_dynamics_residual']).max()),
        partition_residual_max=float(np.abs(partition['residual']).max()),
        peak=dict(substep=sub,joint_index=j,joint=inputs['model']['rows'][j]['name'],dv=float(dv[sub,j]),
             parts={k:float(v[sub,j+6]) for k,v in partition['delta'].items()},
             residual=float(partition['residual'][sub,j+6])),
        warning_origin_verified=False,causal_attribution_verified=False,
        scientific_acceptance=False,runtime_authorized=False,production_authorized=False)

if __name__=='__main__':
    print('R4_R2_STOP_FORENSICS '+b.canon(review(Path.cwd())).decode(),flush=True)
