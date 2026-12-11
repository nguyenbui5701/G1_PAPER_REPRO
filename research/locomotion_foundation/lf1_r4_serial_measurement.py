"""Held serial-context measurement and observed solver residual attribution.

No native loader/dispatch, no scientific acceptance, no historical gate waiver.
The R2 runtime and its consumed reservation remain untouched.
"""
import os
from pathlib import Path
import numpy as np
from . import lf1_r4_diagnostic_binding as b, lf1_r4_diagnostic_runtime as r
from . import lf1_r4_r2_stop_forensics as old
from .lf1_r4_solver_witness import need, array, same, STEPS, DT
from .lf1_r4_euler_attribution import read_euler
from .qualification_reader import replay_physical_sample
from .lf1_r3_archive import safe_path
from .lf1_p1_chain import read_packet

FORENSICS_LOG_SHA='ba4302f8299d3b2ef52585b92494fdde11565d7947a9e240be9aaea65a12b391'
FORENSICS_REPORT_SHA='151a8a5a17d365f98eb32fd89ade6a34e5181a74895cc655e824380fb3daf75c'


def residual_census(trace,mass):
    """Signed observed force balance, with smooth and constraint terms separate.

    No residual threshold or counterfactual: capped solver convergence, internal
    solver context, and causal mechanism are not certified by these arrays.
    """
    m=array(mass,(STEPS,35,35),'mass').astype(np.float64)
    need(np.array_equal(m,m.transpose(0,2,1)),'mass symmetry')
    np.linalg.cholesky(m)
    a,s,fs,fc,pre,post=(array(trace[k],(STEPS,35),k).astype(np.float64)
        for k in ('qacc','qacc_smooth','qfrc_smooth','qfrc_constraint','pre_qvel','post_qvel'))
    mv=lambda x:np.einsum('kij,kj->ki',m,x)
    smooth=mv(s)-fs
    correction=mv(a-s)-fc
    total=mv(a)-fs-fc
    force_reference=np.linalg.solve(m,(fs+fc)[...,None])[...,0]
    euler=post-pre-DT*a
    balance_velocity=DT*(a-force_reference)
    unexplained=post-pre-DT*force_reference
    values=(smooth,correction,total,euler,balance_velocity,unexplained)
    need(all(np.isfinite(x).all() for x in values),'finite residual attribution')
    peak=lambda x:dict(index=list(map(int,np.unravel_index(np.abs(x).argmax(),x.shape))),
                       signed=float(x.flat[np.abs(x).argmax()]),max_abs=float(np.abs(x).max()))
    i,j=map(int,np.unravel_index(np.abs(total).argmax(),total.shape))
    rows=[]
    for k in range(STEPS):
        norm=float(np.linalg.norm(fs[k]+fc[k]))
        rows.append(dict(substep=k,smooth=peak(smooth[k]),constraint_correction=peak(correction[k]),
            total=peak(total[k]),euler=peak(euler[k]),velocity_balance=peak(balance_velocity[k]),
            unexplained_velocity=peak(unexplained[k]),force_rhs_norm=norm,
            force_residual_norm=float(np.linalg.norm(total[k])),
            relative_force_residual=float(np.linalg.norm(total[k])/norm) if norm>0 else None))
    return dict(rows=rows,smooth=peak(smooth),constraint_correction=peak(correction),total=peak(total),
        euler=peak(euler),velocity_balance=peak(balance_velocity),unexplained_velocity=peak(unexplained),
        force_decomposition_roundoff=peak(total-smooth-correction),
        velocity_decomposition_roundoff=peak(unexplained-euler-balance_velocity),
        peak_force_terms=dict(substep=i,dof=j,mass_qacc=float(mv(a)[i,j]),
            smooth_force=float(fs[i,j]),constraint_force=float(fc[i,j])),
        residual_threshold_applied=False,solver_convergence_verified=False,
        causal_attribution_verified=False)


def historical_census(packet,aux,lineage,endpoint,row,lane,tick):
    """Independent reference comparison; exact targets remain mandatory."""
    need((lane,tick) in b.ROWS and (row['lane'],row['index'])==(lane,tick),'historical row')
    ex=row['extras']
    need(type(ex['lf0_episode']) is int and ex['lf0_episode']==0
         and type(ex['lf0_tick']) is int and ex['lf0_tick']==tick
         and ex['lf0_closed'] is False and packet['closed'] is False,'historical lifecycle')
    need(old.difference(packet['target'],ex['lf0_target'])['bitwise_mismatches']==0,'target identity')
    hist=ex['lf0_substeps']['trace']
    need(set(aux['physical'])==set(hist) and set(endpoint)==set(ex['lf0_physical']),'physical inventory')
    sub={k:old.difference(v,hist[k]) for k,v in aux['physical'].items()}
    end={k:old.difference(v,ex['lf0_physical'][k]) for k,v in endpoint.items()}
    successor={k:old.difference(packet['successor_'+k],ex['lf0_successor_'+k]) for k in ('qpos','qvel')}
    first=None
    for i in range(STEPS):
        fields=[k for k,v in aux['physical'].items()
                if old.difference(np.asarray(v[i]),hist[k][i])['bitwise_mismatches']]
        if fields:
            first=dict(substep=i,fields=sorted(fields));break
    exact=all(v['bitwise_mismatches']==0 for v in list(sub.values())+list(end.values())+list(successor.values()))
    return dict(substeps=sub,endpoint=end,successor=successor,first_divergence=first,
        historical_identity=exact,historical_gate='PASS' if exact else 'FAIL',
        batch_context_parity_verified=False,batch_context_cause_verified=False)


def serial_measurement(record,row,lane,tick,expected_start,model,limits,metadata):
    """Held separate reader: own chronology is exact, historical status separate.

    Measurement reconstruction is not physical safety, convergence or historical
    equivalence. Never call this to authorize a worker or reclassify R2 END.
    """
    record=dict(record)
    endpoint=record.pop('endpoint_physical')
    packet,aux,lineage=b.assemble_control(**record)
    for k in ('qpos','qvel'):
        need(same(packet['start_'+k],array(expected_start[k],packet['start_'+k].shape,'expected carry '+k)),
             'serial carry '+k)
    need(type(metadata['disableflags']) is int and metadata['disableflags']==model['disableflags']==b.R15_DISABLEFLAGS
         and type(metadata['eulerdamp_bit']) is int and metadata['eulerdamp_bit']==b.EULERDAMP_BIT,'compiled flag witness')
    d=array(np.asarray(metadata['damping'],np.float32),(35,),'damping')
    need(np.array_equal(d,np.asarray((0.,)*6+b.DAMPING,np.float32)),'compiled damping')
    ev=read_euler(packet,aux,constraint_rows=96,raw_mass=record['trace']['raw_mass'],
        sparse=False,parents=None,addresses=None,damping=d,eulerdamp_disabled=True,lineage=lineage)
    for k,v in (('qpos',lineage['endpoint_qpos'][7:]),('qvel',lineage['endpoint_qvel'][6:]),('ctrl',packet['target'])):
        need(same(endpoint[k],v),'endpoint view '+k)
    physical=[{k:v[i].tolist() for k,v in aux['physical'].items()} for i in range(STEPS)]
    physical.append({k:v.tolist() for k,v in endpoint.items()})
    errors=[float(replay_physical_sample(np,p,model,limits)) for p in physical]
    need(len(errors)==11 and np.isfinite(errors).all(),'physical reconstruction')
    parts=r.contact_attribution(packet['trace'],aux['physical'],record['trace']['contact'],
        {k:np.asarray(v,np.int32) for k,v in metadata['layout'].items()},model['geom_ids'])
    hist=historical_census(packet,aux,lineage,endpoint,row,lane,tick)
    residual=residual_census(packet['trace'],aux['mass'])
    excess={}
    for name in ('ctrl_excess','joint_excess','requested_force_excess','applied_force_excess',
                 'joint_applied_excess','transmission_force_excess'):
        x=array(aux['physical'][name],(STEPS,29),name)
        y=array(endpoint[name],(29,),name)
        need(np.all(x>=0) and np.all(y>=0),'negative excess '+name)
        excess[name]=dict(substep_positive=int(np.count_nonzero(x>0)),endpoint_positive=int(np.count_nonzero(y>0)),
                          max_abs=float(max(x.max(),y.max())))
    return dict(lane=lane,tick=tick,serial_measurement_valid=True,physical_reconstruction_samples=len(errors),
        physical_reconstruction_max=max(errors),historical=hist,residual=residual,
        contact_force_residual_max=float(np.abs(parts['residual']).max()),
        observed_excess=excess,physical_safety_qualified=False,solver_convergence_verified=False,
        exact_replay_verified=False,scientific_acceptance=False,runtime_authorized=False,
        production_authorized=False)


def review(root):
    from . import native_qualification as nq
    root=Path(root).resolve()
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ and root==Path.cwd(),'CPU only')
    accepted=old.review(root)
    need(b.sha(b.canon(accepted))==FORENSICS_REPORT_SHA,'actual prior forensic report identity')
    raw=read_packet(safe_path(root,old.SLOT+'/controls/00.leaf'),
        dict(bytes=old.PINS[old.SLOT+'/controls/00.leaf'][0],sha256=old.PINS[old.SLOT+'/controls/00.leaf'][1]),r.CAP)
    meta=nq.exact_json(read_packet(safe_path(root,old.SLOT+'/setup.json'),
        dict(bytes=old.PINS[old.SLOT+'/setup.json'][0],sha256=old.PINS[old.SLOT+'/setup.json'][1]),r.CAP))
    inputs=b.prepare_inputs(root,None);r.historical_check(inputs);r.inspect_setup(meta,inputs)
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    report=serial_measurement(r._decode_control(raw),inputs['selected_rows'][0],4,0,
         {k:inputs['candidates'][4]['.'+k] for k in ('qpos','qvel')},inputs['model'],c['limits'],meta)
    need(report['historical']['historical_gate']=='FAIL' and report['historical']['first_divergence']['substep']==1,
         'original mismatch retained')
    need(report['historical']['substeps']==accepted['historical']['substeps']
         and report['historical']['endpoint']==accepted['historical']['endpoint']
         and report['historical']['successor']==accepted['historical']['successor'],'independent census identity')
    return dict(schema='LF1_R4_SERIAL_MEASUREMENT_HELD_1',prior_log_sha256=FORENSICS_LOG_SHA,
        prior_report_sha256=FORENSICS_REPORT_SHA,prior_stop_preserved=True,actual_completion=None,
        retry_allowed=False,report=report,warning_origin_verified=False,runtime_authorized=False,
        production_authorized=False)

if __name__=='__main__':
    print('R4_SERIAL_MEASUREMENT_HELD '+b.canon(review(Path.cwd())).decode(),flush=True)
