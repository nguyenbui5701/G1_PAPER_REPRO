"""Held LF1 R4 replay preparation. No native loader, authority or dispatch."""
import hashlib
import json
import numpy as np
from .lf1_r4_solver_witness import SCHEMA2, STEPS, need, same, array
from .lf1_r4_euler_attribution import PREFIXES, verify_plan, read_euler, historical_joint_identity
from .lf1_r4_lineage import inventory, compare_template_leaves

LANE_DIGESTS = {
    4: '6007bea0ba0dd0a832db6c603bd9bcacccc9edf84afe2845d2197d40650ff1f8',
    5: '3f71b09203f73bc4f511c2b34f54b85b5eb72b8fe40e654e57a98e54d847bde6',
    7: '0d42414613332be6db6efc427d9a2bd2241fdb40f66a7b9838b485f97e1979e0',
}
R15_BLOBS = {
    'model_binding.py': '206b4e4b7a01966b4a00918a4fd63c6135a84943',
    'native_binding.py': '828562c2e20e66f6ad9b57302658d86cb76801a7',
    'source_projection.py': 'c7de1c795476f56bfcf24a6da45ae6dd66ca1e47',
    'source_inventory.py': '95b56fe53515a98a59c111b17b75139e7b5c79b2',
    'reset_geometry.py': 'c516668172734eb360d61847c7f972201b06fd6c',
    'foundation_contract.py': '386ee2fd9d6821cef4bdade7b2f4dfd9fbc7fff8',
    'fullstate.py': '0e047719c26594f518875731ddba2306ecff275a',
}
DAMPING = (2.,2.,2.,2.,1.,.2,2.,2.,2.,2.,1.,.2,2.,2.,2.,2.,2.,2.,2.,.2,.2,.2,2.,2.,2.,2.,.2,.2,.2)
ROWS = tuple((lane,tick) for lane,count in PREFIXES for tick in range(count))
# Pinned MuJoCo 3.2.7 mjmodel.h: mjDSBL_EULERDAMP = 1<<14.
EULERDAMP_BIT = 1 << 14
R15_DISABLEFLAGS = 16384


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def lane_digest(leaves):
    return sha(canon({k:sha(v.tobytes(order='C')) for k,v in leaves.items()}))


def bind_sources(directory,*,crb_binding=False):
    """Historical pins remain strict; only explicit CRB scope admits its reviewed blob."""
    from pathlib import Path
    from .lf1_r4_solver_exit_witness import CRB_ADAPTER_BLOB
    need(type(crb_binding) is bool,'R15 source binding scope')
    for name, expected in R15_BLOBS.items():
        if crb_binding and name=='model_binding.py':expected=CRB_ADAPTER_BLOB
        p = Path(directory)/name
        need(p.is_file() and not p.is_symlink() and p.stat().st_size <= 1048576, 'R15 source '+name)
        raw=p.read_bytes()
        actual=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        need(actual==expected,'R15 source digest '+name)
    return dict(source_blobs=len(R15_BLOBS), effective_adapters_verified=False)


def prepare_inputs(root, archive=None,*,crb_binding=False):
    """New offline binding: exact R15 identity and unbatched N1 Data reference.

    Does not reconstruct physics or claim axis-0/static auxiliary parity.
    """
    import os
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'offline only')
    return _historical_inputs(root,archive,crb_binding=crb_binding)


def _historical_inputs(root, archive=None,*,crb_binding=False):
    """Read the same receipts in the CPU reviewer and the held child."""
    from pathlib import Path
    from .lf1_r4_r15_raw_research import source_reader, PRODUCER_SHA, CAP, SNAPCAP, CONTRACT_SHA, f32_json
    from .model_binding import collision_source_witness, solver_source_witness, spatial_force_source_witness
    from .qualification_reader import replay_target
    from .lf1_r3_archive import safe_path
    from .fullstate import decode_leaf_packet
    root=Path(root).resolve()
    contract_raw=safe_path(root,'docs/research_rules/LF0_NATIVE_CONTRACT.json').read_bytes()
    need(sha(contract_raw)==CONTRACT_SHA,'frozen contract')
    contract=json.loads(contract_raw)
    directory=root/'research/locomotion_foundation'
    bind_sources(directory,crb_binding=crb_binding)
    plan=verify_plan((directory/'lf1_r4_historical_plan.json').read_bytes())
    with source_reader(root,archive) as get:
        raw=get('producer.json',CAP); need(sha(raw)==PRODUCER_SHA,'R15 producer')
        p=json.loads(raw); need(p['optimizer_updates']==p['committed_training_transitions']==0,'R15 zero SGD')
        def member(name,cap):
            receipt=p['artifacts'][name];size=receipt['bytes']
            need(type(size) is int and 0<size<=cap,'artifact cap '+name)
            if name in plan['artifacts']:need(receipt==plan['artifacts'][name],'plan receipt '+name)
            raw=get(name,size);need(dict(bytes=len(raw),sha256=sha(raw))==receipt,'artifact identity '+name)
            return raw
        model=json.loads(member('model.json',CAP)); identity=json.loads(member('identity.json',CAP))
        need(model['disableflags']==16384 and tuple(r['damping'] for r in model['rows'])==DAMPING,'historical damping')
        need(identity['collision_adapter']['mode']=='LF0_CPU_PLANE_BOX_ZERO_MARGIN_V1'
             and identity['solver_adapter']['mode']=='LF0_CPU_STYLE_NEWTON_SEARCH_V1'
             and identity['model_copy']['match'] is True,'historical adapter/model receipt')
        need(identity['spatial_force_adapter']['mode']=='LF0_ORDERED_RNE_FORCE_V1','historical spatial receipt')
        source_receipts={k:f(root,contract) for k,f in (('collision_adapter',collision_source_witness),
            ('solver_adapter',solver_source_witness),('spatial_force_adapter',spatial_force_source_witness))}
        for key, receipt in source_receipts.items():
            need(all(k in identity[key] and canon(v)==canon(identity[key][k]) for k,v in receipt.items()),'adapter source receipt '+key)
        header, ref=decode_leaf_packet(np,member('N1_00_start.leaf',SNAPCAP))
        candidates=inventory(member('N4_initial.leaf',SNAPCAP),decode_leaf_packet)
        for lane,leaves in candidates.items():
            need(lane_digest(leaves)==LANE_DIGESTS[lane],'lane digest')
            # N1 and N4 are different states. Shape/path check only; no value substitution.
            check_reference_schema(leaves,ref)
        rows=json.loads(member('N4_rollout.json',CAP));need(type(rows) is list and len(rows)==512,'historical rows')
        _,behavior=decode_leaf_packet(np,member('N4_behavior.leaf',CAP))
        selected=[]
        for lane,tick in ROWS:
            row=rows[lane*32+tick];ex=row['extras']
            need((row['lane'],row['index'])==(lane,tick) and ex['lf0_episode']==0 and ex['lf0_tick']==tick
                 and ex['lf0_closed'] is False,'selected historical lifecycle')
            for name,value,shape in (('obs',row['observation']['state'],(103,)),('raw',row['policy_extras']['raw_action'],(29,)),('action',row['action'],(29,)),('delivered',row['policy_extras']['log_prob'],())):
                a=f32_json(np,value,shape);b=behavior["['"+name+"']"][lane,tick]
                need(isinstance(b,np.ndarray) or isinstance(b,np.float32),'behavior leaf')
                need(same(a,np.asarray(b)),'selected behavior identity '+name)
            replay_target(np,row['action'],ex['lf0_target'],model,contract['limits'])
            selected.append(row)
        return dict(plan=plan,model=model,identity=identity,reference_header=header,reference_leaves=ref,
                    candidates=candidates,selected_rows=selected,batch_context=batch_context_audit(rows),source_receipts=source_receipts,receipts={k:p['artifacts'][k] for k in ('identity.json','N1_00_start.leaf')})


def batch_context_audit(rows):
    """Offline R15 full-cohort lifecycle census, never a new runtime budget."""
    need(type(rows) is list and len(rows)==16*32,'N4 full cohort coverage')
    closed_by_tick=[[] for _ in range(32)]
    for lane in range(16):
        episode=tick=0
        for control in range(32):
            row=rows[lane*32+control]
            need(type(row['lane']) is int and type(row['index']) is int
                 and (row['lane'],row['index'])==(lane,control),'N4 cohort row order')
            ex=row['extras']
            need(type(ex['lf0_episode']) is int and type(ex['lf0_tick']) is int
                 and (ex['lf0_episode'],ex['lf0_tick'])==(episode,tick),'N4 cohort lifecycle')
            closed=ex['lf0_closed']
            need(type(closed) is bool,'N4 cohort closure type')
            if closed:
                closed_by_tick[control].append(lane)
                episode+=1;tick=0
            else:tick+=1
            need(type(ex['lf0_successor_episode']) is int and type(ex['lf0_successor_tick']) is int
                 and (ex['lf0_successor_episode'],ex['lf0_successor_tick'])==(episode,tick),
                 'N4 cohort successor lifecycle')
    horizon=max(tick for _,tick in ROWS)+1
    prior=sum(len(x) for x in closed_by_tick[:horizon-1])
    through=sum(len(x) for x in closed_by_tick[:horizon])
    first=next((i for i,x in enumerate(closed_by_tick) if x),None)
    return dict(schema='LF1_R4_BATCH_CONTEXT_OFFLINE_1',lanes=16,archived_controls=512,
                target_horizon=horizon,selected_controls=len(ROWS),
                closed_lanes_by_tick=closed_by_tick,first_closure_tick=first,
                original_fresh_resets_total=sum(map(len,closed_by_tick)),
                fresh_resets_before_last_selected_tick=prior,
                fresh_resets_through_last_selected_tick=through,
                reset_free_full_cohort_prefix_possible=prior==0,
                hypothetical_batch_lane_controls=16*horizon,
                hypothetical_batch_integrations=16*horizon*STEPS,
                hypothetical_batch_forwards=16*horizon*(STEPS+1),
                hypothetical_counts_exclude_reset_forwards=True,
                serial_budget_unchanged=True,batch_context_parity_verified=False,
                runtime_authorized=False,production_authorized=False)


def check_reference_schema(candidate, reference):
    need(set(candidate)==set(reference) and len(candidate)==122,'unbatched reference paths')
    exceptions=[]
    for k,a in candidate.items():
        b=reference[k]
        need(a.shape==b.shape,'unbatched reference shape '+k)
        if a.dtype!=b.dtype:
            # Previously observed N2 metadata boundary only; no candidate cast.
            need(k=='.efc_type' and a.dtype==np.int32 and b.dtype==np.int64
                 and np.array_equal(b,b.astype(np.int32)) and np.array_equal(a,b),'reference dtype '+k)
            exceptions.append(k)
    return exceptions


def bind_template(candidate, reference, historical_structure, template_structure, template_leaves):
    """Pre-unflatten gate; caller must obtain real template and separate authority."""
    need(type(historical_structure) is str and len(historical_structure)==64
         and template_structure==historical_structure,'unbatched static tree identity')
    check_reference_schema(candidate,reference)
    need(set(template_leaves)==set(candidate),'template paths')
    # Actual template can carry the historical int64 efc_type; use the exact
    # archived N4 int32 values when unflattening, not a lossy cast.
    check_reference_schema(candidate,template_leaves)
    return dict(template_schema_match=True, native_template_verified=False,
                fullstate_restored=False, runtime_authorized=False)


def compare_restored(candidate, restored):
    """Verify every transferred dynamic leaf, no dtype coercion or reset."""
    compare_template_leaves(candidate,restored)
    for k,a in candidate.items():
        need(a.tobytes(order='C')==restored[k].tobytes(order='C'),'restored bytes '+k)
    return dict(dynamic_leaf_identity=True, static_aux_identity_verified=False,
                axis0_semantics_verified=False, fullstate_restored=False, runtime_authorized=False)


def restore_candidate(tree_util, device_put, synchronize, template, candidate, reference, historical_structure):
    """Held typed reconstruction primitive, no model setup or physics calls.

    Call only inside a separately authorized worker. The supplied template
    must come from the exact compiled model, not a reset or qpos-only state.
    """
    pairs,structure=tree_util.tree_flatten_with_path(template)
    names=[tree_util.keystr(path) for path,_ in pairs]
    need(len(names)==len(set(names)),'template duplicate paths')
    template_leaves={k:np.asarray(v) for k,(_,v) in zip(names,pairs)}
    digest=sha(str(structure).encode())
    bind_template(candidate,reference,historical_structure,digest,template_leaves)
    restored=tree_util.tree_unflatten(structure,[candidate[k].copy() for k in names])
    restored=synchronize(device_put(restored))
    pairs2,structure2=tree_util.tree_flatten_with_path(restored)
    names2=[tree_util.keystr(path) for path,_ in pairs2]
    need(names2==names and sha(str(structure2).encode())==digest,'restored tree identity')
    report=compare_restored(candidate,{k:np.asarray(v) for k,(_,v) in zip(names2,pairs2)})
    report['template_structure_match']=True
    return restored,report


def compare_effective_binding(historical, actual):
    """Exact supplied receipts, not proof that runtime callables were installed."""
    for k in ('config_sha256','projection_sha256','reset_projection','model_copy',
              'collision_adapter','solver_adapter','spatial_force_adapter'):
        need(k in historical and k in actual and canon(historical[k])==canon(actual[k]),'effective receipt '+k)
    return dict(receipt_identity=True, effective_adapters_verified=False, runtime_authorized=False)


def assemble_control(trace, start_qpos, start_qvel, integrated_qpos, integrated_qvel,
                     endpoint_qpos, endpoint_qvel, target):
    """Assemble host packet after one already-executed control. No physics here."""
    need(set(trace)=={'trace','input_qpos','input_qvel','mass','physical','raw_mass','contact'},'capture inventory')
    packet=dict(schema=SCHEMA2,closed=False,start_qpos=start_qpos,start_qvel=start_qvel,
                target=target,terminal_qpos=integrated_qpos,terminal_qvel=integrated_qvel,
                successor_qpos=integrated_qpos,successor_qvel=integrated_qvel,trace=trace['trace'])
    aux={k:trace[k] for k in ('input_qpos','input_qvel','mass','physical')}
    lineage=dict(input_qpos=aux['input_qpos'],input_qvel=aux['input_qvel'],
                 endpoint_qpos=endpoint_qpos,endpoint_qvel=endpoint_qvel)
    return packet,aux,lineage


def exact_physical(actual, historical):
    """Exact historical raw physical fields, typed values and signed FP32 zero."""
    need(set(actual)==set(historical),'historical physical fields')
    for k,a in actual.items():
        need(isinstance(a,np.ndarray) and np.isfinite(a).all(),'physical array '+k)
        b=np.asarray(historical[k]); need(a.shape==b.shape,'physical shape '+k)
        if a.dtype==np.float32:
            need(b.dtype.kind in 'fiu' and np.isfinite(b).all(),'physical float '+k)
            with np.errstate(over='raise',invalid='raise'): c=b.astype(np.float32)
            need(np.array_equal(b.astype(np.float64),c.astype(np.float64)) and same(a,c),'physical value '+k)
        elif a.dtype.kind in 'biu':
            need(b.dtype.kind==a.dtype.kind or (a.dtype.kind in 'iu' and b.dtype.kind in 'iu'),'physical type '+k)
            need(np.array_equal(a,b),'physical integer/bool '+k)
        else:raise ValueError('physical dtype '+k)


def read_control(packet, auxiliary, lineage, raw_mass, endpoint_physical, historical,
                 lane, tick, damping, disableflags, eulerdamp_bit, model, limits, physical_reader):
    """Independent reader composition, no new tolerances or runtime grant."""
    need(type(disableflags) is int and disableflags==R15_DISABLEFLAGS
         and type(eulerdamp_bit) is int and eulerdamp_bit==EULERDAMP_BIT,'compiled flag witness')
    d=array(damping,(35,),'damping')
    need(np.array_equal(d,np.asarray((0.,)*6+DAMPING,np.float32)),'compiled damping')
    r=read_euler(packet,auxiliary,constraint_rows=96,raw_mass=raw_mass,sparse=False,parents=None,addresses=None,
                 damping=d,eulerdamp_disabled=bool(disableflags&eulerdamp_bit),lineage=lineage)
    historical_joint_identity(packet,historical,lane,tick)
    ex=historical['extras'];p=auxiliary['physical'];exact_physical(p,ex['lf0_substeps']['trace'])
    exact_physical(endpoint_physical,ex['lf0_physical'])
    for k,v in (('qpos',lineage['endpoint_qpos'][7:]),('qvel',lineage['endpoint_qvel'][6:]),('ctrl',packet['target'])):
        need(same(endpoint_physical[k],v),'endpoint view '+k)
    peak=max(physical_reader(np,{k:v[i].tolist() for k,v in p.items()},model,limits) for i in range(STEPS))
    peak=max(peak,physical_reader(np,{k:v.tolist() for k,v in endpoint_physical.items()},model,limits))
    r.update(historical_physical_identity=True, physical_reconstruction_max_abs=peak,
             batch_context_parity_verified=False, exact_replay_verified=False, runtime_authorized=False)
    return r


class HeldLedger:
    """Reservation/completion semantics for the fixed replay order; no dispatch.

    Each reservation conservatively charges the entire control before native
    dispatch. A missing completion is a STOP, not unused/reusable capacity.
    The enclosing authorized supervisor must persist and fsync events itself.
    """
    def __init__(self):
        self.reserved=0; self.completed=0; self.pending=None; self.stopped=False
    def begin(self,lane,tick):
        need(type(lane) is int and type(tick) is int,'reservation type')
        need(not self.stopped and self.pending is None and self.reserved<len(ROWS)
             and ROWS[self.reserved]==(lane,tick),'diagnostic reservation')
        self.reserved+=1;self.pending=(lane,tick)
        return self.receipt()
    def end(self,lane,tick):
        need(type(lane) is int and type(tick) is int,'completion type')
        need(not self.stopped and self.pending==(lane,tick),'diagnostic completion')
        self.completed+=1;self.pending=None
        return self.receipt()
    def stop(self):
        self.stopped=True;return self.receipt()
    def receipt(self):
        return dict(reserved_controls=self.reserved,completed_controls=self.completed,
                    reserved_integrations=10*self.reserved,reserved_forwards=11*self.reserved,
                    completed_integrations=10*self.completed,completed_forwards=11*self.completed,
                    pending=self.pending,stopped=self.stopped,ledger_coverage_complete=self.completed==49 and self.pending is None and not self.stopped,
                    runtime_authorized=False)
