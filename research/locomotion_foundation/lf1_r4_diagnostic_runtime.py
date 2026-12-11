"""R4 serial replay. Separate exact static seal and Owner grant required."""
import os
import json
import sys
import warnings
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from . import lf1_r4_diagnostic_binding as b
from .lf1_r4_solver_witness import need, array, same, STEPS, DT
from .lf1_r4_euler_attribution import held_scan, PLAN_SHA, SOURCE_PINS
from .lf1_p1_chain import directory, write_packet, read_packet, MANIFEST_CAP
from .lf1_r4_r15_raw_research import CONTRACT_SHA, f32_json

MODEL_COPY = '54a496307648e85adef6f696f28fe597aec388c168d5d07667c8860d86b6ff6d'
ADAPTERS = '9ea76837356a8264c51fd7687b8e76afaef1bf0540e9aedf85e271884cc43626'
TREE = '44354f58fc9661fb6a60155d5600a9a1ae2ba0aee4c84ff9fd8e5a2778ff5151'
PRIOR_SLOT = 'm463_runs/lf1_r4_historical_'+PLAN_SHA
PRIOR_CAPTURE = 'm463_runs/lf1_r4_native_capture_037309cb4ae3_ABfejCSK'
PRIOR_STATIC = 'm463_runs/lf1_r4_diagnostic_static_ad95a6e88d1b_HMTP8ROE'
PRIOR_STOP_SHA = 'c189598d9cefc374ffa3a90f85ebf7bdd8bedffc719890d441aa029ebcee3729'
PRIOR_CAPTURE_SHA = '851156521edec8e045d64f9f133eab7e5a0d568c57878fab92194795d60470fe'
SLOT = 'lf1_r4_historical_r2_'+PRIOR_STOP_SHA
CAP = 268435456
BATCH_CENSUS_SHA = '46a6fbb0caf4cfe039af77f0cba6574edf95c87044791d422883f9b11fa88fc3'
BATCH_CENSUS_LOG_SHA = '803a40bd940d65e514068385974a1fa33b26e569136a4ab1b2d84f0db2f36c43'
ACCEPTED_SERIAL_LOG_SHA = '66cf8eda4088cb9d41e3101d935d8ead4bd4a2b2a9df69a978e9797cc44a8c0f'
ACCEPTED_PROPOSAL_SHA = 'eeb49ce4641da1224043bf0a41a3547fe9cfe256afb3aa42a2b6faa53203e7b9'
SEAL = 'docs/research_rules/LF1_R4_DIAGNOSTIC_R2_STATIC_SEAL.json'
GRANT = 'docs/research_rules/LF1_R4_DIAGNOSTIC_R2_OWNER_ONCE.json'
STATIC_PREFIX = 'lf1_r4_diagnostic_static_'
IDENTITY_FIELDS = ('config','config_sha256','projection_sha256','reset_projection',
                   'model_copy','collision_adapter','solver_adapter','spatial_force_adapter')


# Exact 21 retained files from the verified consumed R1 capture.
PRIOR_FILES = {
    'docs/research_rules/LF1_R4_DIAGNOSTIC_OWNER_ONCE.json':(609,'b07eca947f61f3b56d9ba68c95bac3df4f75a8711a7c2b27504c440620758ebd'),
    'docs/research_rules/LF1_R4_DIAGNOSTIC_STATIC_SEAL.json':(906,'60864e702ef2bbb6d8f0bdb429849da940a33d95416bfad6a62bfba0bafd10a0'),
    PRIOR_CAPTURE+'/gpu_uuid.txt':(40,'bdb407eb93277aba6149089dceec9faf2c26d0eb9a6a604ecd93969baf3422ee'),
    PRIOR_CAPTURE+'/independent_review.txt':(203,'57d482fa70f5da971562c9fcb7cb98331ac87c6d41daa37e7b2974acf369632f'),
    PRIOR_CAPTURE+'/outer.log':(20818,'aba3ff3b569a7c1294cae3a0f1730cc1fc4120928969d9f2f1dbbeca817b9303'),
    PRIOR_CAPTURE+'/outer.receipt.txt':(418,'0cfb4e180a4131e3f9dbd212d0d1dd67449f6c1894407f05e6d20e138359cd53'),
    PRIOR_CAPTURE+'/quiescent.txt':(106,'58ca91bbd98ff6f8c73a13f0d9528a2d2acc15589400d9150870e21e9f26e596'),
    PRIOR_CAPTURE+'/supervisor.log':(302,'2d77741daa4c1a65e386cdc06d647e4d016ffbce095bc44b7b127eb50e20dcb1'),
    PRIOR_CAPTURE+'/supervisor_status.txt':(4,'f4a8ae8e74ddfb896a256de4e3099911dcaa6a9302591713898069b0bcd6e3d7'),
    PRIOR_SLOT+'/binding.json':(32214,'0518619bde99a16696387ef7bd85d0032266ef20531f764b1fb4def8a8874a02'),
    PRIOR_SLOT+'/claim.json':(1809,'43146cb2875cf12f930659547b31f4359fbb20763833ad9829def3c29d96bccd'),
    PRIOR_SLOT+'/model.begin':(86,'814bb002ae46eab0966573b62d92dd237d59ddce91bb4f1f326970bfed673694'),
    PRIOR_SLOT+'/monitor/child_result.json':(433,'a2243449524c0d08dfd6c162b5116c40bc89fb83f14db98a2412a54ac339863a'),
    PRIOR_SLOT+'/monitor/dispatch.json':(162,'7d60d76169a20dbe8a5ef06434ce03c7802f97fe8da44e03283fd6b507750ef5'),
    PRIOR_SLOT+'/monitor/resource.jsonl':(250,'71835edd56ae205166364874eb14d084926bb13b06fa522596afea1260bfe95f'),
    PRIOR_SLOT+'/monitor/worker.log':(1724,'9ea42eb4c567011b13a874da4adf12752e2d600013bb53d07acbecd724f823ed'),
    PRIOR_SLOT+'/setup.begin':(44,'38d858c4927339c6e9851299e61322b845c6b3f0da41289fb90b5ce573c78b61'),
    PRIOR_SLOT+'/stop.json':(1182,PRIOR_STOP_SHA),
    PRIOR_SLOT+'/worker_once.json':(93,'d5297c0debca241a8f7516d25ed78b1b279dd3508a88a863699d5b051ad6db0a'),
    PRIOR_STATIC+'/seal_candidate.json':(906,'60864e702ef2bbb6d8f0bdb429849da940a33d95416bfad6a62bfba0bafd10a0'),
    PRIOR_STATIC+'/static.log':(85823,'8a89254630610400d6ff8d136daa7b43edcd9ed292914d224c08aba853939fdf'),
}


def prior_stop_metadata(root):
    """Preserve consumed reservation and classify only exact prior JSON bytes."""
    from .lf1_r3_archive import safe_path
    root=Path(root).resolve()
    slot=directory(safe_path(root,PRIOR_SLOT))
    expected={k for k in PRIOR_FILES if k.startswith(PRIOR_SLOT+'/')}
    actual=set()
    for path in slot.rglob('*'):
        need(not path.is_symlink(),'prior STOP symlink')
        if path.is_file():actual.add(path.relative_to(root).as_posix())
        else:need(path.is_dir(),'prior STOP nonregular')
    need(actual==expected,'prior STOP reservation inventory drift')
    extra={}
    for name,(size,digest) in sorted(PRIOR_FILES.items()):
        raw=read_packet(safe_path(root,name),dict(bytes=size,sha256=digest),MANIFEST_CAP)
        if name.endswith('.json'):extra[name]=raw
    return extra


def prior_stop_receipt():
    return dict(files=21,metadata=9,prior_stop_sha256=PRIOR_STOP_SHA,
                prior_capture_sha256=PRIOR_CAPTURE_SHA,reservation_consumed=True,
                retry_allowed=False,runtime_authorized=False)


def typed_readback_receipt():
    return dict(lanes=list(b.LANE_DIGESTS),leaves=366,
                lane_digests={str(k):v for k,v in b.LANE_DIGESTS.items()},
                dynamic_leaf_identity=True,solver_niter_scalar=True,
                actual_mjx_template_verified=False,runtime_authorized=False)


def serial_scope(census):
    """Bind the actual accepted census, not a permission or full-batch replay."""
    need(b.sha(b.canon(census))==BATCH_CENSUS_SHA,'historical batch census drift')
    return dict(execution_context='SERIAL_JIT_ARCHIVED_TARGETS',original_batch_size=16,
                diagnostic_batch_size=1,historical_census_sha256=BATCH_CENSUS_SHA,
                historical_census_log_sha256=BATCH_CENSUS_LOG_SHA,
                historical_closures=[[12,5],[5,14]],
                full_batch_replay_authorized=False,batch_context_parity_verified=False,
                diagnostic_only=True,scientific_acceptance=False,runtime_authorized=False)


def proposal():
    from .lf1_p0 import budget
    return dict(schema='LF1_R4_PREFIX_DIAGNOSTIC_HELD_3',contract=CONTRACT_SHA,
                prior_stop_sha256=PRIOR_STOP_SHA,prior_capture_sha256=PRIOR_CAPTURE_SHA,
                prior_reservation_consumed=True,
                execution_context='SERIAL_JIT_ARCHIVED_TARGETS',historical_census_sha256=BATCH_CENSUS_SHA,
                historical_census_log_sha256=BATCH_CENSUS_LOG_SHA,batch_context_parity_verified=False,
                full_batch_replay_authorized=False,diagnostic_only=True,
                resources=budget(1)['resources'],loader_sha256=b.sha(_loader_source().encode()),
                plan=PLAN_SHA,model_copy=MODEL_COPY,adapter_sources=ADAPTERS,tree=TREE,
                controls=49,forwards=539,integrations=490,initial_templates=1,
                restored_lanes=[4,5,7],reset=0,actor=0,optimizer=0,retry_allowed=False,
                runtime_authorized=False,production_authorized=False)


def admission_plan(source,tree,archive=None):
    """Canonical source-only plan; no authority in a static receipt."""
    from .lf1_p0 import digest
    need(digest(source,40) and digest(tree,40),'R4 source/tree identity')
    need(archive is None or (type(archive) is str and Path(archive).is_absolute()
         and str(Path(archive))==archive and '..' not in Path(archive).parts),'R4 archive path')
    need(b.sha(b.canon(proposal()))==ACCEPTED_PROPOSAL_SHA,'R4 accepted proposal drift')
    return dict(schema='LF1_R4_SERIAL_ADMISSION_PLAN_2',source=source,tree=tree,
                proposal_sha256=ACCEPTED_PROPOSAL_SHA,serial_evidence_sha256=ACCEPTED_SERIAL_LOG_SHA,
                archive=archive,slot=SLOT,runtime_authorized=False,production_authorized=False)


def static_review(root,log,plan):
    """Independent exact full-test and historical reference log review."""
    import re
    from .lf1_p1_transaction import gradient_test_inventory
    need(plan==admission_plan(plan['source'],plan['tree'],plan['archive']),'R4 plan drift')
    need(type(log) is bytes and 0<len(log)<=MANIFEST_CAP,'R4 static log bound')
    lines=log.decode('utf-8').splitlines()
    need(lines[-3:]==['STATUS=COMPLETE','ZERO_NEW_NATIVE=1 ZERO_FIT=1 ZERO_PPO_SGD=1',
                      'BODY_RC=0 TEE_RC=0'] and lines.count('STATUS=COMPLETE')==1,
         'R4 static terminal receipt')
    def one(tag):
        rows=[s[len(tag):] for s in lines if s.startswith(tag)]
        need(len(rows)==1,'R4 static marker '+tag)
        v=json.loads(rows[0])
        need(b.canon(v)==rows[0].encode(),'R4 static canonical marker '+tag)
        return v
    need(one('R4_ADMISSION_PLAN ')==plan,'R4 static plan')
    need(one('R4_ADMISSION_PROPOSAL ')==proposal(),'R4 static proposal')
    need(one('R4_PRIOR_STOP_REFERENCE ')==prior_stop_receipt(),'R4 prior STOP static reference')
    need(one('R4_HISTORICAL_TYPED_READBACK ')==typed_readback_receipt(),'R4 historical typed CPU readback')
    count=gradient_test_inventory(root,log)
    need(count>0 and sum(bool(re.fullmatch(r'Ran '+str(count)+r' tests? in [0-9.]+s',s))
         for s in lines)==1 and lines.count('OK')==1,'R4 static test result')
    need(one('LF0_STATIC_ADMISSION_PASS ')==dict(source_head=plan['source'],
         source_tree=plan['tree'],contract_sha256=CONTRACT_SHA,focused_count=count),
         'R4 integrated static identity')
    archived=one('LF0_R15_ARCHIVED_CPU_REPLAY ')
    need(set(archived)=={'N4','N5'},'R4 archived behavior inventory')
    for name,n in [('N4',512),('N5',262144)]:
        row=archived[name]
        need(row['rows']==n and row['pass'] is True and row['invalid_flat_ids']==[]
             and row['action_domain'] is True and 0<=row['action_max_error']<=1e-6,
             'R4 archived behavior evidence')
        for key in ('independent','matched','stacked'):
            v=row[key]
            need(v['violations']==v['nonfinite']==0 and v['first_failures']==[]
                 and 0<=v['max_error']<=1e-4,'R4 archived behavior numerical evidence')
    need(one('R4_ADMISSION_INPUTS ')==dict(historical_controls=49,selected_lanes=[4,5,7],
         proposal_sha256=ACCEPTED_PROPOSAL_SHA,batch_context_parity_verified=False,
         runtime_authorized=False),'R4 static historical inputs')
    return dict(source=plan['source'],tree=plan['tree'],tests=count,
                log_bytes=len(log),log_sha256=b.sha(log),archived_behavior_rows=262656,
                runtime_authorized=False)


def seal_body(plan,capture,static):
    import re
    from .lf1_p0 import digest
    need(plan==admission_plan(plan['source'],plan['tree'],plan['archive']),'R4 seal plan')
    need(type(capture) is str and re.fullmatch(STATIC_PREFIX+plan['source'][:12]+r'_[A-Za-z0-9]{8}',capture),
         'R4 static capture name')
    need(type(static) is dict and set(static)=={'source','tree','tests','log_bytes','log_sha256',
         'archived_behavior_rows','runtime_authorized'} and static['source']==plan['source']
         and static['tree']==plan['tree'] and type(static['tests']) is int and static['tests']>0
         and type(static['log_bytes']) is int and 0<static['log_bytes']<=MANIFEST_CAP
         and digest(static['log_sha256']) and static['archived_behavior_rows']==262656
         and static['runtime_authorized'] is False,'R4 static receipt')
    return dict(schema='LF1_R4_DIAGNOSTIC_R2_STATIC_SEAL_1',plan=plan,capture=capture,static=static,
                runtime_authorized=False)


def grant_body(seal_commit,seal):
    from .lf1_p0 import digest
    need(digest(seal_commit,40) and seal==seal_body(seal['plan'],seal['capture'],seal['static']),
         'R4 canonical seal')
    return dict(schema='LF1_R4_DIAGNOSTIC_R2_OWNER_ONCE_1',seal_commit=seal_commit,
                seal_sha256=b.sha(b.canon(seal)),plan_sha256=b.sha(b.canon(seal['plan'])),
                proposal_sha256=ACCEPTED_PROPOSAL_SHA,scope='SERIAL_JIT_ARCHIVED_TARGETS',
                controls=49,integrations=490,forwards=539,templates=1,model_constructions=1,
                resets=0,actor_calls=0,optimizer_updates=0,retry_allowed=False,
                full_batch_replay_authorized=False,production_authorized=False)


def verify_git_edge(git,parent,child,path,value):
    need(git('rev-list','--parents','-n','1',child).decode().split()==[child,parent]
         and git('diff','--no-renames','--name-status',parent,child,'--')==('A\t'+path+'\n').encode()
         and git('ls-tree',child,'--',path).startswith(b'100644 blob ')
         and git('show',child+':'+path)==b.canon(value),'R4 exact authority Git edge')


def local_admission(root):
    """Read-only admission; no inherited marker, env flag or caller permission."""
    from . import native_qualification as nq,lf1_p1_transaction as t
    root=Path(root)
    try:
        seal=nq.exact_json(t._stop_log_bytes(root/SEAL))
        grant=nq.exact_json(t._stop_log_bytes(root/GRANT))
    except FileNotFoundError as exc:
        raise RuntimeError('R4 diagnostic HELD: separate sealed Owner admission required') from exc
    need(root==Path.cwd()==Path(__file__).resolve().parents[2],'R4 checkout')
    def git(*args):return nq.git(root,*args)
    def rev(name):return git('rev-parse','--verify',name).decode().strip()
    need(git('symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH
         and not git('status','--porcelain','--untracked-files=no'),'R4 clean branch')
    head=rev('HEAD');seal_commit=rev('HEAD^')
    if grant.get('seal_commit')!=seal_commit:
        raise RuntimeError('R4 diagnostic HELD: inactive Owner grant')
    plan=seal['plan']
    need(seal==seal_body(plan,seal['capture'],seal['static'])
         and grant==grant_body(seal_commit,seal),'R4 canonical Owner authority')
    need(rev(plan['source']+'^{tree}')==plan['tree']
         and rev(head+':G1_RESEARCH_RULES.md')==nq.ROOT_BLOB,'R4 source tree/root ABI')
    for parent,child,path,value in ((plan['source'],seal_commit,SEAL,seal),(seal_commit,head,GRANT,grant)):
        verify_git_edge(git,parent,child,path,value)
    capture=directory(directory(root/'m463_runs')/seal['capture'])
    need(capture.resolve()==capture,'R4 static capture path')
    log=t._stop_log_bytes(capture/'static.log')
    need(static_review(root,log,plan)==seal['static'],'R4 independent static review')
    prior_stop_metadata(root)
    return dict(head=head,archive=plan['archive'],seal_commit=seal_commit,
                seal_sha256=b.sha(b.canon(seal)),grant_sha256=b.sha(b.canon(grant)),
                plan_sha256=b.sha(b.canon(plan)),owner_chain_verified=True,
                production_authorized=False)


def require_grant():
    from . import lf1_p1_transaction as t
    grant=local_admission(Path.cwd())
    try:
        t._gradient_cmdline(os.getpid(),_argv('supervise'))
    except (OSError,ValueError):
        t._gradient_cmdline(os.getpid(),_argv('worker'))
        t._gradient_cmdline(os.getppid(),_argv('supervise'))
        need(os.getppid()>1 and os.getsid(0)==os.getpid(),'R4 worker session')
    return grant


def historical_check(data):
    need(b.sha(b.canon(data['identity']['model_copy']))==MODEL_COPY and
         b.sha(b.canon(data['source_receipts']))==ADAPTERS and
         data['reference_header']['structure_sha256']==TREE,'R15 reference identity')
    need(tuple((r['lane'],r['index']) for r in data['selected_rows'])==b.ROWS,'row sequence')
    serial_scope(data['batch_context'])
    reference=data['reference_leaves']
    for lane,digest in b.LANE_DIGESTS.items():
        c=data['candidates'][lane]
        need(b.lane_digest(c)==digest and b.check_reference_schema(c,reference)==['.efc_type']
             and np.array_equal(c['.efc_type'],reference['.efc_type']),'N4 metadata identity')
    return proposal()


def contact_attribution(trace,physical,contact,layout,ids):
    """Partition J.T @ force by actual pyramidal slots, retaining noncontact rows."""
    need(set(contact)=={'geom','dist','margin','address','dim'},'contact fields')
    for k,shape,dt in [('geom',(10,14,2),np.int32),('dist',(10,14),np.float32),
                       ('margin',(10,14),np.float32)]:
        x=array(contact[k],shape,k,dt)
        y=array(physical['contact_'+k],shape,k,dt)
        need(x.tobytes()==y.tobytes(),'same-solve contact '+k)
    types=array(trace['efc_type'],(10,96),'constraint types',np.int32)
    need(np.array_equal(types,np.broadcast_to(array(layout['types'],(96,),'layout types',np.int32),
                                              types.shape)),'constraint type drift')
    for k in ('address','dim'):
        x=array(contact[k],(10,14),k,np.int32)
        need(np.array_equal(x,np.broadcast_to(array(layout[k],(14,),k,np.int32),x.shape)),
             'slot metadata drift')
    jac=array(trace['efc_J'],(10,96,35),'J').astype(np.float64)
    force=array(trace['efc_force'],(10,96),'force').astype(np.float64)
    generalized=jac*force[:,:,None]
    components={k:np.zeros((10,35),np.float64) for k in
                ('left_floor','right_floor','other_floor','self','inactive')}
    used=np.zeros(96,bool)
    active=contact['dist']<contact['margin']
    for i,(address,dim) in enumerate(zip(layout['address'],layout['dim'])):
        start=int(address)
        need(dim in (1,3,4,6),'contact dimension')
        end=start+(1 if dim==1 else 2*(int(dim)-1))
        need(0<=start<end<=96 and not used[start:end].any(),'contact address or overlap')
        need(np.all(types[:,start:end]==(5 if dim==1 else 6)),'contact constraint type')
        used[start:end]=True
        values=generalized[:,start:end].sum(axis=1)
        for t,(a,c) in enumerate(contact['geom'][:,i]):
            pair={int(a),int(c)}
            if not active[t,i]:key='inactive'
            elif ids['floor'] not in pair:key='self'
            elif ids['left_foot'] in pair:key='left_floor'
            elif ids['right_foot'] in pair:key='right_floor'
            else:key='other_floor'
            components[key][t]+=values[t]
    need(np.array_equal(used,np.isin(types[0],(5,6))),'unmapped contact constraint')
    components['noncontact']=generalized[:,~used].sum(axis=1)
    residual=sum(components.values())-array(trace['qfrc_constraint'],(10,35),'constraint force')
    need(np.isfinite(residual).all(),'contact arithmetic')
    return dict(generalized=components,residual=residual,active_slots=active.sum(axis=1),
                contact_rows=int(used.sum()),causal_attribution_verified=False)


def velocity_partition(trace,mass,parts,damping,disabled):
    """Linear decomposition at the *observed* solve, never a counterfactual.

    With implicit Euler damping, H=M+dt*diag(d). With damping disabled
    the integrated acceleration is the solver output, so H=M only provides
    a force-balance reference. Keep any solver/integration defect explicit.
    """
    need(type(disabled) is bool,'damping branch')
    h=array(mass,(STEPS,35,35),'inertia').astype(np.float64)
    d=array(damping,(35,),'compiled damping').astype(np.float64)
    if not disabled:
        h+=np.diag(DT*d)[None]
    actuator=array(trace['qfrc_actuator'],(STEPS,35),'actuator').astype(np.float64)
    smooth=array(trace['qfrc_smooth'],(STEPS,35),'smooth').astype(np.float64)
    components=dict(actuator=actuator,other_smooth=smooth-actuator,**parts['generalized'])
    rhs=np.stack(list(components.values()),axis=-1)
    contributions=DT*np.linalg.solve(h,rhs)
    dv=trace['post_qvel'].astype(np.float64)-trace['pre_qvel'].astype(np.float64)
    residual=dv-contributions.sum(axis=-1)
    need(np.isfinite(contributions).all() and np.isfinite(residual).all(),'velocity decomposition')
    return dict(delta={name:contributions[:,:,j] for j,name in enumerate(components)},
                residual=residual,causal_attribution_verified=False)


def _save(path,value):
    return write_packet(path,b.canon(value),MANIFEST_CAP)


def _event(ledger,index,phase,artifact=None):
    lane,tick=b.ROWS[index]
    counts=ledger.begin(lane,tick) if phase=='begin' else ledger.end(lane,tick)
    return dict(plan=ACCEPTED_PROPOSAL_SHA,index=index,lane=lane,tick=tick,phase=phase,
                counts=counts,artifact=artifact)


def execute_prefix(out,step,validate):
    """Each exclusive BEGIN is durable before dispatch. Never resume a partial prefix."""
    out=directory(out)
    need(not any(out.iterdir()),'consumed prefix')
    ledger=b.HeldLedger()
    for i,(lane,tick) in enumerate(b.ROWS):
        path=out/('%02d'%i)
        _save(path.with_suffix('.begin'),_event(ledger,i,'begin'))
        raw=step(lane,tick)
        receipt=write_packet(path.with_suffix('.leaf'),raw,CAP)
        validate(i,read_packet(path.with_suffix('.leaf'),receipt,CAP))
        _save(path.with_suffix('.end'),_event(ledger,i,'end',receipt))
    return ledger.receipt()


def read_prefix(out,validate):
    """Independent replay of durable order, digests, typed counts and evidence."""
    from .lf1_p1_transaction import _stop_log_bytes
    out=directory(out)
    need({p.name for p in out.iterdir()}=={'%02d.%s'%(i,k) for i in range(49)
         for k in ('begin','leaf','end')},'prefix inventory')
    receipts=[]
    for i,(lane,tick) in enumerate(b.ROWS):
        path=out/('%02d'%i)
        for phase in ('begin','end'):
            raw=_stop_log_bytes(path.with_suffix('.'+phase))
            artifact=None if phase=='begin' else json.loads(raw)['artifact']
            n=i+int(phase=='end')
            counts=dict(reserved_controls=i+1,completed_controls=n,reserved_integrations=(i+1)*10,
                        reserved_forwards=(i+1)*11,completed_integrations=n*10,completed_forwards=n*11,
                        pending=[lane,tick] if phase=='begin' else None,stopped=False,
                        ledger_coverage_complete=n==49,runtime_authorized=False)
            expected=dict(plan=ACCEPTED_PROPOSAL_SHA,index=i,lane=lane,tick=tick,phase=phase,
                          counts=counts,artifact=artifact)
            need(raw==b.canon(expected),'journal identity')
        validate(i,read_packet(path.with_suffix('.leaf'),artifact,CAP))
        receipts.append(artifact)
    return dict(controls=49,integrations=490,forwards=539,packets_sha256=b.sha(b.canon(receipts)),
                actual_dispatch_proven=False,reachability_certified=False,runtime_authorized=False)


def read_stop_prefix(out):
    """Bounded journal inventory after quiescence, not actual dispatch proof.

    END means producer validation finished. BEGIN without END is charged even
    if no packet exists; a pending packet is retained, never accepted or reused.
    """
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r3_archive import regular,stream
    out=directory(out)
    names={p.name for p in out.iterdir()}
    ledger=b.HeldLedger()
    receipts=[]
    pending_packet=None
    for i,(lane,tick) in enumerate(b.ROWS):
        stem='%02d'%i
        begin,leaf,end=(stem+'.'+k for k in ('begin','leaf','end'))
        if begin not in names:
            break
        expected=_event(ledger,i,'begin')
        need(_stop_log_bytes(out/begin)==b.canon(expected),'STOP BEGIN identity')
        names.remove(begin)
        if end not in names:
            if leaf in names:
                with regular(out/leaf) as (f,st):
                    need(0<=st.st_size<=CAP,'pending packet bound')
                    n,digest=stream(f,CAP)
                    need(n==st.st_size,'pending packet length')
                pending_packet=dict(bytes=n,sha256=digest,validated=False)
                names.remove(leaf)
            break
        need(leaf in names,'STOP completed packet missing')
        raw=_stop_log_bytes(out/end)
        artifact=json.loads(raw)['artifact']
        need(raw==b.canon(_event(ledger,i,'end',artifact)),'STOP END identity')
        read_packet(out/leaf,artifact,CAP)
        receipts.append(artifact)
        names.remove(leaf);names.remove(end)
    need(not names,'STOP noncontiguous prefix inventory')
    counts=ledger.stop()
    return dict(counts=counts,producer_validated_packets=len(receipts),
                completed_packet_receipts_sha256=b.sha(b.canon(receipts)),
                pending_packet=pending_packet,actual_dispatch_proven=False,
                independent_physical_validation=False,retry_allowed=False,runtime_authorized=False)


def binding_record(inputs,api):
    """Persist actual supplied model/config and adapter receipts for reread."""
    ident={k:api[k] for k in IDENTITY_FIELDS if k!='config'}
    ident['config']=api['env']._config.to_dict()
    record=dict(model=api['env'].lf0_model_witness,identity=ident)
    inspect_binding(record,inputs)
    return record


def inspect_binding(record,inputs):
    need(type(record) is dict and set(record)=={'model','identity'}
         and type(record['identity']) is dict and set(record['identity'])==set(IDENTITY_FIELDS),
         'R4 binding inventory')
    need(b.canon(record['model'])==b.canon(inputs['model'])
         and b.canon(record['identity'])==b.canon({k:inputs['identity'][k] for k in IDENTITY_FIELDS}),
         'R4 compiled model/config/adapter receipt drift')
    return dict(receipt_identity=True,effective_dispatch_verified=False,runtime_authorized=False)


def pinned_mjx_sources(package):
    """Validate the three extra arithmetic sources before importing MJX."""
    from .source_inventory import file_witness
    rows={}
    for name,digest in SOURCE_PINS.items():
        row=file_witness(Path(package)/'mjx'/'_src'/name,digest)
        need(row['status']=='MATCH','arithmetic dependency '+name)
        rows[name]=row['sha256']
    return rows


def _loader_source():
    from . import native_qualification as nq, lf1_p1_transaction as t
    source=t.project_production_loader(Path(nq.__file__).read_bytes())
    for old,new in [('require_production_authority()','require_grant()'),
                    ('qualification_only=False,raw_trace=False','qualification_only=True,raw_trace=True'),
                    ('def load_production_native','def load_diagnostic')]:
        need(source.count(old)==1,'loader projection anchor')
        source=source.replace(old,new)
    compile(source,'<R4 held loader>','exec',dont_inherit=True)
    return source


def _control_kernel(api):
    """One scanned ten-step control and a separate endpoint measurement."""
    jax,jp,env,forward=(api[k] for k in ('jax','jp','env','forward'))
    model=env.mjx_model
    need(env.n_substeps==STEPS and env.lf0_raw_trace and int(model.opt.cone)==0
         and np.float32(model.opt.timestep)==np.float32(DT),'R4 simulation contract')
    def contact(solved):
        c=solved.contact
        return dict(geom=c.geom,dist=c.dist,margin=c.includemargin,
                    address=jp.asarray(c.efc_address),dim=jp.asarray(c.dim))
    def control(initial,target):
        integrated,trace=held_scan(jax.lax.scan,forward.forward,forward.euler,
            api['support'].full_m,env._lf0_physical_sample,contact,jp.asarray,model,initial,target)
        endpoint=env._lf0_forward_view(integrated)
        return integrated,dict(trace=trace,start_qpos=initial.qpos,start_qvel=initial.qvel,
            integrated_qpos=integrated.qpos,integrated_qvel=integrated.qvel,
            endpoint_qpos=endpoint.qpos,endpoint_qvel=endpoint.qvel,target=target,
            endpoint_physical=env._lf0_physical_sample(endpoint))
    return jax.jit(control)


def _decode_control(raw):
    import re
    from .fullstate import decode_leaf_packet
    _,leaves=decode_leaf_packet(np,raw)
    result={}
    for path,value in leaves.items():
        parts=re.findall(r"\['([a-zA-Z0-9_]+)'\]",path)
        need(1<=len(parts)<=3 and path==''.join("['"+p+"']" for p in parts),'control leaf path')
        node=result
        for part in parts[:-1]:
            node=node.setdefault(part,{})
            need(type(node) is dict,'control path collision')
        need(parts[-1] not in node,'duplicate control field')
        node[parts[-1]]=value
    need(set(result)=={'trace','start_qpos','start_qvel','integrated_qpos','integrated_qvel',
          'endpoint_qpos','endpoint_qvel','target','endpoint_physical'},'control field inventory')
    return result


def _validator(inputs,c,metadata):
    from .qualification_reader import replay_physical_sample
    previous={}
    summaries=[]
    layout={k:np.asarray(v,np.int32) for k,v in metadata['layout'].items()}
    damping=np.asarray(metadata['damping'],np.float32)
    def validate(i,raw):
        lane,tick=b.ROWS[i]
        need(i==len(summaries),'reader order')
        record=_decode_control(raw)
        endpoint=record.pop('endpoint_physical')
        packet,aux,lineage=b.assemble_control(**record)
        for key in ('qpos','qvel'):
            ref=inputs['candidates'][lane]['.'+key] if tick==0 else previous[key]
            need(same(packet['start_'+key],ref),'cross-control carry '+key)
            previous[key]=packet['terminal_'+key].copy()
        row=inputs['selected_rows'][i]
        evidence=b.read_control(packet,aux,lineage,record['trace']['raw_mass'],endpoint,row,lane,tick,
            damping,metadata['disableflags'],metadata['eulerdamp_bit'],inputs['model'],
            c['limits'],replay_physical_sample)
        parts=contact_attribution(packet['trace'],aux['physical'],record['trace']['contact'],
                                  layout,inputs['model']['geom_ids'])
        partition=velocity_partition(packet['trace'],aux['mass'],parts,damping,evidence['eulerdamp_disabled'])
        dv=evidence['velocity_increment'][:,6:]
        sub,joint=map(int,np.unravel_index(np.abs(dv).argmax(),dv.shape))
        summaries.append(dict(lane=lane,tick=tick,substep=sub,joint_index=joint,
            dv=float(dv[sub,joint]),euler_residual_max=float(np.max(np.abs(evidence['euler_velocity_residual']))),
            constraint_residual_max=float(np.max(np.abs(parts['residual']))),
            eulerdamp_disabled=evidence['eulerdamp_disabled'],
            joint_name=inputs['model']['rows'][joint].get('name',str(joint)),
            delta_v_at_peak={k:float(v[sub,joint+6]) for k,v in partition['delta'].items()},
            unexplained_dv_at_peak=float(partition['residual'][sub,joint+6]),
            unexplained_dv_max=float(np.max(np.abs(partition['residual'][:,6:]))),
            causal_attribution_verified=False,
            generalized_at_peak={k:float(v[sub,joint+6]) for k,v in parts['generalized'].items()},
            physical_error=evidence['physical_reconstruction_max_abs']))
    return validate,summaries


def _layout(template,inputs):
    result={}
    for k,x in [('types',template.efc_type),('address',template.contact.efc_address),('dim',template.contact.dim)]:
        a=np.asarray(x)
        need(a.shape==((96,) if k=='types' else (14,)) and a.dtype.kind in 'iu'
             and np.array_equal(a,a.astype(np.int32)),'template contact '+k)
        result[k]=a.tolist()
    need(np.array_equal(result['types'],inputs['reference_leaves']['.efc_type']),'R15 template row types')
    return result


def _run_controls(api,inputs,c,slot):
    from .fullstate import leaf_packet
    from mujoco.mjx._src import types
    from .lf1_p1_transaction import _exclusive_directory
    require_grant()
    env=api['env'];jax=api['jax'];model=env.mjx_model
    need(b.canon(env.lf0_model_witness)==b.canon(inputs['model']),'historical compiled model')
    b.compare_effective_binding(inputs['identity'],api)
    _save(slot/'binding.json',binding_record(inputs,api))
    bit=int(types.DisableBit.EULERDAMP)
    need(bit==int(api['mj'].mjtDisableBit.mjDSBL_EULERDAMP)==b.EULERDAMP_BIT,'Euler flag enum')
    need(int(model.opt.disableflags)==inputs['model']['disableflags']==b.R15_DISABLEFLAGS,'historical flags')
    damping=array(np.asarray(model.dof_damping),(35,),'damping')
    need(np.array_equal(damping,np.asarray((0.,)*6+b.DAMPING,np.float32)),'compiled damping')
    _save(slot/'setup.begin',dict(template=1,physics_forward=0,reset=0))
    template=api['mjx'].make_data(model)
    metadata=dict(layout=_layout(template,inputs),eulerdamp_bit=bit,disableflags=16384,
                  damping=damping.tolist(),restored={})
    states={}
    for lane in b.LANE_DIGESTS:
        state,report=b.restore_candidate(jax.tree_util,jax.device_put,jax.block_until_ready,
            template,inputs['candidates'][lane],inputs['reference_leaves'],TREE)
        states[lane]=state
        metadata['restored'][str(lane)]=report
    inspect_setup(metadata,inputs)
    _save(slot/'setup.json',metadata)
    kernel=_control_kernel(api)
    def step(lane,tick):
        i=b.ROWS.index((lane,tick))
        target=f32_json(np,inputs['selected_rows'][i]['extras']['lf0_target'],(29,))
        integrated,record=jax.block_until_ready(kernel(states[lane],jax.device_put(target)))
        states[lane]=integrated
        return leaf_packet(jax,np,record,CAP)
    validate,summaries=_validator(inputs,c,metadata)
    counts=execute_prefix(_exclusive_directory(slot/'controls'),step,validate)
    return dict(counts=counts,summary=summaries,setup_sha256=b.sha(b.canon(metadata)),
                batch_context_parity_verified=False,reachability_certified=False,
                runtime_authorized=False,production_authorized=False)


def _argv(role):
    need(role in ('supervise','worker'),'R4 role')
    return [sys.executable,'-B','-c','from '+__name__+' import '+role+'; '+role+'()']


def _context():
    from . import native_qualification as nq
    from .lf1_p1_chain import directory
    root=Path.cwd()
    raw=(root/nq.CONTRACT).read_bytes()
    need(b.sha(raw)==CONTRACT_SHA and root==Path(__file__).resolve().parents[2],'checkout/contract')
    parent=directory(root/'m463_runs')
    need(parent.resolve()==parent and 'LF0_NATIVE_ROLE' not in os.environ,'R4 isolated context')
    return root,nq.validate_contract(nq.exact_json(raw)),parent/SLOT


def worker():
    """Fresh CUDA interpreter. No reset or policy call, never use LF0 authorization."""
    import ctypes,signal
    from . import native_qualification as nq,lf1_p1_transaction as t
    from .model_binding import install_plane_box_adapter,install_cpu_style_solver_adapter,install_spatial_force_adapter
    grant=require_grant()
    root,c,slot=_context()
    pid=os.getppid()
    need(pid>1 and os.getsid(0)==os.getpid() and
         ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==pid,'R4 parent guard')
    t._gradient_cmdline(pid,_argv('supervise'))
    t._gradient_cmdline(os.getpid(),_argv('worker'))
    directory(slot)
    need(t._stop_log_bytes(slot/'claim.json')==b.canon(dict(proposal=proposal(),grant=grant,pid=pid)),
         'R4 worker claim')
    dispatch=t._stop_log_bytes(directory(slot/'monitor')/'dispatch.json')
    need(dispatch==b.canon(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=pid,
         argv_sha256=b.sha(b.canon(_argv('worker'))),runtime_authorized=False)),'R4 dispatch')
    _save(slot/'worker_once.json',dict(pid=os.getpid(),dispatch=b.sha(dispatch)))
    with warnings.catch_warnings():
        warnings.simplefilter('always')
        inputs=b._historical_inputs(root,grant.get('archive'))
        historical_check(inputs)
        from importlib.machinery import PathFinder
        package=Path(PathFinder.find_spec('mujoco',sys.path).origin).resolve().parent
        pinned_mjx_sources(package)
        scope=dict(vars(nq),require_grant=require_grant)
        exec(compile(_loader_source(),'<R4 held loader>','exec',dont_inherit=True),scope)
        _save(slot/'model.begin',dict(model_constructions=1,scope='SERIAL_DIAGNOSTIC_SETUP',runtime_authorized=False))
        api=scope['load_diagnostic'](root,c,slot)
        for name in SOURCE_PINS:
            module=sys.modules['mujoco.mjx._src.'+name[:-3]]
            need(Path(module.__file__).resolve()==package/'mjx'/'_src'/name,'arithmetic origin')
        pinned_mjx_sources(package)
        with ExitStack() as stack:
            # Same scoped compatibility role as LF1 rollout R2, never inherited.
            need('LF0_NATIVE_ROLE' not in os.environ and grant==require_grant(),'R4 live grant')
            os.environ['LF0_NATIVE_ROLE']='worker'
            try:
                for key,installer in [('collision_adapter',install_plane_box_adapter),
                                      ('solver_adapter',install_cpu_style_solver_adapter),
                                      ('spatial_force_adapter',install_spatial_force_adapter)]:
                    api[key],restore=installer(root,c,api)
                    stack.callback(restore)
            finally:
                os.environ.pop('LF0_NATIVE_ROLE',None)
            result=_run_controls(api,inputs,c,slot)
    need(require_grant()==grant,'R4 grant drift')
    _save(slot/'candidate.json',result)


def supervise():
    from . import lf1_p1_transaction as t
    grant=require_grant()
    root,c,slot=_context()
    t._gradient_cmdline(os.getpid(),_argv('supervise'))
    t._gradient_remote_head(grant['head'])
    t.gradient_dependency_inventory(root)
    from .lf1_p0 import budget
    res=budget(1)['resources']
    t._exclusive_directory(slot)
    _save(slot/'claim.json',dict(proposal=proposal(),grant=grant,pid=os.getpid()))
    child=t._run_monitored_child(t._exclusive_directory(slot/'monitor'),_argv('worker'),
            cwd=root,environ=dict(os.environ),sample=lambda:t.production_gpu_sample(c),
            deadline_seconds=res['rollout_deadline_seconds'],interval_seconds=res['sample_interval_seconds'],
            log_cap=res['log_bytes'])
    if child['status']!='CHILD_EXIT_ZERO' or child['group_quiescent'] is not True:
        diagnostic=None;prefix=None;prefix_error=None
        if child['group_quiescent'] is True:
            diagnostic=t.gradient_warning_attribution(t._stop_log_bytes(slot/'monitor'/'worker.log'))
            if (slot/'controls').exists():
                try:prefix=read_stop_prefix(slot/'controls')
                except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                    prefix_error=type(exc).__name__+': '+str(exc)[:512]
        _save(slot/'stop.json',dict(child=child,diagnostic=diagnostic,prefix=prefix,
              prefix_error=prefix_error,actual_completion=None,retry_allowed=False))
        raise ValueError('R4 diagnostic child STOP')
    need(require_grant()==grant,'R4 authority drift')
    files=EXIT_FILES
    receipt=_save(slot/'exit.json',{k:b.sha(t._stop_log_bytes(slot/k)) for k in files})
    print('R4_DIAGNOSTIC_EXIT_RECEIPT '+b.canon(receipt).decode(),flush=True)
    return receipt


def inspect_setup(metadata,inputs):
    need(set(metadata)=={'layout','damping','disableflags','eulerdamp_bit','restored'},
         'setup inventory')
    bit=metadata['eulerdamp_bit']
    need(type(bit) is int and bit==b.EULERDAMP_BIT and type(metadata['disableflags']) is int
         and metadata['disableflags']==inputs['model']['disableflags']==b.R15_DISABLEFLAGS,'integrator flags')
    need(b.canon(metadata['damping'])==b.canon(np.asarray((0.,)*6+b.DAMPING,np.float32).tolist()),
         'setup damping')
    layout=metadata['layout']
    need(set(layout)=={'types','address','dim'} and
         b.canon(layout['types'])==b.canon(inputs['reference_leaves']['.efc_type'].tolist()),'setup rows')
    for k in ('address','dim'):
        need(type(layout[k]) is list and len(layout[k])==14
             and all(type(x) is int for x in layout[k]),'setup topology')
    types=np.asarray(layout['types'],np.int32)
    used=np.zeros(96,bool)
    for start,dim in zip(layout['address'],layout['dim']):
        need(dim in (1,3,4,6),'setup contact dimension')
        end=start+(1 if dim==1 else 2*(dim-1))
        need(0<=start<end<=96 and not used[start:end].any(),'setup contact overlap or bounds')
        need(np.all(types[start:end]==(5 if dim==1 else 6)),'setup contact row type')
        used[start:end]=True
    need(np.array_equal(used,np.isin(types,(5,6))),'setup unmapped contact constraint')
    expected=dict(dynamic_leaf_identity=True,static_aux_identity_verified=False,
                  axis0_semantics_verified=False,fullstate_restored=False,runtime_authorized=False,
                  template_structure_match=True)
    need(b.canon(metadata['restored'])==b.canon({str(l):expected for l in b.LANE_DIGESTS}),
         'restoration scope')


EXIT_FILES=('claim.json','worker_once.json','model.begin','binding.json','setup.begin','setup.json','candidate.json',
            'monitor/worker.log','monitor/resource.jsonl','monitor/dispatch.json','monitor/child_result.json')


def review_exit(root,receipt,archive=None):
    """Fresh CPU review. Reparse raw arrays, including each historical successor."""
    from . import native_qualification as nq,lf1_p1_transaction as t
    from .lf1_p1_chain import manifest
    root=Path(root)
    authority=local_admission(root)
    need(archive is None or archive==authority['archive'],'R4 reader archive binding')
    archive=authority['archive']
    slot=directory(directory(root/'m463_runs')/SLOT)
    need({p.name for p in slot.iterdir()}=={k.split('/')[0] for k in EXIT_FILES}|{'controls','exit.json'},
         'attempt inventory')
    ex=manifest(slot/'exit.json',receipt,MANIFEST_CAP)
    raw={k:t._stop_log_bytes(slot/k) for k in EXIT_FILES}
    need(ex=={k:b.sha(v) for k,v in raw.items()},'exit digests')
    claim=nq.exact_json(raw['claim.json'])
    need(set(claim)=={'proposal','grant','pid'} and b.canon(claim['proposal'])==b.canon(proposal())
         and b.canon(claim['grant'])==b.canon(authority)
         and type(claim['pid']) is int and claim['pid']>1,'supervisor claim')
    worker=nq.exact_json(raw['worker_once.json'])
    need(set(worker)=={'dispatch','pid'} and type(worker['pid']) is int and worker['pid']>1
         and worker['dispatch']==ex['monitor/dispatch.json']
         and nq.exact_json(raw['monitor/dispatch.json'])['supervisor_pid']==claim['pid'],'worker receipt')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    monitor=t.read_gradient_monitor(slot/'monitor',_argv('worker'),c,
                                   ex['monitor/dispatch.json'],ex['monitor/child_result.json'])
    inputs=b.prepare_inputs(root,archive)
    historical_check(inputs)
    need(raw['model.begin']==b.canon(dict(model_constructions=1,scope='SERIAL_DIAGNOSTIC_SETUP',runtime_authorized=False)),'model setup reservation')
    inspect_binding(nq.exact_json(raw['binding.json']),inputs)
    need(raw['setup.begin']==b.canon(dict(template=1,physics_forward=0,reset=0)),'setup reservation')
    metadata=nq.exact_json(raw['setup.json'])
    inspect_setup(metadata,inputs)
    validate,summaries=_validator(inputs,c,metadata)
    evidence=read_prefix(slot/'controls',validate)
    need(raw['candidate.json']==b.canon(dict(counts=dict(reserved_controls=49,completed_controls=49,
         reserved_integrations=490,reserved_forwards=539,completed_integrations=490,completed_forwards=539,
         pending=None,stopped=False,ledger_coverage_complete=True,runtime_authorized=False),
         summary=summaries,setup_sha256=ex['setup.json'],batch_context_parity_verified=False,
         reachability_certified=False,runtime_authorized=False,production_authorized=False)),
         'independent candidate replay')
    return dict(evidence=evidence,summary=summaries,monitor=monitor,review_required=True,
                owner_authority_chain_verified=True,warning_origin_verified=False,
                scientific_acceptance=False,runtime_authorized=False)
