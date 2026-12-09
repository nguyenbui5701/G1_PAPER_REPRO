"""Research-only epoch-3 snapshot; source projection remains unconditionally HELD."""
import json
from pathlib import Path
try:
    from . import scphc_r4_l1_repair as repair
except ImportError:
    import scphc_r4_l1_repair as repair

STEP=50593792
POLICY='m463_easy_repeat_support_longtrain_step_050593792.msgpack'
MANIFEST='r4_epoch3_research_snapshot.json'
ANCHOR="        if step!=epoch_steps()[-1]:\n            record('checkpoint',dict(step=step,saved=False))\n"
INSERT="        if step!=epoch_steps()[-1]:\n            if step==epoch_steps()[2]:\n                r4_research_snapshot(out,r,step,pending_policy,serialization,h4m12_tree_equal,jax,np,h4x_storage,r4_checkpoint_prefix)\n            record('checkpoint',dict(step=step,saved=False))\n"

def req(ok, label):
    if not ok: raise ValueError('R4_SNAPSHOT_'+label)

def manifest(report, policy_sha):
    h=report['r4_records']; l=report['r4_learning_records']; ops=report['operational_rows']
    req(len(h)>=12 and len(l)>=12,'PREFIX')
    ends=[i for i,x in enumerate(ops) if x['event']=='eval_after' and x['step']==STEP]
    req(len(ends)==1,'EVAL_EDGE'); edge=ops[:ends[0]+1]
    req(edge[-1]['finite'] is True and sum(x['event']=='chunk_ledger' for x in edge)==12,'OP_EDGE')
    return dict(epoch=3,step=STEP,committed_chunks=12,training_transitions=14942208,optimizer_updates=2280,
                authorization=report['authorization'],host_sha256=h[11]['sha256'],learning_sha256=l[11]['sha256'],
                operational_prefix_sha256=repair.digest(repair.compact(edge)),policy_sha256=policy_sha,
                research_only=True,resume_authorized=False,promotion_authorized=False,scientific_evaluation_authorized=False)

def publish(out,report,step,policy,serialization,tree_equal,jax,np,storage_guard,verify_prefix):
    out=Path(out); req(step==STEP and len(report['r4_records'])==len(report['r4_learning_records'])==12,'EPOCH')
    req(report['operational_rows'][-1]['event']=='eval_after','EDGE')
    req(report['budget']['recorded']['training']==14942208 and report['budget']['recorded']['optimizer']==2280,'BUDGET')
    link=verify_prefix(report); req(link['receipt_count']==link['learning']['receipt_count']==12,'VERIFIED_PREFIX')
    req(json.loads((out/'report.json').read_bytes())==report,'DURABLE_PREFIX')
    req(all(not (out/n).exists() and not (out/n).is_symlink() for n in (POLICY,MANIFEST)),'USED')
    raw=serialization.to_bytes(policy); tree_equal(jax,np,policy,serialization.from_bytes(policy,raw),'RESEARCH_POLICY_ROUNDTRIP')
    req(0<len(raw)<=64*repair.MIB,'POLICY_CAP')
    m=manifest(report,repair.digest(raw))
    # Manifest is committed last. A partial policy alone is never valid evidence.
    repair.write_atomic(out/POLICY,raw,storage_guard=storage_guard,kind='policy')
    repair.write_atomic(out/MANIFEST,repair.compact(m),storage_guard=storage_guard)
    return m

def read(out,report,verify_prefix):
    out=Path(out); link=verify_prefix(report)
    req(link['receipt_count']==len(report['r4_records'])>=12,'READER_PREFIX')
    p=out/POLICY; m=out/MANIFEST
    req(all(x.is_file() and not x.is_symlink() for x in (p,m)),'FILES')
    req(0<p.stat().st_size<=64*repair.MIB and 0<m.stat().st_size<=65536,'SIZE')
    ck=[x for x in report['operational_rows'] if x['event']=='checkpoint' and x['step']==STEP]
    req(ck==[dict(event='checkpoint',step=STEP,saved=False)],'CHECKPOINT_EDGE')
    expected=manifest(report,repair.digest(p.read_bytes()))
    req(json.loads(m.read_bytes())==expected,'MANIFEST')
    return expected

def project(source):
    req(source.count(repair.HOLD)==source.count(ANCHOR)==1 and INSERT not in source,'ANCHOR')
    new=source.replace(ANCHOR,INSERT,1)
    req(new.replace(INSERT,ANCHOR,1)==source and new.count(repair.HOLD)==1,'REVERSE')
    compile(new,'<R4 snapshot HELD>','exec');return new

def held_namespace(root,joystick_source):
    ns,src=repair.held_repaired_namespace(root,joystick_source);src=dict(src)
    src['ptr_clear_lat_worker']=project(src['ptr_clear_lat_worker'])
    ns['r4_research_snapshot']=publish
    exec(compile(src['ptr_clear_lat_worker'],'<R4 snapshot HELD>','exec'),ns)
    prior=ns['ptr_clear_lat_read_complete']
    def reader(out,report,auth):
        result=prior(out,report,auth)
        read(out,report,ns['r4_checkpoint_prefix'])
        return result
    ns['ptr_clear_lat_read_complete']=reader
    return ns,src
