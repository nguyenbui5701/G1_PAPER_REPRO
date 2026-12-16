"""LF1-P0 held host contract. No native imports, learner call, or runtime authority."""
import hashlib
import json
import os
from pathlib import Path

LANES=8192
UNROLL=32
ROLLOUTS=38
UPDATES=40
ROWS=LANES*UNROLL
MAX_BLOCKS=16
DOMAIN="IARL/LF1-P0/2026-12-11/R15"
LF0_CONTRACT="db248e2f2f03a5c57556ab954b890ba31d0216424ab226b2151f4539e594ff9a"
LF0_AUTH="994612acbec56389dcc05e64a32d63f414ea8b4c"
R15_RECEIPT="3ab87406da6bad9e0fbe493d3c143f8c47052163787ee4767d3f0ccb4b0f0389"


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value,n=64):
    return type(value) is str and len(value)==n and all(x in '0123456789abcdef' for x in value)


def need(condition,reason):
    if not condition:
        raise ValueError(reason)


def scientific_candidate():
    """New prospective engineering gates, NOT empirically calibrated or approved."""
    return dict(stand=dict(max_no_support_ticks=5,max_slip_distance_per_foot_m=.10,
                           max_target_rate_rad_s=2.,min_touchdowns_per_foot=0,
                           min_single_support_ticks=0,min_double_support_ticks=450),
                motion=dict(max_no_support_ticks=25,max_slip_distance_per_foot_m=.20,
                            max_target_rate_rad_s=4.,min_touchdowns_per_foot=3,
                            min_single_support_ticks=50,min_double_support_ticks=50),
                retention_max_quality_drop_count=2,retention_max_gait_drop_count=2,
                stagnation_min_quality_gain_count=2,sustained_tracking_window=10,
                max_settle_ticks=75,min_gait_quality_trials=29,min_complete_trials=31,
                min_consecutive_rounds=2)


# Only LF1 is currently admitted for engineering. LF2/LF3 are prospective
# stage configurations, not an automatic dispatch or promotion mechanism.
CURRICULUM_STAGES=(('LF1',0),('LF2',0),('LF2',1),('LF2',2),('LF3',2))


def progressive_curriculum(stage='LF1',tier=0):
    """One canonical command ABI, with retained inventories across stages.

    Weight integers specify a prospective *assignment* distribution, not
    guaranteed lane/transition quotas. Actual duration, terminals and reset
    mix must be measured. The native scheduler/independent reader must bind
    any future weighted sampler before using it. LF1 keeps its existing
    uniform-within-kind assignment and 4:1 steady/transition proposal.
    """
    from .foundation_contract import cells,transition_cases
    need(type(stage) is str and type(tier) is int and
         (stage,tier) in CURRICULUM_STAGES,'progressive curriculum stage')
    i=CURRICULUM_STAGES.index((stage,tier))
    old=CURRICULUM_STAGES[i-1] if i else (stage,tier)
    def table(fn):
        current=tuple(fn(stage,tier));previous=set(fn(*old))
        need(previous<=set(current) and len(set(current))==len(current),
             'progressive retained command inventory')
        retained=tuple(x in previous for x in current)
        n=sum(retained);m=len(current)-n
        # Exact 25% previous-tier assignments when new cases exist,
        # uniform within each group; mirror pairs keep equal probability.
        weights=tuple(m if v else 3*n for v in retained) if m else (1,)*len(current)
        need(all(w>0 for w in weights),'progressive positive weights')
        return dict(cases=current,weights=weights,retained=retained)
    return dict(schema='LF1_PROGRESSIVE_CURRICULUM_1',stage=stage,tier=tier,
        previous_stage=old,steady=table(cells),transition=table(transition_cases),
        steady_kind_weight=4,transition_kind_weight=1,
        assignment_mix='UNIFORM_V1' if i==0 else 'RETAINED_25_PERCENT_PROPOSAL',
        lanes=LANES,unroll=UNROLL,rows_per_rollout=ROWS,updates_per_rollout=UPDATES,
        rollouts_per_block=ROLLOUTS,new_rows_per_block=ROWS*ROLLOUTS,
        monitoring_checkpoints_rollouts=(10,19,38),
        existing_scientific_first_block=2,
        next_stage=CURRICULUM_STAGES[i+1] if i+1<len(CURRICULUM_STAGES) else None,
        current_engineering_scope=(i==0),native_weighted_sampler_admitted=False,
        runtime_authorized=False,scientific_accepted=False)


def continuation_retention_schedule(completed):
    """Prospective whole-rollout retention policy, never deletion authority.

    Predecessor aliases remain within the same rollout. Preserve entire audit
    windows and recent raw trees; future retirement requires a durable,
    independently verified successor and a separate approved evidence contract.
    Incomplete/STOP and historical evidence are outside this schedule.
    """
    need(type(completed) is int and 0<=completed<=ROLLOUTS,
         'continuation retention completed rollout count')
    audit={1,10,19,ROLLOUTS}
    recent=set(range(max(1,completed-1),completed+1))
    retained=sorted(set(range(1,completed+1))&(audit|recent))
    older=sorted(set(range(1,completed+1))-set(retained))
    return dict(schema='LF1_CONTINUATION_RETENTION_PROPOSAL_1',
        completed=completed,full_audit_rollouts=sorted(audit),
        keep_recent=2,protected_complete_raw_rollouts=retained,
        review_for_future_compaction=older,retain_all_checkpoints=True,
        retain_failure_and_historical=True,delete_authorized=False,
        compact_contract_admitted=False)


def continuation_block_contract(block,*,stage='LF1',tier=0):
    """Budget proposal for exact parent continuation; no runtime grant."""
    from .lf1_p1_state import continuation_counters
    need(type(block) is int and 1<=block<=MAX_BLOCKS,'continuation block')
    initial=continuation_counters(1+(block-1)*ROLLOUTS)
    final=continuation_counters(1+block*ROLLOUTS)
    return dict(schema='LF1_CONTINUATION_BLOCK_CONTRACT_1',block=block,
        curriculum=progressive_curriculum(stage,tier),
        retention=continuation_retention_schedule(0),
        initial=initial,final=final,fresh_rows=ROLLOUTS*ROWS,
        fresh_optimizer_updates=ROLLOUTS*UPDATES,
        new_initial_lanes=LANES-256 if block==1 else 0,
        prior_lanes_retained=256 if block==1 else LANES,
        runtime_authorized=False,resource_qualified=False)


def budget(block):
    need(type(block) is int and 1<=block<=MAX_BLOCKS,'block index')
    controls=ROLLOUTS*ROWS
    initial=LANES if block==1 else 0
    train=dict(control_transitions=controls,optimizer_updates=ROLLOUTS*UPDATES,
               reset_cap=initial+controls,initial_resets=initial,
               integration_cap=10*controls,forward_cap=12*controls+initial,
               cpu_forward_cap=0)
    # Evaluation is separate frozen-policy research screening after block 2.
    n=160 if block>=2 else 0
    ev=dict(trials=n,control_cap=n*500,reset_cap=n,integration_cap=n*5000,
            forward_cap=n*5501,optimizer_updates=0,cpu_forward_cap=0)
    return dict(block=block,train=train,evaluation=ev,
                resources=dict(gpu_total_mib=12288,gpu_used_mib_exclusive=11673,
                               sample_interval_seconds=2,rollout_deadline_seconds=3600,
                               block_deadline_seconds=147600,artifact_bytes=268435456,
                               snapshot_bytes=1073741824,log_bytes=16777216,
                               attempt_bytes=None,free_reserve_bytes=None),
                numerical_approved=False,runtime_authorized=False)


def seed_plan(historical,qualification):
    """Deterministic prospective TRAIN-research seeds; no holdout claim."""
    for seq,n in ((historical,159),(qualification,22)):
        need(type(seq) in (list,tuple) and len(seq)==n and
             all(type(x) is int and 0<=x<2**32 for x in seq) and len(set(seq))==n,'seed inventory')
    need(not set(historical)&set(qualification),'qualification exclusion collision')
    blocked=set(historical)|set(qualification)
    excluded_sha=sha(canonical(sorted(blocked)))
    used=set(blocked)
    def draw(label):
        for retry in range(1024):
            value=int.from_bytes(hashlib.sha256(canonical([DOMAIN,excluded_sha,label,retry])).digest()[:4],'big')
            if value not in used:
                used.add(value)
                return value
        raise ValueError('seed derivation exhausted')
    train=draw('fresh-train-root')
    rounds={str(b):[draw('screen/%d/%d'%(b,i)) for i in range(32)] for b in range(2,17)}
    return dict(domain=DOMAIN,excluded_count=len(blocked),excluded_sha256=excluded_sha,
                train_root=train,evaluation_rounds=rounds,holdout=False,
                complete_registry_approved=False,numerical_approved=False,runtime_authorized=False)


PILOT_JOURNALS=('LF1_P0_PILOT_JOURNAL_1','LF1_P0_PILOT_RECOVERY_JOURNAL_1')
CONTINUATION_JOURNAL='LF1_P0_CONTINUATION_BLOCK_JOURNAL_1'


def header(block,lineage,initial,source,contract,seed_sha,*,pilot_held=False,recovered=False,continuation=False):
    need(type(block) is int and 1<=block<=MAX_BLOCKS,'block')
    need(all(digest(v) for v in (lineage,initial,contract,seed_sha)) and digest(source,40),'header digest')
    need(type(pilot_held) is bool and (not pilot_held or block==1),'LF1 journal pilot scope')
    need(type(recovered) is bool and (not recovered or (pilot_held and lineage!=contract)),
         'LF1 recovered journal distinct lineage')
    need(type(continuation) is bool and not (continuation and (pilot_held or recovered)),
         'LF1 continuation journal scope')
    return dict(schema=CONTINUATION_JOURNAL if continuation else PILOT_JOURNALS[int(recovered)] if pilot_held else 'LF1_P0_BLOCK_JOURNAL_1',block=block,lineage=lineage,
                initial=initial,source=source,contract=contract,seed_sha=seed_sha)


def record(previous,event):
    """Canonical hash-linked envelope. Persist and fsync BEFORE each operation."""
    need(type(event) is dict and type(event.get('kind')) is str,'event')
    seq=0 if previous is None else previous['seq']+1
    prev=None if previous is None else sha(canonical(previous))
    return dict(seq=seq,previous=prev,event=json.loads(canonical(event)))


def replay(expected_header,records):
    """Strict host journal replay. Does NOT independently prove raw evidence or commit.

    Each collect is charged full prospective ROWS on BEGIN; END gives executed
    controls only on complete collection. SGD attempts/completions are counted
    separately. An incomplete rollout/block never produces a committed parent.
    """
    need(type(expected_header) is dict,'header type')
    pilot_held=expected_header.get('schema') in PILOT_JOURNALS
    recovered=expected_header.get('schema')==PILOT_JOURNALS[1]
    continuation=expected_header.get('schema')==CONTINUATION_JOURNAL
    need(expected_header==header(
        expected_header['block'],expected_header['lineage'],expected_header['initial'],
        expected_header['source'],expected_header['contract'],expected_header['seed_sha'],pilot_held=pilot_held,
        recovered=recovered,continuation=continuation),'header identity')
    rows,rollouts=ROWS,ROLLOUTS
    if pilot_held:
        from .lf1_r4_candidate import wp5_contract
        proposal=wp5_contract(pilot_held=True)
        rows,rollouts=proposal['controls'],1
        need((rows,proposal['updates'])==(256*UNROLL,UPDATES),'LF1 journal pilot contract')
    need(type(records) is list and 0<len(records)<=1+rollouts*(3+2*UPDATES)+1,'journal bound')
    last=None
    roll=0; updates=0; attempted_updates=0; complete_controls=0; charged_controls=0
    stage='header'; state=expected_header['initial']; candidate=None
    for row in records:
        need(type(row) is dict and set(row)=={'seq','previous','event'} and type(row['seq']) is int,'envelope schema')
        e=row['event']
        need(canonical(row)==canonical(record(last,e)),'journal chain')
        k=e['kind']
        if stage=='header':
            need(canonical(e)==canonical(dict(kind='header',value=expected_header)),'header record')
            stage='collect'
        elif stage=='collect':
            event=(dict(kind='recover_begin',rollout=roll,before=state,original_plan=expected_header['lineage'])
                   if recovered else dict(kind='collect_begin',rollout=roll,before=state))
            need(roll<rollouts and canonical(e)==canonical(event),'collect begin')
            if not recovered:charged_controls+=rows
            stage='pre_sgd'
        elif stage=='pre_sgd':
            need(set(e)=={'kind','rollout','controls','behavior_packet','physical_packet','gae_packet'}
                 and k=='pre_sgd' and type(e['rollout']) is int and e['rollout']==roll
                 and type(e['controls']) is int and e['controls']==rows
                 and all(digest(e[x]) for x in ('behavior_packet','physical_packet','gae_packet')),'pre-SGD binding')
            complete_controls+=rows
            stage='sgd_begin'
        elif stage=='sgd_begin':
            need(canonical(e)==canonical(dict(kind='sgd_begin',rollout=roll,update=updates%UPDATES)),'SGD begin')
            attempted_updates+=1
            stage='sgd_end'
        elif stage=='sgd_end':
            need(set(e)=={'kind','rollout','update','metrics'} and k=='sgd_end'
                 and type(e['rollout']) is int and e['rollout']==roll and type(e['update']) is int
                 and e['update']==updates%UPDATES and digest(e['metrics']),'SGD end')
            updates+=1
            stage='rollout_end' if updates%UPDATES==0 else 'sgd_begin'
        elif stage=='rollout_end':
            need(set(e)=={'kind','rollout','after'} and k=='rollout_end'
                 and type(e['rollout']) is int and e['rollout']==roll
                 and digest(e['after']) and e['after']!=state,'rollout candidate')
            state=e['after'];roll+=1
            stage='snapshot' if roll==rollouts else 'collect'
        elif stage=='snapshot':
            b=expected_header['block']
            if continuation:
                from .lf1_p1_state import continuation_counters
                counters=continuation_counters(1+b*rollouts)
                steps,adam=counters['env_steps'],counters['optimizer_updates']
            else:steps,adam=b*rollouts*rows,b*rollouts*UPDATES
            need(canonical(e)==canonical(dict(kind='snapshot',sha256=state,env_steps=steps,
                         optimizer_updates=adam)),'snapshot counter binding')
            candidate=state;stage='end'
        else:
            raise ValueError('record after candidate')
        last=row
    cumulative={}
    if continuation:
        from .lf1_p1_state import continuation_counters
        cumulative=dict(cumulative_counters=continuation_counters(1+(expected_header['block']-1)*ROLLOUTS+roll))
    return dict(candidate=candidate,completed_rollouts=roll,charged_control_cap=charged_controls,**cumulative,
                completed_collection_controls=0 if recovered else complete_controls,
                **({'recovered_training_rows':complete_controls} if recovered else {}),attempted_updates=attempted_updates,
                completed_updates=updates,pending=None if stage=='end' else stage,
                journal_sha256=sha(canonical(records)),structural_complete=stage=='end',
                raw_evidence_verified=False,committed=False,runtime_authorized=False)


def read_journal(path,max_bytes=16777216):
    """No following symlinks, no ignored/truncated trailing rows, canonical JSONL."""
    p=Path(path)
    need(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=max_bytes,'journal path/bound')
    raw=p.read_bytes()
    need(len(raw)<=max_bytes and raw.endswith(b'\n') and b'\r' not in raw,'journal size/truncation')
    records=[]
    for line in raw.splitlines():
        e=json.loads(line)
        need(canonical(e)==line,'noncanonical journal')
        records.append(e)
    return records


class JournalWriter:
    """Exclusive append-only source primitive; no dispatch or commit authority."""
    def __init__(self,path,expected_header,max_bytes=16777216):
        self.path=Path(path)
        self.expected_header=expected_header
        self.max_bytes=max_bytes
        need(type(max_bytes) is int and 0<max_bytes<=16777216,'journal cap')
        need(not self.path.parent.is_symlink(),'journal parent')
        self.out=self.path.open('xb')
        self.records=[]
        self.size=0
        try:
            self.append(dict(kind='header',value=expected_header))
        except BaseException:
            self.out.close()
            raise

    def append(self,event):
        # A failed or partial write consumes the journal; never retry in place.
        need(not self.out.closed,'journal closed')
        row=record(self.records[-1] if self.records else None,event)
        proposed=self.records+[row]
        status=replay(self.expected_header,proposed)
        raw=canonical(row)+b'\n'
        need(self.size+len(raw)<=self.max_bytes,'journal cap')
        try:
            need(self.out.write(raw)==len(raw),'journal write')
            self.out.flush();os.fsync(self.out.fileno())
        except BaseException:
            self.out.close()
            raise
        self.size+=len(raw)
        self.records=proposed
        return status

    def close(self):
        self.out.close()


def inspect_snapshot(np,raw,expected_sha,block):
    """Read actual typed packet and verify counters; not a restore or commit."""
    from .fullstate import decode_leaf_packet
    need(type(raw) is bytes and 0<len(raw)<=1073741824 and sha(raw)==expected_sha,'snapshot bytes')
    need(type(block) is int and 0<=block<=MAX_BLOCKS,'snapshot block')
    h,a=decode_leaf_packet(np,raw)
    counters={'env_steps':block*ROLLOUTS*ROWS,'optimizer_updates':block*ROLLOUTS*UPDATES,
              'rollouts':block*ROLLOUTS}
    for k,v in counters.items():
        x=a.get("['"+k+"']")
        need(x is not None and x.shape==() and x.dtype.kind in 'iu' and int(x)==v,'snapshot counter '+k)
    fields=('params','optimizer','normalizer','environment','collector_key','sgd_key')
    need(all(any(k.startswith("['"+name+"']") for k in a) for name in fields),'snapshot field inventory')
    for key in ('collector_key','sgd_key'):
        v=a.get("['"+key+"']")
        need(v is not None and v.shape==(2,) and v.dtype==np.uint32,'snapshot RNG '+key)
    return dict(block=block,sha256=expected_sha,bytes=len(raw),structure_sha256=h['structure_sha256'],
                leaf_schema=[dict(path=x['path'],shape=x['shape'],dtype=x['dtype']) for x in h['leaves']],
                **counters)


def check_candidate_snapshot(np,initial_raw,candidate_raw,expected_header,journal):
    """Independent hash/counter/typed inventory binding. Still HELD for raw
    behavior, physical, gradient and committed-reader admission."""
    status=replay(expected_header,journal)
    need(status['structural_complete'],'incomplete candidate')
    b=expected_header['block']
    start=inspect_snapshot(np,initial_raw,expected_header['initial'],b-1)
    end=inspect_snapshot(np,candidate_raw,status['candidate'],b)
    need(start['structure_sha256']==end['structure_sha256'] and start['leaf_schema']==end['leaf_schema'],
         'snapshot schema drift')
    return dict(status=status,initial=start,end=end,committed=False,runtime_authorized=False)


def target_plan(root):
    """Read-only source/seed closure for static phase; never calls native."""
    from . import native_qualification as nq
    from .numerical_proposal import historical_seed_floor,HISTORICAL_ROOT_HEAD,B5_SEED_SOURCE_BLOB,MTR_SEED_SOURCE_BLOB
    from .qualification_reader import validate_scientific_limits
    root=Path(root).resolve()
    raw=nq.git(root,'show','HEAD:'+nq.CONTRACT)
    need(sha(raw)==LF0_CONTRACT,'qualified LF0 contract drift')
    c=nq.validate_contract(nq.exact_json(raw))
    floor=historical_seed_floor(nq.git(root,'show',HISTORICAL_ROOT_HEAD+':G1_RESEARCH_RULES.md'),
                                nq.git(root,'cat-file','blob',B5_SEED_SOURCE_BLOB),
                                nq.git(root,'cat-file','blob',MTR_SEED_SOURCE_BLOB))
    need(floor['sha256']==nq.SEED_REVIEW_FLOOR_SHA,'exclusion floor drift')
    # Full historical bytes are checked by the preceding LF0 static suite.
    q=sum((c['seeds'][k] for k in ('N1','N3','N4','N5')),[])
    plan=seed_plan(floor['excluded_seeds'],q)
    limits=validate_scientific_limits(scientific_candidate())
    return dict(schema='LF1_P0_HELD_PLAN_1',lf0_authority=LF0_AUTH,lf0_contract=LF0_CONTRACT,
                scientific_limits=limits,seed_plan=plan,seed_plan_sha256=sha(canonical(plan)),
                budgets=[budget(b) for b in range(1,17)],
                numerical_approved=False,runtime_authorized=False)


if __name__=='__main__':
    import sys
    need(sys.argv[1:]==['static-plan'],'LF1-P0 HELD: static-plan only')
    print('LF1_P0_HELD_PLAN '+canonical(target_plan(Path(__file__).resolve().parents[2])).decode(),flush=True)
