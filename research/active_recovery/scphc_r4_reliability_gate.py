"""Source-only fail-closed R4 integration. Historical and native routes untouched."""
import math
try:
    from . import scphc_r4_l1_repair as repair, scphc_r4_curriculum_correction as correction
except ImportError:
    import scphc_r4_l1_repair as repair
    import scphc_r4_curriculum_correction as correction

COMPONENTS = ('stability','placement','transfer','priority','completion')

def req(ok, label):
    if not ok: raise ValueError('R4_RELIABILITY_'+label)


def reward_summary(report, *, verify_prefix):
    """Global descriptive totals, not anchor-specific attribution or gradients."""
    link=verify_prefix(report); rows=report['r4_records']; n=len(rows)
    req(0<n<=24 and link['receipt_count']==link['audited_chunks']==n,'PREFIX')
    prior=None; epochs=[]; keys=('eligible','unsafe_eligible','complete','completion_credit','base_abs_sum','delta_sum')+tuple(k+'_marginal_sum' for k in COMPONENTS)
    for j,row in enumerate(rows,1):
        req(row['index']==j and row['source']=='TRAIN' and row['committed'] is True and row['guarded'] is True and row['previous_sha256']==prior and row['sha256']==correction.sha(row),'CHAIN')
        prior=row['sha256']
    def totals(part):
        m={k:math.fsum(float(r['legacy']['iarl']['iarl_'+k]) for r in part) for k in keys}
        steps=sum((5,5,5,4)[(r['index']-1)%4]*262144 for r in part)
        req(all(math.isfinite(v) for v in m.values()) and 0<=m['unsafe_eligible']<=m['eligible']<=steps and 0<=m['completion_credit']<=m['complete']<=m['eligible'] and m['base_abs_sum']>=0,'REWARD_COUNTS')
        req(all(m[k].is_integer() for k in ('eligible','unsafe_eligible','complete','completion_credit')),'INTEGER')
        return dict(m,training=steps,eligible_fraction=m['eligible']/steps,unsafe_eligible_fraction=m['unsafe_eligible']/m['eligible'] if m['eligible'] else None,net_over_base_abs=m['delta_sum']/m['base_abs_sum'] if m['base_abs_sum'] else None)
    for i in range(n//4): epochs.append(dict(epoch=i+1,**totals(rows[4*i:4*i+4])))
    return dict(total=totals(rows),epochs=epochs,partial_chunks=n%4,source='TRAIN_GLOBAL_DESCRIPTIVE',gradient_attribution=None,production_authorized=False)


def baseline_guard(report, *, verify_prefix):
    """Prospective shadow CDF with R3 strict baseline proxy gate.
    Does NOT establish B8 or authorize application. No hard priority for unqualified baseline.
    """
    p=correction.proposal(report,verify_prefix=verify_prefix)
    rows=report['r4_learning_records'][-4:]; host=report['r4_records'][-4:]
    physical=sum(correction.np.asarray(x['physical_counts'],dtype=correction.np.int64) for x in host)
    rates=list(correction.rates_from_physical(physical)); result=[]
    for (group,cell,_),d in zip(correction.ANCHORS,p['details']):
        windows=correction.complete_pre(rows,group,d['level'])
        n=len(windows); safe=[0,0]; total=[0,0]
        for w in windows:
            k=w[0][0]%2; total[k]+=1
            safe[k]+=all(not (r[7]&255) and not (r[7]&512) for r in w)
        blockers=list(d['blockers'])
        if not n or 10*sum(safe)<7*n: blockers.append('PRE_STRICT_PROXY_LOW')
        if any(not t or 2*s<t for s,t in zip(safe,total)): blockers.append('PRE_COHORT_STRICT_PROXY_LOW')
        if not blockers: rates[cell]=d['proposed_rate']
        result.append(dict(d,strict_complete=sum(safe),strict_by_cohort=safe,baseline_blockers=blockers,
            shadow_treatment='KEEP_LEGACY_AND_PRIORITIZE_EASY_COMMAND_DESIGN' if blockers else 'CONSIDER_BOUNDED_HARD_PRIORITY_AFTER_B8',shadow_rate=rates[cell]))
    return dict(p,details=result,guarded_shadow_cdf=correction.cdf(rates),actual_cdf=None,matched_reference='REQUIRED',production_authorized=False)


class LatchedReportWriter:
    """A failed publish is irreversible for this instance, including post-rename errors."""
    def __init__(self): self.failed=False
    def __call__(self,path,report,*,storage_guard):
        req(not self.failed,'PERSISTENCE_LATCHED_STOP')
        try: return repair.write_report(path,report,storage_guard=storage_guard)
        except BaseException:
            self.failed=True
            raise


def project_worker(source):
    """Private repaired worker: instantiate latch before persist, preserve entry HOLD."""
    anchor='    def persist():\n'
    old=repair.REPLACEMENT
    new="        r4_latched_writer(out/'report.json',r,storage_guard=h4x_storage)\n"
    req(source.count(repair.HOLD)==source.count(anchor)==source.count(old)==1,'SOURCE_ANCHOR')
    candidate=source.replace(anchor,'    r4_latched_writer=r4_latched_writer_factory()\n'+anchor,1).replace(old,new,1)
    req(candidate.replace('    r4_latched_writer=r4_latched_writer_factory()\n','',1).replace(new,old,1)==source,'SOURCE_REVERSE')
    compile(candidate,'<R4 reliability HELD>','exec')
    return candidate


def held_namespace(root,joystick_source,*,learning_module=None):
    from . import scphc_r4_snapshot as snapshot
    ns,src=snapshot.held_namespace(root,joystick_source,learning_module=learning_module);src=dict(src)
    src['ptr_clear_lat_worker']=project_worker(src['ptr_clear_lat_worker'])
    ns['r4_latched_writer_factory']=LatchedReportWriter
    exec(compile(src['ptr_clear_lat_worker'],'<R4 reliability HELD>','exec'),ns)
    req(ns['ptr_clear_lat_worker'].__globals__ is ns,'NAMESPACE')
    return ns,src
