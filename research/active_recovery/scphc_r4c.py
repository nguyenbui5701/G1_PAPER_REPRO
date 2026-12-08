"""Offline R4-C reporting only: no scheduler, native, or promotion authority."""
try:
    from . import scphc_r3_held as r3
except ImportError:
    import scphc_r3_held as r3


def describe(active, cohorts, *, calibration, diagnostic_reasons=()):
    """Preserve legacy precedence; expose all simultaneous blockers."""
    r3.require(isinstance(diagnostic_reasons, (list, tuple)) and
               all(type(v) is str and v for v in diagnostic_reasons), 'R4C_DIAGNOSTICS')
    nxt, primary = r3.propose_level(active, cohorts, calibration=calibration)
    rows = [r3.validate_half(x) for x in cohorts]
    t = {k: sum(x[k] for x in rows) for k in r3.FIELDS}
    ns = [sum(x[k] for k in ('safe','live_unsafe','live_other','terminal')) for x in rows]
    n, a = sum(ns), t['assigned']
    reasons = []
    for bad, reason in (
        (t['invalid'] > 0, 'INVALID'),
        (n < 24, 'LOW_RESOLVED'),
        (min(ns) < 8, 'LOW_COHORT_N'),
        (a == 0, 'NO_ASSIGNMENTS'),
        (5*t['exposed'] < 4*a, 'LOW_EXPOSURE'),
        (5*(a-n) > a, 'HIGH_UNRESOLVED'),
        (calibration != 'QUALIFIED', 'CALIBRATION_'+calibration),
        (n == 0, 'NO_RESOLVED'),
        (100*(n-t['terminal']) < 85*n, 'LOW_SURVIVAL'),
        (10*t['safe'] < 7*n, 'LOW_STRICT_RECOVERY')):
        if bad:
            reasons.append(reason)
    for i,(x,m) in enumerate(zip(rows,ns)):
        if not m:
            reasons.append('NO_RESOLVED_COHORT_'+str(i))
        elif 2*x['safe'] < m:
            reasons.append('LOW_STRICT_RECOVERY_COHORT_'+str(i))
    def ratio(x,y):
        return x/y if y else None
    return dict(status='R4C_REPORT_ONLY_HELD', active=active,
                legacy_primary=primary, hypothetical_next=nxt,
                concurrent_reasons=reasons,
                diagnostic_reasons=sorted(set(diagnostic_reasons)),
                totals=t, cohort_resolved=ns, calibration=calibration,
                exposure=ratio(t['exposed'],a), unresolved=ratio(a-n,a),
                survival=ratio(n-t['terminal'],n), strict_recovery=ratio(t['safe'],n),
                demotion_conjunction=all(m>0 and 10*x['safe']<3*m and
                    100*(m-x['terminal'])<85*m for x,m in zip(rows,ns)),
                actual_next=None, mastery=None, numerical_approved=False,
                production_authorized=False, promotion_authorized=False)


def describe_dual(active, chronological, eligible, *, calibration, diagnostic_reasons=()):
    """Separate historical formula output from prospective lane-cohort output.

    No assertion of native provenance or permission to apply either decision.
    Eligible totals must be a componentwise subset of chronological totals.
    Both sets describe the same active-level cell and epoch.
    """
    old = describe(active, chronological, calibration=calibration,
                   diagnostic_reasons=diagnostic_reasons)
    new = describe(active, eligible, calibration=calibration,
                   diagnostic_reasons=diagnostic_reasons)
    r3.require(all(new['totals'][k] <= old['totals'][k] for k in r3.FIELDS),
               'R4C_ELIGIBLE_SUBSET')
    return dict(status='R4C_DUAL_REPORT_ONLY_HELD',
                chronological=old, eligible_lane_cohorts=new,
                legacy_primary=old['legacy_primary'],
                eligible_primary=new['legacy_primary'],
                actual_next=None, mastery=None, numerical_approved=False,
                production_authorized=False, promotion_authorized=False)


def describe_original_epoch(np, chunks, active, tails, *, lanes=8192):
    """Original-command-only host integration; not native or B8 approval.

    tails maps (close tick, lane) to 100 supplied chronological witnesses.
    Each witness binds tick, lane, assignment tick, command and R3 tail row.
    Both cohort views derive from one validated R4-A replay. No bridge rows
    are admitted to this route. Raw native provenance is still required.
    """
    try:
        from . import scphc_r4a as a, hard30_extended as ext
    except ImportError:
        import scphc_r4a as a
        import hard30_extended as ext
    def same_command(value, cmd):
        return (isinstance(value,(tuple,list)) and len(value)==3 and
                all(type(v) in (int,float) for v in value) and tuple(value)==cmd)
    replay=a.replay_epoch(np,chunks,lanes=lanes)
    pending={}; used=set()
    labels={a.SAFE:'safe',a.UNSAFE:'live_unsafe',a.OTHER:'live_other'}
    for chunk in chunks:
        for event in chunk['records']:
            tick,lane,kind=(event[k] for k in ('tick','lane','kind'))
            if kind=='assign':
                cmd=tuple(map(r3.f32,ext.COMMANDS[event['motion']]))
                r3.require('variant' in event and event['variant'] is None and
                           same_command(event['command'],cmd),'R4C_ORIGINAL_IDENTITY')
                pending[lane]=(tick,cmd)
            elif kind=='close':
                assigned,cmd=pending.pop(lane)
                if event['outcome'] not in labels:
                    continue
                key=(tick,lane)
                r3.require(key in tails and key not in used,'R4C_TAIL_INVENTORY')
                used.add(key); witness=tails[key]
                r3.require(len(witness)==100,'R4C_TAIL_LENGTH')
                for age,w in enumerate(witness,1):
                    r3.require(set(w)=={'tick','lane','assigned','command','row'} and
                               all(type(w[k]) is int for k in ('tick','lane','assigned')) and
                               w['tick']==tick-100+age and w['lane']==lane and
                               w['assigned']==assigned and same_command(w['command'],cmd),
                               'R4C_TAIL_IDENTITY')
                r3.require(r3.classify_tail([w['row'] for w in witness])==labels[event['outcome']],
                           'R4C_TAIL_OUTCOME')
    r3.require(set(tails)==used,'R4C_TAIL_INVENTORY')
    eligible=a.progression_inputs(np,replay,active)
    count=replay['counts'].sum(axis=(3,4))
    edge=replay['pending'].sum(axis=(3,4))
    reports={}
    for i,key in enumerate(a.CELLS):
        level=active[key]; chronological=[]
        for half in (0,1):
            x=dict(zip(a.FIELDS,map(int,count[i,level,half])))
            x['pending_unexposed'],x['pending_exposed']=map(int,edge[i,level,half])
            chronological.append(x)
        reports[key]=describe_dual(level,chronological,eligible[key],calibration='UNKNOWN',
                                   diagnostic_reasons=['B8_EMPIRICAL_UNAPPROVED','NATIVE_PROVENANCE_UNVERIFIED'])
    return dict(status='R4_ORIGINAL_EPOCH_REFERENCE_HELD',reports=reports,
                tail_witness_count=len(used),native_verified=False,variant_route_verified=False,
                numerical_approved=False,actual_next=None,production_authorized=False)
