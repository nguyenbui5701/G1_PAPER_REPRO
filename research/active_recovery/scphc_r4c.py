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
