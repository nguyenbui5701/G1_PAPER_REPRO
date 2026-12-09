"""Distinct NDC2 projection over exact NDC1 held sources."""
from . import scphc_r4_ndc_live_sources as prior
from .scphc_r4_ndc_live_sources import canonical, sha, once, entry, generated, bind_reader, verify_receipt, STATIC_HEAD, RECEIPT_SHA

OUTPUT='m463_runs/m470_h4_iarl_v1_scphc_r4_ndc2'
ROLE='IARL_V1_SCPHC_R4_NDC2_CHILD_ROLE'
BOOT_ROLE='IARL_V1_SCPHC_R4_NDC2_BOOTSTRAP_SHA256'


def plan(raw, held):
    sources,_=prior.plan(raw,held)
    sources['worker']=once(sources['worker'], "'m463_iarl_v1_scphc_r4_ndc1_generated'", "'m463_iarl_v1_scphc_r4_ndc2_generated'")
    sources['supervisor']=once(sources['supervisor'], 'R4_NDC1_LAUNCHER_PID', 'R4_NDC2_LAUNCHER_PID')
    sources['supervisor']=once(sources['supervisor'], 'R4_NDC1_EXACT_SOURCE_ADMISSION_PASS', 'R4_NDC2_EXACT_SOURCE_ADMISSION_PASS')
    entry(sources['worker'],'ptr_clear_lat_worker','ndc_worker_gate')
    entry(sources['supervisor'],'supervisor','ndc_supervisor_gate')
    return sources,dict(status='NDC2_LIVE_SOURCE_PLAN_HELD',production_authorized=False)

def verify_projection_parity(sources, prior_pins):
    """Reverse only distinct namespace edits and match the accepted NDC1 seal."""
    prior.req(set(sources)==set(prior_pins)=={'worker','reader','generated','supervisor','factory'},'NDC2_PARITY_INVENTORY')
    restored=dict(sources)
    restored['worker']=once(restored['worker'], "'m463_iarl_v1_scphc_r4_ndc2_generated'", "'m463_iarl_v1_scphc_r4_ndc1_generated'")
    restored['supervisor']=once(restored['supervisor'],'R4_NDC2_LAUNCHER_PID','R4_NDC1_LAUNCHER_PID')
    restored['supervisor']=once(restored['supervisor'],'R4_NDC2_EXACT_SOURCE_ADMISSION_PASS','R4_NDC1_EXACT_SOURCE_ADMISSION_PASS')
    prior.req({k:sha(v.encode()) for k,v in restored.items()}==prior_pins,'NDC2_PARITY')
