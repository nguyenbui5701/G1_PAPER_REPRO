"""Distinct NDC3 projection over exact NDC1 held sources."""
from . import scphc_r4_ndc_live_sources as prior
from .scphc_r4_ndc_live_sources import canonical, sha, once, entry, generated, bind_reader, verify_receipt, STATIC_HEAD, RECEIPT_SHA

OUTPUT='m463_runs/m470_h4_iarl_v1_scphc_r4_ndc3'
ROLE='IARL_V1_SCPHC_R4_NDC3_CHILD_ROLE'
BOOT_ROLE='IARL_V1_SCPHC_R4_NDC3_BOOTSTRAP_SHA256'


def plan(raw, held):
    sources,_=prior.plan(raw,held)
    sources['worker']=once(sources['worker'], "'m463_iarl_v1_scphc_r4_ndc1_generated'", "'m463_iarl_v1_scphc_r4_ndc3_generated'")
    sources['supervisor']=once(sources['supervisor'], 'R4_NDC1_LAUNCHER_PID', 'R4_NDC3_LAUNCHER_PID')
    sources['supervisor']=once(sources['supervisor'], 'R4_NDC1_EXACT_SOURCE_ADMISSION_PASS', 'R4_NDC3_EXACT_SOURCE_ADMISSION_PASS')
    entry(sources['worker'],'ptr_clear_lat_worker','ndc_worker_gate')
    entry(sources['supervisor'],'supervisor','ndc_supervisor_gate')
    return sources,dict(status='NDC3_LIVE_SOURCE_PLAN_HELD',production_authorized=False)

def verify_projection_parity(sources, prior_pins):
    """Reverse only distinct namespace edits and match the accepted NDC1 seal."""
    prior.req(set(sources)==set(prior_pins)=={'worker','reader','generated','supervisor','factory'},'NDC3_PARITY_INVENTORY')
    restored=dict(sources)
    restored['worker']=once(restored['worker'], "'m463_iarl_v1_scphc_r4_ndc3_generated'", "'m463_iarl_v1_scphc_r4_ndc1_generated'")
    restored['supervisor']=once(restored['supervisor'],'R4_NDC3_LAUNCHER_PID','R4_NDC1_LAUNCHER_PID')
    restored['supervisor']=once(restored['supervisor'],'R4_NDC3_EXACT_SOURCE_ADMISSION_PASS','R4_NDC1_EXACT_SOURCE_ADMISSION_PASS')
    prior.req({k:sha(v.encode()) for k,v in restored.items()}==prior_pins,'NDC3_PARITY')


def verify_previous_projection(sources,pins):
    """Only namespace edits relative to the consumed NDC2 seal are allowed."""
    prior.req(set(pins)==set(sources)|{'collision'},'NDC3_PREVIOUS_INVENTORY')
    restored=dict(sources)
    restored['worker']=once(restored['worker'],"'m463_iarl_v1_scphc_r4_ndc3_generated'","'m463_iarl_v1_scphc_r4_ndc2_generated'")
    restored['supervisor']=once(restored['supervisor'],'R4_NDC3_LAUNCHER_PID','R4_NDC2_LAUNCHER_PID')
    restored['supervisor']=once(restored['supervisor'],'R4_NDC3_EXACT_SOURCE_ADMISSION_PASS','R4_NDC2_EXACT_SOURCE_ADMISSION_PASS')
    prior.req({k:sha(v.encode()) for k,v in restored.items()}=={k:v for k,v in pins.items() if k!='collision'},'NDC3_PREVIOUS_PARITY')
