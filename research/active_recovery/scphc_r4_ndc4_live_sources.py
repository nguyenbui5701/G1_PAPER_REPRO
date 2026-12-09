"""NDC4 source-only projection from the sealed NDC3 plan."""
from . import scphc_r4_ndc3_live_sources as prior
from . import scphc_r4_ndc4_guard_evidence as guards
from .scphc_r4_ndc_live_sources import canonical, sha, once, entry, bind_reader, verify_receipt, STATIC_HEAD, RECEIPT_SHA

OUTPUT='m463_runs/m470_h4_iarl_v1_scphc_r4_ndc4'
ROLE='IARL_V1_SCPHC_R4_NDC4_CHILD_ROLE'
BOOT_ROLE='IARL_V1_SCPHC_R4_NDC4_BOOTSTRAP_SHA256'

def generated(held):
    return guards.project_generated(prior.generated(held))

def plan(raw,held,prior_pins,factory):
    sources,_=prior.plan(raw,held)
    sources['worker']=once(sources['worker'],'    def persist():\n',
        "    r['ndc_native_model']=ndc_model_witness(env,jax,np)\n    def persist():\n")
    sources['factory']=factory
    if set(prior_pins)!=set(sources)|{'collision'} or any(sha(v.encode())!=prior_pins[k] for k,v in sources.items()):
        raise ValueError('NDC4_NDC3_PROJECTION_PARITY')
    sources['generated']=guards.project_generated(sources['generated'])
    sources['worker']=once(sources['worker'],"'m463_iarl_v1_scphc_r4_ndc3_generated'","'m463_iarl_v1_scphc_r4_ndc4_generated'")
    sources['supervisor']=once(sources['supervisor'],'R4_NDC3_LAUNCHER_PID','R4_NDC4_LAUNCHER_PID')
    sources['supervisor']=once(sources['supervisor'],'R4_NDC3_EXACT_SOURCE_ADMISSION_PASS','R4_NDC4_EXACT_SOURCE_ADMISSION_PASS')
    entry(sources['worker'],'ptr_clear_lat_worker','ndc_worker_gate')
    entry(sources['supervisor'],'supervisor','ndc_supervisor_gate')
    entry(sources['generated'],'train','_r4_ndc_generated_gate')
    return sources
