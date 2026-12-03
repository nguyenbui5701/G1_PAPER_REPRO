"""Reversible source-only RAC1 trainer projection. The execution HOLD is mandatory."""
import hashlib
from . import core
from ..lc import held as h
from ..lc.production import HELD_SHA


def make_held_source(source):
    """Input must be the exact qualified LC1 held generated source.

    No installed source is edited. The generated file cannot dispatch.
    """
    if hashlib.sha256(source.encode()).hexdigest()!=HELD_SHA:
        raise RuntimeError('RAC_LC_GENERATED_PIN')
    from ..v3 import config as c
    import m463_instrument_brax as b
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS+c.FIELDS
    fmt=lambda keys:"extra_fields=('truncation', "+', '.join(repr(k) for k in keys)+'),'
    edits=(
        ("  raise RuntimeError('IARL_LC_GENERATED_EXECUTION_HOLD')\n",
         "  raise RuntimeError('IARL_RAC_GENERATED_EXECUTION_HOLD')\n"),
        (fmt(fields),fmt(fields+core.FIELDS)),
        ('  from research.active_recovery.lc.integration import build_shadow_loss\n',
         '  from research.active_recovery.rac.integration import build_shadow_loss\n'),
        ('    from research.active_recovery.lc.integration import replay,reduce_replay,bind_credit\n',
         '    from research.active_recovery.lc.integration import reduce_replay\n'
         '    from research.active_recovery.rac.integration import replay_and_bind,census\n'),
        ("    r12_bad,iarl_derived=replay(jnp,data,{**r12_before,**ptr_before,**iarl_before},{**state.info,'iarl3_root_endpoint':root_endpoint(jnp,state.data)},ptr_before_done,state.done)\n"
         '    data,lc_bad,lc_tag,lc_reason=bind_credit(jnp,data,iarl_derived)\n'
         '    r12_bad=r12_bad|lc_bad\n',
         "    data,r12_bad,iarl_derived,lc_tag,lc_reason,rac_feedback=replay_and_bind(jnp,data,{**r12_before,**ptr_before,**iarl_before},{**state.info,'iarl3_root_endpoint':root_endpoint(jnp,state.data)},ptr_before_done,state.done,environment._rac_layout)\n"),
        ('    coverage.update(reduce_replay(jnp,data.reward,r12_extra,r12_bad,r12_valid,iarl_derived,lc_tag,lc_reason))\n',
         "    coverage.update(reduce_replay(jnp,r12_extra['iarl3_delivered'],r12_extra,r12_bad,r12_valid,iarl_derived,lc_tag,lc_reason))\n"
         '    rac_counts=census(jnp,data,iarl_derived,lc_tag,lc_reason,rac_feedback)\n'
         '    coverage.update({k:jnp.where(r12_valid,v,jnp.zeros_like(v)) for k,v in rac_counts.items()})\n'),
        ("if k.startswith('lc_loss_'):\n","if k.startswith(('lc_loss_','rac_loss_')):\n"),
        ("(metrics['lc_loss_shadow_nonfinite_visits']==0)\n",
         "(metrics['lc_loss_shadow_nonfinite_visits']==0) & (metrics['rac_loss_shadow_nonfinite_visits']==0)\n"),
        ("if k.startswith(('iarl3_','lc_')):\n","if k.startswith(('iarl3_','lc_','rac_')):\n"),
        ("if k.startswith(('iarl3_','lc_'))}\n","if k.startswith(('iarl3_','lc_','rac_'))}\n"),
    )
    out=h.project(source,edits)
    compile(out,'<RAC1 held generated>','exec')
    if out.count("raise RuntimeError('IARL_RAC_GENERATED_EXECUTION_HOLD')")!=1:
        raise RuntimeError('RAC_GENERATED_HOLD')
    return out
