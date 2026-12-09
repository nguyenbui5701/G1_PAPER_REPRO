"""HELD diagnostic projection for the consumed NDC3 generated PPO source.
No native imports, runtime authority, marker, or modification of guard decisions.
The projection is not a production route; it requires independent integration.
"""
import hashlib

NDC3_GENERATED_SHA = '74720d9e23d7f262a270d068d66ef6fc873179edb32f913bbcc43cf5bc055b56'


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('NDC4_GUARD_ANCHOR')
    return source.replace(old, new, 1)


def project_variant(source):
    """Separate transaction, native physical, partition and conservation gates."""
    edits = (
        ("        bad=bad|xp.any(physical(xp,data,state.info,nxt.info,state.done,nxt.done))",
         "        guard_transaction=bad\n        guard_native=xp.any(physical(xp,data,state.info,nxt.info,state.done,nxt.done))\n        bad=bad|guard_native"),
        ("        bad=bad|eligible['bad']|part['bad']|left['bad']|right['bad']",
         "        guard_eligible=eligible['bad']\n        guard_partition=part['bad']\n        guard_left_edge=left['bad']\n        guard_right_edge=right['bad']\n        bad=bad|guard_eligible|guard_partition|guard_left_edge|guard_right_edge"),
        ("        bad=bad|a.partition_balance_bad(xp,split,left['edge'],right['edge'])",
         "        guard_balance=a.partition_balance_bad(xp,split,left['edge'],right['edge'])\n        bad=bad|guard_balance"),
        ("        bad=bad|physical_partition_bad(xp,physical_counts,split,left['edge'],right['edge'])",
         "        guard_physical_partition=physical_partition_bad(xp,physical_counts,split,left['edge'],right['edge'])\n        bad=bad|guard_physical_partition"),
        ("        return dict(environment=nxt,data=data,carry=candidate,bad=bad,payload=payload)",
         "        guard_evidence=dict(transaction=guard_transaction,native=guard_native,eligibility=guard_eligible,partition=guard_partition,left_edge=guard_left_edge,right_edge=guard_right_edge,balance=guard_balance,physical_partition=guard_physical_partition)\n        return dict(environment=nxt,data=data,carry=candidate,bad=bad,payload=payload,guard_evidence=guard_evidence)"),
    )
    for old, new in edits:
        source = once(source, old, new)
    compile(source, '<NDC4 held variant projection>', 'exec')
    return source


def project_learning(source):
    """Input is the exact private learning source AFTER nominal.project()."""
    edits = (
        ("        payload = dict(out['payload'], learning_ticks=z)",
         "        guard_evidence = dict(out['guard_evidence'], inherited=out['bad'], ticks=bad)\n        payload = dict(out['payload'], learning_ticks=z)"),
        ('            bad = bad | physical_bad',
         "            guard_evidence['physical'] = physical_bad\n            bad = bad | physical_bad"),
        ('            bad = bad | window_bad',
         "            guard_evidence['windows'] = window_bad\n            bad = bad | window_bad"),
        ("        payload['nominal_counts']=nominal", "        guard_evidence['nominal'] = nominal_bad\n        payload['nominal_counts']=nominal"),
        ('        return dict(out, bad=bad, payload=payload)',
         '        return dict(out, bad=bad, payload=payload, guard_evidence=guard_evidence)'),
    )
    for old, new in edits:
        source = once(source, old, new)
    compile(source, '<NDC4 held learning projection>', 'exec')
    return source


def project_generated(source):
    """Preserve all numerical predicates, metrics and atomic rollback."""
    if hashlib.sha256(source.encode()).hexdigest() != NDC3_GENERATED_SHA:
        raise ValueError('NDC4_GUARD_SOURCE_PIN')
    edits = (
        ("(data,r4_result['carry'],r4_result['bad'],r4_result['payload'])",
         "(data,r4_result['carry'],r4_result['bad'],r4_result['payload'],r4_result['guard_evidence'])"),
        ('(data,r4_carries,r4_bads,r4_payloads) = jax.lax.scan(',
         '(data,r4_carries,r4_bads,r4_payloads,r4_guard_evidence) = jax.lax.scan('),
        ('    r12_valid=~jnp.any(r12_bad)\n    for r12_leaf in jax.tree_util.tree_leaves((data,training_state,state)):\n      r12_valid=r12_valid & jnp.all(jnp.isfinite(r12_leaf))',
         '    r12_pre_finite=jnp.asarray(True)\n    for r12_leaf in jax.tree_util.tree_leaves((data,training_state,state)):\n      r12_pre_finite=r12_pre_finite & jnp.all(jnp.isfinite(r12_leaf))\n    r12_valid=(~jnp.any(r12_bad)) & r12_pre_finite'),
        ("    metrics['h4x_finite'] = h4x_finite.astype(jnp.float32)\n",
         "    metrics['h4x_finite'] = h4x_finite.astype(jnp.float32)\n"
         "    for name, flag in r4_guard_evidence.items():\n"
         "      metrics['r12_guard_'+name] = jnp.any(flag).astype(jnp.float32)\n"
         "    metrics['r12_guard_collector'] = r4_collect_bad.astype(jnp.float32)\n"
         "    metrics['r12_guard_pre_nonfinite'] = (~r12_pre_finite).astype(jnp.float32)\n"
         "    metrics['r12_guard_post_nonfinite'] = (r12_valid & ~h4x_finite).astype(jnp.float32)\n"
         "    metrics['r12_guard_rollouts_executed'] = jnp.asarray(1.,jnp.float32)\n"
         "    metrics['r12_guard_sgd_entered'] = r12_valid.astype(jnp.float32)\n"
         "    metrics['r12_guard_committed_rollouts'] = (r12_valid & h4x_finite).astype(jnp.float32)\n"),
        ("      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)",
         "      # Keep diagnostics in STOP evidence, not in the frozen success ledger.\n"
         "      guard_metrics={k:metrics.pop(k) for k in tuple(metrics) if k.startswith('r12_guard_')}\n"
         "      if any(float(guard_metrics[k])!=chunk_rollouts for k in ('r12_guard_rollouts_executed','r12_guard_sgd_entered','r12_guard_committed_rollouts')) or any(float(v)!=0. for k,v in guard_metrics.items() if k not in ('r12_guard_rollouts_executed','r12_guard_sgd_entered','r12_guard_committed_rollouts')):\n"
         "        if r12_abort_fn is not None: r12_abort_fn(idx+1,carry,{**metrics,**guard_metrics})\n"
         "        raise RuntimeError('NDC4_GUARD_EVIDENCE_INCONSISTENT')\n"
         "      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)"),
    )
    for old, new in edits:
        source = once(source, old, new)
    compile(source, '<NDC4 held generated projection>', 'exec')
    return source
