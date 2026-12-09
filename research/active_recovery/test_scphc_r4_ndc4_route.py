"""Fail-closed NDC4 authority and source projection regressions (no native calls)."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from . import scphc_r4_ndc4_authority as a
from . import scphc_r4_ndc4_runtime as r
from . import scphc_r4_ndc4_live_sources as live
from . import scphc_r4_ndc4_guard_evidence as g
from . import scphc_r4_ndc4_static as history

ROOT=Path(__file__).resolve().parents[2]

class RouteTests(unittest.TestCase):
    def test_contract_preserved(self):
        prior=a.ndc3.contract(ROOT)
        self.assertEqual(hashlib.sha256(live.canonical(prior)).hexdigest(),history.CONTRACT_SHA)
        c=a.contract(ROOT)
        self.assertEqual(c['inherited_numerical_contract_sha256'],history.CONTRACT_SHA)
        self.assertEqual(c['prior_marker'],a.ndc3.MARKER)
        self.assertEqual(c['proposed_marker'],a.MARKER)
        self.assertEqual(c['focused_count'],a.FOCUSED_COUNT)
        self.assertNotEqual(c['output'],prior['output'])
        for key in prior:
            if key not in ('id','output','prior_marker','proposed_marker','prior_authorized_head',
                           'focused_count','inherited_focused_count','prior_stop_evidence','prior_stop_outer'):
                self.assertEqual(c[key],prior[key])

    def test_exact_history_and_generated_projection(self):
        p=history.verify_stop(ROOT)
        raw=p.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),g.NDC3_GENERATED_SHA)
        q=g.project_generated(raw.decode())
        self.assertEqual(r.generated_sha(ROOT),hashlib.sha256(q.encode()).hexdigest())
        live.entry(q,'train','_r4_ndc_generated_gate')
        self.assertIn("r12_guard_committed_rollouts",q)
        self.assertIn("NDC4_GUARD_EVIDENCE_INCONSISTENT",q)
        self.assertIn("jax.lax.cond(r12_valid,r12_update,r12_reject,None)",q)

    def test_root_transition_requires_exact_close_and_open(self):
        old=a.git(ROOT,'show',history.NDC3_HEAD+':'+a.ROOT)
        lines=[line for line in old.splitlines(keepends=True) if line.startswith((a.OLD+': ').encode())]
        self.assertEqual(len(lines),1)
        closed=old.replace(lines[0],b'',1)
        auth={'id':a.ID,'promotion_authorized':False}
        opened=closed+(a.MARKER+': ').encode()+live.canonical(auth)+b'\n'
        a.root_transition(old,closed,opened,auth)
        for invalid in (opened+b'\n',old,closed):
            with self.assertRaises(ValueError):a.root_transition(old,closed,invalid,auth)
        with self.assertRaises(ValueError):a.root_transition(old,closed+b'\n',opened,auth)

    def test_legacy_roles_and_reserved_namespace_rejected(self):
        with self.assertRaises(ValueError):r.require_role_environment('static',{'IARL_V1_SCPHC_R4_NDC3_CHILD_ROLE':'producer'})
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/r.OUT
            out.parent.mkdir(parents=True)
            r.require_unused_route(root)
            Path(str(out)+'_outer.log').touch()
            with self.assertRaises(ValueError):r.require_unused_route(root)
            Path(str(out)+'_outer.log').unlink()
            out.symlink_to(root/'missing')
            with self.assertRaises(ValueError):r.require_unused_route(root)

if __name__=='__main__':unittest.main()
