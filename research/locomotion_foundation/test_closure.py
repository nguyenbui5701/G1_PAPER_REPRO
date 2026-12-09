import hashlib
import tempfile
import unittest
from pathlib import Path
from .foundation_contract import BASIC, HORIZON, transition_cases
from .qualification_reader import gait_metrics,integrated_screen,proposed_budget,read_fullstate
from .fullstate import FIELDS,check_counters,write_snapshot,restore_snapshot,verify_initial_snapshot
from .numerical_proposal import proposal
from .source_projection import BINDING_ANCHORS


class ClosureTest(unittest.TestCase):
    def test_budget_includes_transitions(self):
        b=proposed_budget('LF1',0)
        self.assertEqual(b['steady_trials'],96)
        self.assertEqual(b['transition_trials'],64)
        self.assertEqual(b['eval_physical_cap'],80000)
        self.assertEqual(b['eval_reset_cap'],160)
        self.assertFalse(b['numerical_approved'])

    def test_missing_inventory_cannot_pass(self):
        r=integrated_screen('LF1',0,range(32),{}, {}, {})
        self.assertFalse(r['steady']['screen_pass'])
        self.assertEqual(r['transition_missing'],64)
        self.assertIsNone(r['integrated_pass'])

    def test_gait_loaded_only_and_transfer(self):
        rows=[(1.,0.,.2,9.,[0.]*29)]*250+[(0.,1.,9.,.1,[0.]*29)]*250
        g=gait_metrics(rows)
        self.assertEqual(g['support_ticks'],[0,250,250,0])
        self.assertEqual(g['touchdowns'],[0,1])
        self.assertAlmostEqual(g['loaded_slip_distance'][0],1.)
        self.assertAlmostEqual(g['loaded_slip_distance'][1],.5)
        self.assertEqual(g['target_rate_rms'],0.)
        with self.assertRaises(ValueError): gait_metrics(rows[:-1])

    def test_snapshot_digest_and_exclusive(self):
        class Serializer:
            @staticmethod
            def to_bytes(state): return b'typed-test'
            @staticmethod
            def from_bytes(template,raw): return template
        state={k:None for k in FIELDS}
        state.update(rollouts=38,env_steps=9961472,optimizer_updates=1520)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ckpt'
            rec=write_snapshot(Serializer,state,p,100)
            self.assertEqual(restore_snapshot(Serializer,state,p,rec),state)
            with self.assertRaises(FileExistsError): write_snapshot(Serializer,state,p,100)
            p.write_bytes(b'bad')
            with self.assertRaises(ValueError): read_fullstate(p,rec['sha256'],rec['bytes'])

    def test_counter_rejection(self):
        s={k:None for k in FIELDS}
        s.update(rollouts=38,env_steps=9961472,optimizer_updates=1520)
        self.assertEqual(check_counters(s),1)
        for k,v in [('rollouts',1),('env_steps',False),('optimizer_updates',1519)]:
            with self.assertRaises(ValueError): check_counters({**s,k:v})

    def test_proposal_held(self):
        p=proposal()
        self.assertEqual(p['training']['train_cap'],398458880)
        self.assertFalse(p['runtime_authorized'])
        self.assertFalse(p['numerical_approved'])
        self.assertIsNone(p['actual_next'])
        self.assertTrue(p['unresolved'])

    def test_binding_anchor_inventory(self):
        self.assertEqual(len(BINDING_ANCHORS),6)
        self.assertEqual(len({a for a,b in BINDING_ANCHORS}),6)

    def test_reset_projection_uses_forward_witness(self):
        text=''.join(b for a,b in BINDING_ANCHORS)
        self.assertIn('reset_slip, reset_valid, reset_load, reset_by_foot = self._lf0_slip_witness(data)',text)
        self.assertIn('"lf0_contact_valid": reset_valid',text)
        self.assertNotIn('"lf0_contact_valid": jp.array(True)',text)

    def test_zero_snapshot_cannot_be_production_parent(self):
        class Serializer:
            @staticmethod
            def to_bytes(state): return b'initial-test'
            @staticmethod
            def from_bytes(template,raw): return template
        state={k:None for k in FIELDS}
        state.update(rollouts=0,env_steps=0,optimizer_updates=0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'initial'
            rec=write_snapshot(Serializer,state,p,100)
            self.assertEqual(verify_initial_snapshot(Serializer,state,p,rec),state)
            with self.assertRaises(ValueError): restore_snapshot(Serializer,state,p,rec)
            with self.assertRaises(ValueError): verify_initial_snapshot(Serializer,state,p,{**rec,'optimizer_updates':1})

    def test_endpoint_physical_witness_binding(self):
        text=''.join(b for a,b in BINDING_ANCHORS)
        self.assertIn('self._lf0_physical_sample(data)',text)
        self.assertIn('"lf0_physical": reset_physical',text)
        self.assertIn('state.info["lf0_physical"]',text)

    def test_qualification_audit_has_no_update_calls(self):
        import ast
        from . import scratch_ppo
        tree=ast.parse(Path(scratch_ppo.__file__).read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='audit_rollout')
        names={n.attr for n in ast.walk(fn) if isinstance(n,ast.Attribute)}
        self.assertFalse(names.intersection({'update','apply_updates','value_and_grad'}))
