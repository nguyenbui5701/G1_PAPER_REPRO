import hashlib
import tempfile
import unittest
from pathlib import Path
from .foundation_contract import BASIC, HORIZON, transition_cases
from .qualification_reader import gait_metrics,integrated_screen,proposed_budget,read_fullstate
from .fullstate import FIELDS,check_counters,write_snapshot,restore_snapshot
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
        self.assertEqual(len(BINDING_ANCHORS),5)
        self.assertEqual(len({a for a,b in BINDING_ANCHORS}),5)
