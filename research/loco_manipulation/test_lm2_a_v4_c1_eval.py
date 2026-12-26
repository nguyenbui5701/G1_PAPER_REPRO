"""CPU-only C1 evaluator regression, including optional real R2 evidence."""
import os
from pathlib import Path
import unittest
import numpy as np
from . import lm2_a_v4_c1_eval as e
from .test_lm2_a_eval import trace, CONSTANTS

def synth(candidate_error=.10,candidate_tilt=20.,candidate_track=.10,initial_only=False):
    rows=[]
    for j in e.schedule():
        ref=j["mode"]=="R38"
        t={k:x[:,:e.H].copy() for k,x in trace(j,error=.22 if ref else candidate_error,
            tilt=50. if ref else candidate_tilt,tracking=.10 if ref else candidate_track).items()}
        if initial_only and not ref:t["holder_error"][:,32:]=.3
        rows.extend(e.reduce_trace(t,j,*CONSTANTS))
    return rows

class C1Tests(unittest.TestCase):
    def test_budget(self):
        jobs=e.schedule()
        self.assertEqual(sum(j["charged_controls"] for j in jobs),2048)
        self.assertEqual(len(jobs),4)
        for a,b in zip(jobs[::2],jobs[1::2]):
            self.assertEqual(a["conditions"],b["conditions"])
            self.assertNotEqual(a["mode"],b["mode"])
        self.assertEqual(len({c["seed"] for j in jobs[::2] for c in j["conditions"]}),16)
        self.assertFalse(e.contract()["training_authorized"])
        self.assertEqual(e.contract()["optimizer_updates"],0)
        self.assertEqual(e.ev.H,500)
    def test_pass_not_promotion(self):
        got=e.report_rows(synth())
        self.assertEqual(got["disposition"],"C1_PASS_REVIEW")
        self.assertFalse(got["next_stage_authorized"])
        self.assertFalse(got["scientific_acceptance"])
        self.assertIsNone(got["parent_selected"])
    def test_hold_and_tracking(self):
        for kw in (dict(candidate_error=.2),dict(candidate_tilt=31.),dict(initial_only=True),dict(candidate_track=.5)):
            self.assertEqual(e.report_rows(synth(**kw))["disposition"],"HOLD_C1")
    def test_incomplete_duplicate(self):
        rows=synth()
        self.assertEqual(e.report_rows(rows[:-1])["disposition"],"INCOMPLETE")
        with self.assertRaises(RuntimeError):e.report_rows(rows+[rows[0]])
    def test_terminal_cannot_credit_padding(self):
        j=e.schedule()[0]
        t={k:x[:,:e.H].copy() for k,x in trace(j).items()}
        t["done"][0,3]=t["terminal"][0,3]=1
        for x in t.values():x[0,4:]=0
        row=e.reduce_trace(t,j,*CONSTANTS)[0]
        self.assertFalse(row["survived"])
        self.assertEqual(row["c1_max_streak"],3)
        self.assertEqual(row["c1_settled_controls"],0)
    @unittest.skipUnless(os.environ.get("LM2_V4_R2_FIXTURE"),"No R2 fixture")
    def test_actual_r2(self):
        got,_=e.retained(Path(os.environ["LM2_V4_R2_FIXTURE"]))
        self.assertEqual(got["ledger"]["optimizer_updates"],96)
        self.assertEqual(got["checkpoints"][0]["label"],"V4_C1_4")
