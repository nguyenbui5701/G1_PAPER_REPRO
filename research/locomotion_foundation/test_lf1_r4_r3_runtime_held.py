"""Synthetic held R3 orchestration regressions; no native imports or dispatch."""
import tempfile
import unittest
from pathlib import Path
from . import lf1_r4_r3_runtime_held as r

class R3RuntimeHeldTest(unittest.TestCase):
    def plan(self):
        return r.plan('a'*40,'b'*40)

    def report(self,passed=True):
        return dict(measurement_valid=True,logical_solve_records=11,solver_reports=[{}]*11,
            scientific_acceptance=False,runtime_authorized=False,production_authorized=False,
            physical=dict(historical=dict(historical_gate='PASS' if passed else 'FAIL',
                historical_identity=passed,batch_context_parity_verified=False)))

    def test_plan_scope_and_no_authority(self):
        p=self.plan()
        self.assertEqual((p['controls'],p['integrations'],p['forwards']),(49,490,539))
        self.assertEqual(p['packet_bytes_cap'],49*4*1024*1024)
        self.assertNotEqual(p['slot'],r.old.SLOT)
        self.assertFalse(p['runtime_authorized'])
        with self.assertRaises(RuntimeError):r.require_grant()
        for k,v in [('controls',50),('runtime_authorized',True),('historical_mismatch_policy','CONTINUE')]:
            with self.assertRaises(ValueError):r.require_held_plan(dict(p,**{k:v}))

    def test_interface_receipt_rejects_substitution(self):
        with self.assertRaises(ValueError):r.interface_receipt(b'PASS')
        with self.assertRaises(ValueError):r.interface_receipt(b'x'*r.INTERFACE_BYTES)

    def test_complete_journal_and_independent_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=self.plan();calls=[];seen=[]
            def step(lane,tick):
                calls.append((lane,tick));return bytes([lane,tick])
            def validate(i,raw):
                self.assertEqual(raw,bytes(r.b.ROWS[i]));seen.append(i);return self.report()
            counts=r.execute_prefix(out,p,step,validate)
            self.assertEqual(calls,list(r.b.ROWS));self.assertEqual(counts['completed_controls'],49)
            seen.clear()
            result=r.read_prefix(out,p,validate,complete=True)
            self.assertEqual(seen,list(range(49)))
            self.assertEqual(result['journal_completed_controls'],49)
            self.assertIsNone(result['actual_completion'])
            self.assertFalse(result['actual_dispatch_proven'])
            with self.assertRaises(ValueError):r.execute_prefix(out,p,step,validate)

    def test_historical_fail_retains_unaccepted_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=self.plan();calls=[]
            def step(lane,tick):
                calls.append((lane,tick));return b'packet'
            with self.assertRaisesRegex(ValueError,'historical identity FAIL'):
                r.execute_prefix(out,p,step,lambda i,raw:self.report(False))
            self.assertEqual(len(calls),1)
            self.assertEqual({x.name for x in out.iterdir()},{'00.begin','00.leaf'})
            result=r.read_prefix(out,p,lambda i,raw:self.fail('pending accepted'),complete=False)
            self.assertEqual(result['counts']['reserved_controls'],1)
            self.assertEqual(result['counts']['completed_controls'],0)
            self.assertFalse(result['pending_packet']['validated'])
            self.assertIsNone(result['actual_completion'])
            pending=r.review_pending(out,p,lambda i,raw:self.report(False))
            self.assertEqual(pending['pending_report']['physical']['historical']['historical_gate'],'FAIL')
            self.assertFalse(pending['accepted'])
            self.assertFalse((out/'00.end').exists())
            with self.assertRaises(ValueError):r.read_prefix(out,p,lambda i,raw:self.report(),complete=True)

    def test_dispatch_error_charges_begin(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=self.plan()
            def fail(*args):raise RuntimeError('synthetic dispatch failure')
            with self.assertRaises(RuntimeError):r.execute_prefix(out,p,fail,lambda i,raw:self.report())
            result=r.read_prefix(out,p,lambda i,raw:self.report(),complete=False)
            self.assertEqual(result['counts']['reserved_integrations'],10)
            self.assertEqual(result['counts']['reserved_forwards'],11)
            self.assertIsNone(result['pending_packet'])
            (out/'02.leaf').write_bytes(b'out of order')
            with self.assertRaises(ValueError):r.read_prefix(out,p,lambda i,raw:self.report(),complete=False)

    def test_corrupted_completed_packet_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=self.plan()
            r.execute_prefix(out,p,lambda lane,tick:b'packet',lambda i,raw:self.report())
            (out/'00.leaf').write_bytes(b'tamper')
            with self.assertRaises(ValueError):r.read_prefix(out,p,lambda i,raw:self.report(),complete=True)


    def test_reuse_exact_role_projection_and_hold(self):
        raw=Path(r.old.__file__).read_bytes()
        projected=r.project_roles(raw)
        self.assertEqual(set(projected),{'controls','worker','supervisor','stop_prefix'})
        self.assertIn('bind_kernel(api,Path.cwd())',projected['controls'])
        self.assertIn('active_plan(),step,checked',projected['controls'])
        self.assertIn('warning_scope(slot)',projected['worker'])
        self.assertIn('t._run_monitored_child',projected['supervisor'])
        self.assertIn('storage_preflight(root)',projected['supervisor'])
        with self.assertRaises(ValueError):r.project_roles(raw+b' ')
        scope=r._private_roles()
        self.assertIs(scope['require_grant'],r.require_grant)
        self.assertIs(scope['execute_prefix'],r.execute_prefix)
        self.assertIs(scope['SLOT'],r.SLOT)
        with self.assertRaises(RuntimeError):r.worker()
        with self.assertRaises(RuntimeError):r.supervise()

    def test_runtime_boundary_receipt_rejects_substitution(self):
        with self.assertRaises(ValueError):r.boundary_receipt(b'PASS')
        with self.assertRaises(ValueError):r.boundary_receipt(b'x'*r.BOUNDARY_BYTES)
