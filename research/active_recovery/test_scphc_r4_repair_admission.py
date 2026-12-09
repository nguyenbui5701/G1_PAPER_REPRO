import os
import unittest
import zipfile
try:
    from . import scphc_r4_repair_admission as a
except ImportError:
    import scphc_r4_repair_admission as a

class TestAdmission(unittest.TestCase):
    def test_historical_sha_reject(self):
        with self.assertRaisesRegex(ValueError,'HISTORICAL_SHA'):a.historical_projection(b'wrong')
    @unittest.skipUnless(os.environ.get('R4_L1_ZIP'),'historical archive not mounted')
    def test_exact_historical_generated(self):
        with zipfile.ZipFile(os.environ['R4_L1_ZIP']) as z:
            names=[n for n in z.namelist() if n.endswith('/m463_brax_ppo_instrumented.py')]
            self.assertEqual(len(names),1);result=a.historical_projection(z.read(names[0]))
        self.assertEqual(result['expected_held_generated_sha256'],a.NEW_HELD_SHA)
        self.assertFalse(result['production_authorized'])
    @unittest.skipUnless(all(os.environ.get(k) for k in ('R4_EXACT_REPO_ROOT','R4_JOYSTICK_SOURCE','R4_BRAX_TRAIN_SOURCE','R4_EXPECTED_HEAD')),'exact target checkout not mounted')
    def test_target_static_admission(self):
        import subprocess,sys
        code="""import os
from research.active_recovery import scphc_r4_repair_admission as a
r=a.static_admission(os.environ['R4_EXACT_REPO_ROOT'],os.environ['R4_JOYSTICK_SOURCE'],os.environ['R4_BRAX_TRAIN_SOURCE'],expected_head=os.environ['R4_EXPECTED_HEAD'])
assert r['status']=='R4_REPAIR_STATIC_ADMISSION_HELD_PASS' and r['production_authorized'] is False
print(r['status'])
"""
        p=subprocess.run([sys.executable,'-c',code],cwd=os.environ['R4_EXACT_REPO_ROOT'],capture_output=True,text=True,timeout=120)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('R4_REPAIR_STATIC_ADMISSION_HELD_PASS',p.stdout)
if __name__=='__main__':unittest.main()
