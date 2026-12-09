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
r=a.static_admission(os.environ['R4_EXACT_REPO_ROOT'],os.environ['R4_JOYSTICK_SOURCE'],os.environ['R4_BRAX_TRAIN_SOURCE'],expected_head=os.environ['R4_EXPECTED_HEAD'],nominal_treatment=True)
assert r['nominal_treatment'] is True and r['numerical_approved'] is False and r['production_authorized'] is False
print(r['status'])
"""
        p=subprocess.run([sys.executable,'-c',code],cwd=os.environ['R4_EXACT_REPO_ROOT'],capture_output=True,text=True,timeout=120)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('R4_REPAIR_STATIC_ADMISSION_HELD_PASS',p.stdout)
    def test_resolve_actual_origin(self):
        import sys,tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pg=root/'mujoco_playground';br=root/'brax'
            js=pg/'_src/locomotion/g1/joystick.py';train=br/'training/agents/ppo/train.py'
            for f in (js,train):
                f.parent.mkdir(parents=True);f.write_text('source')
            for f in (pg/'__init__.py',br/'__init__.py'):f.write_text('raise RuntimeError("do not import")')
            with patch.object(sys,'path',[d]):
                self.assertEqual(a.resolve_installed_sources(js,train),(js,train))
                with self.assertRaisesRegex(ValueError,'DEPENDENCY_PATH_MISMATCH'):
                    a.resolve_installed_sources(root/'other.py',train)
    def test_loaded_module_path_and_bytes(self):
        import sys,tempfile,types
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);f=root/'m999_probe.py';f.write_bytes(b'x=1\n')
            module=types.ModuleType('m999_probe');module.__file__=str(f)
            with patch.dict(sys.modules,{'m999_probe':module}):
                a.verify_loaded_repo_sources(root,lambda *args:f.read_bytes())
                with self.assertRaisesRegex(ValueError,'MODULE_BYTES'):
                    a.verify_loaded_repo_sources(root,lambda *args:b'wrong')
                module.__file__='/outside/m999_probe.py'
                with self.assertRaisesRegex(ValueError,'MODULE_ROOT'):
                    a.verify_loaded_repo_sources(root,lambda *args:b'wrong')
if __name__=='__main__':unittest.main()
