import hashlib
import tempfile
import unittest
from pathlib import Path
from .source_inventory import file_witness


class InventoryTest(unittest.TestCase):
    def test_file_hashes_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source.py'; p.write_bytes(b'abc')
            blob=hashlib.sha1(b'blob 3\0abc').hexdigest()
            sha=hashlib.sha256(b'abc').hexdigest()
            self.assertEqual(file_witness(p,blob)['status'],'MATCH')
            self.assertEqual(file_witness(p,sha)['status'],'MATCH')
            self.assertEqual(file_witness(p,'0'*40)['status'],'MISMATCH')
            self.assertEqual(file_witness(p,None)['status'],'UNPINNED')
            self.assertEqual(file_witness(p/'missing',None)['status'],'MISSING_OR_UNREADABLE')

    def test_host_bootstrap_rejects_system_python_and_bad_overlay(self):
        from .source_inventory import host_bootstrap_identity,host_bootstrap_paths
        import os
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'lf0-worktree'
            venv,paths=host_bootstrap_paths(root)
            for p in (venv/'bin',*paths):
                p.mkdir(parents=True,exist_ok=True)
            exe=venv/'bin/python3'
            exe.touch()
            exe.chmod(0o700)
            env=dict(PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONNOUSERSITE='1',JAX_PLATFORMS='cpu')
            def check(executable=exe,prefix=venv,environ=env):
                return host_bootstrap_identity(root,executable=executable,prefix=prefix,environ=environ)
            self.assertEqual(check()['reasons'],[])
            self.assertIn('PINNED_VENV_REQUIRED',check('/usr/bin/python3','/usr')['reasons'])
            self.assertIn('PINNED_VENV_REQUIRED',check(exe,'/usr')['reasons'])
            self.assertIn('EXACT_OVERLAY_ORDER_REQUIRED',check(environ={**env,'PYTHONPATH':str(root)})['reasons'])
            self.assertIn('USER_SITE_NOT_DISABLED',check(environ={**env,'PYTHONNOUSERSITE':'0'})['reasons'])
            self.assertIn('INHERITED_BOOTSTRAP_OVERRIDE',check(environ={**env,'PYTHONHOME':'/usr'})['reasons'])
            self.assertIn('HOST_CPU_REQUIRED',check(environ={**env,'JAX_PLATFORMS':'cuda'})['reasons'])

    def test_required_source_pins_complete(self):
        from .source_inventory import PINS, VERSIONS
        self.assertEqual(sum(len(v) for v in PINS.values()), 24)
        self.assertTrue(all(isinstance(p, str) and len(p) in (40, 64) and all(c in '0123456789abcdef' for c in p) for files in PINS.values() for p in files.values()))
        self.assertEqual(VERSIONS['brax'], '0.12.1')


    def test_asset_inventory_identity_and_shadow(self):
        from .source_inventory import asset_inventory, ASSET_GROUPS
        self.assertEqual(sum(len(g[2]) for g in ASSET_GROUPS), 62)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'first').mkdir()
            (root/'second').mkdir()
            p=root/'first'/'a.xml'
            p.write_bytes(b'abc')
            blob=hashlib.sha1(b'blob 3\0abc').hexdigest()
            groups=(('first','*.xml',{'a.xml':(blob,3)}),('second','*',{}))
            self.assertEqual(asset_inventory(root,groups)['status'],'ASSET_SOURCE_MATCH')
            (root/'second'/'a.xml').write_bytes(b'abc')
            r=asset_inventory(root,groups)
            self.assertIn('ASSET_SHADOW:a.xml',r['reasons'])
            self.assertIn('ASSET_EXTRA:second/a.xml',r['reasons'])
            p.write_bytes(b'abd')
            self.assertIn('ASSET_IDENTITY:first/a.xml',asset_inventory(root,groups)['reasons'])
            p.unlink()
            self.assertIn('ASSET_MISSING:first/a.xml',asset_inventory(root,groups)['reasons'])
