"""Focused source-only production route regression; no JAX/native/SGD."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
try:
    from . import scphc_r3_production as p
except ImportError:
    import scphc_r3_production as p

class ProductionTests(unittest.TestCase):
    def test_contract_pin(self):
        self.assertEqual(p.b._json_sha(p.b.numerical_contract()),p.CONTRACT_SHA)
        self.assertEqual(p.b.numerical_contract()['training'],29884416)
        self.assertFalse(p.b.numerical_contract()['production_authorized'])
    def test_closure_exact(self):
        old=b'original\n'+p.OLD_MARKER.encode()+b': {}\n';self.assertEqual(p.closure(old),b'original\n')
        with self.assertRaises(RuntimeError):p.closure(old+old)
    def test_actual_root_only_authorization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=lambda *a:subprocess.check_output(['git',*a],cwd=root,stderr=subprocess.DEVNULL).decode().strip()
            run('init','-b','experiment/iarl-v1-recovery');run('config','user.email','fixture@example.invalid');run('config','user.name','Fixture')
            old=b'root bytes\n'+p.OLD_MARKER.encode()+b': {}\n';(root/p.ROOT_RULE).write_bytes(old);(root/p.LAUNCHER).write_text('# fixture\n')
            run('add','.');run('commit','-m','old');oldhead=run('rev-parse','HEAD')
            with patch.object(p,'OLD_HEAD',oldhead):
                with self.assertRaisesRegex(RuntimeError,'AUTH_HELD'):p.marker_read(root)
                closed=p.closure(old);(root/p.ROOT_RULE).write_bytes(closed);run('add',p.ROOT_RULE);run('commit','-m','close');parent=run('rev-parse','HEAD')
                with self.assertRaisesRegex(RuntimeError,'AUTH_HELD'):p.marker_read(root)
                marker=p.marker_payload(root,parent);(root/p.ROOT_RULE).write_bytes(closed+(p.MARKER+': '+p.canon(marker)+'\n').encode());run('add',p.ROOT_RULE);run('commit','-m','authorize')
                self.assertEqual(p.marker_read(root),(run('rev-parse','HEAD'),marker))
                (root/p.LAUNCHER).write_text('# changed\n')
                with self.assertRaisesRegex(RuntimeError,'AUTH_BRANCH_CLEAN'):p.marker_read(root)
    def test_generated_guard_projection(self):
        old="def train():\n  raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')\n  jax.lax.cond(r12_valid,r12_update,r12_reject,None)\n"
        new=p.generated_projection(old);self.assertIn('ext_epoch_fn, sc3_controller)',new);self.assertIn('jax.lax.cond(r12_valid,r12_update,r12_reject,None)',new)
        with self.assertRaises(ValueError):p.generated_projection(new)
    def test_no_context_constructor(self):
        with self.assertRaisesRegex(RuntimeError,'NATIVE_CONTEXT'):p.native_type(Path('.'),lambda *a:None)
    def test_evidence_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'evidence';path.write_bytes(b'preserved');p.file_pin(path,p.sha(b'preserved'));path.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'EVIDENCE_SHA'):p.file_pin(path,p.sha(b'preserved'))
    def test_worker_projection(self):
        worker="""def worker(a,auth,root,out):
    raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')
    modspec='m463_iarl_v1_hard30m_generated'
    if k.startswith(('r12_','ptr_','iarl_','hard30_')) or k=='h4x_finite': pass
    ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn)
"""
        supervisor="""def supervisor(argv):
    raise RuntimeError('HARD30_SUPERVISOR_EXECUTION_HELD')
    code='from research.active_recovery.hard30_admission import production_main;production_main(sys.argv[1:])'
    print('HARD30_INDEPENDENT_READER_PASS',flush=True)
    b'HARD30_INDEPENDENT_READER_PASS'
    print('HARD30_SUPERVISOR_COMPLETE',flush=True)
"""
        old=dict(ptr_clear_lat_worker=worker,ptr_clear_lat_runtime_main=supervisor);new=p.worker_projection(old)
        self.assertIn("cfg['ext_epoch_fn'],cfg['sc3_controller']",new['ptr_clear_lat_worker'])
        self.assertIn('SCPHC_R3_SUPERVISOR_COMPLETE',new['ptr_clear_lat_runtime_main']);self.assertEqual(old['ptr_clear_lat_worker'],worker)
    def test_no_native_import(self):
        import sys
        self.assertFalse(any(k.split('.')[0] in ('jax','jaxlib','mujoco','brax','mujoco_playground') for k in sys.modules))

if __name__=='__main__':unittest.main(verbosity=2)
