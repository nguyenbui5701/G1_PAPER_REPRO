import tempfile,time,unittest,sys
from pathlib import Path
from unittest.mock import patch
try:
    from . import scphc_r4q_r3_dispatch as d
except ImportError:
    import scphc_r4q_r3_dispatch as d


class TestDispatch(unittest.TestCase):
    def test_generated_gate_and_mutation(self):
        source="def train(environment,h4x_audit_fn,m470_resume_state_path,r4_collect_fn,r4_prepare_fn,r4_reduce_fn,r4_commit_fn,ext_epoch_fn):\n    raise RuntimeError('SCPHC_R4_QUALIFICATION_EXECUTION_HELD')\n    return 7\n"
        with patch.object(d,'HELD_GENERATED',d.sha(source.encode())):
            live=d.live_generated(source)
            with self.assertRaisesRegex(RuntimeError,'HELD_GENERATOR_PIN'):d.live_generated(source+'\n')
        calls=[];ns={'q4_runtime_gate':lambda *args:calls.append(args)};exec(live,ns)
        self.assertEqual(ns['train'](*range(8)),7);self.assertEqual(calls,[tuple(range(8))])
        ns['q4_runtime_gate']=lambda *args:(_ for _ in ()).throw(RuntimeError('HELD'))
        with self.assertRaisesRegex(RuntimeError,'HELD'):ns['train'](*range(8))
    def test_worker_projection_and_pin(self):
        source="def worker(root,out,auth):\n    raise RuntimeError('R4Q_WORKER_EXECUTION_HELD')\n    require(sha(raw)==auth['generated_sha256'],'GENERATED_SHA')\n    modspec.loader.exec_module(mod)\n"
        with patch.object(d,'HELD_WORKER',d.sha(source.encode())):
            live=d.live_worker(source);self.assertIn('q4_entry_gate(root,out,auth)',live);self.assertIn('mod.q4_runtime_gate=q4_runtime_gate',live);self.assertIn('==q4_live_generated_sha256',live)
            with self.assertRaisesRegex(RuntimeError,'HELD_WORKER_PIN'):d.live_worker(source+'\n')
        with self.assertRaisesRegex(RuntimeError,'SOURCE_ANCHOR'):d.replace_once('x=1\nx=1\n','x=1','x=2')
    def test_single_child_log_and_timeout(self):
        # Execute real subprocesses, no native imports or simulator.
        import subprocess
        orig=subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);auth={'bootstrap_sha256':'fixture'}
            def launch(*args,**kw):return orig([sys.executable,'-c','print("child")'],**kw)
            with patch.object(d.subprocess,'Popen',side_effect=launch):
                self.assertGreater(d.run_child(root,root,auth,'reader',time.monotonic()+5),0)
                self.assertEqual((root/'reader.log').read_text(),'child\n')
                with self.assertRaises(FileExistsError):d.run_child(root,root,auth,'reader',time.monotonic()+5)
            def hang(*args,**kw):return orig([sys.executable,'-c','import time;time.sleep(20)'],**kw)
            with patch.object(d.subprocess,'Popen',side_effect=hang):
                with self.assertRaisesRegex(RuntimeError,'WATCHDOG'):d.run_child(root,root,auth,'producer',time.monotonic()+.05)


    def test_entry_abi(self):
        worker="def q4_worker(a,auth,root,out):\n    q4_entry_gate(root,out,auth)\n"
        gen="def train(environment,h4x_audit_fn,m470_resume_state_path,r4_collect_fn,r4_prepare_fn,r4_reduce_fn,r4_commit_fn,ext_epoch_fn):\n    q4_runtime_gate(environment,h4x_audit_fn,m470_resume_state_path,r4_collect_fn,r4_prepare_fn,r4_reduce_fn,r4_commit_fn,ext_epoch_fn)\n"
        d.verify_entry_abi(worker,gen)
        with self.assertRaisesRegex(RuntimeError,'GENERATED_ABI'):d.verify_entry_abi(worker,gen.replace('ext_epoch_fn','wrong'))
        with self.assertRaisesRegex(RuntimeError,'ENTRY_GATE'):d.verify_entry_abi(worker,gen.replace('q4_runtime_gate(environment,','q4_runtime_gate(None,'))
    def test_regression_before_full_admission(self):
        with patch.object(d,'run_child') as child,patch.object(d,'admitted_sources') as admission:
            calls=[]
            child.side_effect=lambda *a:calls.append('focused')
            admission.side_effect=lambda *a:calls.append('admission') or 'admitted'
            self.assertEqual(d.integrated_admission(None,None,{},1),'admitted')
            self.assertEqual(calls,['focused','admission'])
            admission.reset_mock()
            child.side_effect=RuntimeError('focused STOP')
            with self.assertRaisesRegex(RuntimeError,'focused STOP'):
                d.integrated_admission(None,None,{},1)
            admission.assert_not_called()

    def test_r2_stop_rejects_incomplete_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/d.FAILED_R2_OUT;p.mkdir(parents=True)
            (p/'attempt.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'FAILED_R2_INVENTORY'):d.failed_r2_predecessor(root)
            (p/'supervisor.failed.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'FAILED_R2_PIN'):d.failed_r2_predecessor(root)

    def test_final_artifact_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);g=out/'m463_brax_ppo_instrumented.py';p=out/'q4_report.json'
            g.write_bytes(b'generated');p.write_bytes(b'report');gs=d.sha(g.read_bytes());rs=d.sha(p.read_bytes())
            admission={'generated_sha256':gs};receipt={'name':p.name,'bytes':6,'sha256':rs};decision={'report_sha256':rs}
            self.assertEqual(d.verify_final_artifacts(out,admission,receipt,decision),dict(generated_sha256=gs,report_sha256=rs))
            with self.assertRaisesRegex(RuntimeError,'FINAL_REPORT_SHA'):d.verify_final_artifacts(out,admission,receipt,{'report_sha256':'wrong'})
            g.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'FINAL_GENERATED_SHA'):d.verify_final_artifacts(out,admission,receipt,decision)


if __name__=='__main__':unittest.main()
