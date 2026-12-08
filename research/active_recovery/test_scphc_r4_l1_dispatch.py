import ast
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
try:
    from . import scphc_r4_l1_dispatch as d, scphc_r4_learning as l, test_scphc_r4_learning as lt
except ImportError:
    import scphc_r4_l1_dispatch as d
    import scphc_r4_learning as l
    import test_scphc_r4_learning as lt


class RuntimeTests(unittest.TestCase):
    def test_budget(self):
        q=d.runtime_contract()
        self.assertEqual(q['transitions'],8192*32*114)
        self.assertEqual(q['optimizer_updates'],114*40)
        self.assertEqual(q['budget'],d.CAP)
        self.assertEqual(q['total_physical_step_cap'],29896416)
        self.assertEqual(q['scientific_evaluation'],0)
        self.assertTrue(q['empirical_b8_exception_required']);self.assertFalse(q['retry'])

    def test_exact_root(self):
        prior=b'rules\n'+(l.L1_PREDECESSOR+': {}\n').encode();closed=b'rules\n'
        a=d.authorization_payload('a'*40,'b'*40,prior,b'launcher')
        opened=closed+(l.L1_MARKER+': ').encode()+d.canonical(a)+b'\n'
        d.check_root_transition(prior,closed,opened,a)
        for p,c,o,z in ((prior,closed+b'x',opened,a),(prior,closed,opened+b'x',a),
                          (prior,closed,opened,dict(a,empirical_b8_exception_approved=False)),
                          (prior+b'OTHER_GO: {}\n',closed,opened,a)):
            with self.assertRaises(ValueError):d.check_root_transition(p,c,o,z)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/d.ROOT_FILE;path.write_bytes(prior)
            with self.assertRaisesRegex(ValueError,'AUTHORIZATION_HELD'):d.authorize(Path(tmp))

    def test_exact_generator(self):
        import inspect
        tree=ast.parse(inspect.getsource(lt))
        src=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.startswith('def train():'))
        src=''.join(' '*((len(line)-len(line.lstrip(' ')))//2)+line.lstrip(' ') for line in src.splitlines(keepends=True))
        live=d.live_generated(src)
        self.assertIn('generated_gate(environment,h4x_audit_fn',live)
        self.assertIn('jax.lax.cond(r12_valid,r12_update,r12_reject,None)',live)
        with self.assertRaises(ValueError):d.live_generated(src.replace('jnp.sum(v,axis=0)','jnp.mean(v,axis=0)'))
        with self.assertRaisesRegex(ValueError,'DIRECT_GENERATED_FORBIDDEN'):d.generated_gate()

    def test_worker_projection(self):
        src='''def ptr_clear_lat_worker(a,auth,root,out):
    raise RuntimeError('SCPHC_R4_L1_WORKER_EXECUTION_HELD')
    name='m463_iarl_v1_scphc_r4_generated'
    h4m12_require(hashlib.sha256(raw).hexdigest()==auth['generated_sha256'],'GENERATED_SHA')
    monitor=GPUMonitor()
    h4x_write_json(out/'worker.started.json',{'authorization':auth,'pid':os.getpid()},exclusive=True)
'''
        live=d.live_worker(src);self.assertIn('l1_worker_gate(root,out,auth)',live);self.assertIn('monitor.samples.append(sample_gpu())',live)
        with self.assertRaises(ValueError):d.live_worker(src.replace("auth['generated_sha256']",'other'))
        with self.assertRaises(ValueError):d.live_worker(src+src)
        read="def ptr_clear_lat_read_complete(out,r,auth):\n    h4x_file_pin(out/'m463_brax_ppo_instrumented.py',auth['generated_sha256'])\n"
        self.assertIn('l1_live_generated_sha256',d.live_reader(read))
        with self.assertRaises(ValueError):d.live_reader(read.replace("auth['generated_sha256']",'other'))

    def test_durable_exclusive_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);d.write_record(p,'attempt.json',{'x':1});self.assertEqual(d.read_json(p/'attempt.json'),{'x':1})
            with self.assertRaises(FileExistsError):d.write_record(p,'attempt.json',{'x':2})
            self.assertEqual(d.read_json(p/'attempt.json'),{'x':1})
            with self.assertRaises(ValueError):d.write_record(p,'../bad',{})
            (p/'link').symlink_to(p/'attempt.json')
            with self.assertRaises(ValueError):d.read_json(p/'link')

    def test_reservation_and_dispatch_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/l.L1_OUTPUT;out.mkdir(parents=True);a={'id':'fixture'}
            att=dict(authorization=a,authorization_head='a'*40,parent_pid=os.getppid())
            d.write_record(out,'attempt.json',att)
            with patch.object(d,'attempt',return_value=att),patch.dict(os.environ,{l.L1_ROLE:'producer',l.L1_BOOT:d.BOOT}):
                d.reservation(root,out,a,require_worker=False)
                d.write_record(out,'worker.started.json',dict(authorization=a,pid=os.getpid()))
                d.reservation(root,out,a,require_worker=True)
                with self.assertRaises(ValueError):d.reservation(root,out,a,require_worker=False)
                d.write_record(out,'dispatch.started.json',{})
                with self.assertRaisesRegex(ValueError,'DISPATCH_USED'):d.reservation(root,out,a,require_worker=True)
            with self.assertRaises(ValueError):l.controlled_reservation_status(root)


    def test_readonly_preflight(self):
        import sys
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/l.L1_OUTPUT;out.parent.mkdir()
            trainer=SimpleNamespace(ssrpc_static_no_native=lambda:True,
                ptr_clear_bootstrap=lambda args:None,ssrpc_bootstrap_identity=lambda root:d.BOOT)
            with patch.dict(sys.modules,{'m463_push_ppo_train':trainer}),patch.dict(os.environ,{},clear=True),patch.object(d,'authorize',return_value={}),patch.object(d,'verify_prior') as prior,patch.object(d.shutil,'disk_usage',return_value=SimpleNamespace(free=10*1024**3)):
                prior.side_effect=ValueError('missing prior')
                with self.assertRaisesRegex(ValueError,'missing prior'):d.preflight(root,{})
                self.assertEqual(list(out.parent.iterdir()),[])
                prior.side_effect=None;d.preflight(root,{})
                self.assertEqual(list(out.parent.iterdir()),[])
                out.mkdir()
                with self.assertRaisesRegex(ValueError,'ROUTE_NAMESPACE_CONSUMED'):d.preflight(root,{})

    def test_launcher_preflight_before_reservation(self):
        import subprocess
        here=Path(__file__).resolve().parent
        path=here/d.LAUNCHER
        if not path.is_file():path=here.parents[1]/d.LAUNCHER
        src=path.read_text();subprocess.run(['bash','-n',str(path)],check=True)
        pre='research.active_recovery.scphc_r4_l1_dispatch preflight'
        sup='research.active_recovery.scphc_r4_l1_dispatch supervisor'
        self.assertLess(src.index(pre),src.index('exec 9>'))
        self.assertLess(src.index('exec 8>'),src.index(sup))
        self.assertEqual(src.count(pre),1);self.assertEqual(src.count(sup),1)
        # Run the real shell in a deliberately wrong branch. No git fetch,
        # pinned Python, output or outer receipt may be reached.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);launcher=root/d.LAUNCHER;launcher.write_text(src)
            (root/'m463_runs').mkdir()
            subprocess.run(['git','init','-q','-b','wrong-branch',str(root)],check=True)
            proc=subprocess.run(['bash',str(launcher),'a'*40],capture_output=True,text=True)
            self.assertEqual(proc.returncode,69,proc.stdout+proc.stderr)
            self.assertIn('namespace not reserved',proc.stderr)
            self.assertEqual(list((root/'m463_runs').iterdir()),[])

if __name__=='__main__':unittest.main()
