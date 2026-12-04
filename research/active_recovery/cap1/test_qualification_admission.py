import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from . import qualification_admission as a


class Tests(unittest.TestCase):
    def setUp(self):
        self.source='a'*40;self.launcher='b'*64
        self.old=b'# Rules\n'+a.OLD+b'{"old":true}\n'
        self.auth=a.expected_marker(self.source,self.launcher)
        self.new=self.old.replace(a.OLD,a.CLOSED)+a.MARKER+a.canonical(self.auth)
    def test_exact(self):self.assertEqual(a.validate_marker(self.old,self.new,self.source,self.launcher),self.auth)
    def test_distinct_repair_scope(self):
        self.assertEqual(a.OLD,b'H4IARL_CAP1_PRETRAIN_QUAL_R1_GO: ')
        self.assertEqual(a.CLOSED,b'H4IARL_CAP1_PRETRAIN_QUAL_R1_CONSUMED: ')
        self.assertEqual(a.MARKER,b'H4IARL_CAP1_PRETRAIN_QUAL_R2_GO: ')
        self.assertEqual(a.LAUNCHER,'m463_iarl_cap1_pretrain_qual_r2_launcher.sh')
        self.assertEqual(self.auth['id'],'H4-M42-CAP1-PRETRAIN-QUAL-R2')
        self.assertEqual(self.auth['output'],'m463_runs/m470_h4_m42_cap1_pretrain_qual_r2')
        self.assertEqual(self.auth['scope'],dict(constructor_calls=1,abstract_reset_traces=1,reference_updates=2,cap1_proposals=3,physical_transitions=0,production_optimizer_updates=0))
        self.assertIs(self.auth['training_authorized'],False)
        with self.assertRaisesRegex(RuntimeError,'ROOT_DELTA'):a.validate_marker(self.old,self.old,self.source,self.launcher)

    def test_mutations(self):
        for bad in (self.old,self.new+b'x',self.new.replace(b'training_authorized":false',b'training_authorized":true'),self.new.replace(b'"cap1_proposals":3',b'"cap1_proposals":4'),self.new.replace(a.CLOSED,a.OLD),self.new.replace(b'# Rules',b'# Changed')):
            with self.assertRaisesRegex(RuntimeError,'ROOT_DELTA'):a.validate_marker(self.old,bad,self.source,self.launcher)
    def test_prior_marker(self):
        for old in (b'# Rules\n',self.old+b'OTHER_GO: {}\n',self.old+a.CLOSED+b'{}\n'):
            with self.assertRaisesRegex(RuntimeError,'OLD_MARKER'):a.validate_marker(old,self.new,self.source,self.launcher)
    def test_release(self):
        with TemporaryDirectory() as d:
            root=Path(d);(root/a.ROOT).write_bytes(self.new);(root/a.LAUNCHER).write_bytes(b'launch')
            launcher=a.sha(b'launch');auth=a.expected_marker(self.source,launcher);new=self.old.replace(a.OLD,a.CLOSED)+a.MARKER+a.canonical(auth);(root/a.ROOT).write_bytes(new);head='c'*40
            def fake(root,*args):
                return {('rev-parse','HEAD'):head.encode(),('symbolic-ref','--short','HEAD'):b'experiment/b1-hardware-scaled',('status','--porcelain','--untracked-files=no'):b'',('rev-list','--parents','-n','1',head):(head+' '+self.source).encode(),('diff','--name-only',self.source,head):a.ROOT.encode(),('rev-parse',self.source+':'+a.ROOT):a.ROOT_BLOB.encode(),('show',self.source+':'+a.ROOT):self.old,('show',head+':'+a.ROOT):new}[args]
            with patch.object(a,'git',fake):
                self.assertEqual(a.validate_release(root,head),auth)
                (root/a.ROOT).write_bytes(new+b'x')
                with self.assertRaisesRegex(RuntimeError,'ROOT_DELTA'):a.validate_release(root,head)
    def test_reserve_once(self):
        with TemporaryDirectory() as d:
            root=Path(d);(root/a.OUT.parent).mkdir()
            with patch.object(a.shutil,'disk_usage',return_value=type('Disk',(),{'free':3*1024**3})()):
                out,pin=a.reserve(root,self.auth,'c'*40)
                self.assertEqual(a.sha((out/'attempt.json').read_bytes()),pin)
                with self.assertRaisesRegex(RuntimeError,'OUTPUT_USED'):a.reserve(root,self.auth,'c'*40)
            with self.assertRaises(FileExistsError):a.write_once(out/'attempt.json',{})
    def test_context(self):
        with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):a.require_context(None)
        with TemporaryDirectory() as d:
            root=Path(d);out=root/a.OUT;out.mkdir(parents=True);pin=a.write_once(out/'attempt.json',{})
            ctx=dict(root=root,out=out,pid=os.getpid(),training_authorized=False,qualification_role='CAP1_DISPOSABLE_LEARNING',attempt_sha256=pin,release_head='c'*40,authorization=self.auth)
            with patch.object(a,'_CONTEXT',ctx),patch.object(a,'validate_release',return_value=self.auth):
                self.assertIs(a.require_context(root),ctx)
                ctx['training_authorized']=True
                with self.assertRaisesRegex(RuntimeError,'CONTEXT'):a.require_context(root)
                ctx['training_authorized']=False;(out/'attempt.json').write_bytes(b'bad')
                with self.assertRaisesRegex(RuntimeError,'ATTEMPT'):a.require_context(root)

if __name__=='__main__':unittest.main()
