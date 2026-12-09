import unittest,tempfile,json
from pathlib import Path
from . import scphc_r4_snapshot as s
class Serializer:
    to_bytes=staticmethod(lambda x:json.dumps(x).encode())
    from_bytes=staticmethod(lambda _,x:json.loads(x))
class Test(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.out=Path(self.t.name)
        self.r=dict(authorization={'test':True},r4_records=[{'sha256':str(i)} for i in range(12)],r4_learning_records=[{'sha256':str(i+12)} for i in range(12)],operational_rows=[{'event':'chunk_ledger'}]*12+[{'event':'eval_after','step':s.STEP,'finite':True}],budget={'recorded':{'training':14942208,'optimizer':2280}})
        self.verify=lambda r:{'receipt_count':len(r['r4_records']),'learning':{'receipt_count':len(r['r4_learning_records'])}}
        (self.out/'report.json').write_bytes(s.repair.compact(self.r))
    def publish(self):return s.publish(self.out,self.r,s.STEP,{'p':[1,2]},Serializer,lambda j,n,a,b,k:self.assertEqual(a,b),None,None,lambda *a,**k:None,self.verify)
    def finish(self):self.r['operational_rows'].append(dict(event='checkpoint',step=s.STEP,saved=False))
    def test_roundtrip(self):
        m=self.publish();self.finish();self.assertEqual(s.read(self.out,self.r,self.verify),m);self.assertFalse(m['resume_authorized'])
    def test_missing_checkpoint(self):
        self.publish()
        with self.assertRaisesRegex(ValueError,'CHECKPOINT_EDGE'):s.read(self.out,self.r,self.verify)
    def test_tamper(self):
        self.publish();self.finish();(self.out/s.POLICY).write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'MANIFEST'):s.read(self.out,self.r,self.verify)
    def test_no_overwrite(self):
        self.publish()
        with self.assertRaisesRegex(ValueError,'USED'):self.publish()
    def test_prefix_mismatch(self):
        self.r['authorization']={}
        with self.assertRaisesRegex(ValueError,'DURABLE_PREFIX'):self.publish()
    def test_projection(self):
        src='def worker():\n'+s.repair.HOLD+'    def save():\n'+s.ANCHOR
        ns={};exec(s.project(src),ns)
        with self.assertRaisesRegex(RuntimeError,'HELD'):ns['worker']()
