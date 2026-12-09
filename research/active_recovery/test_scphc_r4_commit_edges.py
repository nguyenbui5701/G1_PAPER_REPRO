import json
import tempfile
import unittest
from pathlib import Path
try:
    from . import scphc_r4_commit_edges as e
except ImportError:
    import scphc_r4_commit_edges as e


def fixture(n=24):
    r = dict(r4_records=[dict(index=i, sha256=f'{i:064x}') for i in range(1,n+1)],
             r4_learning_records=[dict(index=i, sha256=f'{100+i:064x}') for i in range(1,n+1)],
             operational_rows=[dict(event='chunk_ledger') for _ in range(n)],
             status='TECHNICAL_PASS', promotion_authorized=False, authorization={'fixture':True},
             spec={'budget':dict(e.CAP)}, budget=dict(complete=True, attempted=dict(e.CAP), recorded=dict(e.CAP)),
             clear_exposure={'combined':{'fixture':'PASS'}})
    link = dict(receipt_count=n, audited_chunks=n, receipt_sha256=r['r4_records'][-1]['sha256'],
                learning=dict(receipt_count=n, last_sha256=r['r4_learning_records'][-1]['sha256'],production_authorized=False),
                production_authorized=False,promotion_authorized=False)
    return r,link

class CommitEdgesTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.out=Path(self.tmp.name)
        self.r,self.link=fixture();self.digest='a'*64
        self.write('attempt_result.json',dict(status='PRODUCER_COMPLETE',authorization=self.r['authorization'],producer_rc=0,report_sha256=self.digest))
        self.write('reader.decision.json',dict(status='CONTROLLED_PPO_EVIDENCE_REPLAYED',report_sha256=self.digest,learning_sha256=self.link['learning']['last_sha256'],exposure=self.r['clear_exposure']['combined'],mastery=None,promotion_authorized=False))
    def write(self,name,value): (self.out/name).write_text(json.dumps(value))
    def check(self):return e.final_records(self.out,self.r,self.link,self.digest)
    def test_complete(self):self.assertEqual(self.check()['report_sha256'],self.digest)
    def test_provisional_receipt(self):
        self.link['audited_chunks']=23
        with self.assertRaisesRegex(ValueError,'AUDITED_COUNT'):self.check()
    def test_operational_gap(self):
        self.r['operational_rows'].pop()
        with self.assertRaisesRegex(ValueError,'OP_COUNT'):self.check()
    def test_tip(self):
        self.link['learning']['last_sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'TIP_HASH'):self.check()
    def test_budget(self):
        self.r['budget']['recorded']['training']-=1
        with self.assertRaisesRegex(ValueError,'FINAL_BUDGET'):self.check()
    def test_producer_hash(self):
        p=self.out/'attempt_result.json';x=json.loads(p.read_bytes());x['report_sha256']='b'*64;self.write(p.name,x)
        with self.assertRaisesRegex(ValueError,'PRODUCER_RESULT'):self.check()
    def test_reader_wrong_learning(self):
        p=self.out/'reader.decision.json';x=json.loads(p.read_bytes());x['learning_sha256']='b'*64;self.write(p.name,x)
        with self.assertRaisesRegex(ValueError,'READER_DECISION'):self.check()
    def test_reader_wrong_exposure(self):
        p=self.out/'reader.decision.json';x=json.loads(p.read_bytes());x['exposure']={};self.write(p.name,x)
        with self.assertRaisesRegex(ValueError,'READER_DECISION'):self.check()
    def test_duplicate_key(self):
        (self.out/'reader.decision.json').write_text('{"status":"x","status":"y"}')
        with self.assertRaisesRegex(ValueError,'DUPLICATE_KEY'):self.check()
    def test_nonfinite(self):
        (self.out/'reader.decision.json').write_text('{"x":NaN}')
        with self.assertRaisesRegex(ValueError,'NONFINITE_JSON'):self.check()
    def test_checkpoint(self):
        r,_=fixture(12);r['operational_rows']+= [dict(event='eval_after',step=50593792,finite=True),dict(event='checkpoint',step=50593792,saved=False)]
        e.checkpoint_edge(r,50593792)
        r['operational_rows'].insert(-1,dict(event='epoch'))
        with self.assertRaisesRegex(ValueError,'CHECKPOINT_ADJACENCY'):e.checkpoint_edge(r,50593792)
    def test_authority(self):
        self.link['promotion_authorized']=True
        with self.assertRaisesRegex(ValueError,'AUTHORITY'):self.check()
if __name__=='__main__':unittest.main()
