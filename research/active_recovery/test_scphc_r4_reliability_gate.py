import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
try:
    from . import scphc_r4_reliability_gate as g
    from .test_scphc_r4_curriculum_correction import fixture
except ImportError:
    import scphc_r4_reliability_gate as g
    from test_scphc_r4_curriculum_correction import fixture

class Test(unittest.TestCase):
    def test_unsafe_shadow(self):
        r,v=fixture();p=g.baseline_guard(r,verify_prefix=lambda _:v)
        self.assertEqual(p['guarded_shadow_cdf'],p['original_cdf']);self.assertIsNone(p['actual_cdf']);self.assertTrue(all('PRE_STRICT_PROXY_LOW' in x['baseline_blockers'] for x in p['details']))
    def test_missing_audit(self):
        r,v=fixture();v['audited_chunks']=3
        with self.assertRaises(ValueError):g.baseline_guard(r,verify_prefix=lambda _:v)
    def test_before_rename_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json';p.write_bytes(b'old');w=g.LatchedReportWriter()
            def fail(*a,**k):raise ValueError('CAP')
            with self.assertRaisesRegex(ValueError,'CAP'):w(p,{},storage_guard=fail)
            with self.assertRaisesRegex(ValueError,'LATCHED'):w(p,{},storage_guard=lambda *a,**k:None)
            self.assertEqual(p.read_bytes(),b'old')
    def test_after_rename_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json';p.write_bytes(b'old');w=g.LatchedReportWriter()
            with patch.object(g.repair,'sync_dir',side_effect=OSError('dir')):
                with self.assertRaises(OSError):w(p,{'uncertain':True},storage_guard=lambda *a,**k:None)
            uncertain=p.read_bytes();self.assertNotEqual(uncertain,b'old')
            with self.assertRaisesRegex(ValueError,'LATCHED'):w(p,{},storage_guard=lambda *a,**k:None)
            self.assertEqual(p.read_bytes(),uncertain)
    def test_projection(self):
        source='def worker():\n'+g.repair.HOLD+'    def persist():\n'+g.repair.REPLACEMENT
        ns={};exec(g.project_worker(source),ns)
        with self.assertRaisesRegex(RuntimeError,'HELD'):ns['worker']()
    def test_reward_counter_bounds(self):
        r,v=fixture();prior=None
        for row in r['r4_records']:
            iarl={'iarl_'+k:0 for k in ('eligible','unsafe_eligible','complete','completion_credit','base_abs_sum','delta_sum')+tuple(x+'_marginal_sum' for x in g.COMPONENTS)}
            iarl['iarl_eligible']=1;iarl['iarl_unsafe_eligible']=2
            row['legacy']={'iarl':iarl};row['previous_sha256']=prior;row['sha256']=g.correction.sha(row);prior=row['sha256']
        with self.assertRaisesRegex(ValueError,'REWARD_COUNTS'):g.reward_summary(r,verify_prefix=lambda _:v)
if __name__=='__main__':unittest.main()
