import json,tempfile,unittest
from pathlib import Path
from . import scphc_r4_supervisor_projection as s
from .test_scphc_r4_commit_edges import fixture

class SupervisorProjectionTests(unittest.TestCase):
    def test_held_projection(self):
        body=('def supervisor(root,auth):\n    deadline=time.monotonic()+WATCHDOG;ns=None\n    try:\n'+s.PRODUCER+'\n'+s.INVENTORY+'\n    except BaseException:\n'+s.PARTIAL+'\n        except Exception:pass\n')
        code=s.project_body(body);ns={};exec(code,ns)
        self.assertIn('r4_review_inventory(out,auth,ns)',code)
        self.assertIn('producer_published=True',code)
        with self.assertRaisesRegex(RuntimeError,'SUPERVISOR_HELD'):ns['supervisor'](None,None)
    def test_pin_failure(self):
        with self.assertRaisesRegex(ValueError,'PIN'):s.project_pinned_dispatcher(b'forged')
    def test_missing_anchor(self):
        with self.assertRaisesRegex(ValueError,'ANCHOR'):s.project_body('def supervisor(root,auth):\n    pass\n')
    def test_before_admission(self):self.assertEqual(s.review_stop(None,None,None,False)['status'],'STOP_BEFORE_ADMISSION')
    def test_uncertain_producer(self):self.assertIsNone(s.review_stop(None,None,{},False)['credited_chunks'])
    def test_verified_post_producer_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);r,link=fixture();raw=json.dumps(r).encode();(out/'report.json').write_bytes(raw)
            p=dict(status='PRODUCER_COMPLETE',authorization=r['authorization'],producer_rc=0,report_sha256=s.edges.sha256(raw));(out/'attempt_result.json').write_text(json.dumps(p))
            ns={'r4_checkpoint_prefix':lambda x:link}
            self.assertEqual(s.review_stop(out,r['authorization'],ns,True)['credited_chunks'],24)
            p['report_sha256']='b'*64;(out/'attempt_result.json').write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError,'PRODUCER_RESULT'):s.review_stop(out,r['authorization'],ns,True)
