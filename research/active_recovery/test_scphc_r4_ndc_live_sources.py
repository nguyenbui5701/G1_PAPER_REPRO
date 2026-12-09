import json,os,unittest,zipfile
from pathlib import Path
try:
    from . import scphc_r4_ndc_live_sources as p
except ImportError:
    import scphc_r4_ndc_live_sources as p

class Tests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("NDC_RECEIPT"),"target receipt unavailable")
    def test_receipt(self):
        raw=Path(os.environ['NDC_RECEIPT']).read_bytes();self.assertEqual(p.verify_receipt(raw)['status'],'R4_NDC_TARGET_STATIC_HELD_PASS')
        r=json.loads(raw);r['numerical_approved']=True
        with self.assertRaisesRegex(ValueError,'RECEIPT_PIN'):p.verify_receipt(p.canonical(r))
    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,'DUPLICATE_KEY'):p.verify_receipt(b'{"a":0,"a":1}')
    @unittest.skipUnless(os.environ.get("NDC_L1_ZIP"),"historical archive unavailable")
    def test_real_generated(self):
        with zipfile.ZipFile(os.environ['NDC_L1_ZIP']) as z:
            names=[n for n in z.namelist() if n.endswith('/m463_brax_ppo_instrumented.py')];self.assertEqual(len(names),1)
            raw=z.read(names[0]);self.assertEqual(p.sha(raw),'87690372c130dcd0d3db7ec9b887f1d38293342e771be34b040221b4bfeb8a74')
        s=raw.decode();old=('  from research.active_recovery.scphc_r4_l1_dispatch import generated_gate\n'
            '  generated_gate(environment,h4x_audit_fn,__file__,m470_resume_state_path,r12_abort_fn,h4_chunk_fn,r4_collect_fn,r4_prepare_fn,r4_reduce_fn,r4_commit_fn,ext_epoch_fn)\n')
        s=p.once(s,old,"  raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')\n")
        s=s.replace(repr(tuple(range(13))+(14,)),repr(tuple(range(13))+(15,)))
        s=p.once(s,'from research.active_recovery.scphc_r4_treatment import atomic_batch_carry','atomic_batch_carry=_r4_private_atomic_batch_carry')
        out=p.generated(s);self.assertNotIn('scphc_r4_l1_dispatch import generated_gate',out);print('NDC1_LIVE_GENERATED_CANDIDATE_SHA256',p.sha(out.encode()))
        with self.assertRaisesRegex(ValueError,'PIN_generated'):p.generated(s+'\n')
    def test_entry_not_first(self):
        with self.assertRaisesRegex(ValueError,'ENTRY_GATE'):p.entry('def train():\n    side_effect()\n    gate()\n','train','gate')
    def test_reader_snapshot_preserved(self):
        calls=[];ns={'r4_checkpoint_prefix':lambda r:None,'calls':calls}
        source='def ptr_clear_lat_read_complete(out,report,auth):\n    calls.append("reader")\n    return 5\n'
        f=p.bind_reader(ns,source,'digest',lambda *args:calls.append('snapshot'))
        self.assertEqual(f(None,{},{}),5);self.assertEqual(calls,['reader','snapshot'])
    def test_reader_snapshot_failure(self):
        ns={'r4_checkpoint_prefix':lambda r:None}
        def fail(*args):raise ValueError('invalid snapshot')
        f=p.bind_reader(ns,'def ptr_clear_lat_read_complete(out,report,auth): return True\n','digest',fail)
        with self.assertRaisesRegex(ValueError,'invalid snapshot'):f(None,{},None)
if __name__=='__main__':unittest.main()
