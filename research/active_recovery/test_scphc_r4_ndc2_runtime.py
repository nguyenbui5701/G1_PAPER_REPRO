"""Focused route checks. No native import, authority issuance or reservation."""
import unittest
from unittest.mock import patch
from . import scphc_r4_ndc2_authority as a, scphc_r4_ndc2_runtime as r
from . import scphc_r4_ndc2_live_sources as live, scphc_r4_ndc2_held as h

class Tests(unittest.TestCase):
    def test_distinct_namespace(self):
        self.assertNotEqual(live.OUTPUT,a.prior.sources.OUTPUT)
        self.assertNotEqual(live.ROLE,a.prior.sources.ROLE)
        self.assertNotEqual(a.MARKER,a.OLD)
        self.assertEqual(r.OUT,live.OUTPUT)
        old=dict(worker="'m463_iarl_v1_scphc_r4_ndc1_generated'",reader='reader',generated='generated',
            factory='factory',supervisor='R4_NDC1_LAUNCHER_PID R4_NDC1_EXACT_SOURCE_ADMISSION_PASS')
        new=dict(old,worker=old['worker'].replace('ndc1','ndc2'),supervisor=old['supervisor'].replace('NDC1','NDC2'))
        pins={k:live.sha(v.encode()) for k,v in old.items()}
        live.verify_projection_parity(new,pins)
        new['reader']+='x'
        with self.assertRaisesRegex(ValueError,'NDC2_PARITY'):live.verify_projection_parity(new,pins)
    def test_exact_root_transition(self):
        old=b'rules\n'+(a.OLD+': {}\n').encode()
        closed=b'rules\n';auth={'id':a.ID}
        opened=closed+(a.MARKER+': ').encode()+live.canonical(auth)+b'\n'
        with patch.object(a,'OLD_ROOT_BLOB',a.blob(old)):
            a.root_transition(old,closed,opened,auth)
            with self.assertRaisesRegex(ValueError,'EXACT_CLOSE'):a.root_transition(old,closed+b'x',opened,auth)
            with self.assertRaisesRegex(ValueError,'EXACT_OPEN'):a.root_transition(old,closed,opened+old,auth)
    def test_owner_scope(self):
        s=b'held seal';head='a'*40;c='b'*64
        d=dict(decision='OWNER_APPROVED_NDC2_ONE_USE_CANDIDATE_ONLY_BEFORE_B8',source_head=head,
            final_admission_sha256=a.sha(s),numerical_contract_sha256=c,numerical_approved=True,
            empirical_b8_exception_approved=True,production_authorized=True,promotion_authorized=False)
        a.owner_value(live.canonical(d)+b'\n',s,head,c)
        d['empirical_b8_exception_approved']=False
        with self.assertRaisesRegex(ValueError,'OWNER_SCOPE'):a.owner_value(live.canonical(d)+b'\n',s,head,c)
    def test_old_role_rejected(self):
        for k in ('IARL_V1_SCPHC_R4_NDC1_CHILD_ROLE','R4_NDC1_LAUNCHER_PID'):
            with self.assertRaisesRegex(ValueError,'LEGACY_ROLE_CONFLICT'):r.require_role_environment('static',{k:'old'})
    def test_collision_witness_scope(self):
        w=r.collision_witness()
        self.assertEqual(w['candidate_sha256'],h.CANDIDATE_SHA)
        self.assertEqual(w['driver_blob'],h.DRIVER_BLOB)
        self.assertFalse(w['native_verified']);self.assertFalse(w['promotion_authorized'])
        self.assertNotIn(h.COLLISION,r.sys.modules)
        self.assertNotIn(h.DRIVER,r.sys.modules)

if __name__=='__main__':unittest.main()
