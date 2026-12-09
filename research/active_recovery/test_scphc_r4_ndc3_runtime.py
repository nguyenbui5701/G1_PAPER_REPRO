"""Five additional technical guards; original 158 cases retained."""
import unittest
from pathlib import Path
from unittest.mock import patch
from . import scphc_r4_ndc3_authority as a, scphc_r4_ndc3_runtime as r
from . import scphc_r4_ndc3_live_sources as live, scphc_r4_ndc3_inventory as inv
from . import scphc_r4_ndc2_live_sources as old

class Tests(unittest.TestCase):
    def test_exact_inventory(self):
        manifest=inv.source_manifest(Path(__file__).resolve().parents[2])
        ids=[x for n,v in manifest.items() for x in v if x not in {inv.PREFIX+n+'.'+e for e in inv.SPECS[n][2]}]
        self.assertEqual(len(ids),163);self.assertEqual(inv.INHERITED_COUNT,158)
        inv.validate_ids(ids,ids)
        for changed in (ids[:-1],ids[:-1]+ids[:1],ids[:-1]+['foreign.test']):
            with self.assertRaisesRegex(ValueError,'NDC3_INVENTORY_MISMATCH'):
                inv.validate_ids(changed,ids)
    def test_static_source_inventory(self):
        result=inv.verify_source_inventory(Path(__file__).resolve().parents[2])
        self.assertEqual(result['modules']['ndc_runtime'],26)
        self.assertEqual(result['modules']['ndc2_runtime'],5)
        self.assertEqual(result['total'],163)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_SOURCE_METHOD'):
            inv.source_ids(b'class T:\n    def test_a(self):pass\n    def test_a(self):pass\n')
        with self.assertRaisesRegex(ValueError,'DYNAMIC_LOAD_TESTS'):
            inv.source_ids(b'def load_tests(loader,tests,pattern):return tests\n')
    def test_distinct_projection(self):
        self.assertNotEqual(live.OUTPUT,old.OUTPUT);self.assertNotEqual(live.ROLE,old.ROLE)
        self.assertNotEqual(a.MARKER,a.OLD)
        previous=dict(worker="'m463_iarl_v1_scphc_r4_ndc2_generated'",reader='reader',
            generated='generated',factory='factory',supervisor='R4_NDC2_LAUNCHER_PID R4_NDC2_EXACT_SOURCE_ADMISSION_PASS')
        candidate=dict(previous,worker=previous['worker'].replace('ndc2','ndc3'),
                       supervisor=previous['supervisor'].replace('NDC2','NDC3'))
        pins={k:live.sha(v.encode()) for k,v in previous.items()};pins['collision']='fixture'
        live.verify_previous_projection(candidate,pins)
        candidate['reader']+='x'
        with self.assertRaisesRegex(ValueError,'PREVIOUS_PARITY'):
            live.verify_previous_projection(candidate,pins)
    def test_authority_scope(self):
        old_root=b'rules\n'+(a.OLD+': {}\n').encode()
        closed=b'rules\n';payload={'id':a.ID}
        opened=closed+(a.MARKER+': ').encode()+live.canonical(payload)+b'\n'
        with patch.object(a,'OLD_ROOT_BLOB',a.blob(old_root)):
            a.root_transition(old_root,closed,opened,payload)
            with self.assertRaisesRegex(ValueError,'EXACT_CLOSE'):
                a.root_transition(old_root,old_root,opened,payload)
        s=b'held seal';head='a'*40;c='b'*64
        d=dict(decision='OWNER_APPROVED_NDC3_ONE_USE_CANDIDATE_ONLY_BEFORE_B8',source_head=head,
            final_admission_sha256=a.sha(s),numerical_contract_sha256=c,numerical_approved=True,
            empirical_b8_exception_approved=True,production_authorized=True,promotion_authorized=False)
        a.owner_value(live.canonical(d)+b'\n',s,head,c)
        d['empirical_b8_exception_approved']=False
        with self.assertRaisesRegex(ValueError,'OWNER_SCOPE'):
            a.owner_value(live.canonical(d)+b'\n',s,head,c)
    def test_legacy_role_rejected(self):
        for key in ('IARL_V1_SCPHC_R4_NDC2_CHILD_ROLE','R4_NDC2_LAUNCHER_PID','R4_NDC1_LAUNCHER_PID'):
            with self.assertRaisesRegex(ValueError,'LEGACY_ROLE_CONFLICT'):
                r.require_role_environment('static',{key:'old'})

if __name__=='__main__':unittest.main()
