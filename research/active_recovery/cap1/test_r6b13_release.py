"""Pure host R6B13 release fixtures: no native imports or dispatch."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from . import r6b13_artifacts as a,r6b13_admission as ad,r6b13_binding as b

class TestRelease(unittest.TestCase):
    def test_bundle_roundtrip_exclusive_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp).resolve()/'x.zip'
            x=dict(label='UNKNOWN',a=np.array([0.,-0.],np.float32),nested=[np.array([True],bool)])
            pin,_=a.encode(p,x);y=a.decode(p,pin)
            self.assertEqual(x['a'].tobytes(),y['a'].tobytes())
            self.assertEqual(y['label'],'UNKNOWN')
            with self.assertRaises(FileExistsError):a.encode(p,x)
            with self.assertRaises(ValueError):a.decode(p,'0'*64)
            with self.assertRaises(ValueError):a.flatten(dict(x=np.array([object()],dtype=object)))
            with self.assertRaises(ValueError):a.flatten(dict(x=np.array([np.nan],np.float32)))
    def test_charge_journal_partial_and_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp).resolve();j=a.Journal(p,3)
            j.reserve('F',(4,4),10,False,2);j.complete()
            j.reserve('O',(3,),11,True,3);j.complete();j.close()
            pin=a.digest(j.path,a.JOURNAL_CAP)
            calls,used=a.read_journal(j.path,pin,3)
            self.assertEqual((len(calls),used),(2,3))
            with self.assertRaises(ValueError):a.read_journal(j.path,pin,2)
        with tempfile.TemporaryDirectory() as tmp:
            j=a.Journal(Path(tmp).resolve(),1);j.reserve('F',(0,),0,False,1);j.close()
            with self.assertRaises(ValueError):a.read_journal(j.path,a.digest(j.path,a.JOURNAL_CAP),1)
    def test_source_regex_is_exact(self):
        import re
        self.assertEqual(re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',b'X_GO: {}\nX_CONSUMED: {}\n'),[b'X_GO: {}'])
    def test_charge_cap_and_duplicate(self):
        c=b.Charge(2);c.reserve('x',1,1)
        with self.assertRaises(ValueError):c.reserve('x',1,1)
        c.reserve('y',1,1)
        with self.assertRaises(ValueError):c.reserve('z',1,1)
    def test_exact_root_only_release(self):
        from unittest.mock import patch
        closed=b'closed root\n';auth={'id':ad.ID,'fit_authorized':False}
        with patch.object(b,'ROOT_BLOB',ad.q.blob(closed)):
            valid=closed+ad.MARKER+a.canonical(auth)
            ad.validate_release(closed,valid,auth)
            with self.assertRaises(ValueError):ad.validate_release(closed,valid+b'\n',auth)
            with self.assertRaises(ValueError):ad.validate_release(closed,closed,auth)
    def test_numeric_owner_hold_and_schema(self):
        # The same suite must remain valid after a separate Owner freeze.
        if ad.APPROVED_SEARCH is not None:ad.validate_search(ad.APPROVED_SEARCH)
        sample=dict(prefix_ticks=608,rounds=2,candidates=8,elites=2,intervention=8,
                    radius=.2,initial_std=.1,std_floor=.01,linear_limit=.4,yaw_limit=.4,seed=1)
        self.assertEqual(ad.validate_search(sample),sample)
        with self.assertRaises(ValueError):ad.validate_search(dict(sample,candidates=9))
        with self.assertRaises(ValueError):ad.validate_search(dict(sample,radius=float('nan')))

if __name__=='__main__':unittest.main()
