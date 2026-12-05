"""Focused host-only tests of R6B7 fit admission and evidence; no JAX."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from . import probe, r6b7_fit as q, r6b7_predictor as pred


class R6B7FitTest(unittest.TestCase):
    def test_exact_marker_transition(self):
        from .qualification_admission import canonical
        old=q.OLD+b'{"consumed_by_execution":true}\n'
        source='a'*40
        launcher='b'*64
        auth=q.marker_payload(source,launcher)
        new=old.replace(q.OLD,q.CLOSED,1)+q.MARKER+canonical(auth)
        with patch.object(q,'ROOT_BLOB',q.git_blob(old)):
            self.assertEqual(q.release_marker(old,new,source,launcher),auth)
            for mutated in (new+b'\n',new.replace(b'"fit_authorized":true',b'"fit_authorized":false'),
                            new.replace(q.CLOSED,q.OLD,1),new.replace(b'400',b'401')):
                with self.assertRaises(ValueError):
                    q.release_marker(old,mutated,source,launcher)
        self.assertTrue(auth['fit_authorized'])
        self.assertFalse(auth['training_authorized'] or auth['promotion_authorized'])
        self.assertEqual(auth['scope']['physical_transitions'],0)
        self.assertEqual(auth['scope']['ppo_optimizer_updates'],0)

    def test_array_pins_and_train_only(self):
        n=3105
        raw=np.zeros((n,235),np.float32)
        z=np.zeros((n,64),np.float32)
        target=np.zeros((n,67),np.float32)
        split=np.asarray(['train']*1562+['validation']*779+['test']*764)
        role=np.zeros(n,bool)
        meta=np.zeros((n,12),np.int32)
        scale=np.ones(67,np.float32)
        raw[1562:,103:132]=1
        z[1562:]=7
        target[1562:]=3
        train=pred.train_inputs(raw,split,z,target)
        self.assertEqual(tuple(x.shape for x in train),((1562,64),(1562,29),(1562,67)))
        self.assertFalse(any(x.any() for x in train))
        self.assertFalse(any(np.shares_memory(x,y) for x,y in zip(train,(z,raw,target))))
        data=(raw,meta,split,role,scale,target)
        pins=q.data_pins(data)
        raw[0,0]=1
        self.assertNotEqual(pins,q.data_pins(data))
        with self.assertRaises(ValueError):
            pred.train_inputs(raw,np.asarray(['train']*n),z,target)

    def test_head_trace_and_artifact_mutations(self):
        head=tuple(np.zeros(s,np.float32) for s in probe.SHAPES)
        trace=np.zeros(200,np.float32)
        z=np.zeros((3105,64),np.float32)
        arrays=q.fit_arrays((head,trace),(head,trace),z)
        self.assertEqual(len(arrays),11)
        for bad in (np.zeros(199,np.float32),np.full(200,np.nan,np.float32),
                    np.full(200,-1,np.float32),np.zeros(200,np.float64)):
            with self.assertRaises(ValueError):
                q.fit_arrays((head,bad),(head,trace),z)
        with self.assertRaises(ValueError):
            q.unpack_arrays(dict(arrays,extra=z))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'heads.npz'
            np.savez(path,**arrays)
            pin=hashlib.sha256(path.read_bytes()).hexdigest()
            loaded=q.read_artifact(path,pin)
            self.assertEqual({k:q.array_pin(v) for k,v in loaded.items()},
                             {k:q.array_pin(v) for k,v in arrays.items()})
            with self.assertRaises(ValueError):
                q.read_artifact(path,'0'*64)
            np.savez_compressed(path,**arrays)
            with self.assertRaises(ValueError):
                q.read_artifact(path,hashlib.sha256(path.read_bytes()).hexdigest())

    def test_prior_receipt_mutation_rejected_before_reader(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve()
            out=root/q.prev.OUT
            out.mkdir(parents=True)
            Path(str(out)+'_outer.log').write_bytes(b'not original')
            Path(str(out)+'_outer.receipt.json').write_bytes(b'{}')
            with patch.object(q.pred,'prepare') as prepare:
                with self.assertRaises(ValueError):
                    q.prior_inputs(root)
                prepare.assert_not_called()

    def test_diagnostic_not_production_gate(self):
        raw=np.zeros((3105,235),np.float32)
        meta=np.zeros((3105,12),np.int32)
        split=np.asarray(['train']*1562+['validation']*779+['test']*764)
        role=np.zeros(3105,bool)
        z=np.zeros((3105,64),np.float32)
        scale=np.ones(67,np.float32)
        ordinary=np.zeros(3105,bool)
        offset=0
        for s in ('train','validation','test'):
            n=pred.COUNTS[s]['ordinary']
            ordinary[offset:offset+n]=True
            offset+=n+pred.COUNTS[s]['recovery']
        raw[:,132]=1
        head=tuple(np.zeros(s,np.float32) for s in probe.SHAPES)
        useful=list(head)
        useful[-1]=head[-1].copy()
        useful[-1][0]=1
        with patch.object(probe,'support',return_value=(ordinary,~ordinary,pred.COUNTS,True)):
            result=pred.score_pair(raw,meta,split,role,z,scale,head,tuple(useful))
        self.assertEqual(result['diagnostic_pair'],dict(ordinary=True,recovery=True))
        self.assertFalse(any(result[k] for k in ('D01','D02','D03','D04','fit_authorized',
                                                  'learning_verified','production_release_ready')))
        self.assertFalse(result['provenance_verified'])


if __name__=='__main__':
    unittest.main()
