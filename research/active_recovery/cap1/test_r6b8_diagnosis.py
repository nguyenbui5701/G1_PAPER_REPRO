"""Focused synthetic host regressions; no real fit/native/SGD."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from . import r6b8_diagnosis as d


class DiagnosisTest(unittest.TestCase):
    def test_marker(self):
        old=b'closed\n';source='a'*40;launcher='b'*64
        new=old+d.ID.encode()+b': '+d.canonical(d.marker(source,launcher))
        with patch.object(d,'ROOT_BLOB',d.blob(old)):
            self.assertEqual(d.validate_marker(old,new,source,launcher),d.marker(source,launcher))
            for bad in (new+b'\n',new.replace(b'"fit_authorized":false',b'"fit_authorized":true'),new.replace(b'"train_rows":1562',b'"train_rows":1563')):
                with self.assertRaises(ValueError):d.validate_marker(old,bad,source,launcher)
        self.assertFalse(any(d.DENIALS.values()))

    def test_pin_and_exclusive(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td).resolve()/'report.json';pin=d.write_once(p,{'x':1})
            self.assertEqual(pin,hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(d.read_pin(p,pin,256),p.read_bytes())
            with self.assertRaises(FileExistsError):d.write_once(p,{'x':2})
            with self.assertRaises(ValueError):d.read_pin(p,'0'*64,256)
            with self.assertRaises(ValueError):d.read_pin(p,pin,1)
            q=p.with_name('link');q.symlink_to(p)
            with self.assertRaises(ValueError):d.read_pin(q,pin,256)

    def test_neighbors(self):
        x=np.array([[0.],[0.],[1.],[1.],[0.]])
        m=np.zeros((5,12),np.int32);m[:,0]=[1,1,2,3,4];m[:,7]=[0,0,0,0,1]
        np.testing.assert_array_equal(d.neighbors(x,m),[2,2,3,2,-1])
        self.assertEqual(d.neighbors(x[:0],m[:0]).size,0)
        z,n=d.standard(np.ones((2,3),np.float32));self.assertEqual(n,0);self.assertFalse(z.any())
        self.assertIsNone(d.stats([]))

    def test_guard(self):
        for name in ('jax','jax.numpy','mujoco','optax','brax','flax'):
            with self.assertRaises(ImportError):d.NoNative().find_spec(name)
        self.assertIsNone(d.NoNative().find_spec('numpy'))
        d.clean_native()

    def test_train_isolation_and_empty_groups(self):
        from . import probe
        n=3105;raw=np.zeros((n,235),np.float32);meta=np.zeros((n,12),np.int32)
        split=np.array(['train']*1562+['validation']*779+['test']*764);role=np.zeros(n,bool)
        meta[:,0]=np.arange(n);meta[:,1]=1;meta[:,9]=1
        at=0
        for ordinary,recovery in ((1024,538),(512,267),(512,252)):
            meta[at+ordinary:at+ordinary+recovery,7:9]=1;at+=ordinary+recovery
        raw[:,103]=np.linspace(-1,1,n,dtype=np.float32);raw[:,0]=raw[:,103]
        raw[:,132]=raw[:,0]+raw[:,103]
        scale=np.ones(67,np.float32);target=probe.target(raw,scale)
        arrays={'latent':np.zeros((n,64),np.float32)}
        for name in ('state','action'):
            arrays.update({name+'_'+str(i):np.zeros(s,np.float32) for i,s in enumerate(probe.SHAPES)})
            arrays[name+'_trace']=np.ones(200,np.float32)
        arrays['action_0'][64,0]=1;arrays['action_2'][0,0]=1
        data=(raw,meta,split,role,scale,target);before=[d.sha(x.tobytes()) for x in data]
        result=d.diagnose(data,arrays);self.assertEqual(before,[d.sha(x.tobytes()) for x in data])
        self.assertEqual(len(result['groups']),24);self.assertEqual(result['groups']['ordinary:0:0']['raw']['matched'],1024)
        self.assertEqual(result['groups']['ordinary:0:1']['raw']['matched'],0)
        self.assertIsNone(result['groups']['ordinary:0:1']['raw']['action_distance'])
        self.assertGreater(result['groups']['ordinary:0:0']['raw']['model_swap_change']['velocity']['mean'],0)
        self.assertLess(len(d.canonical(result)),d.CAP)
        self.assertFalse(any(result[k] for k in ('D01','D02','D03','D04',*d.DENIALS)))
        raw[1562:,0]=99;arrays['latent'][1562:]=99;target[1562:]=99
        self.assertEqual(result,d.diagnose(data,arrays))


if __name__=='__main__':unittest.main()
