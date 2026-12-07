import tempfile
import unittest
from pathlib import Path
import numpy as np
import scphc_r4b5_journal as j

class TestTransport(unittest.TestCase):
    def rows(self):
        x=np.zeros(3,dtype=j.ROW); x['age']=np.arange(3); return x
    def test_budget(self):
        self.assertEqual(j.ROW.itemsize,5116)
        self.assertLessEqual(240000*j.ROW.itemsize,j.ARCHIVE_CAP)
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            x=self.rows();r=j.write_group(d,0,x,447)
            self.assertEqual(j.read_group(d,r,0,447).tobytes(),x.tobytes())
            with self.assertRaises(FileExistsError):j.write_group(d,0,x,447)
    def test_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            x=self.rows();r=j.write_group(d,0,x,447);p=Path(d)/r['name']
            raw=bytearray(p.read_bytes());raw[-1]^=1;p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'DIGEST'):j.read_group(d,r,0,447)
    def test_bad_row(self):
        for name,value,err in [('age',4,'CLOCK'),('flags',2,'FLAGS'),('risk',np.nan,'FINITE')]:
            x=self.rows();x[name][1]=value
            with self.assertRaisesRegex(ValueError,err):j.validate_rows(x,447)
    def test_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            x=self.rows();r=j.write_group(d,0,x,447);p=Path(d)/r['name'];q=p.with_suffix('.other');p.rename(q);p.symlink_to(q)
            with self.assertRaises(OSError):j.read_group(d,r,0,447)
    def test_cap(self):
        with self.assertRaisesRegex(ValueError,'SCHEMA'):j.validate_rows(self.rows(),2)

class TestBoundEvents(unittest.TestCase):
    def fixture(self):
        x=np.zeros(3,dtype=j.ROW);x['age']=np.arange(3);x['pre_quat'][:,0]=1
        x['ordinal'][1]=1;x['direction'][1]=2;x['magnitude'][1]=np.float32(.1)
        before=np.zeros(35,np.float32);after=before.copy();after[1]=np.float32(.1)
        return x,[dict(age=1,ordinal=1,before=before.tolist(),injected=after.tolist())]
    def test_event(self):
        x,e=self.fixture();self.assertEqual(j.verify_event_rows(x,e),1)
        for value,err in [(0.,'EVENT_DELTA'),(float(np.float32(-.1)),'EVENT_DELTA')]:
            x,e=self.fixture();e[0]['injected'][1]=value
            with self.assertRaisesRegex(ValueError,err):j.verify_event_rows(x,e)
    def test_other_dof_and_event_inventory(self):
        x,e=self.fixture();e[0]['injected'][3]=-0.
        with self.assertRaisesRegex(ValueError,'EVENT_OTHER_DOF'):j.verify_event_rows(x,e)
        with self.assertRaisesRegex(ValueError,'EVENT_INVENTORY'):j.verify_event_rows(x,[])
    def test_bound_roundtrip(self):
        x,e=self.fixture();key=(0,18425001,2,0,0,2);model='a'*64
        with tempfile.TemporaryDirectory() as d:
            r=j.write_group(d,0,x,447);v=j.group_evidence(x,r,key,model,e,[1,2])
            meta=j.write_sidecar(d,'events_000.json',v,32768)
            a,b=j.read_bound_group(d,r,meta,0,key,447,model)
            self.assertEqual(a.tobytes(),x.tobytes());self.assertEqual(b,v)
            with self.assertRaisesRegex(ValueError,'GROUP_BIND'):j.read_bound_group(d,r,meta,0,key,447,'b'*64)
            with self.assertRaises(FileExistsError):j.write_sidecar(d,'events_000.json',v,32768)
    def test_phase_drift(self):
        x,e=self.fixture();x['phase_target'][1]=1;key=(0,18425001,2,0,0,2);model='a'*64
        with tempfile.TemporaryDirectory() as d:
            r=j.write_group(d,0,x,447);meta=j.write_sidecar(d,'events_000.json',j.group_evidence(x,r,key,model,e,[1,2]),32768)
            with self.assertRaisesRegex(ValueError,'PHASE_DRIFT'):j.read_bound_group(d,r,meta,0,key,447,model)

class TestModelSidecar(unittest.TestCase):
    def fixture(self):
        m={k:np.zeros(shape,np.float32) for k,shape in j.MODEL_FLOATS.items()}
        m.update({k:np.zeros(shape,np.int32) for k,shape in j.MODEL_INTS.items()})
        m['actuator_joint_ids']=np.arange(1,30,dtype=np.int32)
        m['jnt_qposadr']=np.array([0]+list(range(7,36)),np.int32)
        m['actuator_gear'][0,0]=-0.
        m.update(disableflags=0,ngravcomp=0)
        names=dict(actuators=['a%d'%i for i in range(29)],joints=['j%d'%i for i in range(30)])
        return m,names
    def test_model_roundtrip(self):
        m,n=self.fixture();r=j.model_record(m,n);d=j.decode_model(r)
        for k in j.MODEL_FLOATS: self.assertEqual(d[k].tobytes(),m[k].tobytes())
        with tempfile.TemporaryDirectory() as path:
            rec=j.write_sidecar(path,'model.json',r,65536)
            self.assertEqual(j.read_sidecar(path,rec,'model.json',65536),r)
    def test_model_dtype(self):
        m,n=self.fixture();m['actuator_gear']=m['actuator_gear'].astype(np.float64)
        with self.assertRaisesRegex(ValueError,'MODEL_FLOAT'):j.model_record(m,n)
    def test_model_order(self):
        m,n=self.fixture();m['actuator_joint_ids'][0]=2
        with self.assertRaisesRegex(ValueError,'MODEL_R11_MAPPING'):j.model_record(m,n)
    def test_model_flags(self):
        m,n=self.fixture();m['jnt_limited'][0]=2
        with self.assertRaisesRegex(ValueError,'MODEL_FLAG'):j.model_record(m,n)
    def test_model_names(self):
        m,n=self.fixture();n['joints'][1]=n['joints'][0]
        with self.assertRaisesRegex(ValueError,'MODEL_NAMES'):j.model_record(m,n)

if __name__=='__main__':unittest.main()
