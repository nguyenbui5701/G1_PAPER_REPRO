import copy, sys, unittest, tempfile
from pathlib import Path
import numpy as np
import b5r4_curriculum as b
A=Path('/mnt/data')
if len(sys.argv)==4:
    archives=list(map(Path,sys.argv[1:]));sys.argv=sys.argv[:1]
else:archives=[A/'iarl_v1_b5_dev_q7UmnHiQ.tar.gz',A/'iarl_v1_b5_r2_AP2FK4v5.tar.gz',A/'iarl_v1_b5_r3_QAvjPO3q.tar.gz']
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f,cls.rep,cls.tr,cls.j=b.archive(archives[2]);cls.lim=b.r3.archive_r2(archives[1])[2]
    def test_r1_selection(self):self.assertEqual(b.r2.prior_data(archives[0])[1]['eligible'],['B_R5'])
    def test_r3_archive(self):self.assertEqual(len(self.f),52);self.assertEqual(len(self.tr),12)
    def test_r3_journal(self):self.assertEqual(sum(len(j[-1]['candidates']) for j in self.j.values()),131)
    def test_r3_substep_limits(self):
        n=0
        for rec in self.rep['rows']:
            z=self.tr[rec['name']]
            for i,row in enumerate(z['sub']):
                for a in row:
                    self.assertFalse(b.r2.faults(a[:36],a[36:71],z['target'][i],a[71:],*self.lim)[0]);n+=1
        self.assertEqual(n,5360)
    def test_archive_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad';p.write_bytes(b'x');
            with self.assertRaisesRegex(RuntimeError,'HASH'):b.archive(p)
    def test_exact_anchor(self):self.assertEqual(b.replace_once('a-b','a','c'),'c-b')
    def test_duplicate_anchor(self):
        with self.assertRaisesRegex(RuntimeError,'ADAPTER_ANCHOR'):b.replace_once('aa','a','b')
    def test_missing_anchor(self):
        with self.assertRaisesRegex(RuntimeError,'ADAPTER_ANCHOR'):b.replace_once('a','b','c')
    def test_project_sources(self):
        old="postures==['crouch']*4+['kneel']*8 and np.array_equal(bridge_sides,[-1]*8+[0,1,0,1])"
        smoke='np.any(bridge&(ix%2==0)) and np.any(bridge&(ix%2==1)) and\n             np.any(kneel&~bridge)\nnp.any(kneel) and np.any(seeded&~kneel)\nnp.any(continuing&kneel)\nbilateral=int((kneel&~bridge).sum()),'
        x,y=b.project_sources(old,smoke,True);self.assertIn("['crouch']*8+['kneel']*4",x);self.assertIn('near_crouch',y)
        x,y=b.project_sources(old,smoke,False);self.assertIn("['crouch']*8 and",x);self.assertIn('not np.any(kneel)',y);self.assertIn('continuing&seeded',y)
    def test_sampler(self):
        class R:
            @staticmethod
            def randint(k,*_):return np.int32(k)
        class J:random=R()
        self.assertEqual([int(b.sampler(J,np,0,i)) for i in range(4)],[0,4,4,8]);self.assertEqual([int(b.sampler_easy(J,np,0,i)) for i in range(4)],[0,4,4,4])
    def rows(self,ids):return [dict(bridge=i,qpos=np.full(36,j,np.float32),trace=str(j)) for j,i in enumerate(ids)]
    def test_near_bank_select(self):self.assertEqual([x['bridge'] for x in b.select_bank(self.rows([0,0,1,1,2,2,3,3]),'near_crouch')],[0,1,2,3])
    def test_bridge_balance(self):self.assertEqual([x['bridge']%2 for x in b.select_bank(self.rows([0,0,1,1]),'near_bridge')],[0,1,0,1])
    def test_bridge_one_side_rejected(self):self.assertFalse(b.select_bank(self.rows([0,0,2,2]),'near_bridge'))
    def test_duplicates_rejected(self):
        r=self.rows([0,0,1,1]);r[3]['qpos']=r[0]['qpos'];self.assertFalse(b.select_bank(r,'near_bridge'))
    def test_combine(self):
        def bank(i):return {k:np.tile(np.arange(i,i+4,dtype=np.float32)[:,None],(1,n)) for k,n in [('qpos',36),('qvel',35),('ctrl',29)]}
        self.assertEqual(b.combine(bank(0),bank(4),bank(8))['bridge_side'],[-1]*8+[0,1,0,1]);self.assertEqual(len(b.combine(bank(0),bank(4),None)['qpos']),8)
        with self.assertRaisesRegex(RuntimeError,'BANK_DUPLICATE'):b.combine(bank(0),bank(0),None)
    def test_margin(self):
        class N:lo=np.full(29,-1.);hi=np.ones(29)
        class D:qpos=np.zeros(36);ctrl=np.zeros(29)
        self.assertEqual(b.pose_margin(N,D),1.);D.qpos[7]=.98;self.assertLess(b.pose_margin(N,D),.05)
    def test_probe_budget(self):self.assertLessEqual(131*2+131*11,b.PROBE_CAP);self.assertEqual(2*b.BANK_CAP*b.SETTLE,5120)
if __name__=='__main__':unittest.main(verbosity=2)
