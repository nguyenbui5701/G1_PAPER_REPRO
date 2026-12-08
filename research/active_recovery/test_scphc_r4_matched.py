import unittest
import numpy as np
if __package__:
    from . import scphc_r4_matched as m
else:
    import scphc_r4_matched as m


class Tests(unittest.TestCase):
    def test_plan(self):
        reg=list(range(149))+[18425001,18425003];p=m.plan(reg)
        self.assertEqual((len(p['keys']),p['schedule_cap'],p['physical_cap']),(288,128736,144000))
        self.assertFalse(p['native_authorized']);self.assertEqual(sum(k[3]=='OFF' for k in p['keys']),96)
        with self.assertRaises(ValueError):m.plan(reg+[m.CAL[0]])
    def test_descriptor(self):
        self.assertEqual(m.descriptor(('CAL',m.CAL[0],11,'RIGHT'))['profile'],3)
        with self.assertRaises(ValueError):m.descriptor(('VAL',m.CAL[0],0,'OFF'))
    def test_off(self):
        for x in (False,True):
            p=dict(event=np.bool_(x),expire=np.bool_(not x),pending=np.bool_(True),ordinal=np.int32(1),direction=np.int32(2))
            self.assertEqual(m.suppress_plan(np,p,np.bool_(False)),p)
            q=m.suppress_plan(np,p,np.bool_(True));self.assertFalse(any(q[k] for k in ('event','expire','pending','ordinal')));self.assertEqual(q['direction'],2)
    def test_anchor(self):
        a="def f():\n    event = jp.where(ext_hard,ext_plan['event'],event)\n"
        self.assertIn('mtr_suppress_plan',m.project_coverage(a))
        with self.assertRaises(ValueError):m.project_coverage(a+a)
    def test_tick_anchor(self):
        a="def tick():\n    action,_=policy(state.obs,jax.random.PRNGKey(0))\n    return after,row,dict(bad=bad,other=0)\n"
        self.assertEqual(m.project_tick(a).count('=policy('),1)
        with self.assertRaises(ValueError):m.project_tick(a.replace('policy','other'))
    def rows(self,n=447):
        b=np.zeros(n,dtype=[('request','<f4',(29,)),('pre_quat','<f4',(4,)),('joint','<f4',(29,)),('pre_commands','<f4',(3,3)),('post_commands','<f4',(3,3)),('ordinal','u1'),('magnitude','<f4'),('direction','i1'),('age','<u2')]);b['direction']=-1;b['age']=np.arange(n)
        return b,np.zeros(n,m.EXTRA),np.zeros(29,np.float32)
    def test_bind(self):
        b,x,p=self.rows();self.assertEqual(m.validate_extra(b,x,p,True),[])
        for k,idx in [('action',(1,2)),('injected',(1,0)),('pre_rng',(1,0)),('pre_qpos',(1,3)),('post_actor',(1,9))]:
            y=x.copy();y[k][idx]=1
            with self.assertRaises(ValueError):m.validate_extra(b,y,p,True)
    def test_off_event(self):
        b,x,p=self.rows();b['ordinal'][300]=1
        with self.assertRaises(ValueError):m.validate_extra(b,x,p,True)
    def test_match(self):
        _,x,_=self.rows();y=x.copy();y['pre_actor'][301,0]=1
        self.assertTrue(m.matched_prefix(x,y,300));y['pre_actor'][300,0]=1
        self.assertFalse(m.matched_prefix(x,y,300))
    def test_tail(self):
        _,x,_=self.rows();u=np.ones(len(x),bool);e=np.zeros((len(x),3));p=e.copy();p[421:431,0]=.2
        r=m.compare_tail(x,x,300,330,u,u,e,p);self.assertTrue(r['complete']);self.assertAlmostEqual(r['delta'][0],.2);self.assertIsNone(r['mastery'])
        u[430]=False;self.assertFalse(m.compare_tail(x,x,300,330,u,u,e,p)['complete'])


if __name__=='__main__':unittest.main()
