import unittest
import numpy as np
try:
    from . import scphc_r4_nominal as n
except ImportError:
    import scphc_r4_nominal as n

I=np.int32; F=np.float32

def fixture(lanes=8192,ticks=2):
    p=np.zeros((lanes,ticks),I);p[::4]=1;p[1::4]=2
    age=np.broadcast_to(np.arange(ticks,dtype=I),p.shape).copy();ids,_=n.target(np,p,age,I(1));m=np.where(ids>=0,ids,I(0)).astype(I)
    u=np.zeros(p.shape+(3,),F);u[...,1]=np.where(m==5,F(.35),np.where(m==7,F(-.35),F(0)))
    obs=np.zeros(p.shape+(20,),F);obs[...,9:12]=u
    x=dict(ext_pre_profile=p,h4_age=age,ptr_pre_step=age.copy(),r4_variant=np.zeros_like(p),m463_no_push=(p==0).astype(I),m463_event=np.zeros_like(p),h4_motion=m,h4_actor_motion=m.copy(),q4_request=np.zeros(p.shape+(29,),F),q4_velocity=u.copy())
    x['h4_class']=(p!=0).astype(I);x['q4_ctrl']=x['q4_request'].copy();x['r12_ctrl_excess']=np.zeros_like(p)
    for j in range(3):x['ptr_pre_native_'+str(j)]=u[...,j].copy()
    for k in ('r12_terminal','r12_timeout','h4_changed','h4_refresh'):x[k]=np.zeros_like(p)
    r=np.broadcast_to(np.array([-.2618,.2618],F),(29,2)).copy();limited=np.ones(29,bool)
    return x,obs,obs.copy(),r,limited

class Tests(unittest.TestCase):
    def test_full_lane_balance(self):
        p=np.zeros(8192,I);seen=np.zeros(8192,I)
        for e in range(1,7):
            ids,bad=n.target(np,p,np.zeros_like(p),I(e));self.assertFalse(bad)
            for m in (5,7):
                self.assertEqual(np.count_nonzero(ids==m),1024)
                self.assertEqual(np.count_nonzero(ids[::2]==m),512)
            if e<=4:seen+=(ids>=0)
        np.testing.assert_array_equal(seen,1)
    def test_only_nominal(self):
        p=np.arange(8192,dtype=I)%6; ids,bad=n.target(np,p,np.zeros_like(p),I(3));self.assertFalse(bad);self.assertTrue((ids[p!=0]==-1).all())
    def test_invalid_epoch(self):
        self.assertTrue(n.target(np,np.zeros(16,I),np.zeros(16,I),I(0))[1]);self.assertTrue(n.target(np,np.zeros(16,I),np.zeros(16,I),I(7))[1])
    def test_apply(self):
        p=np.zeros(16,I);p[1]=3;u=np.zeros((16,3),F);o=np.arange(16*20,dtype=F).reshape(16,20)
        q=dict(original_preview=dict(ext_pre_profile=p,h4_boundary=np.ones_like(p)),command=u,obs=dict(state=o,privileged_state=o.copy()),bad=np.asarray(False),variant=np.zeros(16,I),counts=np.ones((16,2),I))
        out=n.apply(np,q,dict(m463_age=np.zeros_like(p)),I(1));ids,_=n.target(np,p,np.zeros_like(p),I(1));sel=ids>=0
        np.testing.assert_array_equal(out['command'][sel],n.command(np,ids)[sel]);np.testing.assert_array_equal(out['command'][~sel],u[~sel])
        for k in q['obs']:
            np.testing.assert_array_equal(out['obs'][k][:,:9],o[:,:9]);np.testing.assert_array_equal(out['obs'][k][:,12:],o[:,12:]);np.testing.assert_array_equal(out['obs'][k][sel,9:12],out['command'][sel]);np.testing.assert_array_equal(out['obs'][k][~sel],o[~sel])
        self.assertIs(out['variant'],q['variant']);self.assertIs(out['counts'],q['counts'])
        q['bad']=np.asarray(True);out=n.apply(np,q,dict(m463_age=np.zeros_like(p)),I(1));np.testing.assert_array_equal(out['command'],u);np.testing.assert_array_equal(out['obs']['state'],o)
    def test_counts(self):
        x,a,c,r,l=fixture();z,bad=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(True));self.assertFalse(bad)
        n.read_counts(np,z,8192*2,int((x['ext_pre_profile']==0).sum()));self.assertGreater(z[4,0],0);self.assertEqual(z[4,0],z[4,6]);self.assertEqual(z[4,0],z[4,7])
    def test_signed_violation_and_terminal(self):
        x,a,c,r,l=fixture();ids,_=n.target(np,x['ext_pre_profile'],x['h4_age'],I(1));mask=ids==7
        x['q4_request'][mask,5]=F(-.4);x['q4_request'][mask,11]=F(.4);x['q4_velocity'][mask,1]=F(.2)
        x['q4_ctrl']=x['q4_request'].copy();x['r12_ctrl_excess'][mask]=1
        x['r12_terminal'][mask]=1;x['r12_terminal'][:,0]=0
        z,bad=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(True));self.assertFalse(bad);self.assertEqual(z[4,2],z[4,1]);self.assertEqual(z[4,4],z[4,1]);self.assertEqual(z[4,6],0);self.assertEqual(z[4,8],z[4,0]-z[4,1])
        n.read_counts(np,z,8192*2,int((x['ext_pre_profile']==0).sum()))
    def test_wrong_critic(self):
        x,a,c,r,l=fixture();ids,_=n.target(np,x['ext_pre_profile'],x['h4_age'],I(1));c[ids==7,10]=0
        z,bad=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(True));self.assertTrue(bad);self.assertFalse(z.any())
    def test_push_and_bridge_alias(self):
        for k,value in [('m463_event',1),('r4_variant',15),('m463_no_push',0)]:
            x,a,c,r,l=fixture();x[k][x['ext_pre_profile']==0]=value
            z,bad=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(True));self.assertTrue(bad);self.assertFalse(z.any())
    def test_unaccepted(self):
        x,a,c,r,l=fixture();z,bad=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(False));self.assertFalse(bad);self.assertFalse(z.any())
    def test_reader_reject(self):
        x,a,c,r,l=fixture();z,bad=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(True));nom=int((x['ext_pre_profile']==0).sum())
        with self.assertRaisesRegex(ValueError,'CONSERVATION'):n.read_counts(np,z,8192*2,nom-1)
        z[4,4]=z[4,1]+1
        with self.assertRaisesRegex(ValueError,'SUBSET'):n.read_counts(np,z,8192*2,nom)
    def test_refresh_release(self):
        p=np.zeros((16,3),I);age=np.broadcast_to(np.array([499,500,501],I),p.shape)
        ids,bad=n.target(np,p,age,I(1));self.assertFalse(bad)
        self.assertTrue((ids[:,2]==-1).all());np.testing.assert_array_equal(ids[:,0],ids[:,1])
    def test_wrong_first_block_clock(self):
        x,a,c,r,l=fixture();ids,_=n.target(np,x['ext_pre_profile'],x['h4_age'],I(1));x['ptr_pre_step'][ids==7]+=1
        z,bad=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(True));self.assertTrue(bad);self.assertFalse(z.any())
    def test_jax_cpu_parity(self):
        import jax
        import jax.numpy as jp
        x,a,c,r,l=fixture(32,2);want=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(True))
        f=jax.jit(lambda x,a,c,r,l:n.reduce(jp,x,a,c,jp.int32(1),r,l,accepted=jp.asarray(True)))
        got=f(x,a,c,r,l);np.testing.assert_array_equal(got[0],want[0]);self.assertEqual(bool(got[1]),bool(want[1]))
    def test_actual_age_cannot_evade_selection(self):
        x,a,c,r,l=fixture(32,1);x={k:v[:,0].copy() for k,v in x.items()};a=a[:,0];c=c[:,0]
        p=x['ext_pre_profile'];age=x['h4_age'].copy();ids,_=n.target(np,p,age,I(1));selected=ids==7
        prepared=dict(original_preview=dict(ext_pre_profile=p.copy()),nominal_age=age,nominal_ids=ids)
        self.assertFalse(n.prepared_row_bad(np,prepared,x,a,c,I(1)).any())
        x['h4_age'][selected]=501;x['ptr_pre_step'][selected]=0
        self.assertFalse(n.row_bad(np,x,a,c,I(1)).any())
        self.assertTrue(n.prepared_row_bad(np,prepared,x,a,c,I(1))[selected].all())
    def test_native_ctrl_mismatch(self):
        for mode in ('stored','flag','flag_value','class'):
            x,a,c,r,l=fixture(32,2);mask=x['ext_pre_profile']==0
            if mode=='stored':x['q4_ctrl'][mask,5]=F(.4)
            elif mode=='flag':x['r12_ctrl_excess'][mask]=1
            elif mode=='flag_value':x['r12_ctrl_excess'][mask]=2
            else:x['h4_class'][mask]=1
            z,bad=n.reduce(np,x,a,c,I(1),r,l,accepted=np.asarray(True));self.assertTrue(bad,mode);self.assertFalse(z.any())
    def test_boundary_domain(self):
        p=np.zeros(16,I);u=np.zeros((16,3),F);obs=np.zeros((16,20),F)
        q=dict(original_preview=dict(ext_pre_profile=p,h4_boundary=np.full(16,2,I)),command=u,obs=dict(state=obs,privileged_state=obs),bad=np.asarray(False))
        out=n.apply(np,q,dict(m463_age=np.zeros_like(p)),I(1));self.assertTrue(out['bad']);np.testing.assert_array_equal(out['command'],u)
if __name__=='__main__':unittest.main()
