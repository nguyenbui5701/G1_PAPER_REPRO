import unittest
import numpy as np
from . import r6b9_qualification as r


def trace(t,n):
    d={k:np.zeros((t,n),bool) for k in ('boundary','timeout','changed','truncation','terminal','nominal','event','joint','ctrl','force','foot','assigned','repeat','eligible')}
    d.update({k:np.zeros((t,n),np.int32) for k in ('episode','motion','actor_motion','attain')})
    d.update({k:np.zeros((t,n),np.float32) for k in ('linear_error','yaw_error')})
    return d


def fixture():
    p=trace(r.PREFIX,4); p['boundary'][0]=True
    p['nominal'][:,0]=True; p['assigned'][0,1:]=True
    p['event'][20,1:]=True; p['eligible'][21,1:]=True
    p['force'][30,2]=True; p['attain'][40,3]=4
    arms=[trace(r.TAIL,4),trace(r.TAIL,4)]
    return p,arms


def predict(z,a,h):
    return np.broadcast_to(a[:,:1],(len(a),67)).astype(np.float64)


class R6B9(unittest.TestCase):
    def test_budget_and_denial(self):
        self.assertEqual(r.SCOPE['native_steps_max'],38016)
        self.assertTrue(all(v is False for v in r.DENIALS.values()))
        with self.assertRaisesRegex(RuntimeError,'ADMISSION_HOLD'): r.runtime()

    def test_anchor_pre_only(self):
        p,_=fixture(); ordinary,recovery=r.anchors(p)
        np.testing.assert_array_equal(ordinary,[1,0,0,0]);np.testing.assert_array_equal(recovery,[0,1,0,0])
        p['changed'][5,1]=True
        self.assertFalse(r.anchors(p)[1].any())

    def test_boundary_and_repeat(self):
        p,_=fixture();p['boundary'][30,0]=True;p['repeat'][20,1]=True
        self.assertFalse(any(a.any() for a in r.anchors(p)))

    def test_effect_and_empty(self):
        pre=np.zeros((2,103),np.float32);post=np.zeros((2,2,103),np.float32)
        a=np.zeros((2,2,29),np.float32);a[1,:,0]=.5;post[1,:,:9]=.5;post[1,:,12:70]=.5
        z=np.zeros((2,64),np.float32);scale=np.ones(67,np.float32)
        result=r.contrast(pre,post,a,z,scale,None,predict,np.array([True,False]))
        self.assertEqual(result['gravity']['prediction_contrast_mse'],0.)
        result=r.contrast(pre,post,a,z,scale,None,predict,np.zeros(2,bool))
        self.assertIsNone(result['gravity']['actual_rms'])
        post[1,0,9]=1
        with self.assertRaisesRegex(ValueError,'COMMAND'):r.contrast(pre,post,a,z,scale,None,predict,np.array([True,False]))

    def test_attempted_not_filtered_by_terminal(self):
        p,arms=fixture();arms[1]['terminal'][0,1]=True
        arms[0]['joint'][2,0]=True
        def read(t):return {'lanes':[{'first_status':'UNSAFE' if t['terminal'][:,i].any() else 'SUCCESS'} for i in range(4)]}
        pre=np.zeros((4,103),np.float32);post=np.zeros((2,4,103),np.float32)
        a=np.zeros((2,4,29),np.float32);z=np.zeros((4,64),np.float32);scale=np.ones(67,np.float32)
        got=r.summarize(p,arms,pre,post,a,z,scale,None,predict,read,np.zeros(4,bool))
        self.assertEqual(len(got['groups']),24);self.assertEqual(got['anchor_count'],2)
        g=got['groups']['recovery:0:0'];self.assertEqual(g['attempted'],1);self.assertEqual(g['valid_one_step'],0)
        self.assertEqual(g['pairs'],{'SUCCESS:UNSAFE':1});self.assertEqual(g['first_unsafe'][1],{'terminal':1})
        self.assertEqual(got['groups']['ordinary:0:0']['pairs'],{'UNSAFE:SAFE_WINDOW':1})
        self.assertFalse(got['causal_effect_verified'])

    def test_signed_zero_identity(self):
        self.assertFalse(r.exact(np.array([0.],np.float32),np.array([-0.],np.float32)))
        self.assertFalse(r.exact(np.array([0.],np.float32),np.array([0.],np.float64)))


if __name__=='__main__':unittest.main()
