import unittest
from .learning_contract import command_identity, scratch_receipt


class LearningContractTest(unittest.TestCase):
    def test_command_freshness(self):
        a,b=(100,0,0),(200,0,0)
        self.assertTrue(command_identity(a,a,a,a,a,b,b,b))
        self.assertFalse(command_identity(a,a,a,a,b,b,b,b))
        self.assertFalse(command_identity(a,a,a,a,a,b,a,b))
        with self.assertRaises(ValueError):
            command_identity(a,a,a,a,(100,False,0),b,b,b)

    def test_scratch_lineage(self):
        keys=('actor','critic','optimizer','normalizer','actor_rng','critic_rng','reset_rng','scheduler_rng')
        r={k:format(i,'064x') for i,k in enumerate(keys)}
        r.update(env_steps=0,optimizer_updates=0,restore=None,parent=None)
        self.assertTrue(scratch_receipt(r)['schema_pass'])
        for field, value in [('restore','M37'),('env_steps',False),('optimizer_updates',1),('actor_rng',r['critic_rng'])]:
            with self.assertRaises(ValueError):
                scratch_receipt({**r,field:value})

    def test_block_continuity(self):
        from .learning_contract import block_continuity
        a=dict(lineage='a'*64,snapshot='b'*64,parent=None,block=0,env_steps=0,optimizer_updates=0)
        b=dict(lineage='a'*64,snapshot='c'*64,parent='b'*64,block=1,env_steps=9961472,optimizer_updates=1520)
        self.assertTrue(block_continuity(a,b))
        for field,value in [('parent','d'*64),('lineage','e'*64),('env_steps',9961471),('optimizer_updates',0)]:
            self.assertFalse(block_continuity(a,{**b,field:value}))

    def test_gae_boundary_replay(self):
        from .learning_contract import gae_reference
        kw=dict(discount=.98,lambda_=.95,reward_scaling=.1)
        vs,adv=gae_reference([10.,20.],[0.,0.],100.,[False,True],[False,False],**kw)
        self.assertAlmostEqual(vs[0],1+.98*.95*2)
        self.assertAlmostEqual(adv[0],1+.98*2)
        self.assertEqual(vs[1],2.)
        self.assertEqual(adv[1],2.)
        vs,adv=gae_reference([10.,20.],[0.,3.],100.,[False,False],[False,True],**kw)
        self.assertEqual(vs[1],3.)
        self.assertEqual(adv[1],0.)
        self.assertAlmostEqual(adv[0],1+.98*3)
        with self.assertRaises(ValueError):
            gae_reference([1.],[0.],0.,[True],[True],**kw)
