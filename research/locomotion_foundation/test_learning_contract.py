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
