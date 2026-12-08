"""CPU fixtures only; no simulator, PPO or authorization."""
import unittest
import numpy as np
try:
    from .scphc_r4_bilateral import paired,compare_progress,window,ROW,COMMANDS
except ImportError:
    from scphc_r4_bilateral import paired,compare_progress,window,ROW,COMMANDS


class TestBilateral(unittest.TestCase):
    def setUp(self):
        self.b=np.zeros(100,dtype=ROW)
        self.b['age']=np.arange(200,300)
        self.b['flags'][:,0:2]=1
        self.b['direction']=-1
        self.b['pre_commands']=self.b['post_commands']=COMMANDS[7]
        self.bounds=np.tile([-.2618,.2618],(29,1)).astype(np.float32)
        self.limited=np.ones(29,bool)

    def read(self):
        return window(self.b,7,self.bounds,self.limited)

    def test_contact_conservation(self):
        self.b['pre_contact'][50:]=3
        r=self.read();self.assertEqual(r['contact_bins'],[50,0,0,50])
        self.assertEqual(r['contact_transitions'][0][3],1)
        self.assertEqual(sum(map(sum,r['contact_transitions'])),99)
        self.assertIsNone(r['mastery'])

    def test_wrong_way_signed(self):
        self.assertEqual(paired({'mean_velocity':[0,.2,0]},{'mean_velocity':[0,.1,0]},1)['right'],-.1)

    def test_symmetry_by_regression(self):
        r=compare_progress({'left':.2,'right':.01,'minimum':.01,'gap':.19},{'left':.01,'right':.01,'minimum':.01,'gap':0})
        self.assertLess(r['gap_change'],0);self.assertLess(r['left_delta'],0)
        self.assertEqual(r['minimum_delta'],0);self.assertIsNone(r['mastery'])

    def test_clock(self):
        self.b['age'][0]=201
        with self.assertRaisesRegex(ValueError,'CLOCK'):self.read()

    def test_terminal(self):
        self.b['flags'][0,2]=1
        with self.assertRaisesRegex(ValueError,'LIFECYCLE'):self.read()

    def test_contact(self):
        self.b['pre_contact'][0]=4
        with self.assertRaisesRegex(ValueError,'FLAGS'):self.read()

    def test_command(self):
        self.b['pre_commands'][0,0,1]=0
        with self.assertRaisesRegex(ValueError,'COMMAND'):self.read()

    def test_excess(self):
        self.b['request'][0,5]=self.b['ctrl'][0,5]=.5
        with self.assertRaisesRegex(ValueError,'EXCESS'):self.read()

    def test_event(self):
        self.b['ordinal'][0]=1
        with self.assertRaisesRegex(ValueError,'OFF'):self.read()

    def test_nonfinite(self):
        self.b['velocity'][0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'FINITE'):self.read()


if __name__=='__main__':unittest.main()
