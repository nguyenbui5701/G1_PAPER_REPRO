import unittest
from . import foundation_contract as f


class FoundationContractTest(unittest.TestCase):
    def test_joint_order(self):
        self.assertEqual(len(set(f.JOINTS)),29)
        self.assertEqual(len(f.NEUTRAL),29)
        self.assertEqual(f.JOINTS[5],'left_ankle_roll_joint')
        self.assertEqual(f.JOINTS[11],'right_ankle_roll_joint')

    def test_reset_negative_and_zero(self):
        rows=f.reset_envelope(f.JOINTS,f.NEUTRAL,[(-4,4)]*29,[True]*29,[(-4,4)]*29)
        self.assertAlmostEqual(rows[0][1],-.468); self.assertAlmostEqual(rows[0][2],-.156)
        self.assertEqual(rows[5][1:3],(0.,0.))
        self.assertTrue(all(r[3] and r[4] for r in rows))

    def test_reset_violation_and_order(self):
        ranges=[(-4,4)]*29; ranges[0]=(-.4,.4)
        rows=f.reset_envelope(f.JOINTS,f.NEUTRAL,ranges,[True]*29,[(-4,4)]*29)
        self.assertFalse(rows[0][3]); self.assertTrue(rows[0][4])
        with self.assertRaises(ValueError): f.reset_envelope(f.JOINTS[::-1],f.NEUTRAL,ranges,[True]*29,ranges)

    def test_cells_mirrored_and_retained(self):
        old=set(f.BASIC)
        for tier in range(3):
            table=f.cells('LF2',tier)
            self.assertTrue(old<=set(table))
            self.assertEqual(len(table),len(set(table)))
            self.assertTrue(all((x,-y,-w) in table for x,y,w in table))
            old=set(table)
        self.assertEqual(f.cells('LF3',2),f.cells('LF2',2))

    def test_slot_and_stage(self):
        for i,c in enumerate(f.cells('LF2',0)): self.assertEqual(f.sample_cell('LF2',0,i),c)
        for slot in (-1,True,len(f.cells('LF2',0))):
            with self.assertRaises(ValueError): f.sample_cell('LF2',0,slot)
        with self.assertRaises(ValueError): f.cells('LF1',1)

    def test_tracking_direction_and_slow(self):
        self.assertTrue(f.tracking_ok((0,-100,0),(0,-.1,0)))
        self.assertFalse(f.tracking_ok((0,-100,0),(0,0,0)))
        self.assertFalse(f.tracking_ok((0,-100,0),(0,.1,0)))
        self.assertFalse(f.tracking_ok((0,0,0),(.05,0,0)))
        self.assertFalse(f.tracking_ok((100,0,0),(.1,.05,0)))

    def fixtures(self):
        return [(c,s,'complete',False,40) for c in f.BASIC for s in range(32)]

    def test_round_pass_is_held(self):
        r=f.round_screen('LF1',0,self.fixtures(),range(32))
        self.assertTrue(r['screen_pass']); self.assertFalse(r['numerical_approved']); self.assertIsNone(r['actual_next'])

    def test_round_missing_and_hard(self):
        rows=self.fixtures(); rows[0]=(f.BASIC[0],0,'complete',True,40)
        r=f.round_screen('LF1',0,rows[:-1],range(32))
        self.assertFalse(r['screen_pass']); self.assertIn('HARD_VIOLATION',r['reasons'][f.BASIC[0]])
        self.assertIn('MISSING',r['reasons'][f.BASIC[-1]])

    def test_round_terminal_and_censored(self):
        rows=self.fixtures(); rows[0]=(f.BASIC[0],0,'terminal',False,0); rows[1]=(f.BASIC[0],1,'terminal',False,0)
        rows[32]=(f.BASIC[1],0,'censored',False,0)
        r=f.round_screen('LF1',0,rows,range(32))
        self.assertIn('SURVIVAL',r['reasons'][f.BASIC[0]])
        self.assertIn('INVALID_OR_CENSORED',r['reasons'][f.BASIC[1]])

    def test_round_quality_and_duplicate(self):
        rows=self.fixtures()
        for i in range(4): rows[i]=(f.BASIC[0],i,'complete',False,35)
        self.assertIn('QUALITY',f.round_screen('LF1',0,rows,range(32))['reasons'][f.BASIC[0]])
        with self.assertRaises(ValueError): f.round_screen('LF1',0,rows+[rows[0]],range(32))

    def test_budget(self):
        self.assertEqual(f.BLOCK_TRANSITIONS,9961472)
        self.assertEqual(f.BLOCK_UPDATES,1520)
        self.assertEqual(sum(f.MAX_BLOCKS.values())*f.BLOCK_TRANSITIONS,398458880)

    def test_steady_trial(self):
        c=(0,-100,0)
        rows=[(i,c,(0,-.1,0),True,True,False,False,False,False,False,False,True,0.) for i in range(500)]
        self.assertEqual(f.steady_trial(c,rows),('complete',False,40))
        self.assertEqual(f.steady_trial(c,rows[:200]),('censored',False,0))
        rows[0]=rows[0][:7]+(True,)+rows[0][8:]
        self.assertEqual(f.steady_trial(c,rows),('complete',True,40))
        rows[100]=rows[100][:2]+((0,0,0),)+rows[100][3:]
        self.assertEqual(f.steady_trial(c,rows),('complete',True,39))
        rows[200]=rows[200][:1]+((0,100,0),)+rows[200][2:]
        self.assertEqual(f.steady_trial(c,rows),('invalid',True,0))

    def test_steady_terminal_and_bad_tick(self):
        c=(0,0,0); row=(0,c,(0,0,0),True,True,True,False,False,False,False,False,True,0.)
        self.assertEqual(f.steady_trial(c,[row]),('terminal',False,0))
        with self.assertRaises(ValueError): f.steady_trial(c,[row,row])
        with self.assertRaises(ValueError): f.steady_trial(c,[(1,)+row[1:]])
