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


class TransitionContractTest(unittest.TestCase):
    def test_retained_mirrored_cases(self):
        old=set(f.transition_cases('LF1',0))
        for tier in range(3):
            cases=set(f.transition_cases('LF2',tier))
            self.assertTrue(old<=cases)
            self.assertTrue(all(tuple((x,-y,-w) for x,y,w in case) in cases for case in cases))
            old=cases
        self.assertEqual(old,set(f.transition_cases('LF3',2)))

    def test_exact_ramp_and_holds(self):
        c=(f.STAND,(100,0,0),f.STAND)
        self.assertEqual([f.transition_numerator(c,t)[0] for t in (99,100,124,125,299,300,324,325,499)],
                         [0,100,2500,2500,2500,2400,0,0,0])
        with self.assertRaises(ValueError): f.transition_numerator(c,500)

    def rows(self, case):
        result=[]
        for tick in range(500):
            u=f.transition_numerator(case,tick)
            result.append((tick,u,tuple(x/25000 for x in u),True,True,False,False,False,False,False,False,True,0.))
        return result

    def test_transition_metrics_and_held(self):
        case=f.transition_cases('LF1')[0]
        r=f.transition_trial('LF1',0,case,self.rows(case))
        self.assertEqual(r['status'],'complete')
        self.assertEqual(r['strict_windows'],(10,10))
        self.assertEqual(r['first_band_entry'],(0,0))
        self.assertIsNone(r['actual_next'])
        self.assertFalse(r['numerical_approved'])

    def test_stale_or_censored_no_credit(self):
        case=f.transition_cases('LF1')[0]
        rows=self.rows(case)
        rows[100]=rows[100][:1]+(f.STAND,)+rows[100][2:]
        r=f.transition_trial('LF1',0,case,rows)
        self.assertEqual(r['status'],'invalid')
        self.assertEqual(r['strict_windows'],(0,0))
        r=f.transition_trial('LF1',0,case,self.rows(case)[:200])
        self.assertEqual(r['status'],'censored')
        self.assertEqual(r['strict_windows'],(0,0))

    def test_hard_warmup_and_terminal(self):
        case=f.transition_cases('LF1')[0]
        rows=self.rows(case)
        rows[0]=rows[0][:7]+(True,)+rows[0][8:]
        r=f.transition_trial('LF1',0,case,rows)
        self.assertTrue(r['hard'])
        self.assertEqual(r['strict_windows'],(0,0))
        rows=self.rows(case)[:250]
        rows[-1]=rows[-1][:5]+(True,)+rows[-1][6:]
        self.assertEqual(f.transition_trial('LF1',0,case,rows)['status'],'terminal')

    def test_strict_command_and_seed_types(self):
        with self.assertRaises(ValueError):
            f.tracking_ok((0,0,False),(0,0,0))
        with self.assertRaises(ValueError):
            f.round_screen('LF1',0,[(f.STAND,False,'complete',False,40)],range(32))
        with self.assertRaises(ValueError):
            f.round_screen('LF1',0,[((0.,0,0),0,'complete',False,40)],range(32))
        with self.assertRaises(ValueError):
            f.steady_trial(f.STAND,[(0,(0.,0,0),(0,0,0),True,True,False,False,False,False,False,False,True,0.)])


    def test_invalid_case_even_without_rows(self):
        with self.assertRaises(ValueError):
            f.transition_trial('LF1',0,((0.,0,0),(100,0,0),f.STAND),[])

    def test_two_consecutive_steady_screens(self):
        def round_at(block,seed0,sha):
            seeds=range(seed0,seed0+32)
            trials=[(c,s,'complete',False,40) for c in f.BASIC for s in seeds]
            return block,sha,seeds,trials
        a=round_at(2,0,'a'*64)
        b=round_at(3,32,'b'*64)
        r=f.consecutive_steady_screens('LF1',0,[a,b])
        self.assertTrue(r['two_steady_screens_pass'])
        self.assertIsNone(r['actual_next'])
        self.assertFalse(r['numerical_approved'])
        c=round_at(4,0,'a'*64)
        r=f.consecutive_steady_screens('LF1',0,[a,c])
        self.assertEqual(set(r['reasons']),{'NONCONSECUTIVE_BLOCKS','REUSED_SNAPSHOT','REUSED_SEEDS'})
