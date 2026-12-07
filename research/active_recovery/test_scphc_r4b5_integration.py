"""Host-only causal lifecycle/mutation tests. No simulator, FIT or JAX needed.
Synthetic states exercise the actual pinned E2 scheduler and B5 reader.
"""
import unittest
import numpy as np
from research.active_recovery import (hard30_extended as ext, scphc_r4b5 as b5,
    scphc_r4b5_journal as j, scphc_r4b5_native as native)


def model_fixture():
    m={k:np.zeros(shape,np.float32) for k,shape in j.MODEL_FLOATS.items()}
    m.update({k:np.zeros(shape,np.int32) for k,shape in j.MODEL_INTS.items()})
    m['actuator_joint_ids']=np.arange(1,30,dtype=np.int32)
    m['actuator_gear'][:,0]=1
    m['jnt_qposadr']=np.array([0]+list(range(7,36)),np.int32)
    m['jnt_dofadr']=np.array([0]+list(range(6,35)),np.int32)
    m['jnt_type'][1:]=3
    m['dof_jntid']=np.r_[np.zeros(6,np.int32),np.arange(1,30,dtype=np.int32)]
    for k in ('actuator_ctrlrange','actuator_forcerange','jnt_range','jnt_actfrcrange'):
        m[k][:]=[-1,1]
    for k in ('actuator_ctrllimited','actuator_forcelimited','jnt_limited','jnt_actfrclimited'):
        m[k][:]=1
    m.update(disableflags=0,ngravcomp=0)
    return m


def scenario(profile,*,terminal_at=None,invalid_at=None,invalid_risk=False,unsafe=False,other=False):
    motion=6 if profile==3 else 0
    key=(0,b5.SEEDS[0],profile,motion,0,2);d=b5.descriptor(key)
    rows=np.zeros(d['cap'],dtype=j.ROW);model=model_fixture()
    s=ext.begin(np,profile,motion,d['due'],2)
    geom=np.array([.5,.5, 0,.1,1,0,0,1,.09,.03, 0,-.1,1,0,0,1,.09,.03, 0,0],np.float32)
    cmd=np.asarray(ext.COMMANDS[motion],np.float32)
    for age,r in enumerate(rows):
        side=int(s['direction']);count=int(s['count']);contact=1 if side==2 else 2
        valid=not (invalid_risk and count>0)
        risk,rv=ext.risk_pre(np,geom,np.array([1,0,0,0],np.float32),cmd,np.asarray(valid))
        plan=ext.plan_row(np,s,matched=True,live=True,coherent=True,risk=risk,risk_valid=rv)
        event=bool(plan['event']);terminal=age==terminal_at;post_valid=age!=invalid_at
        nxt,w=ext.finish_row(np,s,plan,actual=event,gap=30,terminal=terminal,timeout=False,
            coherent=True,refresh=False,actual_direction=side,draw_direction=5-side if profile==4 else side)
        r['age']=age;r['due']=s['due'];r['pre_step']=age;r['post_step']=0 if terminal else age+1
        r['ordinal']=w['ordinal'];r['direction']=side if event else -1
        r['phase_target']=0;r['pre_contact']=contact
        r['magnitude']=d['magnitudes'][count] if event else 0
        r['pre_commands']=r['post_commands']=cmd;r['velocity']=cmd
        r['pre_sample']=r['post_sample']=geom;r['pre_quat']=[1,0,0,0]
        r['risk']=risk;r['track_l']=1;r['track_a']=.75
        r['moment'][np.arange(29),np.arange(6,35)]=1
        tail=(int(nxt['count'])==len(d['directions']) and int(nxt['last'])>=0 and age-int(nxt['last'])>=91)
        ctrl_bad=unsafe and tail
        if ctrl_bad:r['request'][0]=r['ctrl'][0]=2
        if other and tail:r['tilt']=20
        flags=dict(valid=post_valid,sync=True,terminal=terminal,timeout=False,refresh=False,changed=False,
            ext_censored=int(w['outcome'])==ext.CENSORED,control=ctrl_bad,joint=False,force=False,collision=False,
            iarl_safe=not ctrl_bad,pre_valid=valid,pre_live=True,pre_coherent=True,risk_valid=bool(rv))
        r['flags']=[flags[k] for k in j.FLAGS]
        s=nxt
        if int(s['outcome'])!=ext.LIVE or not post_valid:break
    return rows[:age+1],key,model,int(s['outcome'])


class TestLifecycle(unittest.TestCase):
    def replay(self,profile,**kw):
        rows,key,m,actual=scenario(profile,**kw)
        out=j.replay_recovery(rows,key,m)
        if out['outcome']!='invalid':self.assertTrue(j.bind_native_outcome(out['outcome'],actual))
        return rows,key,m,out

    def test_double_and_complex(self):
        for p in (2,3):
            rows,_,_,out=self.replay(p)
            self.assertEqual(out['outcome'],'safe');self.assertEqual(out['push_count'],2)
            self.assertEqual(rows['age'][rows['ordinal']>0].tolist(),[300,330])
            self.assertTrue(out['baseline']['strict'] and out['tail']['strict']);self.assertIsNone(out['mastery'])

    def test_multi(self):
        rows,_,_,out=self.replay(4)
        self.assertEqual(rows['direction'][rows['ordinal']>0].tolist(),[2,3,2])
        self.assertEqual(out['outcome'],'safe');self.assertEqual(out['push_count'],3)

    def test_adaptive_deadline(self):
        rows,_,_,out=self.replay(5)
        self.assertEqual(rows['age'][rows['ordinal']>0].tolist(),[300,338]);self.assertEqual(out['outcome'],'safe')

    def test_invalid_adaptive_risk(self):
        rows,_,_,out=self.replay(5,invalid_risk=True)
        self.assertEqual(out['outcome'],'censored');self.assertEqual(out['push_count'],1)
        self.assertGreater(out['pre_invalid_ticks'],0);self.assertEqual(int(rows[-1]['age']),338)

    def test_terminal_pre_and_post(self):
        _,_,_,pre=self.replay(2,terminal_at=195)
        self.assertEqual(pre['outcome'],'nonexposed');self.assertEqual(pre['baseline']['terminal'],1)
        _,_,_,post=self.replay(2,terminal_at=425)
        self.assertEqual(post['outcome'],'terminal');self.assertEqual(post['tail']['terminal'],1)

    def test_invalid_and_unsafe(self):
        _,_,_,invalid=self.replay(2,invalid_at=195)
        self.assertEqual(invalid['outcome'],'invalid')
        with self.assertRaisesRegex(ValueError,'NATIVE_REPLAY_OUTCOME'):j.bind_native_outcome('invalid',ext.LIVE)
        _,_,_,unsafe=self.replay(2,unsafe=True)
        self.assertEqual(unsafe['outcome'],'live_unsafe');self.assertGreater(unsafe['tail']['reasons']['control'],0)
        _,_,_,other=self.replay(2,other=True)
        self.assertEqual(other['outcome'],'live_other');self.assertGreater(other['tail']['reasons']['tilt'],0)

    def test_row_mutations(self):
        rows,key,m,_=scenario(2)
        for field,index,value,reason in [('due',3,299,'SOURCE_CLOCK'),('ordinal',300,0,'ORDINAL'),
            ('direction',300,3,'DIRECTION'),('magnitude',300,.2,'DOSE'),('risk',20,.9,'RISK_REPLAY'),
            ('post_step',20,99,'POST_CLOCK')]:
            copy=rows.copy();copy[field][index]=value
            with self.assertRaisesRegex(ValueError,reason):j.replay_recovery(copy,key,m)
        with self.assertRaisesRegex(ValueError,'NATIVE_REPLAY_OUTCOME'):j.bind_native_outcome('safe',ext.CENSORED)

    def test_sample_and_command_chain(self):
        rows,key,m,_=scenario(2)
        for field,err in (('pre_sample','SAMPLE_CHAIN'),('pre_commands','COMMAND_CHAIN')):
            x=rows.copy();x[field][1].flat[0]+=.125
            with self.assertRaisesRegex(ValueError,err):j.replay_recovery(x,key,m)

    def test_terminal_clock_mutation(self):
        rows,key,m,_=scenario(2,terminal_at=195)
        rows['post_step'][-1]=196
        with self.assertRaisesRegex(ValueError,'POST_CLOCK'):j.replay_recovery(rows,key,m)

    def test_physical_window(self):
        _,_,_,out=self.replay(2,unsafe=True)
        ranges=out['physical']['windows']['tail']['ranges']
        self.assertEqual(ranges['request']['excess_ticks'][0],10)
        self.assertEqual(ranges['request']['longest_excess_ticks'][0],10)
        self.assertEqual(ranges['request']['max_excess'][0],1.)
        self.assertEqual(ranges['joint_applied']['min_signed_margin'][0],1.)
        self.assertFalse(out['physical']['thresholds_approved'])
        rows,key,m,_=scenario(2);m['jnt_actfrclimited'][1]=0
        out=j.replay_recovery(rows,key,m)
        self.assertIsNone(out['physical']['windows']['tail']['ranges']['joint_applied']['min_signed_margin'][0])

    def test_model_early_gate(self):
        m=model_fixture();self.assertEqual(j.validate_effort_model(m)['status'],'REPLAY_CONSISTENT')
        m['actuator_gear'][0,0]=2
        with self.assertRaisesRegex(ValueError,'GEAR'):j.validate_effort_model(m)

    def test_clock(self):
        for v in (np.float32(0),np.float32(484),np.int32(33)):
            age,ok=native.normalize_age(np,v);self.assertEqual(age.dtype,np.int32);self.assertTrue(ok)
        for v in (np.float32(.5),np.float32(500),np.float32(-1)):
            self.assertFalse(native.normalize_age(np,v)[1])

    def test_phase_known_vectors(self):
        for mode,seed,reset,key,phase in (
            (False,18425001,[1513093834,3910078633],[3638715971,2575336893],2),
            (False,18425003,[638693605,2439158615],[248528549,246052294],1),
            (True,18425001,[261799541,3747581122],[3088105307,1202096820],0),
            (True,18425003,[2197302268,2659337506],[3694483459,4092501457],1)):
            self.assertTrue(j.bind_reset_seed(seed,reset,mode));self.assertTrue(j.bind_phase(reset,mode,dict(phase_rng=key,phase_target=phase)))
            with self.assertRaisesRegex(ValueError,'PHASE_REPLAY'):j.bind_phase(reset,mode,dict(phase_rng=key,phase_target=(phase+1)%3))
            with self.assertRaisesRegex(ValueError,'RESET_SEED_REPLAY'):j.bind_reset_seed(seed+1,reset,mode)

class TestStableRisk(unittest.TestCase):
    def row(self):
        r=np.zeros((),dtype=j.ROW)
        r['age']=393;r['due']=-1;r['risk']=np.float32(.32370296120643616)
        r['pre_sample']=[.955778181552887,0.,-3.555994749069214,2.602917194366455,
            -.5150735378265381,.8571460843086243,-.8571460843086243,-.5150735378265381,
            .09001661837100983,.0300292931497097,-3.3925578594207764,2.7902915477752686,
            -.5131018757820129,.8583278059959412,-.8583278059959412,-.5131018757820129,
            .09009279310703278,.030727915465831757,-3.562098741531372,2.8063457012176514]
        r['pre_quat']=[.493023157119751,-.01785249263048172,-.046722304075956345,.8685773015022278]
        return r,np.asarray(ext.COMMANDS[2],np.float32),dict(pre_valid=True,risk_valid=True)

    def test_native_tick393(self):
        r,cmd,f=self.row()
        v,ok=j.check_risk_reference(r,cmd,f,stable_reference=True)
        self.assertTrue(ok)
        self.assertLessEqual(abs(float(v)-float(r['risk'])),2e-6)
        self.assertAlmostEqual(float(v),.3237018585205078,places=7)

    def test_tamper_and_validity(self):
        r,cmd,f=self.row();r['risk']+=np.float32(.001)
        with self.assertRaisesRegex(ValueError,'RISK_REPLAY age=393'):
            j.check_risk_reference(r,cmd,f,stable_reference=True)
        r,cmd,f=self.row();f['risk_valid']=False
        with self.assertRaisesRegex(ValueError,'RISK_REPLAY'):
            j.check_risk_reference(r,cmd,f,stable_reference=True)

    def test_support_symmetry_and_invalid(self):
        r,cmd,f=self.row();p=r['pre_sample'].copy()
        v,ok,old=j.stable_risk_reference(p,r['pre_quat'],cmd,True)
        p[:2]=p[:2][::-1];p[2:18]=p[2:18].reshape(2,8)[::-1].ravel()
        w,good,_=j.stable_risk_reference(p,r['pre_quat'],cmd,True)
        self.assertTrue(ok and good);self.assertEqual(v,w)
        p[8]=0.
        w,good,old=j.stable_risk_reference(p,r['pre_quat'],cmd,True)
        self.assertFalse(good);self.assertEqual(w,old)

    def test_double_and_unloaded_identity(self):
        r,cmd,f=self.row()
        for loads in ((.5,.5),(0.,0.)):
            p=r['pre_sample'].copy();p[:2]=loads
            v,ok,old=j.stable_risk_reference(p,r['pre_quat'],cmd,True)
            self.assertEqual(v,old)

    def test_boundary_ambiguity(self):
        from unittest.mock import patch
        r,cmd,f=self.row();r['risk']=np.float32(.6)
        with patch.object(j,'stable_risk_reference',return_value=(np.float32(.6),True,np.nextafter(np.float32(.6),np.float32(0)))):
            with self.assertRaisesRegex(ValueError,'RISK_BOUNDARY'):
                j.check_risk_reference(r,cmd,f,stable_reference=True,adaptive_boundary=True)


class TestSupplement(unittest.TestCase):
    def test_supplement_budget(self):
        from research.active_recovery import scphc_r4b5_runtime as rt
        c=rt.supplement_contract([1])
        self.assertEqual((c['groups'],c['resets'],c['schedule_cap'],c['physical_cap'],c['plan_offset']),(273,273,124311,136500,207))
        self.assertEqual(tuple(c['plan'][0]['key']),(0,18425001,5,2,3,3))
        self.assertEqual(c['historical_native_rows']+c['schedule_cap'],215968)
        self.assertEqual(c['historical_native_rows']+c['physical_cap'],228157)

if __name__=='__main__':unittest.main()
