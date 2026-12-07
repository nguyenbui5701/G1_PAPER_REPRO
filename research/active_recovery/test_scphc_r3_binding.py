import unittest
from types import SimpleNamespace
import numpy as np
try:
    from . import scphc_r3_binding as b,scphc_r3_held as r
except ImportError:
    import scphc_r3_binding as b
    import scphc_r3_held as r

I=np.int32;F=np.float32

def fixture(profile=2,level=2,terminal_at=None,unsafe_at=None,refresh_at=None,start=0):
    # Synthetic valid scheduler witnesses only: not native execution.
    events={start:1,start+16:2}
    if profile==4:events[start+32]=3
    final=max(events);n=0;last=-1;rows=[];old=b.blank(np)
    half=I(1);table=np.full((24,),level,I)
    # draw .30 selects active level for all active levels (including endpoints)
    for age in range(final+101):
        ev=events.get(age,0);prior=n
        if ev:n+=1;last=age
        terminal=age==terminal_at;refresh=age==refresh_at
        if terminal or refresh:stop=True
        else:stop=False
        pre=b.assignment(np,old,np.asarray(age==0),np.asarray(profile,I),np.asarray(0,I),np.asarray(level,I),np.asarray(half,I),np.asarray(.3,F))
        x=dict(ext_pre_profile=profile,ext_pre_motion=0,ext_pre_age=age,ext_pre_count=prior,ext_post_count=n,ext_post_last=last,
            m463_event=bool(ev),m463_direction=2,ext_row_outcome=3 if refresh else 0,r12_terminal=terminal,r12_timeout=False,h4_refresh=refresh,h4_changed=False,
            ptr_coherent=not refresh,iarl_safe=age!=unsafe_at,iarl_post_valid=1,h4_boundary=age==0,
            h4_tick_kind=2 if n>=2 and not ev else 0,h4_tick_age=age-last if n and not ev else 0,h4_tick_survived=not terminal and not ev)
        x={k:np.asarray(v,I) for k,v in x.items()}
        x.update(iarl_post_sample=np.asarray([.5,.5]+[0]*18,F),ptr_tilt=np.asarray(0.,F),iarl_track_l=np.asarray(1.,F),iarl_track_a=np.asarray(.75,F),
                 sc3_draw=np.asarray(.3,F),sc3_active=np.asarray(level,I),sc3_legacy_mag=np.asarray(.5 if ev else 0.,F),m463_magnitude=np.asarray(r.dose(int(pre['level']),ev,.5) if ev else 0.,F),
                 **{'ptr_pre_native_'+str(j):np.asarray(0.,F) for j in range(3)})
        post,bad=b.advance(np,pre,x)
        assert not bad
        x.update({'sc3_pre_'+k:v for k,v in pre.items()});x.update({'sc3_post_'+k:v for k,v in post.items()});rows.append(x);old=post
        if stop:break
    data=SimpleNamespace(extras={'state_extras':{k:np.stack([x[k] for x in rows])[None,...] for k in rows[0]}},discount=np.asarray([[0 if x['r12_terminal'] else 1 for x in rows]],F),next_observation={'privileged_state':np.zeros((1,len(rows),115),F)})
    before=dict(sc3_carry=b.blank(np,(1,)),sc3_active_table=table[None,:],sc3_half_now=np.array([half],I))
    after=dict(sc3_carry={k:np.asarray([v],I) for k,v in old.items()},sc3_active_table=table[None,:],sc3_half_now=np.array([half],I))
    return data,before,after

class Tests(unittest.TestCase):
    def test_double_and_third(self):
        for p in (2,4):
            d,a,z=fixture(p)
            self.assertFalse(b.recovery_bad(np,d,a,z).any());self.assertEqual(z['sc3_carry']['outcome'][0],b.SAFE)
    def test_terminal_final(self):
        d,a,z=fixture(terminal_at=116);self.assertFalse(b.recovery_bad(np,d,a,z).any());self.assertEqual(z['sc3_carry']['outcome'][0],b.TERMINAL)
    def test_terminal_first(self):
        d,a,z=fixture(terminal_at=0);self.assertFalse(b.recovery_bad(np,d,a,z).any());self.assertEqual(z['sc3_carry']['outcome'][0],b.TERMINAL)
    def test_unsafe(self):
        d,a,z=fixture(unsafe_at=107);self.assertFalse(b.recovery_bad(np,d,a,z).any());self.assertEqual(z['sc3_carry']['outcome'][0],b.UNSAFE)
    def test_refresh(self):
        d,a,z=fixture(refresh_at=80);self.assertFalse(b.recovery_bad(np,d,a,z).any());self.assertEqual(z['sc3_carry']['outcome'][0],b.CENSORED)
    def test_tracking_mutation(self):
        d,a,z=fixture();d.extras['state_extras']['iarl_track_l'][0,10]=.9;self.assertTrue(b.recovery_bad(np,d,a,z)[0,10])
    def test_wrong_dose(self):
        d,a,z=fixture();d.extras['state_extras']['m463_magnitude'][0,0]=.5;self.assertTrue(b.recovery_bad(np,d,a,z)[0,0])
    def test_half_mutation(self):
        d,a,z=fixture();d.extras['state_extras']['sc3_pre_half'][0,40]=2;self.assertTrue(b.recovery_bad(np,d,a,z)[0,40])
    def test_context_drift(self):
        d,a,z=fixture();z['sc3_half_now']=np.array([2],I);self.assertTrue(b.recovery_bad(np,d,a,z).all())
    def test_invalid_physical(self):
        d,a,z=fixture();d.extras['state_extras']['iarl_post_valid'][0,20]=0;self.assertTrue(b.recovery_bad(np,d,a,z)[0,20])
    def test_histogram(self):
        d,a,z=fixture();x=d.extras['state_extras'];c=b.compact_reduce(np,x,True);self.assertEqual(c['sc3_counts'].sum(axis=0).tolist(),[1,1,0,1,0,0,0,0,0]);self.assertEqual(c['sc3_dose'].sum(axis=0).tolist(),[0,0,2]);self.assertFalse(b.compact_reduce(np,x,False)['sc3_counts'].any())
    def test_read_chunk(self):
        d,a,z=fixture();c=b.compact_reduce(np,d.extras['state_extras'],True);old={}
        for p,m in sorted({(p,m) for p,m,_,_ in r.CELLS}):
            prefix=f'ext_cell_{p}_{m}_';old.update({prefix+k:0 for k in ('assigned_1','executed_1','success','failed','censored','censored_exposed','tail_second_100')});old.update({prefix+f'dir_{i}_{j}':0 for i in (1,2,3) for j in range(6)})
        for k in ('assigned_1','executed_1','success','dir_1_2','dir_2_2','tail_second_100'):old['ext_cell_2_0_'+k]=1
        e=np.zeros((288,2),I);self.assertTrue(b.read_chunk(np,c['sc3_counts'],c['sc3_dose'],c['sc3_old_tail'],e,e,old,262144,1))
        c['sc3_dose'][6,0]+=1
        with self.assertRaises(ValueError):b.read_chunk(np,c['sc3_counts'],c['sc3_dose'],c['sc3_old_tail'],e,e,old,262144,1)
    def test_legacy_dose_partition(self):
        d,a,z=fixture(level=4);c=b.compact_reduce(np,d.extras['state_extras'],True);self.assertEqual(c['sc3_dose'].sum(axis=0).tolist(),[2,0,0]);self.assertEqual(int(c['sc3_old_tail'].sum()),1)
    def test_patch(self):
        self.assertEqual(b.patch('def f():\n    return 1\n',(('    return 1\n','    return 2\n'),)),'def f():\n    return 2\n')
        with self.assertRaises(ValueError):b.patch('def f():\n    return 1\n',(('x','y'),))


    def test_train_only_calibration_window(self):
        d,a,z=fixture(start=240);c=b.compact_reduce(np,d.extras['state_extras'],True)
        self.assertEqual(c['sc3_cal'].sum(axis=0).tolist(),[1,1]);self.assertFalse(b.recovery_bad(np,d,a,z).any())
        d,a,z=fixture(start=240,unsafe_at=195);c=b.compact_reduce(np,d.extras['state_extras'],True)
        self.assertEqual(c['sc3_cal'].sum(axis=0).tolist(),[1,0]);self.assertFalse(b.recovery_bad(np,d,a,z).any())
        d,a,z=fixture(start=240,terminal_at=180);self.assertFalse(b.compact_reduce(np,d.extras['state_extras'],True)['sc3_cal'].any())
    def test_third_does_not_count_second_tail(self):
        d,a,z=fixture(profile=4,level=4);c=b.compact_reduce(np,d.extras['state_extras'],True)
        self.assertEqual(int(c['sc3_old_tail'].sum()),0)
    def test_calibration_decision_and_provenance(self):
        rows,_,_=ReaderTests().rows();part=rows[:4]
        import copy
        part=copy.deepcopy(part)
        for j in (0,2):
            a=np.asarray(part[j]['counts']);a[4+j//2,0]=12;part[j]['counts']=a.tolist()
            c=np.asarray(part[j]['cal']);c[j//2]=[12,12];part[j]['cal']=c.tolist()
        self.assertEqual(b.calibration_from_rows(np,part)[(2,0)],'QUALIFIED')
        part[2]['cal'][1][1]=0;self.assertEqual(b.calibration_from_rows(np,part)[(2,0)],'PROXY_LIMITED')
        part[2]['cal'][1][0]=13
        with self.assertRaises(ValueError):b.calibration_from_rows(np,part)
    def test_numerical_contract(self):
        q=b.numerical_contract();self.assertEqual(sum(q['rollouts'])*q['lanes']*q['unroll'],q['training']);self.assertEqual(sum(q['rollouts'])*40,q['optimizer']);self.assertEqual(len(q['initial']),24);self.assertEqual(sum(v[-1]==2 for v in q['initial']),2);self.assertFalse(q['production_authorized'])
    def test_legacy_floors(self):
        rows,_,_=ReaderTests().rows();q=b.legacy_dose_report(np,rows);self.assertEqual(len(q['checks']),164);self.assertEqual(q['status'],'PROSPECTIVE_INCONCLUSIVE')
    def test_bad_upper_receipt(self):
        rows,_,_=ReaderTests().rows();rows[0]['upper']=list(rows[0]['upper']);rows[0]['upper'][0]=1
        with self.assertRaises(ValueError):b.calibration_from_rows(np,rows[:4])
    def test_edge_mismatch(self):
        rows,old,_=ReaderTests().rows();a=np.asarray(rows[0]['before']);a[0,0]=1
        with self.assertRaises(ValueError):b.bind_edges(np,a,np.asarray(rows[0]['after']),old[0])


    def test_epoch_promotes_only_on_committed_calibrated_recovery(self):
        import copy
        rows,_,active=ReaderTests().rows();part=copy.deepcopy(rows[:4]);level=active[2,0]
        for j in (0,2):
            half=j//2;counts=np.asarray(part[j]['counts']);counts[level*2+half,[0,1,3]]=16;part[j]['counts']=counts.tolist()
            cal=np.asarray(part[j]['cal']);cal[half]=[16,16];part[j]['cal']=cal.tolist()
            dose=np.asarray(part[j]['dose']);dose[6:8,2]=16;part[j]['dose']=dose.tolist()
            old=part[j]['old_metrics'].copy()
            for key in ('assigned_1','executed_1','success','dir_1_2','dir_2_2'):old['ext_cell_2_0_'+key]=16
            part[j]['old_metrics']=old
        out=b.epoch_counters(np,part,1,active)
        self.assertEqual(out[2,0]['next'],level+1);self.assertEqual(out[2,0]['reason'],'PROMOTE')
        part[2]['cal'][1][1]=0;out=b.epoch_counters(np,part,1,active)
        self.assertEqual(out[2,0]['next'],level);self.assertEqual(out[2,0]['reason'],'HOLD_CALIBRATION')
    def test_combined_exposure_cannot_hide_dose_failure(self):
        old={k:{str(i):True for i in range(n)} for k,n in (('checks',64),('hard30_checks',56),('extended_checks',108))}
        new={'checks':{str(i):True for i in range(164)}}
        self.assertEqual(b.combined_exposure(old,new)['status'],'EXPOSURE_PASS')
        new['checks']['0']=False;self.assertEqual(b.combined_exposure(old,new)['status'],'EXPOSURE_INCONCLUSIVE')

class ReaderTests(unittest.TestCase):
    def rows(self):
        keys=b._keys();active=b.initial_levels();want=np.array([active[k] for k in keys],dtype='<i4');sha=b.hashlib.sha256(want.tobytes()).hexdigest();oldmetrics={};oldedge={}
        for p,m in keys:
            k=f'{p}_{m}';oldedge[k]=dict(pending=[0,0,0],live=0,exposed=0,final=0);prefix='ext_cell_'+k+'_'
            oldmetrics.update({prefix+v:0 for v in ('assigned_1','executed_1','success','failed','censored','censored_exposed','tail_second_100')})
            oldmetrics.update({prefix+f'dir_{i}_{j}':0 for i in (1,2,3) for j in range(6)})
        rows=[];olds=[];edge=np.zeros((288,2),I).tolist();counts=np.zeros((288,9),I).tolist();dose=np.zeros((432,3),I).tolist();tail=np.zeros(24,I).tolist()
        for index in range(1,25):
            old=dict(index=index,source='TRAIN',committed=True,metrics=oldmetrics,before=oldedge,after=oldedge);olds.append(old)
            rows.append(dict(index=index,source='TRAIN',committed=True,guarded=True,half=1 if (index-1)%4<2 else 2,active=want.tolist(),context_sha=sha,committed_rollouts=(5,5,5,4)[(index-1)%4],old_sha=b._json_sha(old),old_metrics=oldmetrics,counts=counts,dose=dose,tail=tail,cal=np.zeros((48,2),I).tolist(),upper=np.zeros(432,I).tolist(),before=edge,after=edge))
        return rows,olds,active
    def test_full_reader(self):
        rows,olds,active=self.rows();calls=[]
        result=b.read_training(np,rows,olds,active,lambda *args:calls.append(args[-1]))
        self.assertEqual(len(calls),24);self.assertEqual(len(result['epochs']),6);self.assertTrue(all(x is None for x in result['epochs'][-1]['next_active']));self.assertFalse(result['production_authorized'])
    def test_full_context_mutation(self):
        rows,olds,active=self.rows();rows[4]['context_sha']='bad'
        with self.assertRaises(ValueError):b.read_training(np,rows,olds,active,lambda *args:None)
    def test_old_receipt_mutation(self):
        rows,olds,active=self.rows();olds[2]=dict(olds[2],source='DEV')
        with self.assertRaises(ValueError):b.read_training(np,rows,olds,active,lambda *args:None)
    def test_partial_prefix(self):
        rows,olds,active=self.rows();report=dict(scphc_r3=dict(initial=[active[k] for k in b._keys()],rows=rows[:4],summary=None,contract_sha256=b._json_sha(b.numerical_contract())),clear_chunks=[dict(extended=x) for x in olds[:5]])
        self.assertEqual(b.read_prefix(np,report,lambda *args:None),dict(committed=4,old_only=1))
        report['clear_chunks'].append(dict(extended=olds[5]))
        with self.assertRaises(ValueError):b.read_prefix(np,report,lambda *args:None)
    def test_snapshot(self):
        state=b.blank(np,(2,));state['level'][0]=2;state['half'][0]=1;state['outcome'][0]=b.PENDING
        e=dict(profile=np.array([2,0],I),motion=np.array([0,0],I),count=np.array([1,0],I));s=b.snapshot(np,dict(sc3_carry=state,ext_carry=e));self.assertEqual(s.sum(axis=0).tolist(),[0,1]);self.assertEqual(s[4,1],1)
    def test_context(self):
        class State:
            def __init__(self,info): self.info=info
            def replace(self,**kw): return State(kw['info'])
        info=dict(sc3_active_table=np.full((1,8192,24),-1,I),sc3_half_now=np.zeros((1,8192),I),rng=object())
        x=State(info);active=dict.fromkeys(b._keys(),3);y=b.context(np,x,active,2)
        self.assertIs(x.info['rng'],y.info['rng']);self.assertTrue((y.info['sc3_active_table']==3).all());self.assertTrue((y.info['sc3_half_now']==2).all());self.assertTrue((x.info['sc3_active_table']==-1).all())
    def test_generator_projection(self):
        fields=('old',);carry=('oldcarry',)
        base="""def train(ext_epoch_fn=None,
    ext_epoch_fn2=None):
  raise RuntimeError('HARD30_EXT_GENERATED_EXECUTION_HOLD')
  def training_step():
    iarl_before={k:state.info[k] for k in ('oldcarry',)}
    acting.generate_unroll(extra_fields=('truncation', 'old'),)
    from research.active_recovery.hard30_e2_ledger import actual_batch,reduce
    jax.lax.cond(r12_valid,r12_update,r12_reject,None)
    for k in metrics:
      if k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_')):pass
  def epoch():
    for idx in range(4):
      h4x_audit_fn('chunk_before', index=idx+1, carry=carry)
      carry, metrics = h4_chunk(*carry,chunk_rollouts)
      metrics = jax.tree_util.tree_map(jnp.mean, metrics)
      h4x_audit_fn('chunk_ledger', index=idx+1)
"""
        # Signature anchor includes 4 leading spaces, as in the actual E2 generator.
        base=base.replace('def train(ext_epoch_fn=None,\n','def train(\n    ext_epoch_fn=None,\n')
        got=b.generator_projection(base,fields,carry)
        self.assertIn('SCPHC_R3_GENERATED_EXECUTION_HELD',got);self.assertIn('sc3_controller.prepare',got);self.assertIn('sc3_controller.commit',got);self.assertIn('metrics.pop(k)[0]',got);self.assertLess(got.index("h4x_audit_fn('chunk_before'"),got.index('sc3_controller.prepare'))

if __name__=='__main__':unittest.main(verbosity=2)
