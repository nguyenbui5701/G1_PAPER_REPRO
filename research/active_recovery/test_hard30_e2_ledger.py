"""Synthetic row/edge regressions; no native or PPO execution."""
import copy
import json
import unittest
import numpy as np
try:
    from . import hard30_extended as e, hard30_e2_ledger as l
except ImportError:
    import hard30_extended as e
    import hard30_e2_ledger as l


def risk(xp,packed,quat,command,valid):
    return packed[...,0],valid==1


def fixture():
    # Two hard lanes, 160 rows, starting at age 239. First lane receives
    # three events; second adaptive lane receives two events. Both survive.
    state=e.begin(np,np.array([4,5],np.int32),np.array([3,0],np.int32),240,2)
    state['age'][:]=239
    before={'ext_carry':copy.deepcopy(state)};rows=[];obs=[]
    for t in range(160):
        s=state;u=e.command(np,s['motion']);rv=np.ones(2,bool);r=np.full(2,.7,np.float32)
        plan=e.plan_row(np,s,matched=True,live=True,coherent=True,risk=r,risk_valid=rv)
        event=plan['event'];direction=s['direction'];draw=np.array([3,2],np.int32)
        state,row=e.finish_row(np,s,plan,actual=event,gap=15,terminal=False,timeout=False,coherent=True,refresh=False,actual_direction=direction,draw_direction=draw)
        z=l.flatten(np,s,state,row,np.full(2,15,np.int32),draw,r,rv)
        f=np.float32;i=np.int32;zero=np.zeros(2,i);ones=np.ones(2,i)
        mag=np.where(event,np.where(s['count']==0,f(.5),f(.4)),f(0)).astype(f)
        z.update(h4_boundary=zero,m463_event=event.astype(i),m463_repeat=(event&(s['count']>0)).astype(i),r12_terminal=zero,r12_timeout=zero,h4_refresh=zero,ptr_pre_live=ones,ptr_coherent=ones,hard30_stratum=2*ones,m463_no_push=zero,h4_age=s['age'],h4_motion=s['motion'],ptr_pre_step=s['age'],m463_phase_target=zero,m463_phase_actual=ones,m463_support_side=np.where(direction==2,1,2).astype(i),iarl_pre_sample=np.tile(r[:,None],(1,20)),iarl_quat=np.tile(np.array([1,0,0,0],f),(2,1)),iarl_pre_valid=ones,m463_direction=direction,m463_magnitude=mag,h4_actual_dx=np.zeros(2,f),h4_actual_dy=np.where(direction==2,mag,-mag).astype(f),h4_first_pending=((state['due']>=0)&(state['count']==0)).astype(i),h4_repeat_pending=((state['due']>=0)&(state['count']>0)).astype(i),h4_repeat_assigned=(row['assigned']>0).astype(i),h4_first_closed=(row['closed']==1).astype(i),h4_repeat_closed=(row['closed']>=2).astype(i),h4_tick_kind=zero,h4_tick_age=zero,h4_tick_survived=zero)
        z.update({f'ptr_pre_native_{j}':u[:,j] for j in range(3)})
        rows.append(z);a=np.zeros((2,12),f);a[:,9:12]=u;obs.append(a)
    x={k:np.stack([r[k] for r in rows],axis=1) for k in rows[0]};a=np.stack(obs,axis=1)
    return x,before,{'ext_carry':state},np.ones((2,160),np.float32),a


class E2LifecycleTest(unittest.TestCase):
    def test_replay_and_mutations(self):
        x,b,a,d,o=fixture()
        self.assertFalse(l.lifecycle_bad(np,x,b,a,d,o,o,risk_fn=risk).any())
        self.assertEqual(x['ext_row_executed'][0].max(),3)
        self.assertEqual(int((x['ext_row_outcome']==e.SUCCESS).sum()),2)
        for k,idx,val in [('ext_post_count',(0,5),2),('ext_row_outcome',(0,2),e.SUCCESS),('ext_risk_row',(1,16),.1),('m463_direction',(0,16),2),('h4_actual_dy',(0,16),.4),('ext_draw_direction',(0,1),9),('h4_repeat_pending',(0,20),0),('ext_pre_motion',(0,3),4)]:
            y={**x,k:x[k].copy()};y[k][idx]=val
            self.assertTrue(l.lifecycle_bad(np,y,b,a,d,o,o,risk_fn=risk).any(),k)

    def test_jit(self):
        import jax,jax.numpy as jp
        x,b,a,d,o=fixture()
        fn=jax.jit(lambda x,b,a,d,o:l.lifecycle_bad(jp,x,b,a,d,o,o,risk_fn=risk))
        self.assertFalse(bool(fn(x,b,a,d,o).any()))

    def test_counts_and_rejection(self):
        x,b,a,d,o=fixture()
        c={k:int(v) for k,v in l.cell_metrics(np,x,True).items()}
        self.assertEqual(c['ext_cell_4_3_executed_3'],1)
        self.assertEqual(c['ext_cell_5_0_executed_3'],0)
        self.assertTrue(all(int(v)==0 for v in l.cell_metrics(np,x,False).values()))

    def test_final_pending_conservation(self):
        keys={f'ext_cell_{p}_{m}_{k}':0 for p,m in l.CELLS for k in l.COUNTS}
        a=l.empty_edge();b=l.empty_edge();a['4_3']=dict(pending=[0,0,1],live=1,exposed=1,final=0)
        # Old conservative reader could credit a success from an exposed lane
        # without proof of its third push. New final-event balance rejects it.
        wrong=keys|{'ext_cell_4_3_closed_3':1,'ext_cell_4_3_success':1}
        with self.assertRaises(RuntimeError):l.read_chunk(wrong,a,b,32)
        good=keys|{'ext_cell_4_3_executed_3':1,'ext_cell_4_3_dir_3_3':1,'ext_cell_4_3_success':1}
        self.assertEqual(l.read_chunk(good,a,b,32)[4,3],(1,0,0))
        # A final event may be pending outcome across a chunk boundary.
        z=l.empty_edge();z['4_3']=dict(pending=[0,0,0],live=1,exposed=1,final=1)
        self.assertTrue(l.read_chunk(keys|{'ext_cell_4_3_executed_3':1,'ext_cell_4_3_dir_3_3':1},a,z,32))
        self.assertTrue(l.read_chunk(keys|{'ext_cell_4_3_success':1},z,b,32))

    def test_epoch_provenance_and_json(self):
        zero={f'ext_cell_{p}_{m}_{k}':0 for p,m in l.CELLS for k in l.COUNTS}
        rows=[dict(index=j,source='TRAIN',committed=True,metrics=dict(zero),before=l.empty_edge(),after=l.empty_edge()) for j in range(1,5)]
        result=l.read_epoch(json.loads(json.dumps(rows)),1)
        self.assertEqual(result['apply_epoch'],2)
        rows[0]['source']='DEV'
        with self.assertRaises(RuntimeError):l.read_epoch(rows,1)

    def test_snapshot(self):
        s=e.begin(np,np.array([2,4],np.int32),np.array([0,3],np.int32),240,2)
        result=l.snapshot(np,s);self.assertEqual(result['2_0']['pending'],[1,0,0])
        s['outcome'][0]=e.SUCCESS
        with self.assertRaises(RuntimeError):l.snapshot(np,s)

class E2IntegrationTest(unittest.TestCase):
    def test_generator_projection_fixture(self):
        # Exact anchors in a synthetic compilable source, not pinned Brax bytes.
        src = """def train(
    h4x_audit_fn: Optional[Callable[..., None]] = None,
):
  raise RuntimeError('HARD30_GENERATED_EXECUTION_HOLD')
  def step():
    iarl_before={k:state.info[k] for k in ('hard30_stratum',)}
    from research.active_recovery.hard30_admission import actual_batch,reduce
    acting(extra_fields=('truncation', 'hard30_stratum'),)
    jax.lax.cond(r12_valid,r12_update,r12_reject,None)
    for k in metrics:
      if k.startswith(('r12_','ptr_','iarl_','hard30_')): pass
    for j in range(6):
        coverage[f'm463_h4_broad_motion_{j}_per_rollout'] = 1
        coverage[f'm463_h4_broad_direction_{j}_per_rollout'] = 1
    for idx in range(6):
        coverage[f'm463_direction_{idx}_per_rollout'] = 1
        coverage[f'm463_motion_{idx}_per_rollout'] = 1
  h4x_audit_fn('initial', training_state=training_state, env_state=env_state,
                finite=True)
  for k in range(6):
      h4x_audit_fn('epoch', keys=epoch_keys, local_key=local_key,
                    training_state=training_state, env_state=env_state)
"""
        out=l.generator_projection(src,('hard30_stratum',),('hard30_stratum',))
        self.assertIn('HARD30_EXT_GENERATED_EXECUTION_HOLD',out)
        self.assertIn('ext_epoch_fn(ext_epoch_index)',out)
        self.assertIn('ext_reset_state=ext_reset_state',out)
        self.assertLess(out.index('ext_reset_state = env_state'),out.index('env_state = apply_epoch_cdf'))
        self.assertIn("'ext_pre_profile'",out)
        self.assertIn('for j in range(12):',out)
        self.assertIn('for idx in range(12):',out)
        self.assertIn('jax.lax.cond(r12_valid,r12_update,r12_reject,None)',out)
        with self.assertRaises(RuntimeError):l.generator_projection(src.replace('ext_epoch_index','bad').replace('HARD30_GENERATED_EXECUTION_HOLD','bad'),('hard30_stratum',),('hard30_stratum',))

    def test_hard_coverage_inventory(self):
        keys={f'ext_cell_{p}_{m}_{k}':0 for p,m in l.CELLS for k in l.COUNTS}
        broad={f'm463_h4_{k}_per_rollout':v for k,v in [('class_0_assign',20),('class_1_assign',80),('first_events',32),('repeat_events',32),('tail_2_100_survived',1)]}
        keys['ext_cell_2_0_assigned_1']=32
        rows=[dict(broad=broad) for _ in range(24)];ext=[dict(metrics=keys) for _ in rows]
        old,new=l.hard_checks(rows,ext)
        self.assertEqual((len(old),len(new)),(56,108));self.assertTrue(old['half_1_assignment_2']);self.assertFalse(old['half_1_hard_cell_0_2_1'])
        bad=[dict(metrics=keys|{'ext_cell_2_0_tail_second_100':2}) for _ in rows]
        with self.assertRaises(RuntimeError):l.hard_checks(rows,bad)

    def test_domain_projection(self):
        src='def f():\n    return sum(range(6))+sum(range(6))\n'
        self.assertIn('range(12)',l.exact_replace_all(src,'range(6)','range(12)',2))
        with self.assertRaises(RuntimeError):l.exact_replace_all(src,'range(6)','range(12)',1)


class E2QualificationRegression(unittest.TestCase):
    def test_epoch_applied_receipt(self):
        from types import SimpleNamespace as S
        from .hard30_e2_binding import initial_cdf
        jax=S(device_get=lambda x:x)
        cdf=initial_cdf();data,reward,done,metrics=(object() for _ in range(4))
        info={k:object() for k in ('ext_carry','first_obs','first_state','hard30_stratum')}
        info.update(rng=np.zeros((1,2,2),np.uint32),ext_baseline_command=np.zeros((1,2,3),np.float32))
        reset=S(data=data,reward=reward,done=done,metrics=metrics,info=info)
        actual=np.broadcast_to(np.asarray(cdf,np.float32),(1,2,6,12)).copy()
        new=S(data=data,reward=reward,done=done,metrics=metrics,info=dict(info,ext_cdf=actual,ext_prepare_bad=np.zeros((1,2),bool)))
        receipt=l.epoch_application_receipt(np,jax,reset,new,cdf,lanes=2)
        self.assertEqual(receipt['extended_applied_cdf'],[list(x) for x in cdf])
        actual[0,1,2,0]=0
        with self.assertRaises(RuntimeError):l.epoch_application_receipt(np,jax,reset,new,cdf,lanes=2)

    def test_partial_prefix_rejects_forged_edge(self):
        zero={f'ext_cell_{p}_{m}_{k}':0 for p,m in l.CELLS for k in l.COUNTS}
        def row(j):
            return dict(index=j,rollouts=5,passed=True,extended=dict(index=j,source='TRAIN',committed=True,metrics=dict(zero),before=l.empty_edge(),after=l.empty_edge()))
        a,b=row(1),row(2)
        self.assertTrue(l.check_partial_prefix([a,b],lambda _:True))
        z=l.empty_edge();z['4_3']=dict(pending=[1,0,0],live=1,exposed=0,final=0)
        b['extended']['before']=z;b['extended']['after']=z
        with self.assertRaises(RuntimeError):l.check_partial_prefix([a,b],lambda _:True)

    def test_epoch_application_reader(self):
        import hashlib
        zero={f'ext_cell_{p}_{m}_{k}':0 for p,m in l.CELLS for k in l.COUNTS}
        rows=[dict(index=j,source='TRAIN',committed=True,metrics=dict(zero),before=l.empty_edge(),after=l.empty_edge()) for j in range(1,25)]
        ops=[]
        for j in range(1,7):
            cdf=l.cdf_for_epoch(rows[:4*(j-1)],j)
            ops.append(dict(event='epoch',extended_applied_cdf=[list(v) for v in cdf],extended_applied_cdf_sha256=hashlib.sha256(np.asarray(cdf,np.float32).tobytes()).hexdigest()))
        l.check_epoch_application(np,rows,ops)
        ops[2]['extended_applied_cdf_sha256']='0'*64
        with self.assertRaises(RuntimeError):l.check_epoch_application(np,rows,ops)


class E2TargetAdmissionTest(unittest.TestCase):
    def test_actual_replicated_epoch_cdf_application(self):
        import jax,jax.numpy as jp
        from typing import NamedTuple
        from .hard30_e2_binding import init_info,initial_cdf
        class S(NamedTuple):
            info:dict;obs:dict;done:object;reward:object
            def replace(self,**kw):return self._replace(**kw)
        u=jp.asarray([.2,0.,0.],jp.float32)
        a=jp.arange(103,dtype=jp.float32).at[9:12].set(u)
        c=jp.arange(180,dtype=jp.float32).at[9:12].set(u)
        keys=jax.random.split(jax.random.PRNGKey(91),256).reshape(1,256,2)
        s=jax.vmap(jax.vmap(lambda rng:S(init_info(jp,dict(command=u,rng=rng)),
                 dict(state=a,privileged_state=c),jp.float32(0),jp.float32(2))))(keys)
        s=s.replace(info={**s.info,'first_obs':s.obs})
        n=dict.fromkeys(l.CELLS,128);f=dict.fromkeys(l.CELLS,0);f[4,3]=128
        cdf=e.epoch_cdf(n,f)
        self.assertNotEqual(cdf,initial_cdf())
        out=l.apply_epoch_cdf(jax,jp,s,cdf)
        p=np.asarray(out.info['ext_prepared']['profile']);m=np.asarray(out.info['ext_prepared']['motion'])
        self.assertEqual(set(p.ravel()),set(range(6)))
        np.testing.assert_array_equal(out.info['rng'],s.info['rng'])
        np.testing.assert_array_equal(out.info['ext_carry']['profile'],s.info['ext_carry']['profile'])
        np.testing.assert_array_equal(out.reward,s.reward)
        np.testing.assert_array_equal(out.info['ext_cdf'],np.broadcast_to(np.asarray(cdf,np.float32),(1,256,6,12)))
        np.testing.assert_array_equal(out.obs['state'][p<2],s.obs['state'][p<2])
        np.testing.assert_array_equal(out.info['command'][p>=2],np.asarray(e.COMMANDS,np.float32)[m[p>=2]])
        np.testing.assert_array_equal(out.obs['state'][p>=2,9:12],out.info['command'][p>=2])
        np.testing.assert_array_equal(out.obs['privileged_state'][p>=2,9:12],out.info['command'][p>=2])

    def test_admission_contract_and_report_mutations(self):
        from . import hard30 as h,hard30_admission as a
        contract=l.admission_contract()
        self.assertEqual(contract['planned_caps']['training'],29884416)
        self.assertEqual(contract['planned_caps']['optimizer'],4560)
        self.assertEqual(contract['final']['steps'],65536000)
        self.assertEqual(contract['credit_cap'],2)
        self.assertFalse(contract['production_authorized'])
        self.assertEqual(contract['tests'],l.E2_TEST_COUNT)
        b=a.Budget()
        for event in a.schedule():b.advance(event)
        head='a'*40;ext={'held':'b'*40};steps={'step':'c'*64};workers={'worker':'d'*64}
        report=dict(status='E2_EXACT_HOST_QUALIFICATION_PASS',head=head,
             source_blobs={**h.SOURCE_BLOBS,**a.LEGACY},extended_source_blobs=ext,
             step_sha256=steps,generated_sha256='e'*64,brax_sha256='f'*64,
             worker_sha256=workers,bootstrap_sha256='1'*64,jax_version='0.4.35',
             fixture_backend='cpu',untyped_fullstate_verified=True,parent_pins=h.PINS,
             tests=l.E2_TEST_COUNT,physical_transitions=0,optimizer_updates=0,typed_restore_verified=False,
             native_verified=False,production_authorized=False,final_admission_authorized=False,
             promotion_authorized=False,admission_contract=contract,planned_budget_fixture=b.snapshot())
        args=(head,ext,steps,'e'*64,'f'*64,workers,'1'*64)
        self.assertTrue(l.validate_host_report(report,*args))
        for k,v in [('tests',36),('jax_version','0.9.0.1'),('physical_transitions',1),
                    ('production_authorized',True),('native_verified',True),
                    ('typed_restore_verified',True),('generated_sha256','0'*64),
                    ('optimizer_updates',False),('final_admission_authorized',True)]:
            with self.assertRaises(RuntimeError):l.validate_host_report(dict(report,**{k:v}),*args)


class FinalAdmissionDeltaTest(unittest.TestCase):
    def test_native_ptr_domain_and_name_mangling(self):
        from pathlib import Path
        from . import hard30 as h,hard30_admission as a
        from .hard30_e2_binding import project_native_ptr
        root=Path(__file__).resolve().parents[2]
        raw=a.source(root,'m463_coverage_env.py',h.SOURCE_BLOBS['m463_coverage_env.py'])
        fn,step=project_native_ptr(raw,h.projected_sources(root)['ptr'])
        self.assertIn('arm=self._PTRHeldCoverageJoystick__ptr_arm,',step)
        self.assertNotIn('self.__ptr_arm',step)
        carry=('active','age','side','kind','motion')
        ns=dict(PTR_CARRY=carry,ptr_init=lambda xp:{'ptr_'+k:xp.asarray(0,xp.int32) for k in carry})
        exec(compile(a.definition(raw,'ptr_risk'),'<delta ptr risk>','exec'),ns)
        exec(compile(fn,'<delta native ptr transition>','exec'),ns)
        f=np.float32;i=np.int32
        def run(m,old,repeat=False):
            return ns['ptr_transition'](np,old,arm='ctrl',gravity=np.asarray([0,0,1],f),
                 base=f(.1),native=f(.1),event=np.bool_(True),repeat=np.bool_(repeat),
                 direction=i(2),motion=i(m),boundary=np.bool_(False),coherent=np.bool_(True),
                 pre_live=np.bool_(True),pre_step=i(260),terminal=np.bool_(False),
                 timeout=np.bool_(False),nominal=np.bool_(False),support_pre=i(1))
        for m in range(12):
            old=ns['ptr_init'](np)
            out,reward=run(m,old);self.assertEqual(int(out['ptr_bad']),0)
            self.assertEqual(int(out['ptr_motion']),m);self.assertEqual(reward,f(.1))
            out,reward=run(m,out,True);self.assertEqual(int(out['ptr_bad']),0)
            self.assertEqual(int(out['ptr_kind']),2);self.assertEqual(reward,f(.1))
        out,_=run(12,ns['ptr_init'](np));self.assertEqual(int(out['ptr_bad']),1)

    def test_extended_pending_domain(self):
        from types import SimpleNamespace as S
        names=('active','age','side','kind','motion')
        info={'ptr_'+k:np.zeros((1,8192),np.int32) for k in names}
        for k,v in zip(names,(1,99,6,2,11)):info['ptr_'+k][0,0]=v
        self.assertEqual(l.extended_ptr_pending(S(info=info),S(device_get=lambda v:v),np),1)
        info['ptr_motion'][0,0]=12
        with self.assertRaises(RuntimeError):l.extended_ptr_pending(S(info=info),S(device_get=lambda v:v),np)
        info['ptr_motion'][0,0]=11;info['ptr_active'][0,0]=0
        with self.assertRaises(RuntimeError):l.extended_ptr_pending(S(info=info),S(device_get=lambda v:v),np)

    def test_full_hard30_counter_schedule(self):
        from pathlib import Path
        from types import SimpleNamespace as S
        from . import hard30 as h
        import m463_push_ppo_train as legacy
        root=Path(__file__).resolve().parents[2]
        source=l.held_worker_sources(root)['ptr_clear_lat_counters']
        class Adam:
            def __init__(self,count): self.count=count
        jax=S(tree_util=S(tree_leaves=lambda x,**kw:[x]),device_get=lambda x:x)
        optax=S(ScaleByAdamState=Adam)
        ns=dict(PTR_CLEAR_ROLLOUTS=h.ROLLOUTS,
                PTR_CLEAR_LAT_START=tuple(h.INITIAL.values()),
                ptr_clear_lat_expected_counters=h.counters,
                h4x_normalizer_expected=legacy.h4x_normalizer_expected,
                h4x_tree_schema=lambda *args:'fixture',PTR_TRAIN_SCHEMA='fixture')
        exec(compile(source,'<E2 full counter schedule>','exec'),ns)
        fn=ns['ptr_clear_lat_counters']
        def state(c,replicated=False,offset=0,dtype=np.float32):
            shape=(1,) if replicated else ()
            return S(env_steps=np.full(shape,c['steps'],np.int32),
                     optimizer_state=Adam(np.full(shape,c['adam'],np.int32)),
                     normalizer_params=S(count=np.full(shape,c['normalizer']+offset,dtype)))
        for i in range(25):
            c=h.counters(i)
            for replicated in (False,True):
                self.assertEqual(fn(state(c,replicated),jax,np,optax,i,replicated=replicated),
                                 dict(c,training_schema='fixture'))
        self.assertEqual(h.counters(9)['normalizer'],448004096)
        self.assertEqual(h.counters(24),dict(steps=65536000,adam=10000,normalizer=466616320))
        for i in (9,24):
            c=h.counters(i)
            for bad in (state(c,offset=32),state(c,dtype=np.float64),state(c,True)):
                with self.assertRaises(RuntimeError):
                    fn(bad,jax,np,optax,i,replicated=False)
        for i in (-1,25,True,9.0):
            with self.assertRaises(RuntimeError):
                fn(state(h.counters(0)),jax,np,optax,i,replicated=False)
        with self.assertRaises(RuntimeError):
            legacy.h4x_normalizer_expected(np,h.INITIAL['normalizer'],'float32',41)

    def test_r1_actual_full_exposure_replay(self):
        """Reproduce the failed final callback on exact retained R1 TRAIN rows."""
        import copy,hashlib,json
        from pathlib import Path
        from . import train as legacy_train
        root=Path(__file__).resolve().parents[2]
        path=root/'m463_runs/m470_h4_iarl_v1_hard30m_e2_r1/report.json'
        self.assertTrue(path.is_file() and not path.is_symlink())
        raw=path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         'f96d233b4a387b16c67c38abe7a85efb61a2cbf5ec9dfdd75bf05dde2680e897')
        report=json.loads(raw)
        self.assertEqual(report['status'],'STOP')
        self.assertFalse(report['artifacts'])
        self.assertEqual(report['budget']['recorded']['training'],29884416)
        self.assertEqual(report['budget']['recorded']['optimizer'],4560)
        rows,epochs=report['clear_chunks'],report['clear_epochs']
        old=legacy_train.exposure
        ln,_=l.expanded_legacy_ledger(root)
        self.assertIs(ln['core_exposure'],ln['core_exposure'].__globals__['exposure'])
        result=l.full_exposure(root,rows,epochs)
        for key,count in (('checks',64),('hard30_checks',56),('extended_checks',108)):
            self.assertEqual(len(result[key]),count)
            self.assertTrue(all(result[key].values()),key)
        l.check_epoch_application(np,[r['extended'] for r in rows],report['operational_rows'])
        self.assertIs(legacy_train.exposure,old)
        bad=copy.deepcopy(rows)
        bad[1]['iarl']['iarl_eligible_motion_6_kind_1']+=1
        with self.assertRaises(RuntimeError):
            l.full_exposure(root,bad,epochs)
        print('E2_R1_REPLAY_228_PASS; ZERO NATIVE / ZERO SGD',flush=True)

    def test_r2_checkpoint_preservation_order_and_fault(self):
        """Real projected callback order plus injected adjudication STOP."""
        import ast,hashlib,tempfile
        from pathlib import Path
        from . import hard30_admission as a
        root=Path(__file__).resolve().parents[2]
        source=l.production_worker_sources(root)['ptr_clear_lat_worker']
        worker=ast.parse(source).body[0]
        funcs={n.name:n for n in worker.body if isinstance(n,ast.FunctionDef)}
        progress=ast.get_source_segment(source,funcs['progress'])
        save=ast.get_source_segment(source,funcs['save_full'])
        self.assertNotIn('ptr_clear_lat_read_ledgers',progress)
        self.assertEqual(save.count('durable_checkpoint_write'),2)
        self.assertLess(source.index("record('checkpoint',dict(step=step,saved=True))"),
                        source.index('adjudicate_saved_final(out,r,budget,'))
        self.assertLess(source.index('_,params,_=mod.train('),
                        source.index('adjudicate_saved_final(out,r,budget,'))
        self.assertLess(source.index('adjudicate_saved_final(out,r,budget,'),
                        source.index("r.update(status='TECHNICAL_PASS'"))
        b=a.Budget()
        for event in a.schedule():b.advance(event)
        names=('policy.msgpack','fullstate.msgpack','manifest.json')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            raw={n:('FIXTURE '+n).encode() for n in names}
            files={n:l.durable_checkpoint_write(out/n,v) for n,v in raw.items()}
            def pin(p,sha):
                if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise RuntimeError('FIXTURE_PIN')
            r=dict(status='RUNNING',promotion_authorized=False,budget=b.snapshot(),
                   artifacts=files,operational_rows=[dict(event='checkpoint',saved=i==5,step=v)
                       for i,v in enumerate(a.epoch_steps())],clear_chunks=[],clear_epochs=[])
            def fail(*args):raise RuntimeError('INJECTED_EXPOSURE_STOP')
            with self.assertRaisesRegex(RuntimeError,'INJECTED_EXPOSURE_STOP'):
                l.adjudicate_saved_final(out,r,b,names,fail,pin)
            self.assertNotIn('clear_exposure',r)
            self.assertEqual(r['status'],'RUNNING') # worker except sets STOP
            self.assertFalse(r['promotion_authorized'])
            for n in names:
                self.assertEqual((out/n).read_bytes(),raw[n])
                with self.assertRaises(FileExistsError):l.durable_checkpoint_write(out/n,b'overwrite')
            l.adjudicate_saved_final(out,r,b,names,lambda *args:dict(fixture=True),pin)
            self.assertEqual(r['clear_exposure'],dict(fixture=True))
            (out/names[0]).write_bytes(b'tampered')
            with self.assertRaisesRegex(RuntimeError,'FIXTURE_PIN'):
                l.adjudicate_saved_final(out,r,b,names,fail,pin)

    def test_r2_complete_reader_with_r1_prefix_fixture(self):
        """Actual 24-chunk R1 prefix; synthetic final suffix/artifacts ONLY in tempdir."""
        import hashlib,tempfile
        from pathlib import Path
        from . import hard30 as h,hard30_admission as a
        root=Path(__file__).resolve().parents[2]
        l.validate_prior_stop(root)
        old=root/l.R1_OUTPUT
        r=json.loads((old/'report.json').read_bytes())
        self.assertEqual(r['status'],'STOP')
        self.assertEqual(r['budget']['events'][-1],'eval_after')
        self.assertFalse(r['artifacts'])
        ns=l.held_worker_namespace(root)
        b=a.Budget()
        for row in r['operational_rows']:b.advance(row['event'])
        self.assertEqual(b.snapshot(),r['budget'])
        last=next(v for v in reversed(r['operational_rows']) if v['event']=='chunk_after')
        suffix=[dict(event='checkpoint',step=65536000,saved=True),
                dict(event='finish',**h.counters(24),training_schema=last['training_schema'])]
        for row in suffix:b.advance(row['event'])
        r['operational_rows'].extend(suffix)
        r['budget']=b.snapshot()
        r['status']='RUNNING'
        auth=r['authorization']
        names=tuple(ns[k] for k in ('PTR_CLEAR_LAT_POLICY','PTR_CLEAR_LAT_FULL','PTR_CLEAR_LAT_MANIFEST'))
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            for name in names[:2]:r['artifacts'][name]=l.durable_checkpoint_write(out/name,b'READER TEST FIXTURE ONLY '+name.encode())
            meta=ns['ptr_clear_lat_checkpoint_meta'](auth,r['artifacts'][names[1]],r['artifacts'][names[0]])
            r['artifacts'][names[2]]=l.durable_checkpoint_write(out/names[2],json.dumps(meta,allow_nan=False).encode())
            gen=(old/'m463_brax_ppo_instrumented.py').read_bytes()
            l.durable_checkpoint_write(out/'m463_brax_ppo_instrumented.py',gen)
            l.adjudicate_saved_final(out,r,b,names,ns['ptr_clear_lat_read_ledgers'],ns['h4x_file_pin'])
            r.update(status='TECHNICAL_PASS',returned_policy_exact=True,
                     gpu=dict(total_mib=12288,peak_used_mib=9000,sampler_errors=[],samples=1))
            read=ns['ptr_clear_lat_read_complete']
            self.assertEqual(read(out,r,auth),r['clear_exposure'])
            for key,count in (('checks',64),('hard30_checks',56),('extended_checks',108)):
                self.assertEqual(len(r['clear_exposure'][key]),count)
            r['status']='STOP'
            with self.assertRaises(RuntimeError):read(out,r,auth)
            r['status']='TECHNICAL_PASS'
            r['operational_rows'][-1]['adam']-=1
            with self.assertRaises(RuntimeError):read(out,r,auth)
            r['operational_rows'][-1]['adam']+=1
            (out/names[0]).write_bytes(b'TAMPERED')
            with self.assertRaises(RuntimeError):read(out,r,auth)
        print('E2_R2_FINAL_READER_FIXTURE_PASS; ZERO NATIVE / ZERO SGD',flush=True)

    def test_generated_guard_projection(self):
        source="def train():\n  raise RuntimeError('HARD30_EXT_GENERATED_EXECUTION_HOLD')\n"
        out=l.guarded_generated_projection(source)
        self.assertIn('production_generated_guard(h4x_audit_fn',out)
        self.assertNotIn('HARD30_EXT_GENERATED_EXECUTION_HOLD',out)
        self.assertFalse(l.production_contract()['production_authorized'])
        self.assertEqual(l.production_contract()['additional_native_diagnostic_transitions'],0)
        from . import hard30 as h
        self.assertNotEqual(l.PRODUCTION_OUTPUT,h.OUT)
        self.assertEqual(l.production_contract()['output'],l.PRODUCTION_OUTPUT)
        self.assertEqual(l.production_contract()['id'],l.PRODUCTION_ID)
        self.assertEqual(l.production_contract()['prior_stop_pins'],l.PRIOR_STOP_PINS)
        self.assertEqual(l.admission_contract()['output'],h.OUT)
        with self.assertRaises(RuntimeError):l.guarded_generated_projection(source.replace('HARD30_EXT_GENERATED_EXECUTION_HOLD','DRIFT'))


if __name__=='__main__':unittest.main()
