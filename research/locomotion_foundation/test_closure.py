import hashlib
import tempfile
import unittest
from pathlib import Path
from .foundation_contract import BASIC, HORIZON, transition_cases
from .qualification_reader import gait_metrics,integrated_screen,proposed_budget,read_fullstate
from .fullstate import FIELDS,check_counters,write_snapshot,restore_snapshot,verify_initial_snapshot
from .numerical_proposal import proposal
from .source_projection import BINDING_ANCHORS


class ClosureTest(unittest.TestCase):
    def test_budget_includes_transitions(self):
        b=proposed_budget('LF1',0)
        self.assertEqual(b['steady_trials'],96)
        self.assertEqual(b['transition_trials'],64)
        self.assertEqual(b['eval_physical_cap'],80000)
        self.assertEqual(b['eval_reset_cap'],160)
        self.assertFalse(b['numerical_approved'])

    def test_missing_inventory_cannot_pass(self):
        r=integrated_screen('LF1',0,range(32),{}, {}, {})
        self.assertFalse(r['steady']['screen_pass'])
        self.assertEqual(r['transition_missing'],64)
        self.assertIsNone(r['integrated_pass'])

    def test_gait_loaded_only_and_transfer(self):
        rows=[(1.,0.,.2,9.,[0.]*29)]*250+[(0.,1.,9.,.1,[0.]*29)]*250
        g=gait_metrics(rows)
        self.assertEqual(g['support_ticks'],[0,250,250,0])
        self.assertEqual(g['touchdowns'],[0,1])
        self.assertAlmostEqual(g['loaded_slip_distance'][0],1.)
        self.assertAlmostEqual(g['loaded_slip_distance'][1],.5)
        self.assertEqual(g['target_rate_rms'],0.)
        with self.assertRaises(ValueError): gait_metrics(rows[:-1])

    def test_snapshot_digest_and_exclusive(self):
        class Serializer:
            @staticmethod
            def to_bytes(state): return b'typed-test'
            @staticmethod
            def from_bytes(template,raw): return template
        state={k:None for k in FIELDS}
        state.update(rollouts=38,env_steps=9961472,optimizer_updates=1520)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ckpt'
            rec=write_snapshot(Serializer,state,p,100)
            self.assertEqual(restore_snapshot(Serializer,state,p,rec),state)
            with self.assertRaises(FileExistsError): write_snapshot(Serializer,state,p,100)
            p.write_bytes(b'bad')
            with self.assertRaises(ValueError): read_fullstate(p,rec['sha256'],rec['bytes'])

    def test_counter_rejection(self):
        s={k:None for k in FIELDS}
        s.update(rollouts=38,env_steps=9961472,optimizer_updates=1520)
        self.assertEqual(check_counters(s),1)
        for k,v in [('rollouts',1),('env_steps',False),('optimizer_updates',1519)]:
            with self.assertRaises(ValueError): check_counters({**s,k:v})

    def test_proposal_held(self):
        p=proposal()
        self.assertEqual(p['training']['train_cap'],398458880)
        self.assertFalse(p['runtime_authorized'])
        self.assertFalse(p['numerical_approved'])
        self.assertIsNone(p['actual_next'])
        self.assertTrue(p['unresolved'])

    def test_binding_anchor_inventory(self):
        self.assertEqual(len(BINDING_ANCHORS),7)
        self.assertEqual(len({a for a,b in BINDING_ANCHORS}),7)

    def test_reset_projection_uses_forward_witness(self):
        text=''.join(b for a,b in BINDING_ANCHORS)
        self.assertIn('reset_slip, reset_valid, reset_load, reset_by_foot = self._lf0_slip_witness(data)',text)
        self.assertIn('"lf0_contact_valid": reset_valid',text)
        self.assertNotIn('"lf0_contact_valid": jp.array(True)',text)

    def test_zero_snapshot_cannot_be_production_parent(self):
        class Serializer:
            @staticmethod
            def to_bytes(state): return b'initial-test'
            @staticmethod
            def from_bytes(template,raw): return template
        state={k:None for k in FIELDS}
        state.update(rollouts=0,env_steps=0,optimizer_updates=0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'initial'
            rec=write_snapshot(Serializer,state,p,100)
            self.assertEqual(verify_initial_snapshot(Serializer,state,p,rec),state)
            with self.assertRaises(ValueError): restore_snapshot(Serializer,state,p,rec)
            with self.assertRaises(ValueError): verify_initial_snapshot(Serializer,state,p,{**rec,'optimizer_updates':1})

    def test_endpoint_physical_witness_binding(self):
        text=''.join(b for a,b in BINDING_ANCHORS)
        self.assertIn('self._lf0_physical_sample(data)',text)
        self.assertIn('"lf0_physical": reset_physical',text)
        self.assertIn('state.info["lf0_physical"]',text)

    def test_qualification_shape_guard(self):
        from .learning_contract import rollout_shape
        self.assertEqual(rollout_shape(2,4,qualification_only=True),(2,4))
        self.assertEqual(rollout_shape(8192,32,qualification_only=False),(8192,32))
        for shape in ((2,4),(8193,32),(True,32),(0,1)):
            with self.assertRaises(ValueError):
                rollout_shape(*shape,qualification_only=False)

    def test_persisted_gae_reader_replays_and_rejects_false_report(self):
        from .qualification_reader import write_gae_evidence,read_gae_evidence
        from .learning_contract import gae_reference
        rew=[1.,2.]
        val=[.1,.2]
        vs,adv=gae_reference(rew,val,.3,(False,True),(False,False),discount=.98,lambda_=.95,reward_scaling=.1)
        row=dict(lane=0,reward=rew,values=val,bootstrap=.3,termination=[0.,1.],truncation=[0.,0.],
                 native_values=vs,native_advantage=adv,reference_values=vs,reference_advantage=adv,max_value_error=0.,max_advantage_error=0.)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'gae'
            rec=write_gae_evidence(p,[row],max_bytes=10000)
            args=dict(lanes=2,unroll=2,selected_lanes=(0,),max_bytes=10000)
            self.assertIsNone(read_gae_evidence(p,rec,**args)['comparison_pass'])
            self.assertTrue(read_gae_evidence(p,rec,**args,tolerance=0.)['comparison_pass'])
            with self.assertRaises(FileExistsError): write_gae_evidence(p,[row],max_bytes=10000)
            q=Path(d)/'bad'
            bad=write_gae_evidence(q,[{**row,'max_value_error':1.}],max_bytes=10000)
            with self.assertRaises(ValueError): read_gae_evidence(q,bad,**args)

    def test_substep_projection_has_exact_single_route(self):
        text=''.join(b for a,b in BINDING_ANCHORS)
        self.assertEqual(text.count('self._lf0_step_evidence('),1)
        self.assertIn('self._lf0_empty_substeps(reset_physical)',text)
        self.assertIn('state.info["lf0_substeps"] = substeps',text)

    def test_substep_reader_rejects_forged_summary(self):
        from .native_binding import SUBSTEP_EXCESS_FIELDS
        from .qualification_reader import replay_substeps
        raw=('qpos','qvel','ctrl','requested_force','actuator_force','joint_applied_force','transmission_force')
        trace={k:[[0.]*29 for _ in range(10)] for k in SUBSTEP_EXCESS_FIELDS+raw}
        trace['foot_foot_contact']=[False]*10
        trace['non_foot_floor_contacts']=[0]*10
        trace['joint_excess'][3][2]=.125
        maxima={k:[0.]*29 for k in SUBSTEP_EXCESS_FIELDS}
        counts={k:[0]*29 for k in SUBSTEP_EXCESS_FIELDS}
        maxima['joint_excess'][2]=.125
        counts['joint_excess'][2]=1
        e=dict(count=10,finite=True,maxima=maxima,positive_counts=counts,foot_foot_ticks=0,other_contact_ticks=0,trace=trace)
        self.assertIsNone(replay_substeps(e)['physical_pass'])
        with self.assertRaises(ValueError): replay_substeps({**e,'count':9})
        counts['joint_excess'][2]=0
        with self.assertRaises(ValueError): replay_substeps(e)

    def test_reward_replay_does_not_grant_numerical_approval(self):
        from .qualification_reader import replay_reward_terms
        r=replay_reward_terms({'reward/a':1.,'reward/b':-.25},.015,('reward/a','reward/b'))
        self.assertIsNone(r['comparison_pass'])
        self.assertFalse(r['numerical_approved'])
        with self.assertRaises(ValueError): replay_reward_terms({'reward/a':1.},.02,('reward/a','reward/b'))

    def test_compact_audit_is_not_production_authority(self):
        from .learning_contract import evidence_mode,rollout_shape
        self.assertFalse(evidence_mode(True,False))
        self.assertTrue(evidence_mode(True,True))
        self.assertFalse(evidence_mode(False,False))
        self.assertEqual(rollout_shape(8192,32,qualification_only=True),(8192,32))
        with self.assertRaises(ValueError): evidence_mode(False,True)
        with self.assertRaises(ValueError): evidence_mode(True,1)

    def test_qualification_caps_count_resets_and_forwards(self):
        from .numerical_proposal import rollout_qualification_caps
        q=rollout_qualification_caps(16,32,raw_trace=True)
        self.assertEqual((q['control_transitions'],q['reset_cap'],q['integration_cap'],q['forward_cap']),(512,528,5120,6160))
        p=rollout_qualification_caps(8192,32,raw_trace=False)
        self.assertEqual((p['reset_cap'],p['forward_cap']),(270336,3153920))
        self.assertEqual(p['optimizer_updates'],0)
        self.assertFalse(p['runtime_authorized'])
        with self.assertRaises(ValueError): rollout_qualification_caps(8192,32,raw_trace=True)

    def test_effective_config_identity(self):
        from .source_projection import config_digest
        self.assertEqual(config_digest({'a':1,'b':2}),config_digest({'b':2,'a':1}))
        self.assertNotEqual(config_digest({'noise':1.}),config_digest({'noise':0.}))
        with self.assertRaises(ValueError): config_digest({'noise':float('nan')})

    def test_rollout_reader_rejects_missing_rows(self):
        from .qualification_reader import write_gae_evidence,read_rollout_evidence
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rollout'
            rec=write_gae_evidence(p,[],max_bytes=10000)
            with self.assertRaisesRegex(ValueError,'coverage'):
                read_rollout_evidence(p,rec,stage='LF1',tier=0,lanes=1,unroll=1,
                                      max_bytes=10000,expected_terms=('reward/a',))

    def test_qualification_audit_has_no_update_calls(self):
        import ast
        from . import scratch_ppo
        tree=ast.parse(Path(scratch_ppo.__file__).read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='audit_rollout')
        names={n.attr for n in ast.walk(fn) if isinstance(n,ast.Attribute)}
        self.assertFalse(names.intersection({'update','apply_updates','value_and_grad'}))


    def test_integrated_native_proposal_accounting(self):
        from .numerical_proposal import integrated_native_caps,lifecycle_fixtures
        p=integrated_native_caps()
        self.assertEqual(p['totals'],dict(control_transitions=262684,reset_cap=270896,
                         cpu_forward_cap=8,integration_cap=2626840,forward_cap=3160420))
        self.assertEqual(len(lifecycle_fixtures()),12)
        self.assertEqual(sum(x['terminal_injected'] for x in lifecycle_fixtures()),1)
        self.assertFalse(p['runtime_authorized'])

    def test_independent_range_replay(self):
        from .qualification_reader import replay_physical_ranges,COMPACT_AXES
        m=[dict(control_range=(-1.,1.),joint_range=(-1.,1.),actuator_force_range=(0.,0.),
                actuator_force_limited=False,joint_force_range=(-2.,2.)) for _ in range(29)]
        sample={k:[0.]*29 for k in (*COMPACT_AXES,'ctrl','qpos','requested_force',
                                  'actuator_force','joint_applied_force','transmission_force')}
        sample['ctrl'][0]=1.5
        sample['ctrl_excess'][0]=.5
        sample['requested_force'][0]=100.
        self.assertEqual(replay_physical_ranges(sample,m),0.)
        sample['ctrl_excess'][0]=0.
        self.assertEqual(replay_physical_ranges(sample,m),.5)

    def test_compact_reader_rejects_bad_lineage_and_counts(self):
        from .qualification_reader import read_compact_evidence,write_gae_evidence,COMPACT_AXES
        meta=dict(lf0_kind=[0],lf0_slot=[0],lf0_tick=[0],lf0_episode=[0],
                  lf0_closed=[False],lf0_terminal=[False],truncation=[0.],
                  lf0_successor_episode=[0],lf0_successor_tick=[1],lf0_valid=[True],
                  lf0_contact_state=[[1,2]],lf0_load_bw=[[.4,0.]],
                   lf0_contact_active_count=[[2,1]],lf0_contact_proof_count=[[0,1]],lf0_contact_approach_count=[[0,0]])
        row=dict(tick=0,lanes=1,meta=meta,command=[[0.,0.,0.]],next_command=[[0.,0.,0.]],
                 successor_command=[[0.,0.,0.]],discount=[1.],maxima={k:[0.]*29 for k in COMPACT_AXES},
                 counts={k:[0]*29 for k in COMPACT_AXES},contacts=dict(foot_foot_ticks=0,other_contact_ticks=0,nonfoot_floor_ticks=0,self_contact_ticks=0),substeps=10)
        with tempfile.TemporaryDirectory() as d:
            args=dict(stage='LF1',tier=0,lanes=1,unroll=1,max_bytes=10000)
            p=Path(d)/'compact'
            rec=write_gae_evidence(p,[row],max_bytes=10000)
            self.assertEqual(read_compact_evidence(p,rec,**args)['rows'],1)
            self.assertIsNone(read_compact_evidence(p,rec,**args)['integrated_pass'])
            for i,bad in enumerate(({**row,'meta':{**meta,'lf0_successor_tick':[0]}},
                                  {**row,'counts':{**row['counts'],'ctrl_excess':[1]+[0]*28}},
                                  {**row,'meta':{**meta,'lf0_contact_state':[[1,1]]}},
                                  {**row,'meta':{**meta,'lf0_load_bw':[[.4,.01]]}})):
                p=Path(d)/str(i)
                rec=write_gae_evidence(p,[bad],max_bytes=10000)
                with self.assertRaises(ValueError): read_compact_evidence(p,rec,**args)


    def test_completed_native_phase_counts_fail_closed(self):
        from .numerical_proposal import check_phase_counts
        a=dict(control_transitions=512,resets=16,cpu_forwards=0,integrations=5120,
               forwards=5648,optimizer_updates=0,committed_training_transitions=0)
        self.assertTrue(check_phase_counts('N4',a)['count_schema_pass'])
        for k,v in [('forwards',5649),('resets',15),('optimizer_updates',1),('integrations',5121)]:
            with self.assertRaises(ValueError): check_phase_counts('N4',{**a,k:v})

    def test_historical_seed_source_wrong_bytes_rejected(self):
        from .numerical_proposal import historical_seed_floor,validate_seed_candidate
        with self.assertRaises(ValueError): historical_seed_floor(b'fake',b'fake',b'fake')
        with self.assertRaises(ValueError):
            validate_seed_candidate(b'fake',b'fake',b'fake',{},[1001],expected_sources={})


    def test_fixture_projection_separate_from_original(self):
        from .source_projection import FIXTURE_ANCHORS,BINDING_ANCHORS
        self.assertEqual(len(FIXTURE_ANCHORS),4)
        self.assertEqual(len(BINDING_ANCHORS),7)
        self.assertIn('lf0_native_done',FIXTURE_ANCHORS[-1][1])

    def test_typed_leaf_packet_rejects_corruption(self):
        import numpy as np
        from .fullstate import decode_leaf_packet,LEAF_MAGIC
        import json,struct
        raw=np.asarray([1.,2.],dtype='<f4').tobytes()
        h=dict(structure_sha256='x',leaves=[dict(path='a',dtype='<f4',shape=[2],
                  bytes=8,sha256=hashlib.sha256(raw).hexdigest())])
        meta=json.dumps(h,sort_keys=True,separators=(',',':')).encode()
        packet=LEAF_MAGIC+struct.pack('>Q',len(meta))+meta+raw
        self.assertEqual(decode_leaf_packet(np,packet)[1]['a'].tolist(),[1.,2.])
        for bad in (packet[:-1],packet+b'x',packet[:-1]+b'x'):
            with self.assertRaises(ValueError):decode_leaf_packet(np,bad)


    def test_operation_ledger_rejects_partial_and_overrun(self):
        from .native_qualification import OperationLedger
        from .qualification_reader import read_operation_ledger
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'operations'
            a=OperationLedger(p)
            try:
                a.start('N1')
                with self.assertRaises(ValueError):a.operation('reset',9,'begin')
                a.operation('reset',1,'begin')
                with self.assertRaises(ValueError):a.finish()
                with self.assertRaises(ValueError):a.operation('reset',2,'end')
            finally:a.close()
            with self.assertRaises(ValueError):read_operation_ledger(p.read_bytes())

    def test_contract_requires_explicit_complete_authority_inputs(self):
        from .native_qualification import validate_contract
        with self.assertRaises(ValueError):validate_contract({})
        with self.assertRaises(ValueError):validate_contract(proposal())

    def test_native_attempt_reader_requires_complete_evidence(self):
        from .qualification_reader import read_operation_ledger
        with self.assertRaises(ValueError):read_operation_ledger(b'')
        with self.assertRaises(ValueError):read_operation_ledger(b'{"event":"phase_start","phase":"N1"}\n')


    def test_scientific_limits_unresolved_cannot_qualify(self):
        from .numerical_proposal import scientific_limits_proposal
        from .qualification_reader import validate_scientific_limits
        with self.assertRaises(ValueError):validate_scientific_limits(scientific_limits_proposal())


    def test_euler_reader_metadata_preserves_order_and_dtype(self):
        import numpy as np
        from .qualification_reader import replay_euler_metadata
        start={'.efc_type':np.array([1,6,6],dtype=np.int64)}
        good={'.efc_type':np.array([1,6,6],dtype=np.int32)}
        self.assertTrue(replay_euler_metadata(np,start,[good]*4))
        for bad in (np.array([1,6,6],dtype=np.int64),
                    np.array([6,1,6],dtype=np.int32),
                    np.array([[1,6,6]],dtype=np.int32),
                    np.array([1,6],dtype=np.int32)):
            with self.assertRaises(ValueError):replay_euler_metadata(np,start,[good]*3+[{'.efc_type':bad}])
        with self.assertRaises(ValueError):replay_euler_metadata(np,start,[good]*3)
        overflow={'.efc_type':np.array([4294967297,6,6],dtype=np.int64)}
        with self.assertRaises(ValueError):replay_euler_metadata(np,overflow,[good]*4)

    def test_seed_scope_tracks_ignored_runs_and_untracked_json(self):
        import subprocess
        from .native_qualification import seed_scope_paths,OUT,RETIRED_OUT,RETIRED_R2_OUT,RETIRED_R3_OUT,RETIRED_R4_OUT,RETIRED_R5_OUT,CONTRACT
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            subprocess.run(['git','init','-q',td],check=True)
            (p/'.gitignore').write_text('m463_runs/\nignored/\n')
            (p/'tracked.json').write_text('{}')
            subprocess.run(['git','add','tracked.json'],cwd=p,check=True)
            (p/'local.json').write_text('{}')
            for name in ('m463_runs/old/other.json','ignored/extra.json',OUT+'/seed_receipt.json',RETIRED_OUT+'/attempt_result.json',RETIRED_R2_OUT+'/N1_00_pair.json',RETIRED_R3_OUT+'/N1_01_pair.json',RETIRED_R4_OUT+'/N2_00_pair.json',RETIRED_R5_OUT+'/N3_00_start.leaf.json',CONTRACT):
                f=p/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text('{}')
            self.assertEqual(seed_scope_paths(p),['ignored/extra.json','local.json','m463_runs/old/other.json','tracked.json'])




    def test_plane_box_candidate_r1_depth_spread(self):
        import numpy as np
        from .model_binding import plane_box_zero_margin_candidate
        angle=np.arcsin(.00108/.18)
        c,s=np.cos(angle),np.sin(angle)
        R=np.array([[c,0,-s],[0,1,0],[s,0,c]])
        size=np.array([.09,.03,.01])
        center=np.array([0.,0.,-.00399736+.09*s+.01*c])
        w=plane_box_zero_margin_candidate(np,np.zeros(3),np.array([0.,0.,1.]),center,R,size)
        self.assertEqual(int(w['valid'].sum()),4)
        self.assertAlmostEqual(float(w['dist'].min()),-.00399736,places=8)
        self.assertAlmostEqual(float(w['dist'].max()-w['dist'].min()),.00108,places=8)
        self.assertEqual(int((w['dist']<w['dist'].min()+.001).sum()),2)

    def test_plane_box_candidate_matches_scalar_cpu_order(self):
        import numpy as np
        from .model_binding import plane_box_zero_margin_candidate
        rng=np.random.default_rng(491)
        normal=np.array([0.,0.,1.])
        for _ in range(128):
            Q,_=np.linalg.qr(rng.normal(size=(3,3)))
            if np.linalg.det(Q)<0:Q[:,0]*=-1
            size=rng.uniform(.01,.12,3)
            center=rng.uniform(-.2,.2,3)
            expected=[]
            for i in range(8):
                v=np.array([size[k] if i&(1<<k) else -size[k] for k in range(3)])
                corner=Q@v
                d=float(normal@(center+corner))
                if d<=0 and normal@corner<=0:
                    expected.append((i,d,center+corner-.5*d*normal))
                    if len(expected)==4:break
            w=plane_box_zero_margin_candidate(np,np.zeros(3),normal,center,Q,size)
            self.assertEqual(w['corner_index'][w['valid']].tolist(),[x[0] for x in expected])
            self.assertTrue(np.allclose(w['dist'][w['valid']],[x[1] for x in expected],atol=1e-12,rtol=0))
            if expected:self.assertTrue(np.allclose(w['pos'][w['valid']],[x[2] for x in expected],atol=1e-12,rtol=0))
            self.assertTrue(np.all(w['dist'][~w['valid']]==1))

    def test_plane_box_candidate_separated_and_exact_touch(self):
        import numpy as np
        from .model_binding import plane_box_zero_margin_candidate
        n=np.array([0.,0.,1.]);size=np.array([.09,.03,.01])
        for z,expected in ((.02,0),(.01,4),(.009,4)):
            w=plane_box_zero_margin_candidate(np,np.zeros(3),n,np.array([0.,0.,z]),np.eye(3),size)
            self.assertEqual(int(w['valid'].sum()),expected)
            self.assertEqual(int((w['dist']<0).sum()),4 if z<.01 else 0)


    def test_cpu_contact_frame_matches_flat_plane_convention(self):
        import numpy as np
        from .model_binding import cpu_contact_frame
        self.assertTrue(np.array_equal(cpu_contact_frame(np,np.array([0.,0.,1.])),
                                       np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])))
        f=cpu_contact_frame(np,np.array([.1,.8,.2]))
        self.assertTrue(np.allclose(f@f.T,np.eye(3),atol=1e-12))
        self.assertAlmostEqual(np.linalg.det(f),1.)

    def test_plane_box_dispatch_jit_scope_and_static_slots(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from types import SimpleNamespace
        from .model_binding import make_plane_box_dispatch
        def original(m,d,key,geom):
            n=geom.shape[0]*4
            return jp.full((n,),7.,dtype=jp.float32),jp.zeros((n,3)),jp.zeros((n,3,3))
        dispatch=make_plane_box_dispatch(jax,jp,original,((0,1),(0,2)))
        m=SimpleNamespace(geom_size=jp.array([[1.,1.,1.],[.09,.03,.01],[.09,.03,.01],[.09,.03,.01]]))
        d=SimpleNamespace(geom_xpos=jp.array([[0.,0.,0.],[0.,0.,.008],[0.,0.,.008],[0.,0.,.008]]),
                          geom_xmat=jp.broadcast_to(jp.eye(3),(4,3,3)))
        ds,ps,fs=jax.jit(lambda geom:dispatch(m,d,None,geom))(jp.array([[0,1],[0,2],[0,3]],dtype=jp.int32))
        self.assertEqual(dispatch.ncon,4)
        self.assertEqual((ds.shape,ps.shape,fs.shape),((12,),(12,3),(12,3,3)))
        self.assertTrue(np.all(np.asarray(ds[:8])<0))
        self.assertTrue(np.all(np.asarray(ds[8:])==7.))
        self.assertTrue(np.all(np.asarray(fs[8:])==0))

    def test_plane_box_scope_rejects_nonzero_margin_and_extra_pair(self):
        import numpy as np
        from types import SimpleNamespace as NS
        from .model_binding import plane_box_scope
        mj=NS(mjtGeom=NS(mjGEOM_PLANE=0,mjGEOM_BOX=6),mjtEnableBit=NS(mjENBL_OVERRIDE=1))
        model=NS(geom_type=np.array([0,6,6,6]),geom_size=np.ones((4,3)),geom_bodyid=np.array([0,1,2,3]),
                 pair_geom1=np.array([0,0]),pair_geom2=np.array([1,2]),pair_dim=np.array([3,3]),
                 pair_margin=np.zeros(2),pair_gap=np.zeros(2),pair_friction=np.ones((2,5)),
                 pair_solref=np.ones((2,2)),pair_solimp=np.ones((2,5)),opt=NS(cone=0,enableflags=0))
        ids=dict(floor=0,left_foot=1,right_foot=2)
        driver=NS(geom_pairs=lambda m:((0,1,0),(0,2,1)))
        self.assertEqual(len(plane_box_scope(mj,np,model,model,driver,ids)),2)
        model.pair_margin[0]=.001
        with self.assertRaises(ValueError):plane_box_scope(mj,np,model,model,driver,ids)
        model.pair_margin[0]=0
        driver.geom_pairs=lambda m:((0,1,0),(0,2,1),(0,3,-1))
        with self.assertRaises(ValueError):plane_box_scope(mj,np,model,model,driver,ids)

    def test_reset_constraint_and_acceleration_full_success_and_tamper(self):
        import copy
        import numpy as np
        from .qualification_reader import replay_reset_pair,replay_constraint_side
        limits=dict(reset_qacc_abs=1.,reset_qacc_rel=.02,reset_quat_error=1e-5,
                    reset_min_height=.5,reset_max_tilt_deg=15.,reset_max_penetration=.005,
                    reset_min_load_bw=.05,contact_point=.002,contact_distance=.001,
                    contact_load_bw=.05,contact_tangent=.01,euler_abs=1e-6,force_abs=.001)
        frame=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
        jac=np.zeros((3,35));jac[:,:3]=np.eye(3)
        loc=frame@jac
        J=np.stack((loc[0]+loc[1],loc[0]-loc[1],loc[0]+loc[2],loc[0]-loc[2]))
        J=np.concatenate((J,J));lam=np.ones(8)
        contacts=[dict(id=i,geom=[0,i+1],point=[0.,float(i),0.],distance=-.001,
                       efc_address=i*4,dim=3,force=[4.,0.,0.,0.,0.,0.],
                       frame=frame.tolist(),jacobian_world=jac.tolist(),friction=[1.]*5,
                       margin=0.,solref=[.02,1.],solimp=[.9,.95,.001,.5,2.],
                       tangent_speed=0.) for i in range(2)]
        side=dict(qpos=[0.,0.,.75,1.,0.,0.,0.]+[0.]*29,qvel=[0.]*35,
                  ctrl=[0.]*29,act=[],time=0.,qacc=[0.]*35,qacc_smooth=[0.]*35,
                  finite=True,contacts=contacts,efc_J=J.tolist(),efc_force=lam.tolist(),
                  qfrc_constraint=(J.T@lam).tolist())
        cpu=copy.deepcopy(side);cpu['initial']={k:cpu[k] for k in ('qpos','qvel','ctrl','act','time')}
        cpu['initial']['qacc_warmstart']=[0.]*35
        model=dict(rows=[dict(control_range=[-1.,1.],joint_range=[-1.,1.]) for _ in range(29)],
                   mass=1.,gravity=[0.,0.,-9.81],geom_ids=dict(floor=0,left_foot=1,right_foot=2))
        result=replay_reset_pair(np,cpu,side,model,limits)
        self.assertEqual(result['matched'],2)
        self.assertEqual(result['qacc_max_error'],0.)
        for field in ('efc_J','qfrc_constraint','efc_force'):
            bad=copy.deepcopy(side)
            if field=='efc_J':bad[field][0][0]+=.1
            else:bad[field][0]+=.1
            with self.assertRaises(ValueError):replay_constraint_side(np,bad,limits)
        bad=copy.deepcopy(side);bad['qacc'][0]=10.
        with self.assertRaisesRegex(ValueError,'reset acceleration parity'):
            replay_reset_pair(np,cpu,bad,model,limits)

    def test_reset_acceleration_report_preserves_exact_gate(self):
        import numpy as np
        from .qualification_reader import reset_acceleration_report
        limits=dict(reset_qacc_abs=1.,reset_qacc_rel=.02)
        a=np.zeros(35);b=np.zeros(35)
        b[6]=1.;b[7]=1.1;a[8]=100.;b[8]=103.
        report=reset_acceleration_report(np,dict(qacc=a),dict(qacc=b),limits)
        expected=np.abs(a-b)<=1.+.02*np.maximum(np.abs(a),np.abs(b))
        self.assertEqual(report['failed_dofs'],np.flatnonzero(~expected).tolist())
        self.assertFalse(report['pass_gate'])
        self.assertEqual(report['cpu'],a.tolist())
        self.assertEqual(report['device'],b.tolist())
        self.assertTrue(reset_acceleration_report(np,dict(qacc=a),dict(qacc=a),limits)['pass_gate'])

    def test_reset_acceleration_report_rejects_invalid_input(self):
        import numpy as np
        from .qualification_reader import reset_acceleration_report
        limits=dict(reset_qacc_abs=1.,reset_qacc_rel=.02)
        for a in ([0.]*34,[float('nan')]*35,[float('inf')]*35):
            with self.assertRaises(ValueError):
                reset_acceleration_report(np,dict(qacc=a),dict(qacc=[0.]*35),limits)

    def test_native_r2_evidence_before_numerical_gate(self):
        import ast
        from . import native_qualification as nq
        src=Path(nq.__file__).read_text()
        ast.parse(src)
        for saved,gate in (("artifacts[pair_name]=save_json(out,pair_name,row,cap)","replay_reset_pair(np,cpu,device,model,limits)"),
                           ("pair_name='N2_%02d_pair.json'%i","'N2 Euler parity'"),
                           ("name='N3_%02d_precheck.json'%i","'N3 physical validity'"),
                           ("name='N3_%02d_pair.json'%i","replay_lifecycle_fixture(rec,c['stage'],c['tier'],reward_terms,limits)")):
            self.assertLess(src.index(saved),src.index(gate))
        self.assertNotEqual(nq.OUT,nq.RETIRED_OUT)

    def test_r3_missing_allowance_exact_noncontributing_only(self):
        from .native_qualification import MISSING_HISTORICAL_ALLOWANCE,validate_missing_allowance
        pins={n:dict(disposition='REVIEWED_NO_NEW_SEED',selectors=[],normalized_sha256=None)
              for n in MISSING_HISTORICAL_ALLOWANCE}
        self.assertEqual(len(validate_missing_allowance(pins,{})),35)
        name=next(iter(pins))
        with self.assertRaises(ValueError):validate_missing_allowance(pins,{name:[]})
        pins[name]['selectors']=[['seeds']]
        with self.assertRaises(ValueError):validate_missing_allowance(pins,{})

    def test_r3_scope_rejects_extra_and_unapproved_missing(self):
        from .native_qualification import verify_seed_scope
        pins={'a.json':{},'b.json':{}}
        verify_seed_scope({'b.json'},pins,{'a.json'})
        verify_seed_scope(set(pins),pins,{'a.json'})
        for scope in ({'a.json'},{'b.json','extra.json'},set()):
            with self.assertRaises(ValueError):verify_seed_scope(scope,pins,{'a.json'})

    def test_r3_absent_only_and_restored_source(self):
        from .native_qualification import historical_copies,reviewed_seed_digest
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);q=p/'other';q.mkdir()
            name='a.json'
            self.assertEqual(historical_copies((p,q),name,{name}),[])
            with self.assertRaises(ValueError):historical_copies((p,q),name,set())
            f=q/name;f.write_bytes(b'{}')
            self.assertEqual(historical_copies((p,q),name,{name}),[f])
            self.assertEqual(reviewed_seed_digest(f,2),hashlib.sha256(b'{}').hexdigest())
            f.write_bytes(b'[]')
            self.assertNotEqual(reviewed_seed_digest(f,2),hashlib.sha256(b'{}').hexdigest())

    def test_r3_invalid_file_never_waived(self):
        from .native_qualification import historical_copies
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);f=p/'a.json'
            f.symlink_to(p/'absent')
            with self.assertRaises(ValueError):historical_copies((p,),'a.json',{'a.json'})
            f.unlink();f.mkdir()
            with self.assertRaises(ValueError):historical_copies((p,),'a.json',{'a.json'})

    def test_r3_duplicate_copy_still_visible_for_hash_replay(self):
        from .native_qualification import historical_copies,reviewed_seed_digest
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);q=p/'other';q.mkdir()
            name='a.json';(p/name).write_bytes(b'{}');(q/name).write_bytes(b'[]')
            copies=historical_copies((p,q,p),name,{name})
            self.assertEqual(copies,[p/name,q/name])
            self.assertNotEqual(*(reviewed_seed_digest(f,2) for f in copies))

    def test_text_seed_rows_reject_unknown_and_wrong_count(self):
        import json
        from .native_qualification import verify_text_seed_rows
        doc={'source_provenance':[{'seed':i} for i in range(1,6)],
             'rows':[{'seeds':'1, 2; 3','n_valid_seeds':3} for _ in range(16)]}
        self.assertEqual(verify_text_seed_rows(json.dumps(doc).encode(),set(range(1,6))),16)
        for text,count in [('1,99',2),('1,1',2),('1,2',3),('seed 1',1)]:
            doc['rows'][0]={'seeds':text,'n_valid_seeds':count}
            with self.assertRaises(ValueError):
                verify_text_seed_rows(json.dumps(doc).encode(),set(range(1,6)))

    def test_seed_root_requires_same_git_repository(self):
        import subprocess
        from .native_qualification import bind_seed_root
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for name in ('one','two'):
                subprocess.run(['git','init','-q',str(p/name)],check=True)
            self.assertEqual(bind_seed_root(p/'one',str(p/'one')),p/'one')
            with self.assertRaises(ValueError):bind_seed_root(p/'one',str(p/'two'))

    def test_seed_review_stream_size_and_digest(self):
        from .native_qualification import reviewed_seed_digest
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'old.json';raw=b'{}'
            p.write_bytes(raw)
            self.assertEqual(reviewed_seed_digest(p,len(raw)),hashlib.sha256(raw).hexdigest())
            with self.assertRaises(ValueError):reviewed_seed_digest(p,len(raw)+1)
            with self.assertRaises(ValueError):reviewed_seed_digest(p,128*1024*1024+1)

    def test_seed_source_rejects_symlink_and_escape(self):
        from .native_qualification import seed_source_path
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'raw.json').write_text('{}')
            (p/'link.json').symlink_to(p/'raw.json')
            self.assertEqual(seed_source_path(p,'raw.json'),p/'raw.json')
            for name in ('link.json','../raw.json','missing.json'):
                with self.assertRaises(ValueError):seed_source_path(p,name)

    def test_raw_seed_manifest_explicit_selectors(self):
        from .numerical_proposal import extract_seed_manifest
        self.assertEqual(extract_seed_manifest(b'{"seeds":[2,1],"other":123}',[['seeds']]),b'{"seeds":[1,2]}')
        for raw in (b'{"seeds":[true]}',b'{"seeds":[1],"seeds":[2]}',b'{"other":123}'):
            with self.assertRaises(ValueError):extract_seed_manifest(raw,[['seeds']])

    def test_raw_reward_rejects_bad_scaled_term(self):
        from .qualification_reader import replay_raw_reward
        replay_raw_reward({'x':2.},{'reward/x':-.5},{'x':-.25},{'reward_abs':0.})
        with self.assertRaises(ValueError):
            replay_raw_reward({'x':2.},{'reward/x':.5},{'x':-.25},{'reward_abs':0.})


    def test_literal_config_parser_never_executes(self):
        from .native_qualification import read_default_config
        self.assertEqual(read_default_config('def default_config():\n  return config_dict.create(a=1,b=config_dict.create(x=[2,3]))\n'),
                         dict(a=1,b=dict(x=[2,3])))
        with self.assertRaises(ValueError):
            read_default_config('def default_config():\n  return unsafe()\n')


    def test_native_loader_requires_actual_authority(self):
        from .native_qualification import load_native
        from unittest.mock import patch
        with patch('research.locomotion_foundation.native_qualification.authorize',side_effect=ValueError('held')):
            with self.assertRaisesRegex(ValueError,'held'):
                load_native(Path('/not-a-runtime'),{})


    def test_inventory_origin_nested_namespace_no_import(self):
        import sys
        from unittest.mock import patch
        from .native_qualification import find_module_origin
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pkg=root/'lf0_namespace_fixture'
            nested=pkg/'_src'/'nested'
            nested.mkdir(parents=True)
            (pkg/'__init__.py').write_text('raise RuntimeError("parent imported")')
            leaf=nested/'transform.py'
            leaf.write_text('raise RuntimeError("leaf imported")')
            with patch.object(sys,'path',[tmp,*sys.path]):
                self.assertEqual(find_module_origin('lf0_namespace_fixture._src.nested.transform'),leaf.resolve())
                self.assertIsNone(find_module_origin('lf0_namespace_fixture._src'))
                self.assertIsNone(find_module_origin('lf0_namespace_fixture._src.missing'))
                self.assertIsNone(find_module_origin('lf0_namespace_fixture._src.nested.transform.child'))
                self.assertFalse(any(k.split('.')[0]=='lf0_namespace_fixture' for k in sys.modules))

    def test_inventory_origin_namespace_overlay_precedence(self):
        import sys
        from unittest.mock import patch
        from .native_qualification import find_module_origin
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            for root in (a,b):
                p=Path(root)/'lf0_overlay_fixture'/'nested'
                p.mkdir(parents=True)
                (p/'target.py').write_text('raise RuntimeError("leaf imported")')
            with patch.object(sys,'path',[a,b,*sys.path]):
                self.assertEqual(find_module_origin('lf0_overlay_fixture.nested.target'),
                                 (Path(a)/'lf0_overlay_fixture/nested/target.py').resolve())
                self.assertFalse(any(k.split('.')[0]=='lf0_overlay_fixture' for k in sys.modules))
            # A concrete package later on sys.path wins over preceding
            # namespace-only portions, exactly as Python import resolution.
            pkg=Path(b)/'lf0_overlay_fixture'
            (pkg/'__init__.py').write_text('raise RuntimeError("parent imported")')
            with patch.object(sys,'path',[a,b,*sys.path]):
                self.assertEqual(find_module_origin('lf0_overlay_fixture.nested.target'),
                                 (pkg/'nested/target.py').resolve())
                self.assertFalse(any(k.split('.')[0]=='lf0_overlay_fixture' for k in sys.modules))


    def test_owner_managed_disk_capacity_policy(self):
        from .native_qualification import validate_resources,storage_check
        from unittest.mock import patch
        res=dict(deadline_seconds=10800,sample_interval_seconds=2,
                 gpu_uuid='GPU-1234',gpu_total_mib=12288,gpu_used_mib_exclusive=11673,
                 log_bytes=8,artifact_bytes=8,snapshot_bytes=8,
                 attempt_bytes=None,free_reserve_bytes=None)
        self.assertEqual(validate_resources(res),res)
        for key,value in (('attempt_bytes',16),('free_reserve_bytes',1),
                          ('artifact_bytes',0),('gpu_used_mib_exclusive',12288)):
            with self.assertRaises(ValueError):
                validate_resources(dict(res,**{key:value}))
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            for name in ('a.json','b.json','c.leaf'):
                (out/name).write_bytes(b'12345678')
            # Total exceeds any individual read bound; no disk query is allowed.
            with patch('shutil.disk_usage',side_effect=AssertionError('unexpected disk admission')):
                storage_check(out,res)
            (out/'bad.log').write_bytes(b'123456789')
            with self.assertRaisesRegex(ValueError,'artifact cap'):
                storage_check(out,res)
            (out/'bad.log').unlink()
            (out/'link.json').symlink_to(out/'a.json')
            with self.assertRaisesRegex(ValueError,'unexpected artifact path'):
                storage_check(out,res)


class SolverSearchRecoveryTest(unittest.TestCase):
    def test_cpu_style_search_quadratic_jit_batch(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from .model_binding import cpu_style_alpha
        def search(target):
            def point(a):
                return jp.stack((a,(a-target)**2,2*(a-target),jp.asarray(2.,a.dtype)))
            return cpu_style_alpha(jax,jp,point,1e-8,5,jp.asarray(0.,target.dtype))
        result=jax.jit(jax.vmap(search))(jp.asarray([1.,-2.,.5]))
        np.testing.assert_allclose(np.asarray(result),[1.,-2.,.5],rtol=0,atol=1e-6)

    def test_cpu_style_search_piecewise_friction(self):
        import jax
        import jax.numpy as jp
        from .model_binding import cpu_style_alpha
        # Start on the saturated friction branch; first Newton point
        # crosses the active-set boundary, then reaches the minimum .75.
        def point(a):
            x=a-1.5
            f=jp.where(jp.abs(x)<1.,.5*x*x,jp.abs(x)-.5)
            return jp.stack((a,.5*a*a+f,a+jp.clip(x,-1.,1.),
                             1.+(jp.abs(x)<1.).astype(a.dtype)))
        ans=jax.jit(lambda:cpu_style_alpha(jax,jp,point,1e-8,5,jp.asarray(0.)))()
        self.assertAlmostEqual(float(ans),.75,places=6)

    def test_solver_scope_and_retired_namespaces(self):
        from . import model_binding as mb,native_qualification as nq
        self.assertEqual(mb.SOLVER_BLOB,'6d3d4f212223afeca8a0020f9e9c9c29855cd19b')
        self.assertEqual(mb.CONSTRAINT_BLOB,'e778bcd8e5076aa3a9e49ae9b8f97819d74ea884')
        self.assertEqual(nq.OUT,'m463_runs/lf0_integrated_native_r15')
        self.assertEqual(nq.RETIRED_R14_OUT,'m463_runs/lf0_integrated_native_r14')
        self.assertEqual(nq.RETIRED_R13_OUT,'m463_runs/lf0_integrated_native_r13')
        self.assertEqual(nq.RETIRED_R12_OUT,'m463_runs/lf0_integrated_native_r12')
        self.assertEqual(nq.RETIRED_R11_OUT,'m463_runs/lf0_integrated_native_r11')
        self.assertEqual(nq.RETIRED_R10_OUT,'m463_runs/lf0_integrated_native_r10')
        self.assertEqual(nq.RETIRED_R9_OUT,'m463_runs/lf0_integrated_native_r9')
        self.assertEqual(nq.RETIRED_R8_OUT,'m463_runs/lf0_integrated_native_r8')
        self.assertEqual(nq.RETIRED_R7_OUT,'m463_runs/lf0_integrated_native_r7')
        self.assertEqual(nq.RETIRED_R6_OUT,'m463_runs/lf0_integrated_native_r6')
        self.assertEqual(nq.RETIRED_R5_OUT,'m463_runs/lf0_integrated_native_r5')
        self.assertEqual(nq.RETIRED_R4_OUT,'m463_runs/lf0_integrated_native_r4')
        self.assertEqual(nq.ATTEMPT_NAMESPACES,(
            'm463_runs/lf0_integrated_native',
            'm463_runs/lf0_integrated_native_r2',
            'm463_runs/lf0_integrated_native_r3',
            'm463_runs/lf0_integrated_native_r4',
            'm463_runs/lf0_integrated_native_r5',
            'm463_runs/lf0_integrated_native_r6',
            'm463_runs/lf0_integrated_native_r7',
            'm463_runs/lf0_integrated_native_r8',
            'm463_runs/lf0_integrated_native_r9',
            'm463_runs/lf0_integrated_native_r10',
            'm463_runs/lf0_integrated_native_r11',
            'm463_runs/lf0_integrated_native_r12',
            'm463_runs/lf0_integrated_native_r13',
            'm463_runs/lf0_integrated_native_r14',
            'm463_runs/lf0_integrated_native_r15',
        ))


class GeometryResetRecoveryTest(unittest.TestCase):
    def test_geometry_reset_jit_vmap_root_only(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from types import SimpleNamespace
        from .reset_geometry import align_reset
        model=SimpleNamespace(geom_size=jp.asarray([[1.,1.,1.],[.1,.05,.02],[.1,.05,.02]]))
        def fk(m,d):
            # Synthetic foot center, with a joint-dependent height and fixed flat floor.
            z=d.qpos[2]+d.qpos[7]
            return d.replace(geom_xpos=jp.stack([jp.zeros(3),jp.array([0.,0.,z]),jp.array([0.,0.,z+.01])]),
                             geom_xmat=jp.broadcast_to(jp.eye(3),(3,3,3)))
        def run(scale):
            q=jp.zeros(36).at[2].set(.755).at[3].set(1.).at[7].set(-.75*scale)
            aligned,w=align_reset(jp,fk,model,q,(0,1,2))
            return q,aligned,w['delta_z'],w['before_clearance']
        q,a,d,b=jax.jit(jax.vmap(run))(jp.asarray([.5,1.,1.5]))
        np.testing.assert_array_equal(np.asarray(a)[:,np.r_[0:2,3:36]],np.asarray(q)[:,np.r_[0:2,3:36]])
        np.testing.assert_allclose(np.min(b,axis=1)+d,-.004,rtol=0,atol=1e-6)
        np.testing.assert_allclose(a[:,2]-q[:,2],d,rtol=0,atol=1e-6)

    def test_rotated_box_clearance_all_eight_corners(self):
        import numpy as np
        from itertools import product
        from .reset_geometry import foot_clearances
        rng=np.random.default_rng(408)
        s=np.array([.10,.05,.02])
        for _ in range(128):
            rot,_=np.linalg.qr(rng.normal(size=(3,3)))
            if np.linalg.det(rot)<0:rot[:,0]*=-1
            p=rng.normal(size=3)
            vertices=np.array(list(product((-1,1),repeat=3)))*s
            expected=np.min((vertices@rot.T+p)[:,2])-.1
            self.assertAlmostEqual(float(foot_clearances(np,p,rot,s,.1)),expected,places=12)

    def test_independent_reset_geometry_rejects_tamper(self):
        import numpy as np
        import copy
        from .qualification_reader import replay_reset_geometry
        q=np.zeros(36);q[2]=float(np.float32(.755));q[3]=1.
        aligned=q.copy();aligned[2]+=.026
        scope=dict(mode='LF0_GEOMETRY_ROOT_Z_V1',ids=[0,1,2],foot_sizes=[[.1,.05,.02]]*2,
                   floor_z=0.,target_depth=.004,fk_only=True,root_z_only=True)
        model=dict(reset_geometry=scope,geom_ids=dict(floor=0,left_foot=1,right_foot=2),neutral=q.tolist())
        witness=dict(sampled_qpos=q.tolist(),before_clearance=[-.03,-.029],delta_z=.026,
                     after_clearance=[-.004,-.003],centers=[[0,0,.016],[0,0,.017]],
                     rotations=[np.eye(3).tolist()]*2,load_bw=[.4,.4],valid=True)
        lim=dict(euler_abs=1e-6,reset_max_penetration=.005,reset_min_height=.5,reset_min_load_bw=.05)
        self.assertEqual(replay_reset_geometry(np,witness,aligned,model,lim)['resets'],1)
        for key,value in [('delta_z',.02),('load_bw',[0.,0.]),('valid',False),('centers',[[0,0,.04],[0,0,.017]])]:
            bad=copy.deepcopy(witness);bad[key]=value
            with self.assertRaises(ValueError):replay_reset_geometry(np,bad,aligned,model,lim)
        bad=aligned.copy();bad[7]=.1
        with self.assertRaises(ValueError):replay_reset_geometry(np,witness,bad,model,lim)

    def test_fresh_reset_geometry_exact_lane_coverage(self):
        import numpy as np
        from .qualification_reader import replay_fresh_reset_geometry
        closed=np.array([[True,False],[False,True]])
        rows=[dict(tick=i,lanes=[i],clearance=[-.004],load_bw=[.2],valid=[True],
                   sampled_base_twist=[[0.,.2,0.,0.,0.,0.]],sampled_joint_max=[0.],max_abs_qvel=[0.]) for i in range(2)]
        lim=dict(euler_abs=1e-6,reset_max_penetration=.005,reset_min_load_bw=.05)
        self.assertEqual(replay_fresh_reset_geometry(np,rows,closed,lim),2)
        import copy
        for key,value in [('lanes',[1]),('sampled_base_twist',[[0.]*5]),('sampled_base_twist',[[.51]*6]),('sampled_joint_max',[1e-9]),('max_abs_qvel',[1e-9])]:
            bad=copy.deepcopy(rows);bad[0][key]=value
            with self.assertRaises(ValueError):replay_fresh_reset_geometry(np,bad,closed,lim)
        # Empty reset ticks must be represented, not omitted.
        empty=dict(tick=0,lanes=[],clearance=[],load_bw=[],valid=[],sampled_base_twist=[],sampled_joint_max=[],max_abs_qvel=[])
        self.assertEqual(replay_fresh_reset_geometry(np,[empty],np.zeros((2,1),dtype=bool),lim),0)

    def test_reset_velocity_reader_rejects_tamper(self):
        import numpy as np
        from .qualification_reader import replay_reset_velocity
        v=np.zeros((2,35),dtype=np.float32)
        sampled=v.copy();sampled[:,:6]=.49
        self.assertTrue(replay_reset_velocity(np,{'sampled_qvel':sampled},v))
        for i,x in ((0,.51),(6,.001),(2,float('nan'))):
            bad=sampled.copy();bad[0,i]=x
            with self.assertRaises(ValueError):replay_reset_velocity(np,{'sampled_qvel':bad},v)
        for i in (2,6):
            bad=v.copy();bad[1,i]=1e-9
            with self.assertRaises(ValueError):replay_reset_velocity(np,{'sampled_qvel':sampled},bad)
        with self.assertRaises(ValueError):replay_reset_velocity(np,{'sampled_qvel':sampled[0]},v)

    def test_reset_diagnostic_reader_reconstructs_actual_load(self):
        import copy
        import numpy as np
        from .qualification_reader import replay_reset_diagnostic
        q=np.zeros(36);v=np.zeros(35)
        g=np.array([[8,55],[0,17],[0,31]])
        f=np.array([0.,4.,4.,4.,4.,0.,0.,0.,0.])
        w=dict(sampled_qvel=v.tolist(),load_bw=[.16,0.])
        model=dict(mass=10.,gravity=[0.,0.,-10.],
                   geom_ids=dict(floor=0,left_foot=17,right_foot=31),
                   explicit_contact_pairs=[dict(geom1=int(a),geom2=int(b),dim=d) for (a,b),d in zip(g,(1,3,3))])
        lim=dict(euler_abs=1e-6,force_abs=1e-3,reset_min_load_bw=.05,reset_max_penetration=.005)
        arrays={'.qpos':q,'.qvel':v,'.contact.geom':g,'.contact.dist':np.array([1.,-.004,1.]),
                '.contact.includemargin':np.zeros(3),'.efc_force':f,
                '.efc_type':np.array([5]+[6]*8),'.efc_J':np.zeros((9,35))}
        row=dict(qpos=q.tolist(),qvel=v.tolist(),geometry=w,contact_valid=True,contacts=[
            dict(slot=i,geom=g[i].tolist(),distance=float(arrays['.contact.dist'][i]),margin=0.,
                 address=a,dim=d,normal_velocity=0.,normal_force=force)
            for i,(a,d,force) in enumerate(((0,1,0.),(1,3,16.),(5,3,0.)))])
        self.assertTrue(replay_reset_diagnostic(np,row,arrays,w,model,lim))
        for key,val in [('normal_force',0.),('normal_velocity',.1),('address',2),('geom',[0,31])]:
            bad=copy.deepcopy(row);bad['contacts'][1][key]=val
            with self.assertRaises(ValueError):replay_reset_diagnostic(np,bad,arrays,w,model,lim)
        bad=dict(arrays);bad['.efc_force']=np.zeros(9)
        with self.assertRaises(ValueError):replay_reset_diagnostic(np,row,bad,w,model,lim)

    def test_raw_fresh_reset_record_reconciliation(self):
        from .qualification_reader import replay_raw_fresh_reset_records
        ex=dict(lf0_closed=True,lf0_reset_clearance=-.004,lf0_reset_load=.2,
                lf0_reset_valid=True,lf0_reset_sampled_base_twist=[.1]*6,
                lf0_reset_sampled_joint_max=0.,lf0_reset_max_abs_qvel=0.)
        rows=[dict(lane=0,index=0,extras=ex),dict(lane=1,index=0,extras=dict(ex,lf0_closed=False))]
        rec=dict(tick=0,lanes=[0],clearance=[-.004],load_bw=[.2],valid=[True],
                 sampled_base_twist=[[.1]*6],sampled_joint_max=[0.],max_abs_qvel=[0.])
        self.assertTrue(replay_raw_fresh_reset_records(rows,[rec],2,1))
        for k,v in (('lanes',[1]),('load_bw',[.3]),('sampled_base_twist',[[0.]*6])):
            with self.assertRaises(ValueError):replay_raw_fresh_reset_records(rows,[dict(rec,**{k:v})],2,1)

    def test_reset_failure_evidence_before_gates(self):
        from . import native_qualification as nq,native_binding as nb
        src=Path(nq.__file__).read_text()
        for name,gate in (("diagnostic_name='N3_%02d_start_reset.json'%i","'N3 initial reset geometry'"),
                          ("diagnostic_name='N3_%02d_successor_reset.json'%i","'N3 fresh reset geometry'")):
            self.assertLess(src.index(name),src.index(gate))
        src=Path(nb.__file__).read_text()
        for kind,gate in (("reset_failure('initial'","'invalid initial reset'"),
                          ("reset_failure('fresh'","'invalid fresh reset'")):
            self.assertLess(src.index(kind),src.index(gate))

    def test_reset_projection_single_init_and_preserved_sampling(self):
        from .source_projection import project_geometry_reset
        source='def reset(self,qpos,qvel,assignment,reset_load):\n    data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])\n    info = {\n        "lf0_assignment": assignment,\n    }\n    return data,info\n'
        out=project_geometry_reset(source)
        self.assertEqual(out.count('mjx_env.init('),1)
        self.assertLess(out.index('self._lf0_align_reset(qpos)'),out.index('mjx_env.init('))
        self.assertLess(out.index('mjx_env.init('),out.index('self._lf0_reset_geometry(data'))
        self.assertNotIn('random.',out)
        with self.assertRaises(ValueError):project_geometry_reset(out)


class SpatialForceR7Test(unittest.TestCase):
    def test_spatial_projection_exact_anchor(self):
        from .model_binding import spatial_force_projection
        s='def _decode_pyramid(pyramid,mu,condim):\n    return pyramid[0 : 2 * (condim - 1)].sum()\n'
        old,new=spatial_force_projection(s,'_decode_pyramid')
        self.assertIn('.sum()',old)
        self.assertIn('_lf0_ordered_normal',new)
        with self.assertRaises(ValueError):spatial_force_projection(new,'_decode_pyramid')
        with self.assertRaises(ValueError):spatial_force_projection(s.replace('.sum()','.mean()'),'_decode_pyramid')
        rne=("def rne_postconstraint(m,d):\n"
             "  for dim in set(d.contact.dim):\n"
             "    pass\n"
             "  if True:\n"
             "    cfrc_ext = cfrc_ext.at[cfrc_idx.reshape(-1)].add(\n"
             "        cfrc_contact.reshape((-1, 6))\n"
             "    )\n"
             "  cfrc_int = scan.body_tree(\n"
             "      m,\n"
             "      lambda c, p: p + c if c is not None else p,  # add child to parent\n"
             "      'b',\n"
             "      'b',\n"
             "      cfrc_int,\n"
             "      reverse=True,\n"
             "  )\n")
        _,projected=spatial_force_projection(rne,'rne_postconstraint')
        self.assertIn('_lf0_ordered_body_add',projected)
        self.assertIn('_lf0_ordered_body_tree',projected)
        self.assertIn('sorted(set(d.contact.dim))',projected)
        self.assertNotIn('scan.body_tree',projected)
        with self.assertRaises(ValueError):spatial_force_projection(rne.replace('reverse=True','reverse=False'),'rne_postconstraint')

    def test_spatial_reader_pre_solver_and_tamper(self):
        import numpy as np
        from .qualification_reader import replay_spatial_force
        f=lambda x:np.asarray(x,dtype=np.float32)
        view={'.qpos':f([0,0,0,1,0,0,0]+[0]*29),'.qvel':f([0]),'.ctrl':f([0]),'.time':f(0),
              '.contact.geom':np.array([[0,1]],np.int32),'.efc_type':np.full(4,6,np.int32),
              '.xfrc_applied':f(np.zeros((2,6))),'.contact.pos':f([[0,1,0]]),
              '.contact.frame':f([np.eye(3)]),'.contact.friction':f([[.5,.5,0,0,0]]),
              '.subtree_com':f(np.zeros((2,3))),'.xipos':f(np.zeros((2,3))),
              '.cinert':f(np.zeros((2,10))),'.cvel':f(np.zeros((2,6))),'.cacc':f(np.zeros((2,6))),
              '.efc_force':f([9,9,9,9])}
        endpoint=dict(view);endpoint['.efc_force']=f([1,1,1,1])
        view['.cfrc_ext']=f([[0,0,0,0,0,0],[0,0,-4,4,0,0]])
        view['.cfrc_int']=f([[0,0,4,-4,0,0],[0,0,4,-4,0,0]])
        model=dict(geom_count=2,geom_ids={'floor':0},explicit_contact_pairs=[dict(geom1=0,geom2=1,dim=3)])
        topo=dict(geom_bodyid=[0,1],body_parentid=[0,0],body_rootid=[0,1])
        lim=dict(force_abs=.001,euler_abs=1e-6)
        self.assertEqual(replay_spatial_force(np,endpoint,view,model,topo,lim)['external_max_abs'],0.)
        with self.assertRaises(ValueError):replay_spatial_force(np,view,view,model,topo,lim)
        for key in ('.cfrc_ext','.cfrc_int'):
            bad=dict(view);bad[key]=view[key].copy();bad[key][1,0]+=.1
            with self.assertRaises(ValueError):replay_spatial_force(np,endpoint,bad,model,topo,lim)

    def test_spatial_topology_digest_tamper(self):
        import numpy as np,hashlib
        from .qualification_reader import replay_spatial_topology
        topo=dict(geom_bodyid=[0,1],body_parentid=[0,0],body_rootid=[0,1])
        rows=[]
        for key,val in topo.items():
            x=np.asarray(val,dtype=np.int32)
            rows.append(dict(field=key,shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.tobytes()).hexdigest()))
        self.assertTrue(replay_spatial_topology(np,topo,dict(fields=rows)))
        bad=dict(topo,body_rootid=[0,0])
        with self.assertRaises(ValueError):replay_spatial_topology(np,bad,dict(fields=rows))


class UnilateralR8Test(unittest.TestCase):
    def test_reader_same_state_unloaded_and_tamper(self):
        import copy
        import numpy as np
        from .qualification_reader import replay_slip
        # One unloaded right foot; full actual-view-shaped raw witness.
        q=np.zeros(36);v=np.zeros(35);v[2]=.2;ctrl=np.zeros(29)
        J=np.zeros((1,4,35));J[:,:,2]=1.
        frame=np.array([[[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]])
        w=dict(active=[[False],[True]],proof=[[False],[True]],load=[[0.],[0.]],
               foot_velocity=[[[0.,0.,0.]],[[1.,0.,.2]]],surface_velocity=[[[0.,0.,0.]],[[0.,0.,0.]]],
               normal=[[[0.,0.,1.]],[[0.,0.,1.]]],body_weight=40.,efc_force=[0.]*4,efc_type=[6]*4,efc_address=[0],dim=[3],
               geom=[[0,2]],dist=[-.001],margin=[0.],frame=frame.tolist(),point=[[0.,0.,0.]],
               normal_velocity=[[0.],[.2]],pyramid_J=J.tolist(),pyramid_aref=[[-1.]*4],
               pyramid_residual=[[1.]*4],pyramid_velocity=[[.2]*4],row_mean_velocity=[.2],qpos=q.tolist(),qvel=v.tolist(),
               qacc=np.zeros(35).tolist(),ctrl=ctrl.tolist(),time=.02,
               valid=True,reset_valid=False,contact_state=[0,2],active_count=[0,1],proof_count=[0,1],
               slip=0.,slip_by_foot=[0.,0.],load_bw=[0.,0.],min_normal_velocity=[0.,.2],
               min_row_velocity=[0.,.2],min_residual=[0.,1.])
        physical=dict(contact_geom=w['geom'],contact_dist=w['dist'],contact_margin=w['margin'],
                      qpos=q[7:].tolist(),qvel=v[6:].tolist(),ctrl=ctrl.tolist())
        ex=dict(lf0_contact_detail=w,lf0_physical=physical,lf0_slip_by_foot=[0.,0.],lf0_load_bw=[0.,0.],
                lf0_contact_state=[0,2],lf0_reward_raw={'feet_slip':0.})
        model=dict(geom_count=3,geom_ids={'floor':0,'left_foot':1,'right_foot':2},mass=4.,gravity=[0.,0.,-10.])
        lim=dict(force_abs=.001,contact_tangent=.01,contact_load_bw=.05)
        self.assertEqual(replay_slip(np,ex,model,lim)['contact_state'],[0,2])
        for key,value in (('contact_state',[0,1]),('reset_valid',True),('efc_force',[0.,0.,0.,-1.]),
                          ('pyramid_residual',[[-1.]*4]),('pyramid_aref',[[1.]*4]),
                          ('efc_address',[-1]),('efc_type',[5]*4),('proof',[[False],[False]]),
                          ('normal_velocity',[[0.],[-.2]]),('dist',[-.002])):
            bad=copy.deepcopy(ex);bad['lf0_contact_detail'][key]=value
            with self.assertRaises(ValueError,msg=key):replay_slip(np,bad,model,lim)
        bad=copy.deepcopy(ex);bad['lf0_load_bw']=[0.,.01]
        with self.assertRaises(ValueError):replay_slip(np,bad,model,lim)

    def test_endpoint_diagnostic_uses_view_not_raw_terminal(self):
        import numpy as np
        from types import SimpleNamespace
        from .native_qualification import endpoint_contact_evidence
        info=dict(lf0_contact_detail={'qpos':np.array([1.]),'residual':np.array([np.nan])},
                  lf0_physical={},lf0_load_bw=np.array([0.,0.]),lf0_slip_by_foot=np.array([0.,0.]),
                  lf0_reward_raw={'feet_slip':np.float32(0.)})
        state=SimpleNamespace(info=info,data=SimpleNamespace(qpos=np.array([9.])))
        out=endpoint_contact_evidence(np,state)
        self.assertEqual(out['lf0_contact_detail']['qpos'],[1.])
        self.assertEqual(out['lf0_contact_detail']['residual'],['nan'])


class CollisionResetR9Test(unittest.TestCase):
    def test_capsule_and_box_certificate_geometry(self):
        import numpy as np
        from .reset_geometry import capsule_gap,box_separation,pose_gaps
        from .qualification_reader import independent_self_gaps
        r=np.eye(3);p=np.zeros(3)
        s=np.array([.06,.10,0.]);u=np.array([.05,.025,0.])
        self.assertAlmostEqual(float(capsule_gap(np,p,r,s,np.array([.098644611,0.,0.]),r,u)),-.011355389,places=9)
        self.assertAlmostEqual(float(capsule_gap(np,p,r,s,np.array([.2,0.,0.]),r,u)),.09)
        # Nonparallel interior intersection, and parallel endpoint case.
        t=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
        self.assertAlmostEqual(float(capsule_gap(np,p,r,s,p,t,u)),-.11)
        box=np.array([.09,.03,.008])
        self.assertAlmostEqual(float(box_separation(np,p,r,box,np.array([0.,.08,0.]),r,box)),.02)
        self.assertLess(float(box_separation(np,p,r,box,np.array([0.,.02,0.]),r,box)),0)
        rng=np.random.default_rng(91)
        sizes=np.array([s,u,s,u,box,box])
        for _ in range(64):
            c=rng.uniform(-.3,.3,(6,3))
            rotations=[]
            for i in range(6):
                x,_=np.linalg.qr(rng.normal(size=(3,3)))
                if np.linalg.det(x)<0:x[:,0]*=-1
                rotations.append(x)
            rot=np.array(rotations)
            np.testing.assert_allclose(pose_gaps(np,c,rot,sizes),independent_self_gaps(np,c,rot,sizes),rtol=0,atol=1e-10)

    def test_pose_ladder_jit_vmap_first_feasible_and_fail_closed(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from types import SimpleNamespace
        from .reset_geometry import align_feasible_reset,collision_pose_actual
        size=jp.zeros((7,3),jp.float32).at[1:5].set(jp.asarray([.05,.05,0.])).at[5:].set(jp.asarray([.09,.03,.008]))
        model=SimpleNamespace(geom_size=size)
        neutral=jp.zeros(36,jp.float32).at[2].set(.755).at[3].set(1.).at[7].set(1.)
        scope=dict(ids=[1,2,3,4,5,6],clearance=1e-6)
        def fk(m,d):
            # sampled q[7]=1.5 overlaps; first valid alpha .5 (.12 separation).
            distance=.22-.4*(d.qpos[7]-1.)
            xyz=jp.array([[0.,0.,0.],[0.,0.,.5],[0.,.3,.5],[0.,0.,.5],[distance,0.,.5],
                          [0.,.2,.1],[0.,-.2,.1]],jp.float32)
            # actual FK includes root height translation for all non-world geoms
            xyz=xyz.at[1:,2].add(d.qpos[2]-.755)
            return d.replace(geom_xpos=xyz,geom_xmat=jp.broadcast_to(jp.eye(3,dtype=jp.float32),(7,3,3)))
        def run(v):
            q=neutral.at[7].set(v)
            a,w=align_feasible_reset(jax,jp,fk,model,q,(0,5,6),scope,neutral)
            return a,w,collision_pose_actual(jp,model,fk(model,SimpleNamespacePose(a)),w,scope)
        from .reset_geometry import Pose as P
        SimpleNamespacePose=lambda q:P(qpos=q)
        a,w,actual=jax.jit(jax.vmap(run))(jp.asarray([1.,1.5],jp.float32))
        self.assertEqual(w['pose_index'].tolist(),[0,4])
        self.assertEqual(w['sampled_qpos'][:,7].tolist(),[1.,1.5])
        self.assertEqual(a[:,7].tolist(),[1.,1.25])
        self.assertTrue(bool(jp.all(actual['pose_actual_valid'])))
        np.testing.assert_array_equal(np.asarray(a)[:,[0,1,3,4,5,6]],np.asarray(w['sampled_qpos'])[:,[0,1,3,4,5,6]])
        def blocked(m,d):
            out=fk(m,d)
            return out.replace(geom_xpos=out.geom_xpos.at[4].set(out.geom_xpos[3]))
        _,bad=jax.jit(lambda q:align_feasible_reset(jax,jp,blocked,model,q,(0,5,6),scope,neutral))(neutral)
        self.assertFalse(bool(bad['pose_valid']))
        self.assertEqual(int(bad['pose_index']),8)

    def test_view_quaternion_normalization_not_global_tolerance(self):
        import numpy as np
        from .qualification_reader import replay_view_qpos
        q=np.zeros(36,np.float32);q[3:7]=np.array([.8,.6,0.,0.],np.float32)*np.float32(.9999999)
        b=q.copy();b[3:7]=(q[3:7].astype(np.float64)/np.linalg.norm(q[3:7].astype(np.float64))).astype(np.float32)
        lim=dict(euler_abs=1e-6)
        self.assertTrue(replay_view_qpos(np,q,b,lim))
        for i,value in [(2,1e-8),(7,1e-8),(3,-b[3]),(5,1e-8)]:
            bad=b.copy();bad[i]=value
            with self.assertRaises(ValueError):replay_view_qpos(np,q,bad,lim)

    def test_pose_projection_independent_tamper_and_compact(self):
        import copy
        import numpy as np
        from .qualification_reader import independent_self_gaps,replay_pose_projection,replay_fresh_reset_geometry
        sizes=np.array([[.05,.05,0.]]*4+[[.09,.03,.008]]*2)
        neutral=np.zeros(36);neutral[2]=.755;neutral[3]=1.;neutral[7]=1.
        sampled=neutral.copy();sampled[7]=1.5
        pose=sampled.copy();pose[7]=1.4375
        c=np.array([[0.,0.,.5],[0.,.3,.5],[0.,0.,.5],[.09,0.,.5],[0.,.2,.1],[0.,-.2,.1]])
        rot=np.broadcast_to(np.eye(3),(6,3,3)).copy()
        cs=np.zeros((9,6,3));rs=np.zeros((9,6,3,3));g=np.zeros((9,3))
        cs[0]=c;cs[1]=c;cs[1,3,0]=.12;rs[:2]=rot
        for k in range(2):g[k]=independent_self_gaps(np,cs[k],rs[k],sizes)
        scope=dict(mode='LF0_COLLISION_FREE_LADDER_V1',ids=[8,55,22,71,17,31],pairs=[[8,55],[22,71],[17,31]],
                   alphas=[1.,.875,.75,.625,.5,.375,.25,.125,0.],sizes=sizes.tolist(),clearance=1e-6)
        model=dict(neutral=neutral.tolist(),reset_geometry=dict(collision_pose=scope))
        w=dict(sampled_qpos=sampled,pose_qpos=pose,pose_index=1,pose_valid=True,pose_actual_valid=True,
               pose_gaps=g,pose_centers=cs,pose_rotations=rs,pose_actual_centers=cs[1],pose_actual_rotations=rot,
               pose_actual_gaps=g[1],delta_z=0.)
        lim=dict(euler_abs=1e-6,reset_max_penetration=.005,reset_min_load_bw=.05)
        self.assertTrue(replay_pose_projection(np,w,pose,model,lim))
        for key,value in [('pose_index',0),('pose_actual_gaps',[-.1,.1,.1]),('pose_valid',False),('pose_qpos',sampled)]:
            bad=copy.deepcopy(w);bad[key]=value
            with self.assertRaises(ValueError):replay_pose_projection(np,bad,pose,model,lim)
        row=dict(tick=0,lanes=[0],clearance=[-.004],load_bw=[.2],valid=[True],sampled_base_twist=[[0.]*6],
                 sampled_joint_max=[0.],max_abs_qvel=[0.],sampled_joints=[sampled[7:].tolist()],
                 effective_joints=[pose[7:].tolist()],pose_index=[1],pose_gaps=[g[1].tolist()])
        self.assertEqual(replay_fresh_reset_geometry(np,[row],np.array([[True]]),lim,model),1)
        with self.assertRaises(ValueError):replay_fresh_reset_geometry(np,[dict(row,pose_index=[0])],np.array([[True]]),lim,model)


class TypedLifecycleR10Test(unittest.TestCase):
    @staticmethod
    def _fixture(jp,key,terminal=False):
        from .native_binding import typed_raw_reward
        raw=dict(collision=jp.array(terminal),termination=jp.array(terminal),
                 tracking=jp.float32(.25 if terminal else 0.))
        return dict(info=dict(lf0_reward_raw=typed_raw_reward(jp,raw,raw.keys()),
                              rng=key,step=jp.int32(499 if terminal else 0),
                              contact_valid=jp.array(True)),
                    obs=jp.array([2.,3.] if terminal else [4.,5.],dtype=jp.float32),
                    reward=jp.float32(-1. if terminal else 0.),
                    done=jp.float32(1. if terminal else 0.))

    def test_r10_raw_scalar_canonical_and_exact_values(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from .native_binding import typed_raw_reward
        raw=dict(collision=jp.array(False),termination=jp.array(True),tracking=jp.float32(-.1875))
        out=jax.jit(lambda x:typed_raw_reward(jp,x,raw.keys()))(raw)
        self.assertEqual(set(out),set(raw))
        self.assertTrue(all(v.shape==() and v.dtype==jp.float32 for v in out.values()))
        self.assertEqual(float(out['collision']),0.)
        self.assertEqual(float(out['termination']),1.)
        self.assertEqual(np.asarray(out['tracking']).tobytes(),np.asarray(raw['tracking']).tobytes())
        self.assertEqual(raw['termination'].dtype,jp.bool_)

    def test_r10_reject_unexpected_reward_schema(self):
        import jax.numpy as jp
        from .native_binding import typed_raw_reward
        keys=('collision','tracking')
        for raw in (dict(collision=jp.array(True)),dict(collision=jp.array(True),tracking=jp.array(False)),
                    dict(collision=jp.array([True]),tracking=jp.float32(0)),
                    dict(collision=jp.int32(1),tracking=jp.float32(0)),
                    dict(collision=jp.array(True),tracking=jp.float16(1)),
                    dict(collision=jp.array(True),tracking=jp.float32(0),extra=jp.float32(0))):
            with self.assertRaises(ValueError):typed_raw_reward(jp,raw,keys)

    def test_r10_scalar_boundary_preserves_rng_episode_and_terminal(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from .native_binding import fresh_boundary
        k=jax.random.PRNGKey(123); t=self._fixture(jp,k,True)
        reset=lambda rng:self._fixture(jp,rng)
        fn=jax.jit(lambda d:fresh_boundary(jax,jp,reset,t,k,jp.int32(7),d))
        live,lk,le=fn(jp.array(False)); fresh,fk,fe=fn(jp.array(True))
        expected_key,expected_reset=jax.random.split(k)
        np.testing.assert_array_equal(lk,k);np.testing.assert_array_equal(fk,expected_key)
        np.testing.assert_array_equal(fresh['info']['rng'],expected_reset)
        np.testing.assert_array_equal(live['obs'],t['obs'])
        self.assertEqual((int(le),int(fe)),(7,8))
        self.assertEqual((float(live['reward']),float(fresh['reward'])),(-1.,0.))
        self.assertEqual(float(t['info']['lf0_reward_raw']['termination']),1.)
        self.assertEqual(float(fresh['info']['lf0_reward_raw']['termination']),0.)
        self.assertTrue(bool(fresh['info']['contact_valid']))

    def test_r10_mixed_lanes_lax_map_and_vmap(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from .native_binding import fresh_boundary
        keys=jax.random.split(jax.random.PRNGKey(456),3)
        states=jax.vmap(lambda k:self._fixture(jp,k,True))(keys)
        episodes=jp.array([0,4,9],dtype=jp.int32); closed=jp.array([True,False,True])
        def one(args):
            s,k,e,d=args
            return fresh_boundary(jax,jp,lambda rng:self._fixture(jp,rng),s,k,e,d)
        args=(states,keys,episodes,closed)
        mapped=jax.jit(lambda x:jax.lax.map(one,x))(args)
        vector=jax.jit(jax.vmap(one))(args)
        for a,b in zip(jax.tree_util.tree_leaves(mapped),jax.tree_util.tree_leaves(vector)):
            np.testing.assert_array_equal(a,b)
        s,k,e=mapped
        np.testing.assert_array_equal(e,[1,4,10])
        np.testing.assert_array_equal(s['reward'],[0.,-1.,0.])
        np.testing.assert_array_equal(k[1],keys[1])
        for i in (0,2):
            next_key,reset_key=jax.random.split(keys[i])
            np.testing.assert_array_equal(k[i],next_key)
            np.testing.assert_array_equal(s['info']['rng'][i],reset_key)
        self.assertEqual(s['info']['step'].dtype,jp.int32)
        self.assertEqual(s['info']['rng'].dtype,jp.uint32)
        self.assertEqual(s['info']['contact_valid'].dtype,jp.bool_)

    def test_r10_full_pytree_guard_and_original_cond_failure(self):
        import jax
        import jax.numpy as jp
        from .native_binding import fresh_boundary,assert_lifecycle_schema
        k=jax.random.PRNGKey(1); t=self._fixture(jp,k,True)
        for bad in (dict(t,obs=jp.zeros(3,jp.float32)),dict(t,done=jp.array(True)),dict(t,extra=jp.int32(1))):
            with self.assertRaises(ValueError):assert_lifecycle_schema(jax,jp,t,bad)
        bad=dict(t,info=dict(t['info'],lf0_reward_raw=dict(t['info']['lf0_reward_raw'],termination=jp.array(True))))
        with self.assertRaises(TypeError):
            jax.lax.cond(jp.array(True),lambda _:t,lambda _:bad,operand=None)
        with self.assertRaises(ValueError):
            fresh_boundary(jax,jp,lambda _:bad,t,k,jp.int32(0),jp.array(True))

    def test_r10_reader_numeric_indicators_and_reward_invariance(self):
        import jax.numpy as jp
        import numpy as np
        from .native_binding import typed_raw_reward
        from .qualification_reader import replay_raw_reward
        raw=dict(collision=jp.array(False),termination=jp.array(True),tracking=jp.float32(.25))
        scales=dict(collision=-.1,termination=-1.,tracking=2.)
        # Recomputing a bool*negative scale may change the sign bit of zero.
        # The actual already-computed reward is not recomputed by BoundLF0.
        before={k:float(v*scales[k]) for k,v in raw.items()}
        typed=typed_raw_reward(jp,raw,scales.keys())
        self.assertEqual(before,{k:float(v*scales[k]) for k,v in typed.items()})
        numeric={k:np.asarray(v).tolist() for k,v in typed.items()}
        scaled={'reward/'+k:v*scales[k] for k,v in numeric.items()}
        replay_raw_reward(numeric,scaled,scales,{'reward_abs':0.})
        for x in (True,.5,-1.,float('nan')):
            bad=dict(numeric,termination=x); bad_scaled=dict(scaled,**{'reward/termination':-float(x)})
            with self.assertRaises(ValueError):replay_raw_reward(bad,bad_scaled,scales,{'reward_abs':0.})


class DynamicContactR11Test(unittest.TestCase):
    @staticmethod
    def _historical():
        import json
        root=Path(__file__).resolve().parents[2]
        old=root/'m463_runs'/'lf0_integrated_native_r10'
        raw=(old/'N4_contact_failure.json').read_bytes()
        model=(old/'model.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!='c1a1098a99c68217b1a4bb58c5c938b88e13cb27eee483a8098029e57c854fbf':
            raise ValueError('R10 actual failure pin')
        # Exact old model and the unchanged prospective numerical contract.
        if hashlib.sha256(model).hexdigest()!='281dd3052e8c4374aa765174923814593759f49ce6926fd196d2703f9e9c5c97':
            raise ValueError('R10 model pin')
        c=json.loads((root/'docs/research_rules/LF0_NATIVE_CONTRACT.json').read_bytes())
        return json.loads(raw),json.loads(model),c['limits']

    @staticmethod
    def _project(e):
        import copy
        import numpy as np
        import jax
        import jax.numpy as jp
        from .native_binding import zero_load_contact_proof,classify_foot_contact
        ex=copy.deepcopy(e);w=ex['lf0_contact_detail']
        active=jp.asarray(w['active']);rows=[];types=[]
        for a,d in zip(w['efc_address'],w['dim']):
            ok=0<=a and a+4<=len(w['efc_force']) and d==3
            rows.append(w['efc_force'][a:a+4] if ok else [0.]*4)
            types.append(w['efc_type'][a:a+4] if ok else [0]*4)
        rows=jp.asarray(rows,jp.float32);rr=jp.asarray(w['pyramid_residual'],jp.float32)
        rv=jp.asarray(w['pyramid_velocity'],jp.float32)
        ok=jp.all(jp.asarray(types)==6,axis=-1)&jp.all(jp.isfinite(rows)&(rows>=0),axis=-1)&jp.all(jp.isfinite(rr)&jp.isfinite(rv),axis=-1)
        proof,approach=jax.jit(lambda a,b,c,d,e,f:zero_load_contact_proof(jp,a,b,c,d,e,f))(
            active,ok,rows,rr,jp.asarray(w['row_mean_velocity'],jp.float32),jp.asarray(w['normal_velocity'],jp.float32))
        np.testing.assert_array_equal(proof,w['proof'])
        total=jp.sum(jp.asarray(w['load'],jp.float32),axis=1)
        valid=jp.all(~jp.any(active,axis=1)|(total>0)|jp.all(~active|proof|approach,axis=1))
        state=classify_foot_contact(jp,active,total,proof,approach,valid)
        # Prospective copy only, never change the historical producer verdict.
        w.update(valid=bool(valid),contact_state=np.asarray(state).tolist(),
                 approach_proof=np.asarray(approach).tolist(),approach_count=np.asarray(approach.sum(axis=1)).tolist())
        ex.update(lf0_contact_state=w['contact_state'],lf0_contact_active_count=w['active_count'],
                  lf0_contact_proof_count=w['proof_count'],lf0_contact_approach_count=w['approach_count'])
        return ex

    def test_r11_actual_r10_three_lane_replay(self):
        import numpy as np
        from .qualification_reader import replay_slip,replay_compact_contact
        report,model,limits=self._historical()
        self.assertEqual(report['invalid_lanes'],[0,1,5])
        expected={0:([0,4],[0,2]),1:([0,4],[0,2]),5:([1,4],[2,1])}
        for row in report['detailed_lanes']:
            e=row['endpoint'];self.assertFalse(e['lf0_contact_detail']['valid'])
            ex=self._project(e);w=ex['lf0_contact_detail']
            self.assertEqual((w['contact_state'],w['approach_count']),expected[row['lane']])
            self.assertFalse(w['reset_valid'])
            self.assertEqual(replay_slip(np,ex,model,limits)['contact_state'],w['contact_state'])
            self.assertTrue(replay_compact_contact(w['contact_state'],w['load_bw'],w['active_count'],w['proof_count'],w['approach_count']))
            self.assertEqual(w['load_bw'][1],0.)

    def test_r11_actual_failure_tamper_rejected(self):
        import copy
        import numpy as np
        from .qualification_reader import replay_slip
        report,model,limits=self._historical()
        ex=self._project(report['detailed_lanes'][1]['endpoint'])
        w=ex['lf0_contact_detail'];slot=next(i for i,v in enumerate(w['approach_proof'][1]) if v)
        for case in ('negative_force','negative_residual','missing_proof','wrong_sign','false_support','reset_waiver'):
            bad=copy.deepcopy(ex);x=bad['lf0_contact_detail']
            if case=='negative_force':x['efc_force'][x['efc_address'][slot]]=-1.
            if case=='negative_residual':x['pyramid_residual'][slot][0]=-1.
            if case=='missing_proof':del x['approach_proof']
            if case=='wrong_sign':x['normal_velocity'][1][slot]=1.
            if case=='false_support':x['contact_state']=[0,1]
            if case=='reset_waiver':x['reset_valid']=True
            with self.assertRaises(ValueError,msg=case):replay_slip(np,bad,model,limits)

    def test_r11_zero_weight_and_strict_reset(self):
        import jax
        import jax.numpy as jp
        from .native_binding import zero_load_contact_proof,classify_foot_contact
        from .learning_contract import contact_slip_array
        active=jp.array([[False,False],[True,True]])
        rows=jp.zeros((2,4),jp.float32);rr=jp.ones_like(rows)
        mean=jp.array([.2,-.3],jp.float32)
        vn=jp.array([[0.,0.],[.2,-.3]],jp.float32)
        proof,ap=zero_load_contact_proof(jp,active,jp.ones(2,jp.bool_),rows,rr,mean,vn)
        n=jp.broadcast_to(jp.array([0.,0.,1.],jp.float32),(2,2,3))
        f=jp.stack((jp.ones_like(vn),jp.zeros_like(vn),vn),axis=-1)
        load=jp.zeros((2,2),jp.float32)
        calc=lambda p:contact_slip_array(jp,active,load,f,jp.zeros_like(f),n,jp.array(True),per_foot=True,unloaded_ok=p)
        cost,valid,_=jax.jit(calc)(proof|ap)
        self.assertEqual(float(cost),0.);self.assertTrue(bool(valid))
        self.assertFalse(bool(calc(jp.zeros_like(active))[1]))
        self.assertEqual(classify_foot_contact(jp,active,load.sum(axis=1),proof,ap,valid).tolist(),[0,4])
        for row_mean,residual in ((jp.array([.2,.3],jp.float32),rr),(mean,rr.at[1,0].set(-1.))):
            p,a=zero_load_contact_proof(jp,active,jp.ones(2,jp.bool_),rows,residual,row_mean,vn)
            self.assertFalse(bool(calc(p|a)[1]))

    def test_r11_compact_certificate_false_support_rejected(self):
        from .qualification_reader import replay_compact_contact
        self.assertTrue(replay_compact_contact([1,4],[.15,0.],[4,3],[0,2],[2,1]))
        for args in (([1,1],[.15,0.],[4,3],[0,2],[2,1]),
                     ([1,4],[.15,.1],[4,3],[0,2],[2,1]),
                     ([1,4],[.15,0.],[4,3],[0,2],[2,0]),
                     ([1,2],[.15,0.],[4,3],[0,2],[2,1]),
                     ([1,3],[.15,0.],[4,3],[0,2],[2,1])):
            with self.assertRaises(ValueError):replay_compact_contact(*args)

    def test_r11_physical_attribution_preserves_legacy_count(self):
        import numpy as np
        from .qualification_reader import replay_physical_sample
        report,model,limits=self._historical()
        for row in report['detailed_lanes']:
            sample=dict(row['endpoint']['lf0_physical'])
            sample['self_contact_count']=int(row['lane']==0)
            sample['nonfoot_floor_count']=0
            self.assertEqual(sample['non_foot_floor_contacts'],sample['self_contact_count']+sample['nonfoot_floor_count'])
            replay_physical_sample(np,sample,model,limits)
            sample['self_contact_count']+=1
            with self.assertRaises(ValueError):replay_physical_sample(np,sample,model,limits)


class SupportResetR12Test(unittest.TestCase):
    def test_r12_actual_r11_failure_geometry(self):
        import numpy as np
        from .reset_geometry import support_margin
        from .qualification_reader import independent_support_margin
        import json
        root=Path(__file__).resolve().parents[2]
        old=root/'m463_runs'/'lf0_integrated_native_r11'
        raw=(old/'N5_reset_failure.json').read_bytes()
        model=(old/'model.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),'17aa774b662d638c25cf17920a92fb0e9e24644fe7e4998f98ae484d31155472')
        self.assertEqual(hashlib.sha256(model).hexdigest(),'281dd3052e8c4374aa765174923814593759f49ce6926fd196d2703f9e9c5c97')
        sizes=np.asarray(json.loads(model)['reset_geometry']['foot_sizes'])
        f=json.loads(raw)
        self.assertEqual(len(f['invalid_lanes']),62)
        self.assertEqual(len(f['detailed_lanes']),8)
        for lane in f['detailed_lanes']:
            g=lane['reset']['geometry'];c=np.asarray(g['centers']);r=np.asarray(g['rotations'])
            a=support_margin(np,c,r,sizes);b=independent_support_margin(np,c,r,sizes)
            self.assertAlmostEqual(float(a),b,places=12)
            self.assertLess(a,.001)
        neutral_raw=(old/'N1_00_pair.json').read_bytes()
        self.assertEqual(hashlib.sha256(neutral_raw).hexdigest(),'01eefc1f1d0a2a24578fce9afdab81e978c5498e91cd27870b675e7b21127b3a')
        neutral=json.loads(neutral_raw)['reset_geometry']
        self.assertGreater(support_margin(np,np.asarray(neutral['centers']),np.asarray(neutral['rotations']),sizes),.001001)

    def test_r12_support_first_feasible_jit_vmap(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from types import SimpleNamespace
        from .reset_geometry import align_feasible_reset,collision_pose_actual,Pose
        sizes=jp.array([[1.,1.,1.]]+[[.05,.05,0.]]*4+[[.09,.03,.008]]*2)
        model=SimpleNamespace(geom_size=sizes)
        scope=dict(ids=[1,2,3,4,5,6],clearance=1e-6,support_min_depth=.001)
        neutral=jp.zeros(36).at[2].set(.755).at[3].set(1.)
        def fk(m,d):
            c=jp.array([[0.,0.,0.],[0.,0.,.5],[0.,.3,.5],[0.,0.,.5],[.3,0.,.5],[0.,.2,0.],[0.,-.2,0.]])
            c=c.at[5:,2].set(d.qpos[2]+jp.array([0.,d.qpos[7]]))
            return d.replace(geom_xpos=c,geom_xmat=jp.broadcast_to(jp.eye(3),(7,3,3)))
        def run(gap):
            q=neutral.at[7].set(gap)
            a,w=align_feasible_reset(jax,jp,fk,model,q,(0,5,6),scope,neutral)
            return a,w,collision_pose_actual(jp,model,fk(model,Pose(qpos=a)),w,scope)
        a,w,actual=jax.jit(jax.vmap(run))(jp.array([0.,.006,.012]))
        self.assertEqual(w['pose_index'].tolist(),[0,5,7])
        np.testing.assert_array_equal(w['sampled_qpos'][:,7],[0.,np.float32(.006),np.float32(.012)])
        self.assertTrue(bool(jp.all(actual['pose_actual_valid'])))
        self.assertTrue(bool(jp.all(actual['pose_actual_support_margin']>=.001)))
        self.assertEqual(float(a[0,7]),0.)

    def test_r12_support_reader_rejects_tamper(self):
        import numpy as np
        from .qualification_reader import independent_self_gaps,replay_pose_projection
        sizes=np.array([[.05,.05,0.]]*4+[[.09,.03,.008]]*2)
        q=np.zeros(36);q[2]=.755;q[3]=1.
        c=np.array([[0.,0.,.5],[0.,.3,.5],[0.,0.,.5],[.3,0.,.5],[0.,.2,.004],[0.,-.2,.004]])
        r=np.broadcast_to(np.eye(3),(6,3,3)).copy()
        cs=np.zeros((9,6,3));rs=np.zeros((9,6,3,3));g=np.zeros((9,3));mm=np.zeros(9)
        cs[0]=c;rs[0]=r;g[0]=independent_self_gaps(np,c,r,sizes);mm[0]=.004
        scope=dict(mode='LF0_COLLISION_FREE_LADDER_V1',ids=[8,55,22,71,17,31],pairs=[[8,55],[22,71],[17,31]],
                   alphas=[1.,.875,.75,.625,.5,.375,.25,.125,0.],sizes=sizes.tolist(),clearance=1e-6,
                   support_mode='LF0_BILATERAL_SOLE_DEPTH_V1',support_min_depth=.001)
        model=dict(neutral=q.tolist(),reset_geometry=dict(collision_pose=scope))
        w=dict(sampled_qpos=q,pose_qpos=q,pose_index=0,pose_valid=True,pose_actual_valid=True,pose_gaps=g,
               pose_centers=cs,pose_rotations=rs,pose_actual_centers=c,pose_actual_rotations=r,pose_actual_gaps=g[0],
               delta_z=0.,pose_support_margin=mm,pose_actual_support_margin=.004)
        lim=dict(euler_abs=1e-6,contact_distance=.001)
        self.assertTrue(replay_pose_projection(np,w,q,model,lim))
        for k,v in [('pose_actual_support_margin',.0005),('pose_support_margin',mm+.001),('pose_actual_support_margin',.005)]:
            with self.assertRaises(ValueError):replay_pose_projection(np,dict(w,**{k:v}),q,model,lim)

    def test_r12_actual_initial_batch_load_replay_and_tamper(self):
        import numpy as np
        import json
        from .fullstate import decode_leaf_packet
        from .qualification_reader import replay_initial_reset_loads
        root=Path(__file__).resolve().parents[2];old=root/'m463_runs'/'lf0_integrated_native_r11'
        raw=(old/'N4_initial.leaf').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),'3da043fdd8bf64e71f3d7350c3906abe864a4f1907b2d99c66b040c396dd30c5')
        model_raw=(old/'model.json').read_bytes()
        self.assertEqual(hashlib.sha256(model_raw).hexdigest(),'281dd3052e8c4374aa765174923814593759f49ce6926fd196d2703f9e9c5c97')
        model=json.loads(model_raw);lim=json.loads((root/'docs/research_rules/LF0_NATIVE_CONTRACT.json').read_bytes())['limits']
        _,a=decode_leaf_packet(np,raw);prefix="['environment']['state']"
        args=[a[prefix+'.data.'+k] for k in ('contact.geom','contact.dist','contact.includemargin','efc_force','efc_type')]
        load=a[prefix+".info['lf0_reset_geometry']['load_bw']"]
        self.assertEqual(replay_initial_reset_loads(np,*args,load,model,lim)['resets'],16)
        with self.assertRaises(ValueError):replay_initial_reset_loads(np,*args,np.zeros_like(load),model,lim)
        bad=list(args);bad[3]=np.zeros_like(args[3])
        with self.assertRaises(ValueError):replay_initial_reset_loads(np,*bad,load,model,lim)

    def test_r12_solver_diagnostic_no_false_support(self):
        import numpy as np
        from .qualification_reader import replay_reset_failure_solver
        lim=dict(force_abs=.001,euler_abs=1e-6)
        j=np.zeros((4,35));j[:,2]=1.
        q=np.zeros(35);q[2]=1.
        solver=dict(ctrl=[0.]*29,qacc=q.tolist(),qacc_smooth=q.tolist(),qacc_warmstart=q.tolist(),
                    qfrc_smooth=[0.]*35,qfrc_constraint=[0.]*35,efc_J=j.tolist(),efc_aref=[0.]*4,
                    efc_force=[0.]*4,efc_type=[6]*4)
        c=dict(slot=0,geom=[0,17],distance=-.004,margin=0.,address=0,dim=3,normal_force=0.,normal_velocity=0.)
        row=dict(solver=solver,qvel=[0.]*35,contacts=[c])
        result=replay_reset_failure_solver(np,row,lim)
        self.assertEqual(result['status'],'DIAGNOSTIC_ONLY')
        self.assertEqual(result['active_slots'][0]['normal_force'],0.)
        self.assertEqual(result['active_slots'][0]['min_residual'],1.)
        with self.assertRaises(ValueError):replay_reset_failure_solver(np,dict(row,contacts=[dict(c,normal_force=1.)]),lim)

    def test_r12_compact_support_margin_rejection(self):
        import numpy as np
        from .qualification_reader import replay_fresh_reset_geometry
        q=[0.]*29
        model=dict(neutral=[0.]*7+q,reset_geometry=dict(collision_pose=dict(alphas=[1.,.875,.75,.625,.5,.375,.25,.125,0.],support_min_depth=.001)))
        lim=dict(euler_abs=1e-6,reset_max_penetration=.005,reset_min_load_bw=.05)
        row=dict(tick=0,lanes=[0],clearance=[-.004],load_bw=[.2],valid=[True],sampled_base_twist=[[0.]*6],
                 sampled_joint_max=[0.],max_abs_qvel=[0.],sampled_joints=[q],effective_joints=[q],
                 pose_index=[0],pose_gaps=[[.1,.1,.1]],support_margin=[.002])
        closed=np.array([[True]])
        self.assertEqual(replay_fresh_reset_geometry(np,[row],closed,lim,model),1)
        for value in ([0.],[float('nan')],[]):
            with self.assertRaises(ValueError):replay_fresh_reset_geometry(np,[dict(row,support_margin=value)],closed,lim,model)


class LocalResetBehaviorR13Test(unittest.TestCase):
    @staticmethod
    def _r12_model():
        import json
        root=Path(__file__).resolve().parents[2]
        old=root/'m463_runs'/'lf0_integrated_native_r12'
        raw=(old/'model.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!='14d2dbee24a2d257c84e2d2b35947f09398c29f93ff7535868606f9df8c19058':
            raise ValueError('R12 actual model pin')
        return old,json.loads(raw)

    def test_r13_actual_r12_distribution_and_candidate_bank(self):
        import numpy as np
        import struct,json
        from .qualification_reader import reset_distribution_summary,independent_r13_bank
        old,model=self._r12_model()
        path=old/'N5_initial.leaf';digest=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
        self.assertEqual(digest.hexdigest(),'837be62591e2d9b34331d27178d59461c122f1e2bd4bee3ea24fe50892cb5029')
        a={}
        with path.open('rb') as f:
            self.assertEqual(f.read(9),b'LF0LEAF1\n')
            header=json.loads(f.read(struct.unpack('>Q',f.read(8))[0]))
            for row in header['leaves']:
                keys=('sampled_qpos','pose_qpos','pose_index')
                key=next((k for k in keys if row['path'].endswith("['"+k+"']")),None)
                if key is None:f.seek(row['bytes'],1);continue
                raw=f.read(row['bytes'])
                self.assertEqual(hashlib.sha256(raw).hexdigest(),row['sha256'])
                a[key]=np.frombuffer(raw,dtype=np.dtype(row['dtype'])).reshape(row['shape'])
        q=a['sampled_qpos'][:,7:];p=a['pose_qpos'][:,7:];n=np.asarray(model['neutral'][7:],dtype=np.float32)
        report=reset_distribution_summary(np,q,p,a['pose_index'],n)
        self.assertEqual(report['lanes'],8192);self.assertEqual(report['neutral'],7656)
        self.assertEqual(report['unchanged'],0)
        self.assertAlmostEqual(report['variance_retained'],.001168563574521298,places=10)
        bank=independent_r13_bank(np,q,n)
        self.assertEqual(bank.shape,(8192,9,29))
        np.testing.assert_array_equal(bank[:,0],q)
        np.testing.assert_array_equal(bank[:,1:5,12:],np.broadcast_to(q[:,None,12:],(8192,4,17)))
        np.testing.assert_array_equal(bank[:,8],np.broadcast_to(n,q.shape))
        b=bank[:,1].astype(np.float64)
        ratio=b.var(axis=0).sum()/q.astype(np.float64).var(axis=0).sum()
        self.assertAlmostEqual(ratio,.5982056667584796,places=6)
        self.assertGreater(ratio,report['variance_retained'])
        # Candidate arithmetic only; no inference about native feasibility.

    def test_r13_jax_bank_matches_independent_least_squares(self):
        import numpy as np
        import jax
        import jax.numpy as jp
        from .reset_geometry import r13_candidates,r13_model_scope
        from .qualification_reader import independent_r13_bank,independent_r13_scope
        _,model=self._r12_model();scope=r13_model_scope(np,model)
        independent_r13_scope(np,model,scope)
        n=np.asarray(model['neutral'][7:],dtype=np.float32)
        q=n[None,:]*(1+np.random.default_rng(8).uniform(-.5,.5,(32,29))).astype(np.float32)
        actual=jax.jit(jax.vmap(lambda x:r13_candidates(jp,x,jp.asarray(n))))(jp.asarray(q))
        expected=independent_r13_bank(np,q,n)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-6)
        np.testing.assert_array_equal(np.asarray(actual)[:,1,12:],q[:,12:])
        np.testing.assert_allclose(np.asarray(actual)[:,1,:6],np.asarray(actual)[:,1,6:12],rtol=0,atol=0)
        delta=np.asarray(actual)[:,1]-n
        np.testing.assert_allclose(delta[:,0]+delta[:,3]+delta[:,4],0,rtol=0,atol=1e-6)
        bad=dict(scope,joint_bounds=[[0.,0.]]*29)
        with self.assertRaises(ValueError):independent_r13_scope(np,model,bad)

    def test_r13_local_projection_minimum_deviation_jit_vmap(self):
        import numpy as np
        import jax
        import jax.numpy as jp
        from types import SimpleNamespace
        from .reset_geometry import align_feasible_reset,collision_pose_actual,r13_candidates,Pose,r13_model_scope
        from .qualification_reader import replay_pose_projection
        _,witness=self._r12_model()
        scope=dict(r13_model_scope(np,witness),mode='LF0_COLLISION_FREE_LADDER_V1',
                   ids=[1,2,3,4,5,6],clearance=1e-6,support_min_depth=.001,
                   support_mode='LF0_BILATERAL_SOLE_DEPTH_V1')
        # Synthetic FK with exact geometry, not the G1 kinematics.
        sizes=jp.array([[1.,1.,1.]]+[[.05,.05,0.]]*4+[[.09,.03,.008]]*2)
        model=SimpleNamespace(geom_size=sizes)
        n=jp.asarray(witness['neutral'],dtype=jp.float32)
        def fk(m,d):
            c=jp.array([[0.,0.,0.],[0.,0.,.5],[0.,.3,.5],[0.,0.,.5],[.3,0.,.5],[0.,.2,0.],[0.,-.2,0.]])
            c=c.at[5:,2].set(d.qpos[2]+jp.stack((d.qpos[7],d.qpos[13])))
            return d.replace(geom_xpos=c,geom_xmat=jp.broadcast_to(jp.eye(3),(7,3,3)))
        def run(offset):
            q=n.at[7].add(offset).at[13].add(-offset).at[22].add(.05)
            a,w=align_feasible_reset(jax,jp,fk,model,q,(0,5,6),scope,n)
            return a,w,collision_pose_actual(jp,model,fk(model,Pose(qpos=a)),w,scope)
        a,w,actual=jax.jit(jax.vmap(run))(jp.array([0.,.04,.08]))
        self.assertEqual(w['pose_index'].tolist(),[0,1,1])
        self.assertTrue(bool(jp.all(actual['pose_actual_valid'])))
        np.testing.assert_array_equal(np.asarray(a)[:,19:],np.asarray(w['sampled_qpos'])[:,19:])
        self.assertTrue(bool(jp.all(w['pose_support_margin'][:,1:5]>=.001)))
        self.assertTrue(bool(jp.all(w['pose_gaps'][:,1:]>=1e-6)))

    def test_r13_reader_minimum_deviation_rejects_more_distant_candidate(self):
        import numpy as np
        from .reset_geometry import r13_model_scope
        from .qualification_reader import independent_r13_bank,independent_self_gaps,replay_pose_projection
        _,model=self._r12_model()
        n=np.asarray(model['neutral'],np.float32)
        q=n.copy();q[7]+=.04;q[13]-=.04;q[22]+=.05
        bank=independent_r13_bank(np,q[7:],n[7:])
        sizes=np.array([[.05,.05,0.]]*4+[[.09,.03,.008]]*2)
        c=np.array([[0.,0.,.5],[0.,.3,.5],[0.,0.,.5],[.3,0.,.5],[0.,.2,.004],[0.,-.2,.004]])
        cs=np.broadcast_to(c,(9,6,3)).copy()
        cs[0,5,2]+=.03
        rot=np.broadcast_to(np.eye(3),(9,6,3,3)).copy()
        gaps=np.stack([independent_self_gaps(np,cs[k],rot[k],sizes) for k in range(9)])
        margins=np.array([-.026]+[.004]*8)
        scope=dict(r13_model_scope(np,model),mode='LF0_COLLISION_FREE_LADDER_V1',ids=[8,55,22,71,17,31],
            pairs=[[8,55],[22,71],[17,31]],alphas=[1.,.875,.75,.625,.5,.375,.25,.125,0.],sizes=sizes.tolist(),
            clearance=1e-6,support_mode='LF0_BILATERAL_SOLE_DEPTH_V1',support_min_depth=.001)
        model=dict(model,reset_geometry=dict(collision_pose=scope))
        pose=q.copy();pose[7:]=bank[1]
        w=dict(sampled_qpos=q,pose_qpos=pose,pose_index=1,pose_valid=True,pose_actual_valid=True,
               pose_gaps=gaps,pose_centers=cs,pose_rotations=rot,pose_actual_centers=cs[1],
               pose_actual_rotations=rot[1],pose_actual_gaps=gaps[1],delta_z=0.,
               pose_support_margin=margins,pose_actual_support_margin=.004)
        lim=dict(euler_abs=1e-6,contact_distance=.001)
        self.assertTrue(replay_pose_projection(np,w,pose,model,lim))
        bad=q.copy();bad[7:]=bank[8]
        with self.assertRaises(ValueError):replay_pose_projection(np,dict(w,pose_index=8,pose_qpos=bad),bad,model,lim)

    def test_r13_actual_r12_actor_replay_and_context_failure(self):
        import numpy as np
        import json
        from .fullstate import decode_leaf_packet
        from .qualification_reader import replay_behavior_packet
        old,model=self._r12_model()
        raw=(old/'N4_initial.leaf').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),'6d963b0a0c8d0367ce467a121e4d900f731a1dbedffe9f7cb7bd6b7306c66b26')
        _,weights=decode_leaf_packet(np,raw)
        raw=(old/'N4_rollout.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),'d212f2dea3dc9549ac3865dbaedc00f5546c0ba778eb92f117f8822f6d6d0681')
        rows=json.loads(raw);del raw
        self.assertEqual([(r['lane'],r['index']) for r in rows],[(i,t) for i in range(16) for t in range(32)])
        def arr(seq,tail=()):return np.asarray(seq,dtype=np.float32).reshape((16,32)+tail)
        delivered=arr([r['policy_extras']['log_prob'] for r in rows])
        packet=dict(obs=arr([r['observation']['state'] for r in rows],(103,)),
            raw=arr([r['policy_extras']['raw_action'] for r in rows],(29,)),
            action=arr([r['action'] for r in rows],(29,)),delivered=delivered,
            stacked=delivered.copy(),matched=delivered.copy(),stacked_finite=np.ones((16,32),bool),matched_finite=np.ones((16,32),bool))
        # Context arrays are synthetic copies for regression; R12 stored
        # delivered logp only. Independent reference uses real historical weights.
        lim=dict(logprob_abs=1e-4,action_abs=1e-6)
        report=replay_behavior_packet(np,weights,packet,16,32,lim)
        self.assertTrue(report['pass']);self.assertLess(report['independent']['max_error'],1e-4)
        packet['stacked'][1,2]+=.001
        report=replay_behavior_packet(np,weights,packet,16,32,lim)
        self.assertFalse(report['pass']);self.assertEqual(report['stacked']['first_failures'],[[1,2]])
        self.assertEqual(report['matched']['violations'],0)
        self.assertEqual(report['invalid_flat_ids'],[34])
        packet['stacked'][1,2]=0.;packet['stacked_finite'][1,2]=False
        self.assertFalse(replay_behavior_packet(np,weights,packet,16,32,lim)['pass'])
        packet['matched'][2,3]+=.001
        self.assertEqual(replay_behavior_packet(np,weights,packet,16,32,lim)['matched']['first_failures'],[[2,3]])
        with self.assertRaises(ValueError):replay_behavior_packet(np,weights,dict(packet,raw=packet['raw'][:1]),16,32,lim)

    def test_r13_distribution_empty_and_joint_group_accounting(self):
        import numpy as np
        from .qualification_reader import reset_distribution_summary
        n=np.zeros(29,np.float32)
        q=np.stack((n,n+1))
        p=q.copy();p[:,:12]=0
        a=reset_distribution_summary(np,q,p,np.array([0,4]),n)
        self.assertEqual(a['upper_variance_retained'],1.)
        self.assertEqual(a['lower_variance_retained'],0.)
        self.assertAlmostEqual(a['variance_retained'],17/29)
        empty=reset_distribution_summary(np,np.empty((0,29)),np.empty((0,29)),np.empty(0,np.int32),n)
        self.assertEqual(empty['lanes'],0);self.assertIsNone(empty['variance_retained'])
        with self.assertRaises(ValueError):reset_distribution_summary(np,q,p,np.array([0,9]),n)


class NativeRepresentationR14Test(unittest.TestCase):
    @staticmethod
    def _compiled_fixture():
        """Historical values reconstructed as host model arrays, no native import.

        Exercise real compiled_witness(), rather than JSON-converted rows alone.
        No MuJoCo compilation, forward, integration, or GPU reset.
        """
        import numpy as np
        from types import SimpleNamespace as S
        from .model_binding import compiled_witness
        _,historical=LocalResetBehaviorR13Test._r12_model()
        rows=historical['rows'];names={r['name']:r for r in rows}
        mj=S(mjtJoint=S(mjJNT_FREE=0,mjJNT_HINGE=3),mjtTrn=S(mjTRN_JOINT=0),
             mjtDyn=S(mjDYN_NONE=0),mjtGain=S(mjGAIN_FIXED=0),mjtBias=S(mjBIAS_AFFINE=1),
             mjtDisableBit=S(mjDSBL_ACTUATION=1024,mjDSBL_CLAMPCTRL=128))
        def a(key):return np.asarray([r[key] for r in rows])
        def j(key,root):return np.asarray([root]+[r[key] for r in rows])
        zeros=np.zeros(29,dtype=np.int32);ones=np.ones(29,dtype=bool)
        g=historical['geom_ids'];pairs=historical['explicit_contact_pairs']
        model=S(nq=36,nv=35,nu=29,njnt=30,na=0,
            jnt_type=np.array([0]+[3]*29),jnt_qposadr=j('qpos',0),jnt_dofadr=j('dof',0),
            keyframe=lambda name:S(qpos=np.asarray(historical['neutral'])),
            joint=lambda name:S(id=names[name]['joint']),actuator=lambda name:S(id=names[name]['actuator']),
            actuator_gear=a('gear'),actuator_gainprm=a('gain'),actuator_biasprm=a('bias'),
            actuator_trnid=np.stack((a('joint'),zeros-1),axis=1),actuator_trntype=zeros,
            actuator_dyntype=zeros,actuator_gaintype=zeros,actuator_biastype=zeros+1,
            jnt_limited=np.array([False]+[True]*29),actuator_ctrllimited=ones,
            jnt_actfrcrange=j('joint_force_range',[0.,0.]),jnt_actfrclimited=np.array([False]+[True]*29),
            actuator_forcerange=a('actuator_force_range'),actuator_forcelimited=a('actuator_force_limited'),
            jnt_range=j('joint_range',[0.,0.]),actuator_ctrlrange=a('control_range'),
            dof_damping=np.r_[np.zeros(6),a('damping')],dof_armature=np.r_[np.zeros(6),a('armature')],
            jnt_axis=j('axis',[0.,0.,0.]),geom=lambda name:S(id=g[name]),
            geom_bodyid=np.zeros(historical['geom_count'],dtype=int),body_mass=np.array([historical['mass']]),
            opt=S(disableflags=historical['disableflags'],gravity=historical['gravity'],timestep=historical['timestep']),
            jnt_actgravcomp=np.zeros(30,dtype=bool),npair=len(pairs),ngeom=historical['geom_count'],
            pair_geom1=np.array([p['geom1'] for p in pairs]),pair_geom2=np.array([p['geom2'] for p in pairs]),
            pair_dim=np.array([p['dim'] for p in pairs]),geom_contype=np.array(historical['geom_contype']),
            geom_conaffinity=np.array(historical['geom_conaffinity']))
        return compiled_witness(mj,model),historical

    def test_r14_compiled_witness_runtime_axis_representation(self):
        import numpy as np
        from .reset_geometry import r13_model_scope
        model,historical=self._compiled_fixture()
        self.assertTrue(all(type(r['axis']) is tuple for r in model['rows']))
        self.assertEqual([list(r['axis']) for r in model['rows']],[r['axis'] for r in historical['rows']])
        self.assertEqual(r13_model_scope(np,model),r13_model_scope(np,historical))
        # Reproduce the exact R13 container mismatch on the real producer return.
        self.assertNotEqual([r['axis'] for r in model['rows'][:12]],[r['axis'] for r in historical['rows'][:12]])

    def test_r14_json_roundtrip_scope_identity(self):
        import numpy as np
        import json
        from .reset_geometry import r13_model_scope
        from .qualification_reader import independent_r13_scope
        model,_=self._compiled_fixture()
        persisted=json.loads(json.dumps(model,allow_nan=False))
        a=r13_model_scope(np,model);b=r13_model_scope(np,persisted)
        self.assertEqual(a,b)
        np.testing.assert_array_equal(independent_r13_scope(np,model,a),independent_r13_scope(np,persisted,b))

    def test_r14_independent_binding_exact_addresses(self):
        import numpy as np
        import copy
        from .reset_geometry import r13_model_scope
        from .qualification_reader import independent_r13_scope
        model,_=self._compiled_fixture();scope=r13_model_scope(np,model)
        for index,field,value in ((0,'joint',2),(28,'dof',0),(12,'qpos',7),(4,'actuator',False),
                                  (2,'name','wrong_joint'),(0,'actuator',0.0)):
            with self.subTest(index=index,field=field):
                bad=copy.deepcopy(model);bad['rows'][index][field]=value
                with self.assertRaises(ValueError):r13_model_scope(np,bad)
                with self.assertRaises(ValueError):independent_r13_scope(np,bad,scope)

    def test_r14_malformed_axis_and_domain_fail_closed(self):
        import numpy as np
        import copy
        from .reset_geometry import r13_model_scope
        from .qualification_reader import independent_r13_scope
        model,_=self._compiled_fixture();scope=r13_model_scope(np,model)
        for axis in ((0.,-1.,0.),(0.,1.+1e-8,0.),(0.,1.),(0.,1.,0.,0.),(0.,float('nan'),0.),
                     (0.,float('inf'),0.),('0',1.,0.),(False,1.,0.),((0.,),1.,0.)):
            with self.subTest(axis=axis):
                bad=copy.deepcopy(model);bad['rows'][0]['axis']=axis
                with self.assertRaises(ValueError):r13_model_scope(np,bad)
                with self.assertRaises(ValueError):independent_r13_scope(np,bad,scope)
        for key,value in (('joint_range',(1.,-1.)),('control_range',(float('nan'),1.))):
            bad=copy.deepcopy(model);bad['rows'][0][key]=value
            with self.assertRaises(ValueError):r13_model_scope(np,bad)
            with self.assertRaises(ValueError):independent_r13_scope(np,bad,scope)

    def test_r14_pre_n1_binding_failure_receipt_and_historical_stop(self):
        import numpy as np
        import json
        from .reset_geometry import r13_model_scope,ResetModelBindingError
        from .native_qualification import construct_native_env,exact_json
        root=Path(__file__).resolve().parents[2];old=root/'m463_runs'/'lf0_integrated_native_r13'
        for name,digest in (('worker.log','f4354145760bbe9a1d1ccbe6700c97990f6d60f656838c693d28724632f834f4'),
                            ('operations.jsonl','e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
                            ('attempt_result.json','2cc4ee95e505f64dafcb14ac2e99ed07414850f4b51a3b7f6c42850e097c26db')):
            self.assertEqual(hashlib.sha256((old/name).read_bytes()).hexdigest(),digest)
        self.assertIn('R13 joint axis/address binding',(old/'worker.log').read_text())
        self.assertEqual((old/'operations.jsonl').stat().st_size,0)
        terminal=json.loads((old/'attempt_result.json').read_bytes())
        self.assertEqual(terminal['status'],'STOP');self.assertFalse(terminal['lf1_authorized'])
        self.assertEqual(terminal['authorization']['output'],'m463_runs/lf0_integrated_native_r13')
        model,_=self._compiled_fixture()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model_binding_failure.json'
            self.assertEqual(construct_native_env(lambda config:r13_model_scope(np,config),model,d,65536),r13_model_scope(np,model))
            self.assertFalse(path.exists())
            model['rows'][0]['axis']=(0.,float('nan'),0.)
            with self.assertRaises(ResetModelBindingError):
                construct_native_env(lambda config:r13_model_scope(np,config),model,d,65536)
            receipt=exact_json(path.read_bytes())
            self.assertEqual(receipt['stage'],'PRE_N1');self.assertEqual(receipt['status'],'STOP')
            self.assertEqual(receipt['detail']['index'],0);self.assertEqual(receipt['detail']['expected'],[0.,1.,0.])
            self.assertEqual(receipt['detail']['actual']['container'],'tuple')
            self.assertEqual(receipt['detail']['actual']['values'],[0.,'nan',0.])
            self.assertLessEqual(path.stat().st_size,65536)
            original=path.read_bytes()
            with self.assertRaises(FileExistsError):
                construct_native_env(lambda config:r13_model_scope(np,config),model,d,65536)
            self.assertEqual(path.read_bytes(),original)
