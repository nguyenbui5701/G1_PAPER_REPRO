import unittest
from collections import namedtuple
import numpy as np
from .lf1_r4_candidate import actor_apply,density_reference,project_c1,read_projection,substep_screen,warning_operand

def model():
    return dict(compiled_schema_pass=True,actuator_gravity_compensation=False,neutral=[0.]*36,timestep=.002,rows=[
        dict(joint=i+1,actuator=i,qpos=i+7,dof=i+6,gear=[1.,0.,0.,0.,0.,0.],gain=[75.]+[0.]*9,bias=[0.,-75.]+[0.]*8,
             joint_range=[-.3,.3],control_range=[-.3,.3],joint_force_range=[-10.,10.],actuator_force_limited=False,actuator_force_range=[0.,0.])
        for i in range(29)])

class R4CandidateTest(unittest.TestCase):
    def test_wp5_lane_local_journal_duration(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from .lf1_r4_candidate import WP2OperationJournal
        from .lf1_r4_solver_exit_witness import read_wp2_operations
        pin='b'*64
        options=dict(full_control=True,wp5_lanes=2,c2_held=True,lane_local=True)
        with TemporaryDirectory() as td:
            path=Path(td)
            journal=WP2OperationJournal(path,pin,0,compact=True,**options)
            def op(kind,index,ids):
                journal('BEGIN',kind,index,len(ids),{},lane_ids=ids)
                detail=dict(attempts=len(ids),positive_trials=0) if kind in ('forward','endpoint') else {}
                journal('END',kind,index,len(ids),detail,lane_ids=ids)
            for k in range(10):
                ids=[0,1] if k<=3 else [0]
                op('forward',k,ids)
                if k==3:
                    op('terminal',k,[1])
                    with self.assertRaises(ValueError):
                        journal('BEGIN','euler',k,2,{},lane_ids=[0,1])
                    with self.assertRaises(ValueError):
                        journal('BEGIN','forward',k+1,1,{},lane_ids=[1])
                op('euler',k,[0,1] if k<3 else [0])
            op('endpoint',10,[0,1])
            read=read_wp2_operations(path,pin,0,**options)
            self.assertTrue(read['operation_sequence_complete'])
            self.assertEqual(read['accepted_substeps'],[10,3])
            self.assertEqual(read['terminal_at'],[-1,3])
            self.assertEqual(read['lane_integrations'],13)
            self.assertEqual(read['host_integrations'],10)
            self.assertEqual(read['lane_forwards'],16)
            self.assertEqual(read['endpoint_lane_ids'],[0,1])
            self.assertEqual(journal.accepted_substeps,read['accepted_substeps'])
            self.assertFalse(read['runtime_authorized'])
            with self.assertRaises(ValueError):
                read_wp2_operations(path,pin,0,full_control=True,wp5_lanes=2,c2_held=True)
            with self.assertRaises(ValueError):
                journal('BEGIN','endpoint',11,2,{},lane_ids=[0,1])
        with TemporaryDirectory() as td:
            path=Path(td)
            journal=WP2OperationJournal(path,pin,0,compact=True,**options)
            op('forward',0,[0,1])
            op('terminal',0,[0,1])
            with self.assertRaises(ValueError):
                journal('BEGIN','euler',0,2,{},lane_ids=[0,1])
            journal('BEGIN','endpoint',1,2,{},lane_ids=[0,1])
            pending=read_wp2_operations(path,pin,0,**options)
            self.assertFalse(pending['operation_sequence_complete'])
            self.assertFalse(pending['actual_completion_known'])
            journal('END','endpoint',1,2,dict(attempts=2,positive_trials=0),lane_ids=[0,1])
            read=read_wp2_operations(path,pin,0,**options)
            self.assertTrue(read['operation_sequence_complete'])
            self.assertEqual(read['accepted_substeps'],[0,0])
            self.assertEqual(read['terminal_at'],[0,0])
            self.assertEqual(read['lane_integrations'],0)
            self.assertEqual(read['lane_forwards'],4)

    def test_wp5_grouped_forward_preserves_evidence_shards(self):
        import os
        import sys
        from pathlib import Path
        if 'jax' not in sys.modules and os.environ.get('JAX_PLATFORMS')=='cpu':
            from .lf1_p1_transaction import apply_lf1_nvcc_compat
            apply_lf1_nvcc_compat(Path(__file__).resolve().parents[2])
        import jax
        import jax.numpy as j
        from .lf1_r4_candidate import _WP5CompiledForward
        from types import SimpleNamespace
        self.assertEqual(jax.default_backend(),'cpu')
        State=namedtuple('GroupedProbe','qpos ctrl')
        state=State(j.arange(64*3,dtype=j.float32).reshape(64,3),j.ones((64,3),j.float32))
        provider=_WP5CompiledForward(jax,2.,lambda m,d:d._replace(qpos=d.qpos+m*d.ctrl))
        for count in (2,4,8):
            shards=tuple(state._replace(qpos=state.qpos+j.float32(i*200)) for i in range(count))
            with self.assertRaisesRegex(ValueError,'unqualified compiled executable'):
                provider.grouped_forward(shards,require_cached=True)
            parts,timing=provider.grouped_forward(shards)
            self.assertEqual(timing['execution_lanes'],count*64)
            self.assertEqual(timing['evidence_shard_lanes'],64)
            self.assertFalse(timing['runtime_authorized'])
            self.assertEqual(len(parts),count)
            for src,dst in zip(shards,parts):
                scalar,_=provider(src)
                for x,y in zip(scalar,dst):
                    self.assertEqual(np.asarray(x).tobytes(),np.asarray(y).tobytes())
            _,repeat=provider.grouped_forward(shards,require_cached=True)
            self.assertTrue(repeat['cache_hit'])
        with self.assertRaises(ValueError):
            provider.grouped_forward((state,))
        with self.assertRaises(ValueError):
            provider.grouped_forward((state,state._replace(qpos=state.qpos[:32])))
        with self.assertRaisesRegex(ValueError,'forward width'):
            provider(State(j.zeros((128,3),j.float32),j.zeros((128,3),j.float32)))
        actual=_WP5CompiledForward(jax,SimpleNamespace(nq=36),lambda m,d:d)
        with self.assertRaisesRegex(ValueError,'actual G1 HOLD'):
            actual.grouped_forward((state,state))

    def test_wp5_retained_grouped_schedule_and_journal_prefix(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from . import lf1_r4_candidate as c
        from .lf1_r4_solver_exit_witness import read_wp2_operations
        schedule=c.wp5_grouped_profile_schedule()
        self.assertEqual(len(schedule),30)
        self.assertEqual(sum(w for w,_,_ in schedule),4096)
        for width in (64,128,256,512):
            for rep in (0,1):
                rows=[ids for w,r,ids in schedule if w==width and r==rep]
                self.assertEqual(tuple(i for row in rows for i in row),tuple(range(1,9)))
                self.assertTrue(all(len(row)*64==width for row in rows))
        digest='c'*64
        with TemporaryDirectory() as td:
            slot=Path(td);seal=dict(hardware_profile=dict(schema='LF1_RETAINED_GROUPED_PROFILE_1'))
            auth=dict(hardware_profile=True,optimizer_updates=0,plan_sha256=digest)
            stage=dict(rollout=-1,dispatches={('recovery',11,60)})
            root=slot/'grouped_probe'/'w064_r0'
            def journal(i):
                path=root/('shard_%03d'%i)/'control_00.operations'
                path.mkdir(parents=True)
                return c.WP2OperationJournal(path,digest,0,full_control=True,wp5_lanes=64,
                    compact=True,c2_held=True,lane_local=True)
            first,second=journal(1),journal(2)
            context=(None,None,slot,seal,auth,None,None)
            with patch.object(c,'wp5_live_worker',return_value=context),patch.object(c,'_WP5_ACTIVE_WORKER',(None,context,None,None,stage)):
                with self.assertRaises(ValueError):c._wp5_grouped_profile_reserve((second,))
                c._wp5_grouped_profile_reserve((first,))
                with self.assertRaises(ValueError):c._wp5_grouped_profile_reserve((first,))
                first('BEGIN','forward',0,64,{})
                pending=read_wp2_operations(first.out,digest,0,full_control=True,wp5_lanes=64,c2_held=True,lane_local=True)
                self.assertFalse(pending['actual_completion_known'])
                first('END','forward',0,64,dict(attempts=70,positive_trials=85))
                report=read_wp2_operations(first.out,digest,0,full_control=True,wp5_lanes=64,c2_held=True,lane_local=True)
                self.assertEqual(report['lane_forwards'],64)
                self.assertEqual(report['lane_integrations'],0)
                self.assertFalse(report['operation_sequence_complete'])
                c._wp5_grouped_profile_reserve((second,))
                stage['rollout']=0
                with self.assertRaises(ValueError):c._wp5_grouped_profile_reserve((second,))

    def test_wp5_factored_reference_recovery(self):
        from .lf1_r4_solver_exit_witness import solve_reference,reference_eval
        m=np.eye(35,dtype=np.float64)
        fs=np.linspace(.5,1.,35);jac=np.zeros((96,35),np.float64);jac[0,0]=1.
        aref=np.zeros(96);aref[0]=.25
        d=np.zeros(96);d[0]=5.
        p=dict(m=m,fs=fs,sm=fs.copy(),center=fs.copy(),lambda_min=1.,j=jac,aref=aref,d=d,
            fl=np.zeros(96),fr=np.zeros(96,np.bool_),bilateral=np.zeros(96,np.bool_))
        start=np.full(35,-.5,np.float64);original=start.copy()
        report=solve_reference(p,start,step_cap=24,trial_cap=24,trace_metrics=True,factored_delta=True)
        self.assertEqual(start.tobytes(),original.tobytes())
        self.assertLess(report['gradient_norm'],1e-8)
        self.assertLess(report['evaluation']['objective'],reference_eval(p,start)['objective'])
        self.assertTrue(np.allclose(report['acceleration'],fs,atol=1e-10,rtol=0))
        self.assertFalse(report['runtime_authorized'])

    def test_wp5_exact_vectorized_gate_matches_scalar(self):
        from .lf1_r4_candidate import one_step_viability
        from .lf1_r4_solver_exit_witness import (read_one_step_viability,
            _wp5_exact_dyadic_batch,_wp5_exact_euler_batch,_wp5_exact_force_batch)
        rng=np.random.default_rng(264)
        shape=(64,29)
        q=rng.uniform(-.05,.05,shape).astype(np.float32)
        v=rng.uniform(-.2,.2,shape).astype(np.float32)
        acc=rng.uniform(-2.,2.,shape)
        requested=rng.uniform(-.25,.25,shape).astype(np.float32)
        applied=requested.copy()
        gate=one_step_viability(np,model(),requested,applied,q,v,acc,
            research_carry='M1',research_batch=True)
        report=read_one_step_viability(model(),requested,applied,q,v,acc,gate,
            research_carry='M1',research_batch=True)
        self.assertEqual(report,read_one_step_viability(model(),requested,applied,q,v,acc,gate,
            research_carry='M1',research_batch=True,_scalar_reference=True))
        def row(packet,i):
            return {k:(row(x,i) if isinstance(x,dict) else x[i].copy() if isinstance(x,np.ndarray)
                       and x.ndim and x.shape[0]==64 else x)
                    for k,x in packet.items()}
        for i,actual in enumerate(report['rows']):
            scalar=row(gate,i);scalar.pop('lane_feasible')
            scalar['applied_in_conditional_interval']=bool(gate['lane_feasible'][i])
            expected=read_one_step_viability(model(),requested[i],applied[i],q[i],v[i],acc[i],scalar,
                 research_carry='M1')
            self.assertEqual(actual,expected)
        # A changed bound or force proof must not be silently accepted.
        import copy
        bad=copy.deepcopy(gate);bad['projection']['lower'][3,4]=np.nextafter(
            bad['projection']['lower'][3,4],np.float32(np.inf))
        with self.assertRaises(ValueError):
            read_one_step_viability(model(),requested,applied,q,v,acc,bad,
                research_carry='M1',research_batch=True)
        # Exercise non-reduced denominators, extreme finite values,
        # subnormal mantissas, zeros and signed values against exact ratios.
        values=[rng.normal(size=(4,29)) for _ in range(8)]
        values[0].flat[:5]=[0.,-0.,np.nextafter(0.,1.),np.finfo(float).max,-np.finfo(float).max]
        scale,*ints=_wp5_exact_dyadic_batch(*values)
        for i,vals in enumerate(zip(*(x.flat for x in values))):
            for n,x in zip(ints,vals):
                num,den=float(x).as_integer_ratio()
                self.assertEqual(int(n.flat[i])*den,num*int(scale.flat[i]))
        def scalar(*vals):
            pairs=[float(x).as_integer_ratio() for x in vals]
            d=max(z for _,z in pairs)
            return [d]+[n*(d//z) for n,z in pairs]
        euler=_wp5_exact_euler_batch(*values)
        lo,hi=_wp5_exact_force_batch(*values[:7])
        for i,vals in enumerate(zip(*(x.flat for x in values))):
            d,X,Y,Z,H,V0,V1,Q0,Q1=scalar(*vals)
            ev=Y*d+H*Z;eq=X*d*d+H*ev
            self.assertEqual(bool(euler.flat[i]),V0*d<=ev<=V1*d and Q0*d*d<=eq<=Q1*d*d)
            d,U,G,K,L,R,A,B=scalar(*vals[:7])
            self.assertEqual(bool(lo.flat[i]),(L+G)*d<=K*(U-B))
            self.assertEqual(bool(hi.flat[i]),K*(U-A)<=(R-G)*d)
        with self.assertRaises(ValueError):_wp5_exact_dyadic_batch(np.array([np.inf]))

    def test_wp5_c2_numeric_stop_gate_replay(self):
        from .lf1_r4_candidate import one_step_viability
        from .lf1_r4_solver_exit_witness import _wp5_c2_gate_packet,read_one_step_viability
        q=np.zeros((2,29),np.float32)
        requested=q.copy();applied=q.copy();applied[1,0]=.2
        acc=np.zeros((2,29),np.float64)
        gate=one_step_viability(np,model(),requested,applied,q,q,acc,
            research_carry='M1',research_batch=True)
        wire={k:v for k,v in gate.items() if isinstance(v,np.ndarray)}
        wire['projection']={k:v for k,v in gate['projection'].items() if isinstance(v,np.ndarray)}
        wire['applied_in_conditional_interval']=np.asarray(gate['applied_in_conditional_interval'],np.bool_)
        self.assertEqual(wire['lane_feasible'].tolist(),[True,False])
        restored=_wp5_c2_gate_packet(wire)
        review=read_one_step_viability(model(),requested,applied,q,q,acc,restored,
            research_carry='M1',research_batch=True)
        self.assertEqual([r['applied_in_conditional_interval'] for r in review['rows']],[True,False])
        self.assertFalse(review['runtime_authorized'])
        self.assertNotIn('research_carry',wire)
        with self.assertRaises(ValueError):
            _wp5_c2_gate_packet(dict(wire,applied_in_conditional_interval=np.asarray(0,np.int32)))
        with self.assertRaises(ValueError):
            read_one_step_viability(model(),requested,applied,q,q,acc,
                _wp5_c2_gate_packet(dict(wire,applied_in_conditional_interval=np.asarray(True,np.bool_))),
                research_carry='M1',research_batch=True)

    def _check_wp5_guarded_scan(self,jax,j,c):
        from .native_binding import SUBSTEP_EXCESS_FIELDS

        class Data(namedtuple('ScanData','qpos qvel ctrl qacc qacc_warmstart efc_force qfrc_constraint ticks')):
            __slots__=()
            def replace(self,**kwargs):
                return self._replace(**kwargs)

        witness=dict(model(),reset_geometry=dict(collision_pose=dict(clearance=1e-6)))
        with jax.experimental.enable_x64():
            # Check the actual point-only function used by the scan, including
            # saturated requests and force-boundary rounding. CPU is not GPU evidence.
            _,g,joint,_,force,slo,shi=c.model_arrays(np,witness,device_bounds=True)
            rng=np.random.default_rng(1534070408)
            q0=rng.uniform(-.29,.29,(64,29)).astype(np.float32)
            u0=rng.uniform(-.5,.5,(64,29)).astype(np.float32)
            host=c.project_c1(np,witness,u0,q0,np.zeros_like(q0),q0,q0,archived_target=True)
            constants=tuple(map(j.asarray,(g,joint,force,slo,shi)))
            probe=jax.jit(lambda q,u:c._wp5_scan_point(j,*constants,q,u))
            point=jax.device_get(probe(j.asarray(q0),j.asarray(u0)))
            self.assertTrue(np.all(point['valid']))
            for k,v in (('target','applied'),('lower','lower'),('upper','upper')):
                self.assertEqual(point[k].tobytes(),host[v].tobytes())
            invalid=q0.copy();invalid[0,0]=1.
            self.assertFalse(bool(probe(j.asarray(invalid),j.asarray(u0))['valid'][0]))
            native_model=namedtuple('NativeModel','opt stat')(
                namedtuple('Opt','tolerance')(j.float32(.01)),
                namedtuple('Stat','meaninertia')(j.float32(1.)))
            def forward(m,d):
                valid=~((d.qpos[1]<0)&(d.ticks>=-d.qpos[1]))
                ex=dict(tolerance=m.opt.tolerance,meaninertia=m.stat.meaninertia,
                        gradient_stop=valid,scaled_gradient=j.float32(0.))
                history=dict(termination=j.int32(1),status=j.int32(0),attempts=j.int32(1),
                             history=dict(count=j.array([2,1],j.int32)))
                return d,ex,{},history
            def euler(m,d):
                dt=float(np.float32(.002))
                v=d.qvel+dt*d.qacc
                return d.replace(qpos=d.qpos.at[7:].add(dt*v[6:]),qvel=v,ticks=d.ticks+1)
            def sample(d):
                return dict({k:j.zeros_like(d.ctrl) for k in SUBSTEP_EXCESS_FIELDS},
                            non_foot_floor_contacts=j.int32(0),foot_foot_contact=j.asarray(False))
            def geometry(q):
                return j.stack((q[:,0]+1.,q[:,0]+1.,q[:,0]+1.),axis=-1)
            compiled=c._WP5CompiledForward(jax,native_model,forward,euler=euler)
            scan=compiled.control_scan(witness,sample,lambda d:dict(valid=j.asarray(True)),geometry,lambda q:q)
            q=j.zeros((2,36),j.float32).at[:,3].set(1.)
            v=j.zeros((2,35),j.float32).at[:,6].set(.01)
            u=j.zeros((2,29),j.float32);zeros=j.zeros((2,35),j.float64)
            init=Data(q,v,u,zeros,zeros,j.zeros((2,1),j.float64),zeros,j.zeros(2,j.int32))
            exe=scan.lower(init,u).compile()
            valid=exe(init,u)
            self.assertFalse(bool(valid['aborted']))
            self.assertEqual(valid['raw'].ticks.tolist(),[10,10])
            self.assertEqual(valid['endpoint']['forwards'].tolist(),[1,1])
            self.assertEqual(valid['substeps']['positive_trials'].tolist(),[[3,3]]*10)
            for width in (64,16,8,4,2,1):
                expanded=jax.tree_util.tree_map(lambda a:j.broadcast_to(a[:1],(width,)+a.shape[1:]),init)
                compare=scan(expanded,expanded.ctrl)
                for a,b in zip(jax.tree_util.tree_leaves(valid['raw']),jax.tree_util.tree_leaves(compare['raw'])):
                    self.assertEqual(np.asarray(a[:1]).tobytes(),np.asarray(b[:1]).tobytes())
            for tick in (1,3,9):
                bad=init.replace(qpos=q.at[1,1].set(-tick))
                stopped=exe(bad,u)
                self.assertTrue(bool(stopped['aborted']))
                self.assertEqual(stopped['raw'].ticks.tolist(),[0,0])
                self.assertEqual(stopped['boundary'].ticks.tolist(),[tick,tick])
                self.assertEqual(stopped['substeps']['code'][tick].tolist(),[0,1])
                self.assertEqual(stopped['substeps']['forwards'].tolist(),[[1,1]]*(tick+1)+[[0,0]]*(9-tick))
                self.assertEqual(stopped['substeps']['integrations'].tolist(),[[1,1]]*tick+[[0,0]]*(10-tick))
                self.assertEqual(stopped['endpoint']['forwards'].tolist(),[0,0])
            geometry_stop=exe(init.replace(qpos=q.at[1,0].set(-1.)),u)
            self.assertTrue(bool(geometry_stop['aborted']))
            self.assertEqual(geometry_stop['substeps']['code'][0].tolist(),[0,7])
            self.assertFalse(np.any(geometry_stop['substeps']['integrations']))
            guarded=compiled.control_scan(witness,sample,lambda d:dict(valid=j.asarray(True)),
                geometry,lambda q:q,point_joint_braking=True)
            outward=init.replace(qpos=q.at[1,7].set(.29),qvel=v.at[1,6].set(1.))
            stopped=guarded(outward,u.at[1,0].set(.29))
            self.assertEqual(stopped['substeps']['code'][1].tolist(),[0,7])
            self.assertEqual(stopped['substeps']['forwards'][:2].tolist(),[[1,1],[0,0]])
            self.assertEqual(stopped['substeps']['integrations'][:2].tolist(),[[1,1],[0,0]])
            first=guarded(outward,u.at[1,0].set(.29),j.array([False,True]))
            self.assertEqual(first['substeps']['code'][0].tolist(),[0,7])
            self.assertEqual(first['substeps']['forwards'][0].tolist(),[0,0])
            self.assertEqual(first['substeps']['integrations'][0].tolist(),[0,0])

    def test_wp5_c2_geometry_guard_and_partition(self):
        """Geometry proposal is not acceptance; no padded or inactive solves."""
        import numpy as np
        from . import lf1_r4_candidate as c
        import jax
        import jax.numpy as j
        model=dict(timestep=.002,rows=[dict(gain=[100.]) for _ in range(29)],
            reset_geometry=dict(collision_pose=dict(pairs=[[8,55],[22,71],[17,31]],
                ids=[8,55,22,71,17,31],clearance=1e-6)))
        q=np.zeros((2,36),np.float32);q[:,3]=1.
        q[:,7]=[.0105,.03]
        v=np.zeros((2,35),np.float32);v[0,6]=-1.1
        acc=np.zeros((2,35),np.float64)
        mass=np.broadcast_to(np.eye(35,dtype=np.float64),(2,35,35)).copy()
        u=np.zeros((2,29),np.float32)
        gate=dict(lane_feasible=np.ones(2,np.bool_),projection=dict(applied=u.copy(),
            lower=np.full_like(u,-.5),upper=np.full_like(u,.5)))
        def gap(p):
            return np.stack((np.ones(len(p)),p[:,7],np.ones(len(p))),axis=1)
        result=c.wp5_c2_geometry_viability(np,model,gap,q,v,acc,mass,u,gate)
        self.assertEqual(result['lane_feasible'].tolist(),[False,True])
        self.assertGreater(result['wide_gap'][0,1],0.)
        self.assertLess(result['forecast_gap'][0,1],0.)
        target=result['replacement']
        self.assertGreater(target[0,0],0.)
        self.assertEqual(target[1].tobytes(),u[1].tobytes())
        self.assertEqual(target[0,1:].tobytes(),u[0,1:].tobytes())
        self.assertTrue(np.all(target>=gate['projection']['lower']) and
                        np.all(target<=gate['projection']['upper']))
        # Only the newly evaluated solve can pass; the simple identity-mass
        # fixture has known acceleration response, unlike real contact G1.
        newer=acc.copy();newer[:,6:]=100.*target.astype(np.float64)
        accepted=c.wp5_c2_geometry_viability(np,model,gap,q,v,newer,mass,target,gate)
        self.assertEqual(accepted['lane_feasible'].tolist(),[True,True])
        # A current overlap cannot be repaired by changing target at same q.
        overlap=q.copy();overlap[0,7]=-.001
        bad=c.wp5_c2_geometry_viability(np,model,gap,overlap,v,acc,mass,u,gate)
        self.assertFalse(bad['lane_feasible'][0])
        self.assertEqual(bad['replacement'].tobytes(),u.tobytes())
        # Actual fresh STOP boundary (lane39 joint17): one FP32 ULP
        # outside the last evaluated box; never waive the gate.
        from .lf1_r4_solver_exit_witness import read_wp5_c2_interior_target,read_wp5_c2_coupled_geometry
        old_u=np.zeros((3,29),np.float32)
        bound=np.float32(.155151576)
        old_u[0,17]=np.nextafter(bound,np.float32(np.inf))
        old_u[1,17]=old_u[0,17]
        hi=np.full_like(old_u,.5);hi[:,17]=bound
        lo=np.full_like(old_u,-.5);base=np.minimum(old_u,hi)
        gate_i=dict(lane_feasible=np.array([False,False,True]),projection=dict(lower=lo,upper=hi))
        geo_i=dict(lane_feasible=np.array([True,False,True]),replacement=base)
        interior=c.wp5_c2_interior_target(np,old_u,gate_i,geo_i)
        self.assertEqual(interior.tobytes(),read_wp5_c2_interior_target(old_u,gate_i,geo_i).tobytes())
        self.assertEqual(interior[0,17],np.nextafter(bound,lo[0,17]))
        self.assertEqual(interior[1:].tobytes(),base[1:].tobytes())
        self.assertEqual(interior[0,:17].tobytes(),base[0,:17].tobytes())
        self.assertEqual(interior[0,18:].tobytes(),base[0,18:].tobytes())
        # Lower bound and single representable point also remain strict.
        old_u[0,17]=np.nextafter(lo[0,17],np.float32(-np.inf))
        geo_i['replacement']=np.clip(old_u,lo,hi)
        interior=c.wp5_c2_interior_target(np,old_u,gate_i,geo_i)
        # -0.5 is an FP32 binade boundary: the outward gap is twice
        # the inward gap. Reflect the full excess, not exactly one ULP.
        self.assertEqual(interior[0,17].view(np.uint32),0xbefffffe)
        self.assertEqual(interior[0,17],np.nextafter(
            np.nextafter(lo[0,17],hi[0,17]),hi[0,17]))
        self.assertEqual(interior.tobytes(),
            read_wp5_c2_interior_target(old_u,gate_i,geo_i).tobytes())
        self.assertTrue(np.all(interior>=lo) and np.all(interior<=hi))
        hi[0,17]=lo[0,17]
        geo_i['replacement']=np.clip(old_u,lo,hi)
        self.assertEqual(c.wp5_c2_interior_target(np,old_u,gate_i,geo_i)[0,17],lo[0,17])
        # Both closing pairs need braking while a third target is outside its
        # actuator box. A contact row changes the response of the first pair.
        q=np.zeros((2,36),np.float32);q[:,3]=1.;q[:,7:9]=[[.0105,.0105],[.03,.03]]
        v=np.zeros((2,35),np.float32);v[0,6:8]=-1.1
        u=np.zeros((2,29),np.float32);u[0,2]=np.nextafter(np.float32(.25),np.float32(np.inf))
        lo=np.full_like(u,-.5);hi=np.full_like(u,.5);hi[0,2]=.25
        hi[:,3]=lo[:,3]=0.;u[1,3]=np.float32(-0.)
        g=dict(lane_feasible=np.array([False,True]),projection=dict(applied=np.clip(u,lo,hi),lower=lo,upper=hi,
            reach_within_joint=np.ones_like(u,np.bool_)))
        def two_gaps(p):
            return np.stack((p[:,7],p[:,8],np.ones(len(p))),axis=1)
        jac=np.zeros((2,96,35),np.float64);jac[0,0,6]=1.
        stiffness=np.zeros((2,96),np.float64);stiffness[0,0]=.25
        active=stiffness>0
        obs=dict(qpos=q,qvel=v,mass=mass,trace=dict(ctrl=u,qacc=acc,efc_J=jac),
                 solver=dict(exit=dict(efc_D=stiffness,active=active)))
        measured=c.wp5_c2_geometry_viability(np,model,two_gaps,q,v,acc,mass,u,g,
                                              constraint=(jac,stiffness,active))
        ref=read_wp5_c2_coupled_geometry(model,two_gaps,obs,g)
        self.assertEqual({k:x.tobytes() for k,x in measured.items()},{k:x.tobytes() for k,x in ref.items()})
        serial=c.wp5_c2_geometry_viability(np,model,two_gaps,q,v,acc,mass,u,g,
            constraint=(jac,stiffness,active),_serial_geometry_reference=True)
        self.assertEqual({k:x.tobytes() for k,x in measured.items()},{k:x.tobytes() for k,x in serial.items()})
        # Multiple simultaneously risky lanes exercise the grouped FD pose inventory.
        def duplicate(x):return np.repeat(x[:1],9,axis=0)
        multi_gate=dict(lane_feasible=duplicate(g['lane_feasible']),
            projection={k:duplicate(x) for k,x in g['projection'].items()})
        operands=(np,model,two_gaps,*(duplicate(x) for x in (q,v,acc,mass,u)),multi_gate)
        constraints=tuple(duplicate(x) for x in (jac,stiffness,active))
        batched=c.wp5_c2_geometry_viability(*operands,constraint=constraints)
        scalar=c.wp5_c2_geometry_viability(*operands,constraint=constraints,_serial_geometry_reference=True)
        self.assertEqual({k:x.tobytes() for k,x in batched.items()},{k:x.tobytes() for k,x in scalar.items()})
        # Preserve the FP64 excursion from the fresh tick-3 rounding case.
        # A diagonal response isolates joint 15 from unrelated G1 operands.
        q_round=np.zeros((1,36),np.float32);q_round[0,3]=1
        v_round=np.zeros((1,35),np.float32)
        a_round=np.zeros((1,35),np.float64)
        u_round=np.zeros((1,29),np.float32)
        lo_round=u_round.copy();hi_round=u_round.copy()
        q_round[0,22]=0.017959846183657646
        v_round[0,21]=-2.6618361473083496
        a_round[0,21]=257.1192751858888
        u_round[0,15]=0.35129299759864807
        lo_round[0,15]=-0.29999998211860657
        hi_round[0,15]=0.34699779748916626
        dt=float(np.float32(model['timestep']))
        wide=float(q_round[0,22])+dt*(float(v_round[0,21])+dt*a_round[0,21])
        response=(0.0008042780265167925-wide)/(float(lo_round[0,15])-float(u_round[0,15]))
        mass_round=np.eye(35,dtype=np.float64)[None]
        mass_round[0,21,21]=dt*dt*100/response
        jac_round=np.zeros((1,96,35),np.float64)
        stiffness_round=np.zeros((1,96),np.float64)
        active_round=stiffness_round>0
        gate_round=dict(lane_feasible=np.array([False]),projection=dict(
            lower=lo_round,upper=hi_round,applied=np.clip(u_round,lo_round,hi_round),
            reach_within_joint=np.ones_like(u_round,np.bool_)))
        obs_round=dict(qpos=q_round,qvel=v_round,mass=mass_round,
            trace=dict(ctrl=u_round,qacc=a_round,efc_J=jac_round),
            solver=dict(exit=dict(efc_D=stiffness_round,active=active_round)))
        def clear_pairs(p):
            return np.ones((len(p),3),np.float64)
        rounded=read_wp5_c2_coupled_geometry(model,clear_pairs,obs_round,gate_round)
        self.assertEqual(rounded['replacement'][0,15],np.float32(0.3341373801231384))
        # Exact per-substep producer reuse; the independent reference is
        # unchanged and receives no cache. Different targets still re-solve.
        pose_cache={};pose_counts=[]
        def counted_gaps(p):
            pose_counts.append(len(p))
            return two_gaps(p)
        for _ in range(2):
            cached=c.wp5_c2_geometry_viability(np,model,counted_gaps,q,v,acc,mass,u,g,
                constraint=(jac,stiffness,active),pose_cache=pose_cache)
            self.assertEqual({k:x.tobytes() for k,x in cached.items()},
                             {k:x.tobytes() for k,x in ref.items()})
            if _==0:before=sum(pose_counts)
        self.assertGreater(before,0)
        self.assertEqual(sum(pose_counts),before)
        self.assertLessEqual(len(pose_cache),1024)
        changed=q.copy();changed[1,7]=np.nextafter(changed[1,7],np.float32(np.inf))
        changed_plain=c.wp5_c2_geometry_viability(np,model,two_gaps,changed,v,acc,mass,u,g,
            constraint=(jac,stiffness,active))
        changed_cached=c.wp5_c2_geometry_viability(np,model,counted_gaps,changed,v,acc,mass,u,g,
            constraint=(jac,stiffness,active),pose_cache=pose_cache)
        self.assertEqual({k:x.tobytes() for k,x in changed_plain.items()},
                         {k:x.tobytes() for k,x in changed_cached.items()})
        self.assertGreater(sum(pose_counts),before)
        with self.assertRaisesRegex(ValueError,'geometry oracle'):
            c.wp5_c2_geometry_viability(np,model,lambda p:np.full((len(p),3),np.nan),
                q,v,acc,mass,u,g,constraint=(jac,stiffness,active),pose_cache={})
        with self.assertRaisesRegex(ValueError,'pose cache scope'):
            c.wp5_c2_geometry_viability(np,model,two_gaps,q,v,acc,mass,u,g,pose_cache={})
        applied=measured['replacement']
        self.assertFalse(measured['lane_feasible'][0])
        self.assertGreater(applied[0,0],applied[0,1])
        self.assertGreater(applied[0,1],0.)
        self.assertLessEqual(applied[0,2],np.array(0x3e7ffffe,np.uint32).view(np.float32))
        self.assertEqual(applied[0,3],0.)
        self.assertEqual(applied[1].tobytes(),u[1].tobytes())
        # Held minimum intervention: a force-only lane has adequate
        # current/next/forecast gaps. No geometric derivative on that
        # lane; the proposal is NOT yet evaluated or accepted.
        quiet=np.zeros_like(v)
        force_obs=dict(obs,qvel=quiet)
        counts=[]
        def force_gap(p):
            counts.append(len(p))
            return two_gaps(p)
        minimal=c.wp5_c2_geometry_viability(np,model,force_gap,q,quiet,acc,mass,u,g,
            constraint=(jac,stiffness,active),force_only_first=True)
        independent=read_wp5_c2_coupled_geometry(model,two_gaps,force_obs,g,force_only_first=True)
        self.assertEqual({k:x.tobytes() for k,x in minimal.items()},
                         {k:x.tobytes() for k,x in independent.items()})
        self.assertEqual(counts,[6])
        self.assertEqual(minimal['lane_feasible'].tolist(),[True,True])
        self.assertFalse(g['lane_feasible'][0])
        self.assertEqual(np.count_nonzero(minimal['replacement'][0]!=u[0]),1)
        self.assertEqual(minimal['replacement'][1].tobytes(),u[1].tobytes())
        self.assertLess(minimal['replacement'][0,2],hi[0,2])
        # For geometry-risk lanes the full correction and unchanged gate
        # remain in force; the held switch is not a blanket C2 bypass.
        risky=c.wp5_c2_geometry_viability(np,model,two_gaps,q,v,acc,mass,u,g,
            constraint=(jac,stiffness,active),force_only_first=True)
        self.assertEqual({k:x.tobytes() for k,x in risky.items()},
                         {k:x.tobytes() for k,x in measured.items()})
        with self.assertRaisesRegex(ValueError,'force-only proposal scope'):
            c.wp5_c2_geometry_viability(np,model,two_gaps,q,v,acc,mass,u,g,force_only_first=True)
        # Predecessor failure mode: the original projection can pass the
        # forecast while repeatedly decreasing clearance. Use a diagonal
        # toy response with enough authority to arrest the closing pair.
        q2=q.copy();q2[:,7:9]=[[.001,.03],[.03,.03]]
        v2=np.zeros_like(v);v2[0,6]=-.15
        u2=np.zeros_like(u);u2[1,3]=np.float32(-0.)
        m2=mass*.1
        j2=np.zeros_like(jac);d2=np.zeros_like(stiffness);a2=d2>0
        g2=dict(lane_feasible=np.ones(2,np.bool_),projection=dict(
            applied=u2.copy(),lower=np.full_like(u2,-.5),upper=np.full_like(u2,.5),
            reach_within_joint=np.ones_like(u2,np.bool_)))
        ob2=dict(qpos=q2,qvel=v2,mass=m2,trace=dict(ctrl=u2,qacc=acc,efc_J=j2),
                 solver=dict(exit=dict(efc_D=d2,active=a2)))
        original=c.wp5_c2_geometry_viability(np,model,two_gaps,q2,v2,acc,m2,u2,g2,
            constraint=(j2,d2,a2),force_only_first=True)
        recover=c.wp5_c2_geometry_viability(np,model,two_gaps,q2,v2,acc,m2,u2,g2,
            constraint=(j2,d2,a2),force_only_first=True,recover_closing_gap=True)
        cold=read_wp5_c2_coupled_geometry(model,two_gaps,ob2,g2,
            force_only_first=True,recover_closing_gap=True)
        self.assertEqual({k:x.tobytes() for k,x in recover.items()},
                         {k:x.tobytes() for k,x in cold.items()})
        for k in ('current_gap','wide_gap','carry_gap','forecast_gap','lane_feasible'):
            self.assertEqual(recover[k].tobytes(),original[k].tobytes())
        self.assertFalse(recover['lane_feasible'][0])
        self.assertGreater(recover['replacement'][0,0],original['replacement'][0,0])
        self.assertEqual(recover['replacement'][0,1:].tobytes(),u2[0,1:].tobytes())
        self.assertEqual(recover['replacement'][1].tobytes(),u2[1].tobytes())
        finite_reserve=dict(force_only_first=True,recover_closing_gap=True,closing_gap_steps=6)
        moderate=c.wp5_c2_geometry_viability(np,model,two_gaps,q2,v2,acc,m2,u2,g2,
            constraint=(j2,d2,a2),**finite_reserve)
        cold=read_wp5_c2_coupled_geometry(model,two_gaps,ob2,g2,**finite_reserve)
        self.assertEqual({k:x.tobytes() for k,x in moderate.items()},
                         {k:x.tobytes() for k,x in cold.items()})
        self.assertGreater(moderate['replacement'][0,0],original['replacement'][0,0])
        self.assertLess(moderate['replacement'][0,0],recover['replacement'][0,0])
        self.assertEqual(moderate['replacement'][1:].tobytes(),u2[1:].tobytes())
        self.assertEqual(moderate['lane_feasible'].tobytes(),original['lane_feasible'].tobytes())
        finite_reserve['closing_gap_steps']=11
        stronger=c.wp5_c2_geometry_viability(np,model,two_gaps,q2,v2,acc,m2,u2,g2,
            constraint=(j2,d2,a2),**finite_reserve)
        cold=read_wp5_c2_coupled_geometry(model,two_gaps,ob2,g2,**finite_reserve)
        self.assertEqual(stronger['replacement'].tobytes(),cold['replacement'].tobytes())
        self.assertGreater(stronger['replacement'][0,0],moderate['replacement'][0,0])
        self.assertLess(stronger['replacement'][0,0],recover['replacement'][0,0])
        self.assertEqual(stronger['lane_feasible'].tobytes(),original['lane_feasible'].tobytes())
        toy_acc=acc.copy();toy_acc[:,6:]=1000.*recover['replacement'].astype(np.float64)
        evaluated=c.wp5_c2_geometry_viability(np,model,two_gaps,q2,v2,toy_acc,m2,
            recover['replacement'],g2,constraint=(j2,d2,a2))
        self.assertTrue(evaluated['lane_feasible'].all())
        self.assertGreaterEqual(min(evaluated['wide_gap'][0,0],evaluated['carry_gap'][0,0]),
                                evaluated['current_gap'][0,0]-1e-9)
        with self.assertRaisesRegex(ValueError,'closing-gap recovery scope'):
            c.wp5_c2_geometry_viability(np,model,two_gaps,q2,v2,acc,m2,u2,g2,
                constraint=(j2,d2,a2),recover_closing_gap=True)
        active[0,0]=False
        tampered=read_wp5_c2_coupled_geometry(model,two_gaps,obs,g)
        self.assertNotEqual(tampered['replacement'][0,0],applied[0,0])
        self.assertEqual(c.wp5_c2_forward_widths(17),(16,1))
        self.assertEqual(c.wp5_c2_forward_widths(63),(16,16,16,8,4,2,1))
        self.assertEqual(c.wp5_c2_forward_widths(64),(64,))
        for n in range(1,65):
            widths=c.wp5_c2_forward_widths(n)
            self.assertEqual(sum(widths),n)
            self.assertTrue(set(widths)<={64,16,8,4,2,1} and len(widths)<=7)
        with self.assertRaises(ValueError):c.wp5_c2_forward_widths(0)
        self._check_wp5_guarded_scan(jax,j,c)
        x=j.arange(64*3,dtype=j.float32).reshape(64,3)
        ids=j.asarray([0,2,3,5,8,9,10,12,14,16,19,23,28,32,35,40,63],j.int32)
        selected=x[ids]
        f=jax.vmap(lambda row:dict(value=row*2+1,bits=row.astype(j.int32)))
        expected=f(selected);parts=[];offset=0
        for n in c.wp5_c2_forward_widths(len(ids)):
            parts.append(f(selected[offset:offset+n]));offset+=n
        got=jax.tree_util.tree_map(lambda *xs:j.concatenate(xs,axis=0),*parts)
        for k in expected:self.assertEqual(np.asarray(expected[k]).tobytes(),np.asarray(got[k]).tobytes())

        # The actual STOP had cinert exact, CRB body 16 unequal: these
        # three FP64 operands are from retained lane 16, component 0.
        from .model_binding import ordered_body_tree,spatial_force_projection
        from .lf1_r4_solver_exit_witness import wp5_c2_crb_reference
        parents=[0,0,1,2,3,4,5,6,1,8,9,10,11,12,1,14,15,16,17,18,19,20,21,22,16,24,25,26,27,28,29]
        cinert=np.zeros((64,31,10),np.float64)
        cinert[:,16,0]=.8943575712914273
        cinert[:,17,0]=.2630562239334712
        cinert[:,24,0]=.24874065000642143
        self.assertNotEqual((cinert[0,16,0]+cinert[0,17,0])+cinert[0,24,0],
                            (cinert[0,16,0]+cinert[0,24,0])+cinert[0,17,0])
        expected_crb=cinert.copy()
        for child in range(30,0,-1):
            expected_crb[:,parents[child],:]+=expected_crb[:,child,:]
        expected_crb[:,0,:]=0.
        with jax.experimental.enable_x64():
            tree=jax.jit(jax.vmap(lambda x:ordered_body_tree(jax,j,x,j.asarray(parents,j.int32),
                                                          components=10).at[0].set(0.)))
            for width in (64,16,8,4,2,1):
                x=j.asarray(cinert[:width]);exe=tree.lower(x).compile()
                first,second=(np.asarray(exe(x)) for _ in range(2))
                self.assertEqual(first.tobytes(),second.tobytes())
                self.assertEqual(first.tobytes(),expected_crb[:width].tobytes())
            # Original 6D spatial-force reduction remains the default.
            raw=j.asarray(cinert[0,:,:6])
            six=np.asarray(ordered_body_tree(jax,j,raw,j.asarray(parents,j.int32)))
            ref=cinert[0,:,:6].copy()
            for child in range(30,0,-1):ref[parents[child]]+=ref[child]
            self.assertEqual(six.tobytes(),ref.tobytes())
            with self.assertRaisesRegex(ValueError,'spatial tree schema'):
                ordered_body_tree(jax,j,raw,j.asarray(parents,j.int32),components=10)
        wrong=expected_crb.copy();wrong[16,16,0]=np.nextafter(wrong[16,16,0],np.inf)
        checked=wp5_c2_crb_reference(np,cinert,wrong,parents,list(range(64)))
        self.assertFalse(checked['exact'])
        self.assertEqual(checked['mismatched_lanes'],[16])
        self.assertEqual(checked['mismatched_bodies'],[16])
        # Exact source-anchor regression; mass construction and world row
        # handling are not part of the replacement.
        original="""def crb(m, d):
  def crb_fn(crb_child, crb_body):
    if crb_child is not None:
      crb_body += crb_child
    return crb_body

  crb_body = scan.body_tree(m, crb_fn, 'b', 'b', d.cinert, reverse=True)
  crb_body = crb_body.at[0].set(0.0)
  return d.replace(crb=crb_body)
"""
        old,projected=spatial_force_projection(original,'crb')
        self.assertNotIn('scan.body_tree',projected)
        self.assertIn('components=10',projected)
        self.assertEqual(old[old.index('  crb_body = crb_body.at'):],
                         projected[projected.index('  crb_body = crb_body.at'):])
        with self.assertRaisesRegex(ValueError,'spatial source anchor'):
            spatial_force_projection(original.replace('reverse=True','reverse=False'),'crb')

        # Ordered COM and RNE reuse the same tree; test the new dimensions
        # on branching topology, preserving separate FP32 and FP64 dtypes.
        with jax.experimental.enable_x64():
            for components,dtype in ((1,np.float32),(3,np.float32),(6,np.float64)):
                operand=np.zeros((64,31,components),dtype)
                operand[:,16,:]=1.
                operand[:,17,:]=np.finfo(dtype).eps/2
                operand[:,24,:]=np.finfo(dtype).eps/2
                reference=operand.copy()
                for child in range(30,0,-1):
                    reference[:,parents[child],:]+=reference[:,child,:]
                reducer=jax.jit(jax.vmap(lambda v:ordered_body_tree(jax,j,v,j.asarray(parents,j.int32),
                                                                  components=components)))
                for width in (64,16,8,4,2,1):
                    part=j.asarray(operand[:width]);executable=reducer.lower(part).compile()
                    first,second=(np.asarray(executable(part)) for _ in range(2))
                    self.assertEqual(first.dtype,dtype)
                    self.assertEqual(first.tobytes(),second.tobytes())
                    self.assertEqual(first.tobytes(),reference[:width].tobytes())
        # Verify actual pinned upstream functions, not another cloned provider.
        # Source lookup only; no environment/model creation in CPU regression.
        import importlib.util
        spec=importlib.util.find_spec('mujoco.mjx._src.smooth')
        self.assertIsNotNone(spec)
        from pathlib import Path
        smooth_source=Path(spec.origin).read_text()
        for name,anchor in (('com_pos','  pos, mass = scan.body_tree('),
                            ('rne','  cfrc = scan.body_tree(m, cfrc_fn,')):
            before,after=spatial_force_projection(smooth_source,name)
            self.assertIn(anchor,before);self.assertNotIn(anchor,after)
            self.assertIn('_lf0_ordered_body_tree',after)
            self.assertEqual(before[before.index('  cond ='):] if name=='com_pos' else before[before.index('  qfrc_bias ='):],
                             after[after.index('  cond ='):] if name=='com_pos' else after[after.index('  qfrc_bias ='):])
            with self.assertRaisesRegex(ValueError,'spatial source anchor'):
                spatial_force_projection(smooth_source.replace(anchor,anchor.replace('scan.body_tree','other.body_tree'),1),name)

        # Dense factorization must preserve the upper qLD ABI and be
        # batch-invariant, including width1, with independent residuals.
        from .model_binding import ordered_dense_factor,ordered_dense_solve
        from .lf1_r4_solver_exit_witness import wp5_c2_dense_reference
        for name,anchor in (('factor_m','qh, _ = jax.scipy.linalg.cho_factor(d.qM)'),
                            ('solve_m','return jax.scipy.linalg.cho_solve((d.qLD, False), x)')):
            before,after=spatial_force_projection(smooth_source,name)
            self.assertIn(anchor,before);self.assertNotIn(anchor,after)
            self.assertIn('_wp5_ordered_dense_',after)
            # All sparse code must remain exact.
            self.assertEqual(before[before.index('  depth = []'):],
                             after[after.index('  depth = []'):])
            with self.assertRaisesRegex(ValueError,'spatial source anchor'):
                spatial_force_projection(smooth_source.replace(anchor,anchor.replace('jax.scipy','other.scipy'),1),name)
        rng=np.random.default_rng(59)
        q=rng.normal(size=(64,35,35))
        matrices=q@np.swapaxes(q,-1,-2)+np.eye(35)*.004
        rhs=rng.normal(size=(64,35))
        with jax.experimental.enable_x64():
            def dense_kernel(m,f):
                u=ordered_dense_factor(jax,j,m)
                return u,ordered_dense_solve(jax,j,u,f)
            dense=jax.jit(jax.vmap(dense_kernel));dense_base=None
            for width in (64,16,8,4,2,1):
                a,b=j.asarray(matrices[:width]),j.asarray(rhs[:width])
                ex=dense.lower(a,b).compile()
                u,x=map(np.asarray,ex(a,b));u2,x2=map(np.asarray,ex(a,b))
                self.assertEqual(u.tobytes(),u2.tobytes());self.assertEqual(x.tobytes(),x2.tobytes())
                if dense_base is None:dense_base=(u,x)
                else:
                    self.assertEqual(u.tobytes(),dense_base[0][:width].tobytes())
                    self.assertEqual(x.tobytes(),dense_base[1][:width].tobytes())
                leaves={"['data']."+k:v for k,v in dict(qM=matrices[:width],qLD=u,qfrc_smooth=rhs[:width],
                    qacc_smooth=x,qacc=x,qfrc_constraint=np.zeros_like(x)).items()}
                self.assertTrue(wp5_c2_dense_reference(np,leaves,list(range(width)))['passed'])
            bad=leaves["['data'].qLD"].copy();bad[0,0,0]*=1.01
            self.assertFalse(wp5_c2_dense_reference(np,dict(leaves,**{"['data'].qLD":bad}),[0])['passed'])
            bad=leaves["['data'].qacc_smooth"].copy();bad[0,0]+=1.
            self.assertFalse(wp5_c2_dense_reference(np,dict(leaves,**{"['data'].qacc_smooth":bad}),[0])['passed'])
            # Preserve native FP32 and promoted RHS semantics outside the
            # diagnostic FP64 context; no silent downcast.
            fp32=ordered_dense_factor(jax,j,4*j.eye(35,dtype=j.float32))
            self.assertEqual(fp32.dtype,j.float32)
            for dtype in (j.float32,j.float64):
                v=ordered_dense_solve(jax,j,fp32,j.full((35,),4.,dtype))
                self.assertEqual(v.dtype,dtype)
                self.assertEqual(np.asarray(v).tobytes(),np.ones(35,np.dtype(dtype)).tobytes())
            indefinite=j.eye(35,dtype=j.float64).at[0,0].set(-1.)
            self.assertFalse(np.isfinite(np.asarray(ordered_dense_factor(jax,j,indefinite))).all())
            with self.assertRaisesRegex(ValueError,'dense mass matrix schema'):
                ordered_dense_factor(jax,j,j.eye(34))
            with self.assertRaisesRegex(ValueError,'dense solve schema'):
                ordered_dense_solve(jax,j,j.eye(35),j.zeros(34))

        # Exact pinned Newton projection: the same helper serves Context.create
        # and every subsequent _update_gradient call. No second solver.
        from .model_binding import ordered_newton_gram
        from .lf1_r4_solver_exit_witness import wp5_c2_newton_reference
        solver_source=Path(importlib.util.find_spec('mujoco.mjx._src.solver').origin).read_text()
        old,new=spatial_force_projection(solver_source,'_update_gradient')
        self.assertIn('_wp5_ordered_newton_gram',new)
        self.assertIn('_wp5_ordered_dense_factor',new)
        self.assertIn('_wp5_ordered_dense_solve',new)
        self.assertNotIn('jax.scipy.linalg.cho_factor(h)',new)
        self.assertIn('grad = ctx.Ma - d.qfrc_smooth - ctx.qfrc_constraint',new)
        self.assertIn('ctx = ctx.replace(grad=grad, Mgrad=mgrad)',new)
        with self.assertRaisesRegex(ValueError,'spatial source anchor'):
            spatial_force_projection(solver_source.replace('jax.scipy.linalg.cho_factor(h)','other(h)',1),'_update_gradient')
        jac=rng.normal(size=(64,96,35));coeff=rng.uniform(.01,2.,(64,96))
        active=rng.random((64,96))>.5
        with jax.experimental.enable_x64():
            operands=tuple(map(j.asarray,(jac[0],coeff[0],active[0])))
            jacobian,weights,mask=operands
            for invalid in ((jacobian,weights.astype(j.float32),mask),
                            (jacobian,weights,mask.astype(j.int32)),
                            (jacobian[:95],weights,mask),
                            (jacobian,weights[:95],mask),
                            (jacobian,weights,mask[:95])):
                with self.assertRaisesRegex(ValueError,'WP5 Newton Gram schema'):
                    ordered_newton_gram(jax,j,*invalid)
            def newton_kernel(m,jac,d,active,g):
                h=m+ordered_newton_gram(jax,j,jac,d,active)
                u=ordered_dense_factor(jax,j,h)
                return h,u,-ordered_dense_solve(jax,j,u,g)
            compiled=jax.jit(jax.vmap(newton_kernel));base_newton=None
            for width in (64,16,8,4,2,1):
                args=tuple(j.asarray(v[:width]) for v in (matrices,jac,coeff,active,rhs))
                executable=compiled.lower(*args).compile()
                out=tuple(map(np.asarray,executable(*args)))
                again=tuple(map(np.asarray,executable(*args)))
                self.assertTrue(all(a.tobytes()==b.tobytes() for a,b in zip(out,again)))
                if base_newton is None:base_newton=out
                self.assertTrue(all(a.tobytes()==b[:width].tobytes() for a,b in zip(out,base_newton)))
                h,u,p=out
                ref=matrices[:width]+(jac[:width].swapaxes(-1,-2)*(coeff[:width]*active[:width])[:,None,:])@jac[:width]
                residual=(ref@p[...,None])[...,0]+rhs[:width]
                scale=np.linalg.norm(ref,np.inf,axis=(1,2))*np.max(np.abs(p),axis=1)+np.max(np.abs(rhs[:width]),axis=1)
                self.assertTrue(np.all(np.max(np.abs(residual),axis=1)/scale<64*131*np.finfo(np.float64).eps))
                self.assertTrue(np.all(np.sum(rhs[:width]*p,axis=1)<0))

        # Persistent AOT executable: exact repeated input, reuse across
        # calls, no ABI recompile and no padding. Synthetic only.
        from .lf1_r4_solver_exit_witness import wp5_c2_compiled_compare,read_wp5_c2_compiled_repro
        from .lf1_p1_chain import write_packet
        from .fullstate import leaf_packet
        from .lf1_r4_diagnostic_binding import canon
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        State=namedtuple('CompiledProbeState','qpos ctrl')
        state=State(j.arange(64*3,dtype=j.float32).reshape(64,3),j.ones((64,3),j.float32))
        def kernel(m,d):
            return d.replace(qpos=d.qpos+m*d.ctrl) if hasattr(d,'replace') else d._replace(qpos=d.qpos+m*d.ctrl)
        provider=c._WP5CompiledForward(jax,2.,kernel,euler=kernel)
        # The native accepted-Euler executable must preserve the scalar
        # callback, exact lane order and dtype without touching forward cache.
        expected=jax.vmap(lambda d:kernel(2.,d))(state)
        integrated=provider.integrate(state)
        self.assertEqual(set(provider.cache),set())
        for a,b in zip(integrated,expected):
            self.assertEqual((a.shape,a.dtype,np.asarray(a).tobytes()),
                             (b.shape,b.dtype,np.asarray(b).tobytes()))
        with self.assertRaisesRegex(ValueError,'unqualified compiled executable'):
            provider(state,require_cached=True)
        self.assertEqual(set(provider.cache),set())
        baseline,first=provider(state,require_cached=False)
        again,repeat=provider(state,require_cached=True)
        self.assertFalse(first['cache_hit']);self.assertTrue(repeat['cache_hit'])
        self.assertEqual((repeat['lower_ns'],repeat['compile_ns']),(0,0))
        self.assertGreater(first['compile_ns'],0)
        self.assertEqual(np.asarray(baseline.qpos).tobytes(),np.asarray(again.qpos).tobytes())
        self.assertEqual(len(provider.cache),1)
        with self.assertRaisesRegex(ValueError,'ABI drift'):
            provider(state._replace(qpos=j.ones((64,4),j.float32)),require_cached=False)
        self.assertEqual(len(provider.cache),1)
        with self.assertRaisesRegex(ValueError,'forward width'):
            provider(jax.tree_util.tree_map(lambda x:x[:3],state))
        compact=jax.tree_util.tree_map(lambda x:x[:3],state)
        idx=j.asarray([1],j.int32)
        picked=provider.gather(compact,idx)
        np.testing.assert_array_equal(picked.qpos,np.asarray(compact.qpos)[[1]])
        merged=provider.merge(compact,idx,picked._replace(qpos=picked.qpos+1))
        np.testing.assert_array_equal(merged.qpos,np.asarray(compact.qpos)+np.asarray([[0],[1],[0]]))
        correction=jax.tree_util.tree_map(lambda x:x[:16],state)
        with self.assertRaisesRegex(ValueError,'unqualified compiled executable'):
            provider(correction,require_cached=True)
        self.assertEqual(set(provider.cache),{64})
        small,profile=provider(correction,require_cached=False)
        self.assertFalse(profile['cache_hit'])
        self.assertEqual(np.asarray(baseline.qpos[:16]).tobytes(),np.asarray(small.qpos).tobytes())
        # Model-lifetime resident transport uses the same unpadded widths,
        # independently reconstructed including all untouched lanes.
        for width in (16,8,4,2,1):
            indices=j.asarray(np.arange(width)*2,j.int32)
            picked=provider.gather(state,indices)
            expected=jax.tree_util.tree_map(lambda x:np.asarray(x)[np.asarray(indices)],state)
            for a,b in zip(picked,expected):self.assertEqual(np.asarray(a).tobytes(),b.tobytes())
            new=picked._replace(qpos=picked.qpos+10)
            merged=provider.merge(state,indices,new)
            ref=np.asarray(state.qpos).copy();ref[np.asarray(indices)]=np.asarray(new.qpos)
            self.assertEqual(np.asarray(merged.qpos).tobytes(),ref.tobytes())
            self.assertEqual(np.asarray(merged.ctrl).tobytes(),np.asarray(state.ctrl).tobytes())
            self.assertTrue(bool(provider.finite(merged)))
        self.assertFalse(bool(provider.finite(state._replace(qpos=state.qpos.at[0,0].set(j.nan)))))
        # Native acceptance reductions preserve the old per-field predicates,
        # including bitwise signed-zero velocity identity and strict threshold.
        Guard=namedtuple('CompiledGuardState','qpos qvel qacc qacc_warmstart efc_force qfrc_constraint ctrl')
        z=j.zeros((64,3),j.float32);g=Guard(z,z,z,z,z,z,z)
        tol=j.float32(1e-6);mean=j.float32(2.)
        ex=dict(tolerance=j.full((64,),tol),meaninertia=j.full((64,),mean),
                gradient_stop=j.ones((64,),j.bool_),scaled_gradient=j.zeros((64,),j.float32))
        h=dict(termination=j.ones((64,),j.int32),status=j.zeros((64,),j.int32))
        check=lambda d=g,x=ex,w=h:bool(provider.solve_checks(g,d,x,w,tol,mean))
        self.assertTrue(check())
        self.assertFalse(check(g._replace(qvel=z.at[0,0].set(-0.))))
        self.assertFalse(check(g._replace(qacc_warmstart=z.at[0,0].set(1.))))
        self.assertFalse(check(g._replace(ctrl=z.at[0,0].set(1.))))
        self.assertFalse(check(g._replace(qpos=z.at[0,0].set(j.nan))))
        self.assertFalse(check(x=dict(ex,scaled_gradient=ex['scaled_gradient'].at[0].set(tol))))
        self.assertFalse(check(x=dict(ex,tolerance=ex['tolerance'].at[0].set(j.float32(2e-6)))))
        self.assertFalse(check(x=dict(ex,meaninertia=ex['meaninertia'].at[0].set(3.))))
        self.assertFalse(check(x=dict(ex,gradient_stop=ex['gradient_stop'].at[0].set(False))))
        self.assertFalse(check(w=dict(h,termination=h['termination'].at[0].set(0))))
        self.assertFalse(check(w=dict(h,status=h['status'].at[0].set(2))))
        contact=(j.zeros((64,),j.int32),j.zeros((64,),j.bool_))
        flags=(j.ones((64,),j.bool_),)
        self.assertTrue(bool(provider.physical_checks((z,)*6,contact,flags)))
        self.assertFalse(bool(provider.physical_checks((z.at[0,0].set(j.nan),)+(z,)*5,contact,flags)))
        self.assertFalse(bool(provider.physical_checks((z.at[0,0].set(1.),)+(z,)*5,contact,flags)))
        self.assertFalse(bool(provider.physical_checks((z,)*6,(contact[0].at[0].set(1),contact[1]),flags)))
        self.assertFalse(bool(provider.physical_checks((z,)*6,contact,(flags[0].at[0].set(False),))))
        self.assertTrue(bool(provider.post_checks(g,g)))
        self.assertFalse(bool(provider.post_checks(g._replace(qfrc_constraint=z.at[0,0].set(1.)),g)))
        self.assertFalse(bool(provider.post_checks(g._replace(qpos=z.at[0,0].set(j.nan)),g)))
        # Full and partitioned operation counts must equal independent
        # integer sums for all admitted widths, including zero-trial lanes.
        for width in (64,16,8,4,2,1):
            a=np.arange(width,dtype=np.int32)%13
            trials=np.arange(width*12,dtype=np.int32).reshape(width,12)%7
            counts=provider.counts(dict(attempts=j.asarray(a),history=dict(count=j.asarray(trials))))
            self.assertEqual(tuple(map(int,jax.device_get(counts))),
                             (int(a.sum()),int(trials.sum())))
        self.assertEqual(set(provider.cache),{64,16})  # transport/gates never dispatch forward
        reference={'qM':np.zeros((64,2),np.float32)}
        change={'qM':np.zeros((2,2),np.float32)}
        self.assertTrue(wp5_c2_compiled_compare(np,reference,change,[2,28])['exact'])
        change['qM'][1,0]=np.float32(-0.)
        diff=wp5_c2_compiled_compare(np,reference,change,[2,28])
        self.assertFalse(diff['exact']);self.assertEqual(diff['mismatched_lanes'],[28])
        self.assertEqual(diff['fields'][0]['max_abs'],0.)

        from .lf1_r4_solver_exit_witness import wp5_c2_cross_width_equivalence
        ref={"['data'].qpos":np.zeros((64,36),np.float32),
             "['data'].qacc":np.ones((64,35),np.float64),
             "['exit']['gradient_stop']":np.ones(64,np.bool_),
             "['exit']['scaled_gradient']":np.zeros(64,np.float64),
             "['exit']['tolerance']":np.full(64,1e-8,np.float64),
             "['exit']['iteration_cap']":np.zeros(64,np.bool_),
             "['history']['termination']":np.ones(64,np.int32)}
        ref["['data'].qpos"][:,3]=1
        ids=[59];alt={k:v[ids].copy() for k,v in ref.items()}
        alt["['data'].qacc"][0,0]+=1e-5
        self.assertTrue(wp5_c2_cross_width_equivalence(np,ref,alt,ids)['equivalent'])
        self.assertFalse(wp5_c2_compiled_compare(np,ref,alt,ids)['exact'])
        for k,index,value in (("['data'].qacc",(0,0),2.),("['data'].qpos",(0,7),1e-7),
                              ("['exit']['gradient_stop']",0,False),("['exit']['tolerance']",0,2e-8)):
            bad={n:v.copy() for n,v in alt.items()};bad[k][index]=value
            self.assertFalse(wp5_c2_cross_width_equivalence(np,ref,bad,ids)['equivalent'])

        # Cold reader independently binds the exact input subset and
        # output/solver-count receipts. No actual G1 dispatch in fixture.
        with TemporaryDirectory() as tmp:
            slot=Path(tmp);out=slot/'compiled_repro';out.mkdir()
            digest='a'*64;cap=32<<20
            widths=[64,16,8,4,2,1];order=[23,2,28,18,33,43,0,1,3,4,5,6,7,8,9,10]
            plan=dict(compiled_repro_widths=widths,compiled_repro_lane_order=order,
                compiled_repro_packet_cap=cap,prior_stop_slot=str(slot),crb_parents=parents,
                dense_factor_reference='FP64_DENSE_BACKWARD_ERROR_V1',
                newton_direction_reference='FP64_NEWTON_DIRECTION_BACKWARD_ERROR_V1',
                max_repro_lane_forwards=190,max_repro_solver_attempts=2280,max_repro_positive_trials=13680)
            prior=leaf_packet(jax,np,dict(state=state,proposal=dict(applied=state.ctrl)),cap)
            CRBData=namedtuple('CRBData','qpos ctrl cinert crb qM qLD qfrc_smooth qacc_smooth qacc qfrc_constraint efc_J efc_D efc_frictionloss efc_aref')
            for width in widths:
                ids=list(range(64)) if width==64 else sorted(order[:width])
                part=jax.tree_util.tree_map(lambda x:x[j.asarray(ids,j.int32)],state)
                inp=write_packet(out/('input_%02d.leaf'%width),leaf_packet(jax,np,dict(state=part),cap),cap)
                for rep in range(2):
                    stem='w%02d_r%d'%(width,rep)
                    begin=dict(plan_sha256=digest,width=width,repeat=rep,lane_ids=ids,input=inp)
                    write_packet(out/(stem+'.begin.json'),canon(begin),4096)
                    mass=np.broadcast_to(np.eye(35,dtype=np.float64),(width,35,35)).copy()
                    force=np.ones((width,35),np.float64)
                    zero=np.zeros((width,96),np.float64)
                    output=CRBData(part.qpos,part.ctrl,cinert[ids],expected_crb[ids],mass,mass,force,force,force,np.zeros_like(force),
                                   np.zeros((width,96,35),np.float64),zero,zero,zero)
                    gradient=np.zeros((width,12,35),np.float64);gradient[:,0]=force
                    status=np.zeros((width,12),np.int32);status[:,0]=1
                    counts=2*status
                    meta=dict(ne=np.zeros(width,np.int32),nf=np.zeros(width,np.int32),
                              cone=np.zeros(width,np.int32),friction_enabled=np.ones(width,np.bool_))
                    result=dict(data=output,exit=dict(cost=j.zeros((width,),j.float32)),metadata=meta,
                        history=dict(attempts=j.ones((width,),j.int32),
                                     history=dict(count=counts,status=status,start=np.zeros_like(gradient),
                                                  grad=gradient,direction=-gradient)))
                    # Independently reject a non-descent direction on the same inputs.
                    from .fullstate import decode_leaf_packet
                    raw=leaf_packet(jax,np,result,cap)
                    _,leaves=decode_leaf_packet(np,raw)
                    self.assertTrue(wp5_c2_newton_reference(np,leaves,ids)['passed'])
                    wrong=leaves["['history']['history']['direction']"].copy();wrong[:,0]*=-1
                    self.assertFalse(wp5_c2_newton_reference(np,dict(leaves,**{"['history']['history']['direction']":wrong}),ids)['passed'])
                    receipt=write_packet(out/(stem+'.leaf'),leaf_packet(jax,np,result,cap),cap)
                    timing=dict(width=width,cache_hit=bool(rep),lower_ns=0 if rep else 1,
                        compile_ns=0 if rep else 1,execute_ns=1)
                    write_packet(out/(stem+'.end.json'),canon(dict(begin=begin,output=receipt,profile=timing,
                        attempts=width,positive_trials=2*width)),4096)
            with patch('research.locomotion_foundation.lf1_p1_chain.read_wp5_packet',return_value=prior):
                review=read_wp5_c2_compiled_repro(slot,plan,digest)
                self.assertTrue(review['exact']);self.assertTrue(review['ordered_crb_exact'])
                self.assertTrue(review['dense_factor_pass']);self.assertTrue(review['newton_direction_pass'])
                self.assertEqual(sum(x['directions'] for x in review['newton_direction_checks']),190)
                self.assertEqual(sum(x['lane_count'] for x in review['dense_factor_checks']),190)
                self.assertEqual(sum(x['body_values'] for x in review['ordered_crb_checks']),58900)
                self.assertEqual(review['completed_lane_forwards'],190)
                end=out/'w01_r1.end.json';saved=end.read_bytes();end.unlink()
                stopped=read_wp5_c2_compiled_repro(slot,plan,digest)
                self.assertFalse(stopped['complete']);self.assertFalse(stopped['exact'])
                self.assertEqual(stopped['pending'],['w01_r1'])
                self.assertEqual(stopped['completed_lane_forwards'],189)
                write_packet(end,saved,4096)
                leaf=out/'w01_r1.leaf';raw=leaf.read_bytes();leaf.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
                with self.assertRaises(ValueError):read_wp5_c2_compiled_repro(slot,plan,digest)

    def test_wp5_live_worker_requires_distinct_claim(self):
        from . import lf1_r4_candidate as c
        from unittest.mock import patch
        from .lf1_r4_solver_exit_witness import reconcile_wp2_packet,read_wp5_reset_packet
        rule=c.WP5_R5_SEARCH_RULE
        plan=c.wp5_r5_reset_contract()
        self.assertEqual((plan['lanes'],plan['shards'],plan['max_solver_attempts'],plan['max_positive_trials']),
                         (8192,128,98304,589824))
        self.assertFalse(any(plan[k] for k in ('lane_integrations','controls','policy_draws','backward_attempts',
                                              'optimizer_updates','committed_training_transitions','native_release')))
        self.assertEqual(plan['search_rule'],rule)
        self.assertEqual(plan['alpha_precision_rule'],c.WP5_R5_PRECISION_RULE)
        self.assertEqual((plan['held_alpha_bracket_abs'],plan['alpha_local_refinements'],
                          plan['alpha_bisection_cap']),(1e-10,2,36))
        with self.assertRaisesRegex(ValueError,'CPU argv scope'):
            c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',r5_reset=True)
        import json
        self.assertEqual(json.loads(c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',
                         wp5=True,r5_reset=True)[-1]),dict(run_static=True,wp5=True,r5_reset=True))
        self.assertEqual(json.loads(c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',
                         wp5=True,r5_fresh=True)[-1]),dict(run_static=True,wp5=True,r5_fresh=True))
        with self.assertRaisesRegex(ValueError,'fresh CPU argv scope'):
            c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',wp5=True,r5_reset=True,r5_fresh=True)
        self.assertEqual(json.loads(c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',
            wp5=True,r5_fresh=True,crb_binding=True)[-1]),dict(run_static=True,wp5=True,r5_fresh=True,crb_binding=True))
        self.assertEqual(json.loads(c.wp4_cpu_argv('.', '.', '.', None, '.', 'abstract',{'bytes':1,'sha256':'a'*64},
            wp5=True,r5_fresh=True,crb_binding=True)[-1])['crb_binding'],True)
        with self.assertRaisesRegex(ValueError,'CRB CPU argv scope'):
            c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',wp5=True,crb_binding=True)
        self.assertTrue(json.loads(c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',
            wp5=True,r5_fresh=True,crb_binding=True,r2_unavailable=True)[-1])['r2_unavailable'])
        self.assertTrue(json.loads(c.wp4_cpu_argv('.', '.', '.', None, '.', 'abstract',{'bytes':1,'sha256':'a'*64},
            wp5=True,r5_fresh=True,crb_binding=True,r2_unavailable=True)[-1])['r2_unavailable'])
        with self.assertRaisesRegex(ValueError,'R2 availability CPU argv scope'):
            c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',wp5=True,r5_fresh=True,r2_unavailable=True)
        for stage,identity in (('static',None),('abstract',{'bytes':1,'sha256':'a'*64})):
            args=c.wp4_cpu_argv('.', '.', '.', None, '.', stage,identity,wp5=True,r5_fresh=True,
                crb_binding=True,r2_unavailable=True,fresh_seed_availability=True)
            self.assertIs(json.loads(args[-1])['fresh_seed_availability'],True)
        with self.assertRaisesRegex(ValueError,'fresh seed availability CPU argv scope'):
            c.wp4_cpu_argv('.', '.', '.', None, '.', 'static',wp5=True,r5_fresh=True,
                crb_binding=True,fresh_seed_availability=True)
        self.assertNotEqual(c.WP5_R5_FRESH_SEAL,c.WP5_SEAL)
        self.assertNotEqual(c.WP5_R5_FRESH_GRANT,c.WP5_GRANT)
        self.assertNotEqual(c._wp5_argv('wp5_native_worker'),c._wp5_argv('wp5_native_worker',r5_fresh=True))
        with self.assertRaisesRegex(ValueError,'held model scope'):
            c.bind_wp2_model(None,None,None,None,research_cap=12,adaptive=True,search_rule=rule)
        with self.assertRaisesRegex(ValueError,'independent batch scope'):
            reconcile_wp2_packet(None,None,None,None,None,0,search_rule=rule)
        with self.assertRaisesRegex(ValueError,'reset packet rule'):
            read_wp5_reset_packet(None,0,None,None,None,None,None,search_rule='INVALID')
        with patch.object(c,'_WP5_ACTIVE_WORKER',None):
            with self.assertRaisesRegex(RuntimeError,'WP5 actual runtime HELD'):c.wp5_live_worker()
            with self.assertRaisesRegex(RuntimeError,'WP5 actual runtime HELD'):
                c.wp5_live_worker(operation=object())
        # The separate physical-only route may not inherit or synthesize
        # an optimizer worker claim; missing authority stops before I/O.
        with patch.object(c,'_WP5_C2_PHYSICAL_WORKER',None):
            with self.assertRaisesRegex(ValueError,'physical-only worker HELD'):
                c.wp5_c2_physical_live()
        with patch.object(c,'_WP5_C2_PHYSICAL_WORKER',dict(pid=-1)),patch.object(c,'_WP5_ACTIVE_WORKER',None):
            with self.assertRaisesRegex(ValueError,'physical-only worker HELD'):
                c.wp5_c2_physical_live()
            with self.assertRaisesRegex(RuntimeError,'WP5 actual runtime HELD'):
                c.wp5_live_worker()
        with self.assertRaisesRegex(ValueError,'explicit physical-only approval'):
            c.wp5_c2_physical_supervise(None,None,None,None,'INVALID')
        with self.assertRaisesRegex(ValueError,'approved plan SHA256 required'):
            c.wp5_c2_physical_supervise(None,None,None,None,c.WP5_C2_PHYSICAL_SCOPE)
        with patch.object(c,'wp5_c2_physical_plan',return_value=({'scope':c.WP5_C2_PHYSICAL_SCOPE},None,None,None)):
            with self.assertRaisesRegex(ValueError,'approved plan identity'):
                c.wp5_c2_physical_supervise(None,None,None,None,c.WP5_C2_PHYSICAL_SCOPE,approved_plan_sha256='0'*64)
        with patch.object(c,'wp5_scan_physical_plan',return_value=({'schema':c.WP5_C2_SCAN_PHYSICAL_SCOPE},None,None,None)) as builder, \
             patch('research.locomotion_foundation.lf1_p1_transaction._gradient_remote_head') as remote:
            with self.assertRaisesRegex(ValueError,'approved plan SHA256 required'):
                c.wp5_c2_physical_supervise(None,None,None,None,c.WP5_C2_SCAN_PHYSICAL_SCOPE)
            builder.assert_not_called()
            with self.assertRaisesRegex(ValueError,'approved plan identity'):
                c.wp5_c2_physical_supervise(None,None,None,None,c.WP5_C2_SCAN_PHYSICAL_SCOPE,approved_plan_sha256='0'*64)
            remote.assert_not_called()
        # Correct digest with missing thread limit must fail before publication,
        # resource probes, reservation, or worker dispatch.
        import os
        from .lf1_r4_diagnostic_binding import canon,sha
        from .lf1_p1_transaction import _exclusive_directory
        plan={'schema':c.WP5_C2_SCAN_PHYSICAL_SCOPE}
        approval=sha(canon(plan))
        for bad in ({}, {'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2'}):
            with patch.dict(os.environ,bad,clear=True), \
                 patch.object(c,'wp5_scan_physical_plan',return_value=(plan,None,None,None)), \
                 patch('research.locomotion_foundation.lf1_p1_transaction._gradient_remote_head') as remote, \
                 patch('research.locomotion_foundation.lf1_p1_transaction._exclusive_directory') as reserve, \
                 patch('research.locomotion_foundation.lf1_p1_transaction._run_monitored_child') as worker:
                with self.assertRaisesRegex(ValueError,'WP5 CPU reader thread limits'):
                    c.wp5_c2_physical_supervise(None,None,None,None,c.WP5_C2_SCAN_PHYSICAL_SCOPE,
                        approved_plan_sha256=approval)
                remote.assert_not_called();reserve.assert_not_called();worker.assert_not_called()
        self.assertEqual(c.wp5_reader_environment(dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')),
                         dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
        self.assertNotEqual(c.WP5_C2_PHYSICAL_SCOPE,c.wp5_contract()['scope'])
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from .lf1_p1_transaction import WP5EvidenceCapture
        from .lf1_r4_solver_exit_witness import read_wp5_stop,read_wp5_scan_retained
        # Regression for R4 cold-reader asset binding; no native dispatch.
        import sys,types
        from contextlib import ExitStack
        from . import lf1_r4_solver_exit_witness as cold_reader
        from . import lf1_r4_diagnostic_binding as binding
        from . import lf1_p1_chain as chain,fullstate,model_binding,source_projection
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'repo'
            root.mkdir()
            assets=str(Path(tmp)/'installed_playground')
            raw=b'retained pre'
            p=dict(schema=c.WP5_C2_SCAN_PHYSICAL_SCOPE,fresh_batches=0,
                   packet_cap=268435456,retained_logical_sha256=sha(raw),r15_archive='historical.zip',
                   search_rule=c.WP5_R5_SEARCH_RULE)
            d=sha(canon(p))
            slot=Path(tmp)/('lf1_wp5_once_'+d)
            shard=slot/'shard_000'
            shard.mkdir(parents=True)
            for name in ('physical_pre_00.leaf','physical_packet_00.leaf'):
                (shard/(name+'.receipt')).write_bytes(canon(dict(bytes=len(raw),sha256=sha(raw))))
            leaves={"['state']."+k:None for k in ('qpos','qvel','qacc_warmstart')}
            leaves.update({"['action']":None,"['requested']":None})
            fake_mj=types.ModuleType('mujoco')
            historical=dict(model=dict(reset_geometry=dict(collision_pose={})))
            with ExitStack() as mocks:
                # The inventory must precede the MuJoCo import. Intercept
                # this exact import without pre-populating sys.modules.
                import builtins
                real_import=builtins.__import__
                order=[]
                def ordered_import(name,*args,**kwargs):
                    if name=='mujoco':
                        self.assertEqual(order, ['prepare'])
                        order.append('mujoco')
                        return fake_mj
                    return real_import(name,*args,**kwargs)
                mocks.enter_context(patch.object(builtins,'__import__',side_effect=ordered_import))
                mocks.enter_context(patch.object(cold_reader,'read_wp2_operations',return_value=dict(scan_segments=[])))
                mocks.enter_context(patch.object(chain,'read_wp5_packet',return_value=raw))
                mocks.enter_context(patch.object(fullstate,'decode_leaf_packet',return_value=(None,leaves)))
                history=mocks.enter_context(patch.object(binding,'_historical_inputs',return_value=historical))
                def prepare_assets():
                    order.append('prepare')
                    return dict(asset_root=assets)
                prepare=mocks.enter_context(patch.object(source_projection,'prepare_native_source',side_effect=prepare_assets))
                compiler=mocks.enter_context(patch.object(model_binding,'compile_flat_model',return_value=object()))
                mocks.enter_context(patch.object(c,'wp5_cpu_geometry',return_value=object()))
                replay=mocks.enter_context(patch.object(cold_reader,'reconcile_wp2_packet',return_value=dict(accepted_control=True)))
                result=read_wp5_scan_retained(root,slot,p,d,{}, {})
                self.assertTrue(result['physical_review']['accepted_control'])
                self.assertEqual(replay.call_args.kwargs['search_rule'],c.WP5_R5_SEARCH_RULE)
                history.assert_called_once_with(root,'historical.zip',crb_binding=True)
                compiler.assert_called_once_with(fake_mj,assets)
                self.assertEqual(order,['prepare','mujoco'])
                order.clear()
                prepare.side_effect=ValueError('pinned asset inventory')
                compiler.reset_mock();replay.reset_mock()
                with self.assertRaisesRegex(ValueError,'pinned asset inventory'):
                    read_wp5_scan_retained(root,slot,p,d,{}, {})
                compiler.assert_not_called();replay.assert_not_called()
                self.assertEqual(order,[])
        with TemporaryDirectory() as tmp:
            physical=dict(schema=c.WP5_C2_SCAN_PHYSICAL_SCOPE,retained_batches=1,fresh_batches=0,
                shard_lanes=64,max_lane_integrations=640,max_lane_forwards=3264,max_solver_attempts=39168,
                max_positive_trials=235008,correction_cap=2560,shard_bytes=1<<30,
                attempt_bytes=2<<30,reserve_bytes=1,packet_cap=268435456,
                optimizer_updates=0,backward_attempts=0,max_reset_lanes=0,max_reset_batches=0,
                retained_training_rows=0,committed_training_transitions=0,runtime_authorized=False,
                training_authorized=False,production_authorized=False,retry_allowed=False)
            pin=sha(canon(physical));slot=Path(tmp)/('lf1_wp5_once_'+pin);slot.mkdir()
            (slot/'claim.json').write_bytes(canon(dict(plan=physical,approval=physical['schema'])))
            stopped=read_wp5_stop(slot,pin,c2_held=True,scan_held=True)
            self.assertEqual(stopped['charged_caps'],dict(lane_forwards=3264,lane_integrations=640,
                solver_attempts=39168,positive_trials=235008))
            self.assertEqual((stopped['missing_shards'],stopped['charged_optimizer_cap'],
                stopped['c2_full_correction_cap']),(1,0,2560))
            self.assertFalse(stopped['actual_completion_known'])
            (slot/'shard_001').mkdir()
            with self.assertRaisesRegex(ValueError,'WP5 STOP shard path'):
                read_wp5_stop(slot,pin,c2_held=True,scan_held=True)
        with TemporaryDirectory() as tmp, patch.object(c,'_WP5_C2_PHYSICAL_WORKER',None):
            with self.assertRaisesRegex(ValueError,'physical-only worker HELD'):
                WP5EvidenceCapture(Path(tmp),None,None,attempt_bytes=1<<30,reserve_bytes=1,
                    packet_cap=268435456,external=True,compact=True,c2_segmented=True)
            self.assertEqual(list(Path(tmp).iterdir()),[])
        with patch.object(c,'wp5_native_context',side_effect=RuntimeError('WP5 HELD')):
            with self.assertRaisesRegex(RuntimeError,'WP5 HELD'):c.wp5_native_supervise()
        with patch.object(c,'wp5_pilot_plan') as builder:
            with self.assertRaisesRegex(ValueError,'explicit Owner plan SHA256'):
                c.wp5_native_supervise(pilot_sha256='not-approved')
            builder.assert_not_called()
            builder.return_value=({'schema':c.WP5_PILOT_SCOPE},None,None,None)
            with self.assertRaisesRegex(ValueError,'approved plan identity'):
                c.wp5_native_supervise(pilot_sha256='0'*64)
        contract=c.wp5_contract(pilot_native=True)
        self.assertEqual((contract['lanes'],contract['controls'],contract['control_batches'],
                          contract['max_reset_batches'],contract['max_lane_forwards'],contract['updates']),
                         (256,8192,128,132,426240,40))
        self.assertEqual(contract['attempt_bytes'],4*contract['shard_bytes']+contract['auxiliary_bytes'])
        self.assertNotEqual(c._wp5_argv('wp5_native_worker',pilot_sha256='a'*64),
                            c._wp5_argv('wp5_native_worker',r5_fresh=True))
        # Synthetic coordinator lifecycle: reject the second initial shard
        # before the rollout becomes ready. No native reset/learner dispatch.
        from types import SimpleNamespace
        from .lf1_p1_transaction import WP5Rollout
        from unittest.mock import Mock
        with TemporaryDirectory() as tmp:
            sinks=[]
            api=dict(jax=SimpleNamespace(default_backend=lambda:'cpu'),jp=None,np=None,types=None)
            for i in range(4):
                path=Path(tmp)/('shard_%03d'%i)
                path.mkdir()
                sinks.append(WP5EvidenceCapture(path,None,None,attempt_bytes=1<<30,reserve_bytes=1,
                    packet_cap=268435456,compact=True))
            factory=Mock(return_value=(None,None))
            bound=dict(search_rule=rule,bind_dynamic_environment=lambda *a,**k:(None,factory),
                dynamic_provider=lambda *a,**k:dict.fromkeys(('reset','control','physical_accept',
                    'physical_finalize','initial_accept')))
            pilot=WP5Rollout(api,bound,None,None,None,None,None,'a'*64,sinks,c2_held=True,pilot_held=True)
            self.assertEqual(pilot.lanes,256)
            self.assertEqual([(c.kwargs['offset'],c.kwargs['lanes'],c.kwargs['unroll'],c.kwargs['pilot_held'])
                for c in factory.call_args_list],[(i*64,64,32,True) for i in range(4)])
            with self.assertRaisesRegex(ValueError,'pilot transaction HOLD'):pilot.transaction(None,None,None)
            with self.assertRaisesRegex(ValueError,'fresh shard inventory'):
                WP5Rollout(api,bound,None,None,None,None,None,'a'*64,sinks,c2_held=True)
        for fail in (False,True):
            events=[]
            obj=WP5Rollout.__new__(WP5Rollout)
            obj.phase='fresh';obj.search_rule=rule;obj.size=64;obj.pilot_held=False
            obj.jax=SimpleNamespace(device_get=lambda x:x)
            obj.parts=[(SimpleNamespace(external=False),lambda key,evidence:i,None)
                       for i in range(2)]
            def accept(i):
                def call(lanes):
                    self.assertEqual(lanes,64);events.append(i)
                    if fail and i==1:raise ValueError('synthetic reset gate STOP')
                return call
            obj.initial_acceptors=[accept(0),accept(1)]
            obj.check_deadline=lambda:None
            obj.check_resources=lambda:None
            obj._join=lambda rows,axis:rows
            obj.stop=lambda exc:events.append('STOP')
            if fail:
                with self.assertRaisesRegex(ValueError,'reset gate STOP'):obj.initialize(None)
                self.assertEqual(obj.phase,'initializing')
                self.assertEqual(events,[0,1,'STOP'])
            else:
                from contextlib import redirect_stdout
                import io
                emitted=io.StringIO()
                with redirect_stdout(emitted):
                    obj.initialize(None)
                self.assertEqual(emitted.getvalue(),'WP5_R5_INITIAL_RESET_GATE_PASS lanes=128\n')
                self.assertEqual(obj.phase,'ready')
                self.assertEqual(events,[0,1])


    def test_wp5_native_bootstrap_precedes_loader(self):
        # Actual first WP5 STOP: source_inventory.inventory rejects a native-imported
        # interpreter. Lock the originating call order and exact projection gate.
        import ast,inspect,textwrap
        from . import lf1_r4_candidate as c
        tree=ast.parse(textwrap.dedent(inspect.getsource(c.wp5_native_worker)))
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
        def only(pred):
            rows=[n for n in calls if pred(n)]
            self.assertEqual(len(rows),1)
            return rows[0].lineno
        def named(n,name):
            return isinstance(n.func,ast.Name) and n.func.id==name
        prepare=only(lambda n:named(n,'prepare_native_source'))
        projection=only(lambda n:named(n,'wp4_host_projection'))
        binding=only(lambda n:named(n,'need') and len(n.args)==2 and
                     isinstance(n.args[1],ast.Constant) and n.args[1].value=='WP5 projection identity')
        loader=only(lambda n:isinstance(n.func,ast.Subscript) and
                    isinstance(n.func.value,ast.Name) and n.func.value.id=='scope' and
                    isinstance(n.func.slice,ast.Constant) and n.func.slice.value=='load_diagnostic')
        self.assertTrue(prepare<projection<binding<loader)
        self.assertNotEqual(c.WP5_SEAL,c.WP5_CONSUMED_SEAL)
        self.assertNotEqual(c.WP5_GRANT,c.WP5_CONSUMED_GRANT)

    def test_wp5_one_use_reservation_identity(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from . import lf1_r4_candidate as c, native_qualification as nq
        from . import lf1_r4_diagnostic_runtime as old, lf1_p1_transaction as t
        head='a'*40; source='b'*40; seal_commit='c'*40
        seal=dict(schema='LF1_WP5_CPU_STATIC_SEAL_2',contract=c.wp5_contract(),
                  source=source,tree='d'*40,plan_sha256='1'*64,numerical_sha256='2'*64,
                  cpu_identity=dict(sha256='3'*64),cpu_out='cpu',r3_archive='r3',
                  wp3_pass_archive='wp3',r15_archive='r15',cpu_review=dict(replay_deadline_risk=False))
        def git(root,*args):
            return {('rev-parse','HEAD'):head.encode(),
                    ('symbolic-ref','--short','HEAD'):nq.BRANCH.encode(),
                    ('status','--porcelain','--untracked-files=no'):b''}[args]
        with tempfile.TemporaryDirectory() as d, patch.object(nq,'git',side_effect=git), \
             patch.object(old,'verify_git_edge') as edge, patch.object(c,'wp4_native_seal',return_value=seal), \
             patch.object(t,'wp5_evidence_parent',return_value=dict(path=d)):
            def verify():return c.verify_wp5_owner_chain(Path(d),seal,seal_commit,head)
            with self.assertRaisesRegex(ValueError,'numerical/resource.*HELD'):verify()
            for key in ('plan_sha256','numerical_sha256'):
                slot=Path(d)/('lf1_wp5_once_'+seal[key])
                slot.mkdir()
                with self.assertRaisesRegex(ValueError,'consumed one-use reservation'):verify()
                slot.rmdir()
                slot.symlink_to(Path(d)/'missing')
                with self.assertRaisesRegex(ValueError,'consumed one-use reservation'):verify()
                slot.unlink()
            # Synthetic chain only: a prospective exact grant must not
            # assert measured actual resource qualification in advance.
            seal['cpu_review'].update(learner_probe=dict(forward_parity=True,gradient_proposal_pass=True,
                adam_proposal_pass=True,loss_proposal_pass=True),native_overhead_measured=False,
                combined_reference_projection_ns=1)
            self.assertEqual(verify(),Path(d)/('lf1_wp5_once_'+seal['plan_sha256']))
            grant=edge.call_args.args[-1]
            self.assertTrue(grant['numerical_approved'] and grant['prospective_resource_only'])
            self.assertFalse(grant['actual_resource_qualified'] or grant['production_authorized'])
            self.assertFalse(seal['contract']['resource_qualified'] or seal['contract']['numerical_approved'])
            seal['cpu_review']['combined_reference_projection_ns']=4100*10**9
            self.assertEqual(verify(),Path(d)/('lf1_wp5_once_'+seal['plan_sha256']))
            seal['cpu_review']['combined_reference_projection_ns']=6135575879340
            self.assertEqual(verify(),Path(d)/('lf1_wp5_once_'+seal['plan_sha256']))
            seal['cpu_review']['combined_reference_projection_ns']=8400*10**9
            with self.assertRaisesRegex(ValueError,'numerical/resource.*HELD'):verify()

    def test_projection_force(self):
        q=np.zeros(29,np.float32);a=np.ones_like(q);p=project_c1(np,model(),a,q,q,q,q)
        self.assertTrue(np.all(p['applied'].astype(np.float64)<=10/75))
        self.assertTrue(read_projection(np,model(),a,q,q,q,q,p)['measurement_valid'])
        # Actual WP2 stage4 lane4 five-axis reproduction, using the exact
        # observed target and position and corresponding gain/force bounds.
        # Other axes in this focused fixture are neutral, not native evidence.
        m=model();idx=[16,22,23,24,25]
        q=np.zeros(29,np.float32);u=q.copy();v=q.copy()
        q[idx]=[0.20779629051685333,0.18930061161518097,-0.26967668533325195,0.,0.49970149993896484]
        u[idx]=[-0.13702356815338135,0.5726401209831238,-0.6185124516487122,0.3963044583797455,1.083389401435852]
        for i,n in zip(idx,(.2,.2,-.2,0.,.6)):
            m['neutral'][7+i]=n
            m['rows'][i].update(joint_range=[-2.,2.],control_range=[-2.,2.],joint_force_range=[-25.,25.])
        original=u.copy()
        p=project_c1(np,m,u,q,v,q,q,archived_target=True)
        self.assertEqual(np.flatnonzero(p['correction']).tolist(),idx)
        np.testing.assert_array_equal(p['requested'],original)
        np.testing.assert_array_equal(u,original)
        self.assertTrue(np.all(abs(75.*(p['applied'][idx].astype(np.float64)-q[idx]))<=25.))
        self.assertTrue(read_projection(np,m,u,q,v,q,q,p,archived_target=True)['measurement_valid'])
        self.assertFalse(p['reachability_certified'] or p['runtime_authorized'])
        p['applied'][25]=u[25]
        with self.assertRaises(ValueError):read_projection(np,m,u,q,v,q,q,p,archived_target=True)
        with self.assertRaises(ValueError):project_c1(np,m,u,q,v,q,q)
        # New sampled action -> requested target -> independently replayed
        # fixed point projection; no new solve or archived-action inference.
        from .lf1_r4_candidate import wp4_target
        from .lf1_r4_solver_exit_witness import read_wp4_target
        limits=dict(action_abs=1e-6,range_abs=1e-6,logprob_abs=1e-4,
                    critic_abs=1e-4,gae_abs=1e-4,euler_abs=1e-6)
        m=model();action=np.ones(29,np.float32);requested=np.full(29,.3,np.float32)
        qpos=np.zeros(36,np.float32);qpos[3]=1
        qvel=np.zeros(35,np.float32)
        p=wp4_target(np,m,action,requested,qpos,qvel,limits)
        self.assertTrue(read_wp4_target(np,m,action,requested,qpos,qvel,p,limits)['measurement_valid'])
        self.assertTrue(np.all(p['applied']<requested))
        self.assertFalse(p['reachability_certified'])
        a2=np.stack((action,-action));u2=np.stack((requested,-requested))
        q2=np.stack((qpos,qpos));v2=np.stack((qvel,qvel))
        bp=wp4_target(np,m,a2,u2,q2,v2,limits,research_batch=True)
        self.assertTrue(read_wp4_target(np,m,a2,u2,q2,v2,bp,limits,research_batch=True)['measurement_valid'])
        for i in range(2):
            scalar=wp4_target(np,m,a2[i],u2[i],q2[i],v2[i],limits)
            for k,x in scalar.items():
                if isinstance(x,np.ndarray):np.testing.assert_array_equal(bp[k][i],x)
        with self.assertRaises(ValueError):wp4_target(np,m,a2,u2,q2,v2,limits)
        bp['applied'][1,0]=u2[1,0]
        with self.assertRaises(ValueError):read_wp4_target(np,m,a2,u2,q2,v2,bp,limits,research_batch=True)
        with self.assertRaises(ValueError):wp4_target(np,m,action,requested+.1,qpos,qvel,limits)
        with self.assertRaises(ValueError):wp4_target(np,m,action.astype(np.float64),requested,qpos,qvel,limits)
        p['applied'][0]=requested[0]
        with self.assertRaises(ValueError):read_wp4_target(np,m,action,requested,qpos,qvel,p,limits)
    def test_wp5_vectorized_terminal_delivery(self):
        # Device-only transport fixture; no actual G1 or solver execution.
        import jax
        import jax.numpy as jp
        from types import SimpleNamespace
        from .lf1_r4_candidate import wp5_terminal_delivery
        D=namedtuple('DeviceData','qvel ctrl')
        S=namedtuple('DeviceState','data reward')
        class Env:
            def step(self,s,a,*,control):
                views,sub=control(s.data,a)
                return S(views['raw'],jp.sum(sub['trace']['force']))
        a=jp.zeros((3,29),jp.float32)
        d=D(jp.zeros((3,35),jp.float32),a)
        s=S(d,jp.zeros(3,jp.float32))
        v=dict(raw=d,evaluated=d)
        sub=dict(count=jp.full((3,),10,jp.int32),finite=jp.ones(3,jp.bool_),
                 trace=dict(force=jp.broadcast_to(jp.arange(3,dtype=jp.float32),(10,3))))
        deliver=jax.jit(lambda s,a,u,v,b:wp5_terminal_delivery(jax,jp,Env(),s,a,u,v,b))
        terminal,valid=deliver(s,a,a,v,sub)
        np.testing.assert_array_equal(terminal.reward,[0.,10.,20.])
        np.testing.assert_array_equal(valid,[True,True,True])
        changed=a.at[1,0].set(-0.)
        _,valid=deliver(s,a,changed,v,sub)
        np.testing.assert_array_equal(valid,[True,False,True])
        wrong=dict(v,evaluated=d._replace(qvel=d.qvel.at[2,0].set(1.)))
        _,valid=deliver(s,a,a,wrong,sub)
        np.testing.assert_array_equal(valid,[True,True,False])
        _,valid=deliver(s,a,a,v,dict(sub,count=sub['count'].at[0].set(9)))
        np.testing.assert_array_equal(valid,[False,True,True])
        # Reuse existing delivery and reward boundaries for an explicit
        # elapsed-aware fixture; not a projected G1 environment.
        from .lf1_r4_candidate import wp4_learner_boundary
        from .qualification_reader import replay_reward_terms
        P=namedtuple('PartialState','data reward done')
        class PartialEnv:
            lf1_elapsed_terminal_rule='ACCEPTED_PREFIX_EVENT_V1'
            def step(self,s,a,*,control):
                views,b=control(s.data,a)
                done=(b['terminal_at']>=0).astype(jp.float32)
                raw=dict(track=jp.float32(1),termination=done)
                scaled=dict(track=jp.float32(2),termination=-10*done)
                obs=dict(state=jp.zeros(103,jp.float32),privileged_state=jp.zeros(216,jp.float32))
                result=wp4_learner_boundary(jp,obs,raw,scaled,jp.float32(.02)*sum(scaled.values()),done,
                    accepted_substeps=b['count'])
                return P(views['raw'],result['reward'],done)
        n=jp.asarray([10,3,0],jp.int32)
        partial=dict(sub,count=n,terminal_at=jp.asarray([-1,3,0],jp.int32),
            accepted_mask=jp.arange(10)[:,None]<n[None,:],elapsed_seconds=n.astype(jp.float32)*jp.float32(.002))
        with self.assertRaisesRegex(ValueError,'mixed-duration terminal'):
            deliver(s,a,a,v,partial)
        ps=P(d,jp.zeros(3,jp.float32),jp.zeros(3,jp.float32))
        call=jax.jit(lambda st,b:wp5_terminal_delivery(jax,jp,PartialEnv(),st,a,a,v,b,lane_local=True))
        out,valid=call(ps,partial)
        np.testing.assert_array_equal(valid,[True,True,True])
        np.testing.assert_array_equal(out.done,[0,1,1])
        np.testing.assert_allclose(out.reward,[.04,-.188,-.2],rtol=0,atol=1e-7)
        for i,count in enumerate((10,3,0)):
            report=replay_reward_terms(dict(track=2.,termination=-10.*int(i>0)),float(out.reward[i]),
                ('track','termination'),tolerance=1e-7,accepted_substeps=count)
            self.assertTrue(report['comparison_pass'])
        _,valid=call(ps,dict(partial,elapsed_seconds=partial['elapsed_seconds'].at[1].set(.02)))
        np.testing.assert_array_equal(valid,[True,False,True])

    def test_wp5_fresh_batch_reconcile_and_stop(self):
        # Exercise routing and complete-lane inventory; the existing
        # independent scalar physical/solver arithmetic is separately tested.
        import jax,copy
        from unittest.mock import patch
        from types import SimpleNamespace
        from .fullstate import leaf_packet
        from .lf1_r4_candidate import wp2_control_capture
        from .lf1_r4_solver_exit_witness import reconcile_wp2_packet
        with self.assertRaisesRegex(ValueError,'actual canonical reset dispatch HELD'):
            wp2_control_capture(None,None,None,None,None,None,None,SimpleNamespace(nq=36),
                None,None,research_carry='M1',strict_physical=True,horizon=0,reset_only=True)
        lanes=2
        counter=lambda x:np.array(x,np.int32)
        tolerance=np.float32(1e-6)
        start=dict(qpos=np.zeros((lanes,36),np.float32),qvel=np.zeros((lanes,35),np.float32))
        action=np.zeros((lanes,29),np.float32)
        dynamic=dict(start=start,action=action,requested=action.copy(),proposal=dict(applied=action.copy()))
        inputs=dict(model={},identity=dict(model_copy=dict(options=dict(tolerance=float(tolerance)))))
        solve=dict(exit=dict(tolerance=np.full(lanes,tolerance,np.float32)),
            history=dict(attempts=np.ones(lanes,np.int32),history=dict(count=np.ones(lanes,np.int32))))
        packet=dict(mode=counter(1),stage=counter(0),forwards=counter(11),integrations=counter(10),
                    prefix=tuple(dict(solver=solve) for _ in range(10)),
                    endpoint=dict(solver=solve),failed={})
        ops=dict(scope='WP5_FRESH_BATCH_M1',control_index=0,lanes=lanes,pending=None,
                 host_forwards=11,host_integrations=10,operation_sequence_complete=True,
                 forward_counts=[dict(attempts=2,positive_trials=2)]*11,solver_attempts=22,positive_trials=22)
        limits=dict(euler_abs=1e-6,reset_quat_error=1e-5,range_abs=1e-6,force_abs=1e-5)
        lane_report=dict(measurement_valid=True,decision_agreement=True,frozen_gradient_comparison=True,
            frozen_returned_balance_comparison=True,physical_reconstruction_evaluated=True,
            raw_carry_lineage_verified=True,canonical_forward_relation_verified=True,
            canonical_endpoint_relation_verified=True,physical_reconstruction_samples=11,
            post_euler_joint_excess_max=0.,velocity_rounding_residual_max=0.,
            translational_joint_rounding_residual_max=0.,quaternion_rounding_residual_max=0.,
            quaternion_norm_error_max=0.,endpoint_normalized=False,endpoint_view_difference=dict(qpos=0.,qvel=0.),
            physical_reports=[dict(contact_measurement_valid=True,range_error_max=0.,force_error_max=0.,
                strict_contact_screen=True,range_excess_max=dict(ctrl=0.))]*11,
            solver_reports=[dict(measurement_valid=True,attempts=1,positive_trials=1,boundary_residual_max=dict(force=0.))]*11)
        from .lf1_r4_solver_exit_witness import decode_wp2_packet
        dense=leaf_packet(jax,np,packet,268435456)
        view=decode_wp2_packet(dense,batch=True,wp5_batch=True)['endpoint']['solver']['exit']['tolerance']
        self.assertFalse(view.flags.writeable)
        self.assertTrue(np.shares_memory(view,np.frombuffer(dense,np.uint8)))
        with self.assertRaisesRegex(ValueError,'leaf digest'):
            decode_wp2_packet(dense[:-1]+bytes([dense[-1]^1]),batch=True,wp5_batch=True)
        def check(value,operation=ops,search_rule=None):
            return reconcile_wp2_packet(leaf_packet(jax,np,value,268435456),operation,inputs,limits,{},0,
                full_control=True,wp4_dynamic=dynamic,adaptive=search_rule is None,wp5_batch=True,search_rule=search_rule)
        module='research.locomotion_foundation.lf1_r4_solver_exit_witness.'
        with patch(module+'read_wp4_target',return_value=dict(measurement_valid=True)), \
             patch(module+'read_wp2_control',return_value=lane_report) as reader:
            result=check(packet)
            self.assertTrue(result['accepted_control'])
            self.assertFalse(result['archive_initial_qpos_qvel_bound'] or result['runtime_authorized'])
            self.assertEqual([c.args[2] for c in reader.call_args_list],[0,1])
            last=reconcile_wp2_packet(leaf_packet(jax,np,packet,268435456),dict(ops,control_index=31),
                inputs,limits,{},31,full_control=True,wp4_dynamic=dynamic,adaptive=True,wp5_batch=True)
            self.assertTrue(last['accepted_control'])
            self.assertEqual(last['mode'],'M1')
            # The C2 accepted rows reuse the same ordered lane dispatcher.
            # Mock arithmetic here only; the coordinator and reference tests
            # separately exercise same-solve and physical numerical evidence.
            from .lf1_r4_candidate import WP5_R5_SEARCH_RULE
            c2_targets=np.arange(10*lanes*29,dtype=np.float32).reshape(10,lanes,29)*np.float32(.001)
            c2=dict(packet,prefix=tuple(dict(solver=solve,physics=dict(fixture=np.zeros(lanes,np.float32))) for _ in range(10)),
                c2_attempts=tuple(dict(point=dict(applied=action.copy()),attempts=(dict(
                source=counter(1),input_warmstart=np.zeros((lanes,35),np.float64),lane_ids=np.arange(lanes,dtype=np.int32)),)) for _ in range(10)))
            c2_dynamic=dict(dynamic,start=dict(start,qacc_warmstart=np.zeros((lanes,35),np.float64)))
            c2_ops=dict(ops,scope='WP5_C2_HELD_M1',lane_forwards=11*lanes)
            c2_review=dict(applied_targets=c2_targets,correction_forwards=0,correction_lane_forwards=0,
                correction_target_changes_by_lane=[0]*lanes,rejected_solver_reports=[],rejected_physical_reports=[],
                held_operation_counts_verified=True)
            reader.reset_mock()
            with patch(module+'read_c2_held_capture',return_value=c2_review):
                cr=reconcile_wp2_packet(leaf_packet(jax,np,c2,268435456),c2_ops,inputs,limits,{},0,
                    full_control=True,wp4_dynamic=c2_dynamic,wp5_batch=True,
                    search_rule=WP5_R5_SEARCH_RULE,c2_held=True)
                self.assertTrue(cr['accepted_control'] and cr['all_attempts_replayed'])
                self.assertFalse(cr['runtime_authorized'])
                for k,call in enumerate(reader.call_args_list):
                    self.assertEqual(call.args[2],k)
                    self.assertTrue(call.kwargs['c2_held'])
                    self.assertEqual(set(call.args[0]),{'mode','stage','forwards','integrations','prefix','endpoint','failed'})
                    np.testing.assert_array_equal(call.kwargs['candidate_target'],c2_targets[:,k])
                self.assertEqual(reader.call_count,lanes)
            reader.reset_mock()
            bad=copy.deepcopy(packet)
            bad['endpoint']['solver']['exit']['tolerance']=np.full(1,tolerance,np.float32)
            with self.assertRaises(ValueError):check(bad)
            with self.assertRaises(ValueError):check(packet,dict(ops,solver_attempts=21))
            reader.reset_mock()
            stop=dict(packet,stage=counter(1),forwards=counter(1),integrations=counter(0),
                prefix=(),endpoint={},failed={"['solver']['exit']['tolerance']|<f4":np.full(lanes,tolerance,np.float32).view(np.uint32),
                    "['solver']['history']['attempts']|<i4":np.ones(lanes,np.int32),
                    "['solver']['history']['history']['count']|<i4":np.ones(lanes,np.int32),
                    "['data'].qpos|<f4":start['qpos'].view(np.uint32)})
            sr=check(stop,dict(ops,host_forwards=1,host_integrations=0,operation_sequence_complete=False,
                forward_counts=[dict(attempts=2,positive_trials=2)],solver_attempts=2,positive_trials=2))
            self.assertFalse(sr['accepted_control'] or sr['independent_stop_cause_verified'])
            self.assertTrue(sr['whole_batch_stop_retained'])
            reader.assert_not_called()
            from .lf1_r4_candidate import WP5_R5_SEARCH_RULE
            stop['stage']=counter(7)
            stop_ops=dict(ops,host_forwards=1,host_integrations=0,operation_sequence_complete=False,
                forward_counts=[dict(attempts=2,positive_trials=2)],solver_attempts=2,positive_trials=2)
            base=dict(failed_target_identity=True,prefix_raw_carry_lineage_verified=True)
            ok=dict(base,failed_viability_detail=[],independent_physical_stop_replayed=False)
            bad=dict(base,failed_viability_detail=[dict(joint_index=0)],independent_physical_stop_replayed=True)
            reader.side_effect=[ok,bad]
            sr=check(stop,stop_ops,WP5_R5_SEARCH_RULE)
            self.assertFalse(sr['accepted_control'])
            self.assertTrue(sr['independent_stop_cause_verified'])
            self.assertEqual((sr['viable_lanes'],sr['violated_lanes'],sr['unknown_lanes']),(1,1,0))
            self.assertEqual([x.args[2] for x in reader.call_args_list],[0,1])
            reader.side_effect=[ok,dict(bad,failed_viability_detail=None)]
            sr=check(stop,stop_ops,WP5_R5_SEARCH_RULE)
            self.assertFalse(sr['accepted_control'] or sr['independent_stop_cause_verified'])
            self.assertEqual(sr['unknown_lanes'],1)

    def test_wp5_preventive_terminal_warning_is_scoped(self):
        import numpy as np
        from .lf1_r4_candidate import _wp5_point_joint_risk
        bounds=np.tile(np.array([-.2618,.2618],np.float64),(29,1))
        q=np.zeros((3,29),np.float32);v=np.zeros_like(q)
        q[0,0]=-.24117;v[0,0]=-3.96619
        q[1,0]=-.24117;v[1,0]=3.96619
        q[2,0]=.245;v[2,0]=1.
        _,risk=_wp5_point_joint_risk(np,bounds,q,v,horizon=.02)
        np.testing.assert_array_equal(risk.any(axis=1),[True,False,True])
        _,old=_wp5_point_joint_risk(np,bounds,q,v)
        np.testing.assert_array_equal(old.any(axis=1),[True,False,False])
        with self.assertRaises(ValueError):_wp5_point_joint_risk(np,bounds,q,v,horizon=1.)
        # V2 detects acceleration towards either boundary even from rest,
        # preserves the strict hard bound, and does not warn on inward motion.
        q=np.zeros((4,29),np.float32);v=np.zeros_like(q);a=np.zeros_like(q,dtype=np.float64)
        q[:,0]=[-.26,.26,-.26,.26];a[:,0]=[-40.,40.,40.,-40.]
        _,risk=_wp5_point_joint_risk(np,bounds,q,v,horizon=.02,acceleration=a,reserve=.001)
        np.testing.assert_array_equal(risk.any(axis=1),[True,True,False,False])
        with self.assertRaises(ValueError):
            _wp5_point_joint_risk(np,bounds,q,v,acceleration=a,reserve=.001)

    def test_wp5_preventive_terminal_reset_reader(self):
        import jax
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .fullstate import leaf_packet
        from .lf1_p1_chain import write_packet
        from .lf1_r4_solver_exit_witness import read_wp5_reset_edge
        D=namedtuple('PreventiveData','qpos qvel ctrl qacc_warmstart')
        S=namedtuple('PreventiveState','data obs reward done info')
        T=namedtuple('PreventiveTransition','observation action reward discount next_observation extras')
        closed=np.array([True,False]);false=np.zeros(2,np.bool_)
        q=np.zeros((2,36),np.float32);q[:,3]=1.;q[0,7]=-.285
        v=np.zeros((2,35),np.float32);v[0,6]=-1.
        target=np.zeros((2,29),np.float32)
        obs={k:np.ones((2,n),np.float32) for k,n in (('state',103),('privileged_state',216))}
        keys=np.asarray(jax.random.split(jax.random.PRNGKey(17),2))
        ep=np.array([0,3],np.int32)
        info=dict(step=np.array([12,9],np.int32),lf0_native_done=false,
                  lf0_fixture_terminal=false,lf1_viability_terminal=closed)
        acceleration=np.zeros((2,35),np.float64)
        terminal=S(D(q,v,target,acceleration),obs,np.array([-.2,1.],np.float32),closed.astype(np.float32),info)
        q_reset=q.copy();q_reset[0,7]=0.
        post_obs={k:x.copy() for k,x in obs.items()}
        for x in post_obs.values():x[0]=0.
        post_keys=keys.copy();post_keys[0]=np.asarray(jax.random.split(keys[0])[0])
        fresh=S(D(q_reset,np.zeros_like(v),target,acceleration),post_obs,np.array([0.,1.],np.float32),
                np.zeros(2,np.float32),dict(info,step=np.array([0,9],np.int32),lf1_viability_terminal=false))
        transition=T(obs,target,terminal.reward,(~closed).astype(np.float32),obs,
                     dict(state_extras=dict(lf0_closed=closed,lf0_terminal=closed,
                         truncation=np.zeros(2,np.float32),lf0_episode=ep,
                         lf0_successor_episode=ep+closed.astype(np.int32))))
        edge={'terminal_00.leaf':dict(state=terminal,reset_keys=keys,episodes=ep,closed=closed),
              'post_00.leaf':dict(state=fresh,reset_keys=post_keys,episodes=ep+closed.astype(np.int32)),
              'transition_00.leaf':transition}
        with TemporaryDirectory() as td:
            def emit(name,values):
                out=Path(td)/name;out.mkdir()
                receipts={k:write_packet(out/k,leaf_packet(jax,np,x,16777216),16777216)
                          for k,x in values.items()}
                return out,receipts
            out,receipts=emit('valid',edge)
            result=read_wp5_reset_edge(jax,np,out,0,receipts,viability_terminal_model=model())
            self.assertEqual(result['closed_lanes'],1)
            self.assertEqual(result['preventive_terminal_count'],1)
            v2=read_wp5_reset_edge(jax,np,out,0,receipts,viability_terminal_model=model(),
                viability_rule='ACCEPTED_BOUNDARY_OUTWARD_20MS_V2')
            self.assertEqual(v2['preventive_terminal_count'],1)
            # V3: geometry-only terminal, with no joint warning. Both reset
            # and open-lane carry are still validated by the persisted reader.
            geometry_edge=dict(edge)
            geometry_edge['terminal_00.leaf']=dict(edge['terminal_00.leaf'],
                state=terminal._replace(data=D(np.zeros_like(q),np.zeros_like(v),target,acceleration),
                    info=dict(info,lf1_geometry_warning=closed)))
            geometry_edge['post_00.leaf']=dict(edge['post_00.leaf'],
                state=fresh._replace(data=D(np.zeros_like(q_reset),np.zeros_like(v),target,acceleration),
                    info=dict(fresh.info,lf1_geometry_warning=false)))
            out_geom,receipts_geom=emit('geometry-only',geometry_edge)
            v3=read_wp5_reset_edge(jax,np,out_geom,0,receipts_geom,viability_terminal_model=model(),
                viability_rule='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3',geometry_warning=closed)
            self.assertEqual(v3['geometry_warning_count'],1)
            self.assertEqual(v3['preventive_terminal_count'],1)
            self.assertEqual(v3['nominal_operating_band']['endpoint_band_lanes'],0)
            with self.assertRaisesRegex(ValueError,'independent boundary geometry identity'):
                read_wp5_reset_edge(jax,np,out_geom,0,receipts_geom,viability_terminal_model=model(),
                    viability_rule='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3',geometry_warning=false)
            # A stationary near-boundary joint is not a V1 warning; the
            # accepted acceleration operand must affect the V2 decision.
            q_acc=q.copy();q_acc[0,7]=-.298
            a_acc=acceleration.copy();a_acc[0,6]=-40.
            acc_edge=dict(edge)
            acc_edge['terminal_00.leaf']=dict(edge['terminal_00.leaf'],
                state=terminal._replace(data=D(q_acc,np.zeros_like(v),target,a_acc)))
            out_acc,receipts_acc=emit('acceleration-only',acc_edge)
            self.assertEqual(read_wp5_reset_edge(jax,np,out_acc,0,receipts_acc,
                viability_terminal_model=model(),viability_rule='ACCEPTED_BOUNDARY_OUTWARD_20MS_V2')
                ['preventive_terminal_count'],1)
            with self.assertRaisesRegex(ValueError,'independent preventive terminal identity'):
                read_wp5_reset_edge(jax,np,out_acc,0,receipts_acc,viability_terminal_model=model())
            self.assertTrue(result['open_lane_leaf_identity'])
            self.assertTrue(result['reset_rng_episode_continuity'])
            with self.assertRaisesRegex(ValueError,'terminal policy scope'):
                read_wp5_reset_edge(jax,np,out,0,receipts)
            bad=dict(edge)
            bad['terminal_00.leaf']=dict(edge['terminal_00.leaf'],
                state=terminal._replace(info=dict(info,lf1_viability_terminal=false)))
            out,receipts=emit('tampered-reason',bad)
            with self.assertRaisesRegex(ValueError,'independent preventive terminal identity'):
                read_wp5_reset_edge(jax,np,out,0,receipts,viability_terminal_model=model())

    def test_wp5_multi_joint_braking_proposal(self):
        from .lf1_r4_candidate import wp5_c2_braking_point
        from .lf1_r4_solver_exit_witness import read_wp5_c2_braking_point
        m=model()
        q=np.zeros((1,29),np.float32);v=np.zeros_like(q)
        q[0,:2]=[.295,-.295];v[0,:2]=[1.,-1.]
        u=np.zeros_like(q);lo=np.full_like(q,-.3);hi=np.full_like(q,.3)
        mass=np.eye(35,dtype=np.float64)[None];mass[:,6,6]=mass[:,7,7]=.01
        prior=dict(mass=mass,trace=dict(efc_J=np.zeros((1,96,35),np.float64),
            ctrl=u,qacc=np.zeros((1,35),np.float64)),
            solver=dict(exit=dict(efc_D=np.zeros((1,96),np.float64),
                                   active=np.zeros((1,96),np.bool_))))
        point=dict(applied=u,lower=lo,upper=hi)
        single=wp5_c2_braking_point(np,m,q,v,point,prior)
        coupled=wp5_c2_braking_point(np,m,q,v,point,prior,multi_joint=True)
        independent=read_wp5_c2_braking_point(m,q,v,point,prior,multi_joint=True)
        self.assertEqual(coupled.tobytes(),independent.tobytes())
        self.assertLess(coupled[0,0],0.)
        self.assertGreater(coupled[0,1],0.)
        self.assertEqual(single[0,1],0.)
        self.assertTrue(np.all(coupled>=lo) and np.all(coupled<=hi))
        # Forecast clipping in the cross-control path cannot enlarge the
        # current point box, even if the two boxes conflict.
        narrow=dict(applied=u,lower=np.full_like(q,-.001),upper=np.full_like(q,.001))
        eligible=np.ones(1,np.bool_)
        proposed=wp5_c2_braking_point(np,m,q,v,narrow,prior,allowed=eligible,multi_joint=True)
        reference=read_wp5_c2_braking_point(m,q,v,narrow,prior,allowed=eligible,multi_joint=True)
        self.assertEqual(proposed.tobytes(),reference.tobytes())
        self.assertTrue(np.all(proposed>=narrow['lower']) and np.all(proposed<=narrow['upper']))

    def test_wp5_joint_braking_requires_a_new_solve(self):
        from .lf1_r4_candidate import one_step_viability,wp5_c2_geometry_viability,wp5_c2_braking_point
        from .lf1_r4_solver_exit_witness import read_one_step_viability,read_wp5_c2_coupled_geometry,read_wp5_c2_braking_point
        m=model()
        m['reset_geometry']=dict(collision_pose=dict(pairs=[[8,55],[22,71],[17,31]],
                ids=[8,55,22,71,17,31],clearance=1e-6))
        q=np.zeros((2,36),np.float32);q[:,3]=1.;q[0,7]=.299
        v=np.zeros((2,35),np.float32);v[0,6]=1.
        u=np.zeros((2,29),np.float32);u[0,0]=.29
        acc=np.zeros((2,35),np.float64)
        mass=np.repeat(np.eye(35,dtype=np.float64)[None],2,axis=0);mass[:,6,6]=.01
        jac=np.zeros((2,96,35),np.float64);weight=np.zeros((2,96),np.float64)
        active=weight.astype(np.bool_)
        kwargs=dict(research_carry='M1',research_batch=True)
        with self.assertRaisesRegex(ValueError,'conditional joint hull outside'):
            one_step_viability(np,m,u,u,q[:,7:],v[:,6:],acc[:,6:],**kwargs)
        gate=one_step_viability(np,m,u,u,q[:,7:],v[:,6:],acc[:,6:],joint_proposal=True,**kwargs)
        read=read_one_step_viability(m,u,u,q[:,7:],v[:,6:],acc[:,6:],gate,**kwargs)
        self.assertEqual([row['applied_in_conditional_interval'] for row in read['rows']],[False,True])
        def gaps(pose):return np.ones((len(pose),3),np.float64)
        obs=dict(qpos=q,qvel=v,mass=mass,trace=dict(ctrl=u,qacc=acc,efc_J=jac),
                 solver=dict(exit=dict(efc_D=weight,active=active)))
        proposed=wp5_c2_geometry_viability(np,m,gaps,q,v,acc,mass,u,gate,constraint=(jac,weight,active))
        cold=read_wp5_c2_coupled_geometry(m,gaps,obs,gate)
        self.assertEqual(proposed['replacement'].tobytes(),cold['replacement'].tobytes())
        reserve=dict(force_only_first=True,recover_closing_gap=True,closing_gap_steps=11,joint_reserve=.0004)
        buffered=wp5_c2_geometry_viability(np,m,gaps,q,v,acc,mass,u,gate,
            constraint=(jac,weight,active),**reserve)
        cold=read_wp5_c2_coupled_geometry(m,gaps,obs,gate,**reserve)
        self.assertEqual(buffered['replacement'].tobytes(),cold['replacement'].tobytes())
        self.assertLess(buffered['replacement'][0,0],proposed['replacement'][0,0])
        self.assertEqual(buffered['replacement'][1].tobytes(),u[1].tobytes())
        self.assertEqual(buffered['lane_feasible'].tobytes(),proposed['lane_feasible'].tobytes())
        original=u.copy()
        target=proposed['replacement']
        self.assertLess(target[0,0],original[0,0])
        self.assertEqual(target[1].tobytes(),original[1].tobytes())
        self.assertEqual(target[0,1:].tobytes(),original[0,1:].tobytes())
        resolved=acc[:,6:]+75.*(target.astype(np.float64)-original)/mass[:,6:,6:].diagonal(axis1=1,axis2=2)
        gate=one_step_viability(np,m,original,target,q[:,7:],v[:,6:],resolved,**kwargs)
        self.assertTrue(read_one_step_viability(m,original,target,q[:,7:],v[:,6:],resolved,gate,
                                                **kwargs)['applied_in_conditional_interval'])
        point=project_c1(np,m,u,q[:,7:],v[:,6:],q[:,7:],q[:,7:],archived_target=True)
        braking=wp5_c2_braking_point(np,m,q[:,7:],v[:,6:],point,obs)
        self.assertEqual(braking.tobytes(),read_wp5_c2_braking_point(
            m,q[:,7:],v[:,6:],point,obs).tobytes())
        self.assertLess(braking[0,0],point['applied'][0,0])
        self.assertEqual(braking[1].tobytes(),point['applied'][1].tobytes())
        allowed=np.array([True,False])
        first=wp5_c2_braking_point(np,m,q[:,7:],v[:,6:],point,obs,allowed=allowed)
        self.assertEqual(first.tobytes(),read_wp5_c2_braking_point(
            m,q[:,7:],v[:,6:],point,obs,allowed=allowed).tobytes())
        self.assertEqual(first[1].tobytes(),point['applied'][1].tobytes())
        excluded=wp5_c2_braking_point(np,m,q[:,7:],v[:,6:],point,obs,allowed=~allowed)
        self.assertEqual(excluded.tobytes(),point['applied'].tobytes())

    def test_robust_interval(self):
        q=np.zeros(29,np.float32);a=np.ones_like(q);p=project_c1(np,model(),a,q,q,q-.05,q+.05)
        self.assertTrue(np.all(p['applied'].astype(np.float64)<=10/75-float(np.float32(.05))))
        self.assertTrue(read_projection(np,model(),a,q,q,q-.05,q+.05,p)['measurement_valid'])
        m=model();m['actuator_gravity_compensation']=False
        # Conditional increment box, not a certified acceleration bound.
        z=np.zeros((10,29),np.float64);dv=np.full_like(z,.01)
        motion=(-dv,dv,z,z)
        p=project_c1(np,m,a,q,q,None,None,archived_target=True,motion_bounds=motion)
        self.assertTrue(read_projection(np,m,a,q,q,None,None,p,archived_target=True,motion_bounds=motion)['measurement_valid'])
        self.assertTrue(p['conditional_interval_only'])
        self.assertFalse(p['motion']['bounds_verified'] or p['reachability_certified'])
        self.assertTrue(np.all(p['force_rounding_bound']>0))
        # Same-solve successor: exact device dt, both carries, no replacing
        # the already evaluated target with a proposal after the solve.
        from .lf1_r4_candidate import one_step_viability
        from .lf1_r4_solver_exit_witness import read_one_step_viability
        for mode,dtp in (('M1',np.float32),('M2',np.float64)):
            q0=q.astype(dtp);v0=q0.copy();acc=np.zeros(29,np.float64);acc[0]=-1000.
            point=project_c1(np,m,a,q0,v0,q0,q0,archived_target=True)['applied']
            gate=one_step_viability(np,m,a,point,q0,v0,acc,research_carry=mode)
            self.assertFalse(gate['applied_in_conditional_interval'])
            target=gate['projection']['applied']
            gate=one_step_viability(np,m,a,target,q0,v0,acc,research_carry=mode)
            self.assertTrue(gate['applied_in_conditional_interval'])
            dt=float(np.float32(.002));vv=v0.astype(np.float64)+dt*acc
            qq=q0.astype(np.float64)+dt*vv
            post=dict(wide_q=qq,wide_v=vv,carry_q=qq.astype(dtp),carry_v=vv.astype(dtp))
            check=read_one_step_viability(m,a,target,q0,v0,acc,gate,research_carry=mode,post=post)
            self.assertTrue(check['conditional_step_accepted'])
            self.assertEqual(check,read_one_step_viability(m,a,target,q0,v0,acc,None,research_carry=mode,post=post))
            self.assertFalse(check['actual_dynamics_verified'] or check['runtime_authorized'])
            post['wide_q']=qq.copy();post['wide_q'][0]+=.001
            self.assertFalse(read_one_step_viability(m,a,target,q0,v0,acc,gate,
                                research_carry=mode,post=post)['conditional_step_accepted'])
            import copy
            bad=copy.deepcopy(gate);bad['applied'][0]=point[0]
            with self.assertRaisesRegex(ValueError,'WP3 immutable evaluated target'):
                read_one_step_viability(m,a,target,q0,v0,acc,bad,research_carry=mode)
            bad=copy.deepcopy(gate);bad['wide_q_lower'][0]=0.
            with self.assertRaisesRegex(ValueError,'WP3 independent Euler enclosure'):
                read_one_step_viability(m,a,target,q0,v0,acc,bad,research_carry=mode)
            huge=acc.copy();huge[0]=-1e6
            with self.assertRaisesRegex(ValueError,'R4 conditional joint hull outside'):
                one_step_viability(np,m,a,target,q0,v0,huge,research_carry=mode)
        # A batch is atomic: one nonviable lane must block the whole batch.
        qs=np.stack((q,q));vs=qs.copy();req=np.stack((a,a))
        acc=np.zeros((2,29),np.float64);acc[1,0]=-1000.
        point=project_c1(np,m,req,qs,vs,qs,qs,archived_target=True)['applied']
        bg=one_step_viability(np,m,req,point,qs,vs,acc,research_carry='M1',research_batch=True)
        br=read_one_step_viability(m,req,point,qs,vs,acc,bg,research_carry='M1',research_batch=True)
        self.assertEqual(bg['lane_feasible'].tolist(),[True,False])
        self.assertFalse(br['applied_in_conditional_interval'])
        raw_detail=read_one_step_viability(m,req[1],point[1],qs[1],vs[1],acc[1],None,
            research_carry='M1',detail=True)
        self.assertEqual([x['joint_index'] for x in raw_detail['violations']],[0])
        self.assertFalse(raw_detail['violations'][0]['upper_force_ok'])
        self.assertTrue(raw_detail['violations'][0]['position_hull_ok'])
        self.assertEqual(read_one_step_viability(m,req[0],point[0],qs[0],vs[0],acc[0],None,
            research_carry='M1',detail=True)['violations'],[])
        target=bg['projection']['applied']
        bg=one_step_viability(np,m,req,target,qs,vs,acc,research_carry='M1',research_batch=True)
        dt=float(np.float32(.002));vv=vs.astype(np.float64)+dt*acc;qq=qs.astype(np.float64)+dt*vv
        post=dict(wide_q=qq,wide_v=vv,carry_q=qq.astype(np.float32),carry_v=vv.astype(np.float32))
        br=read_one_step_viability(m,req,target,qs,vs,acc,bg,research_carry='M1',research_batch=True,post=post)
        self.assertTrue(br['conditional_step_accepted'])
        def replay():
            return read_one_step_viability(m,req,target,qs,vs,acc,None,
                research_carry='M1',research_batch=True,post=post)
        self.assertEqual(replay(),br)
        # Reuse complete exact same-substep proofs, not merely lane IDs.
        proof_cache={}
        self.assertEqual(read_one_step_viability(m,req,target,qs,vs,acc,bg,
            research_carry='M1',research_batch=True,proof_cache=proof_cache),
            read_one_step_viability(m,req,target,qs,vs,acc,bg,
            research_carry='M1',research_batch=True))
        self.assertEqual(len(proof_cache),2)
        self.assertEqual(read_one_step_viability(m,req,target,qs,vs,acc,bg,
            research_carry='M1',research_batch=True,post=post,proof_cache=proof_cache),br)
        self.assertEqual(len(proof_cache),2)
        solves={}
        for tokens,size in (([0,1],2),([0,3],3),([0,3],3)):
            self.assertEqual(read_one_step_viability(m,req,target,qs,vs,acc,bg,
                research_carry='M1',research_batch=True,post=post,proof_cache=solves,proof_tokens=tokens),br)
            self.assertEqual(len(solves),size)
        changed_gate=copy.deepcopy(bg)
        changed_gate['projection']['lower'][0,0]=np.nextafter(
            changed_gate['projection']['lower'][0,0],np.float32(np.inf))
        with self.assertRaises(ValueError):
            read_one_step_viability(m,req,target,qs,vs,acc,changed_gate,
                research_carry='M1',research_batch=True,proof_cache=proof_cache)
        changed_post={k:x.copy() for k,x in post.items()}
        changed_post['wide_v'][1,0]+=.001
        self.assertFalse(read_one_step_viability(m,req,target,qs,vs,acc,bg,
            research_carry='M1',research_batch=True,post=changed_post,
            proof_cache=proof_cache)['conditional_step_accepted'])
        changed_model=copy.deepcopy(m);changed_model['rows'][0]['gain'][0]*=2
        with self.assertRaises(ValueError):
            read_one_step_viability(changed_model,req,target,qs,vs,acc,bg,
                research_carry='M1',research_batch=True,proof_cache=proof_cache)
        bad=copy.deepcopy(bg);bad['lane_feasible'][0]=False
        with self.assertRaises(ValueError):
            read_one_step_viability(m,req,target,qs,vs,acc,bad,research_carry='M1',research_batch=True)
        post['wide_v'][1,0]+=.001
        self.assertEqual([r['conditional_step_accepted'] for r in replay()['rows']],[True,False])
        self.assertFalse(read_one_step_viability(m,req,target,qs,vs,acc,bg,
                         research_carry='M1',research_batch=True,post=post)['conditional_step_accepted'])
        # Full-control fixed-target gate: ten independent successor checks
        # use each current state, not the first acceleration as a bound.
        q0=q.copy();v0=q.copy();u=q.copy();rows=[]
        dt=float(np.float32(.002))
        for i in range(10):
            acc=np.full(29,.1*(i+1),np.float64)
            gate=one_step_viability(np,m,u,u,q0,v0,acc,research_carry='M1')
            wide_v=v0.astype(np.float64)+dt*acc;wide_q=q0.astype(np.float64)+dt*wide_v
            post=dict(wide_q=wide_q,wide_v=wide_v,carry_q=wide_q.astype(np.float32),carry_v=wide_v.astype(np.float32))
            self.assertTrue(read_one_step_viability(m,u,u,q0,v0,acc,gate,research_carry='M1',post=post)['conditional_step_accepted'])
            rows.append(dict(physics=dict(trace=dict(ctrl=u.copy()))))
            q0,v0=post['carry_q'],post['carry_v']
        # On-policy identity only: synthetic complete control + terminal
        # evidence, not actual reward or Actor evaluation.
        from .lf1_r4_solver_exit_witness import read_full_control_transition
        obs=dict(state=np.zeros(103,np.float32),privileged_state=np.zeros(216,np.float32))
        raw=np.linspace(-1.,1.,29,dtype=np.float32);act=np.tanh(raw)
        sampled=dict(observation=obs,action=act,policy_extras=dict(raw_action=raw,log_prob=np.asarray(-5.,np.float32)),
                     requested_target=np.full(29,.01,np.float32))
        endq=np.r_[np.zeros(7,np.float32),q0];endv=np.r_[np.zeros(6,np.float32),v0]
        terminal=dict(observation={k:x+np.float32(1.) for k,x in obs.items()},reward=np.asarray(.2,np.float32),
                      done=np.asarray(False),timeout=np.asarray(True),qpos=endq,qvel=endv)
        record=dict(mode=1,stage=0,forwards=11,integrations=10,prefix=tuple(rows),
                    endpoint=dict(qpos=endq,qvel=endv,trace=dict(ctrl=u)))
        import hashlib
        digest=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
        review=dict(mode='M1',lanes=[4],accepted_control=True,operation_complete=True,
                    reports=[dict(full_control_prefix_replayed=10,
                        requested_target_sha256=digest(sampled['requested_target']),
                        applied_target_sha256=digest(u),terminal_qpos_sha256=digest(endq),terminal_qvel_sha256=digest(endv))])
        transition=dict(observation=obs,action=act,reward=terminal['reward'],discount=np.asarray(0.,np.float32),
             next_observation=terminal['observation'],extras=dict(policy_extras=sampled['policy_extras'],
                state_extras=dict(truncation=np.asarray(1.,np.float32),lf0_target=sampled['requested_target'])))
        self.assertTrue(read_full_control_transition(record,review,sampled,terminal,transition)['transport_valid'])
        import copy
        for key,value in (('action',u),('next_observation',obs),('discount',np.asarray(1.,np.float32)),
                          ('reward',np.asarray(0.,np.float32))):
            with self.assertRaises(ValueError):
                read_full_control_transition(record,review,sampled,terminal,dict(transition,**{key:value}))
        other=np.zeros(29,np.float32)
        bad=copy.deepcopy(transition);bad['extras']['state_extras']['lf0_target']=other
        with self.assertRaisesRegex(ValueError,'WP3 PPO independent control binding'):
            read_full_control_transition(record,review,dict(sampled,requested_target=other),terminal,bad)
        bad=copy.deepcopy(transition);bad['extras']['policy_extras']['log_prob']=np.asarray(-4.,np.float32)
        with self.assertRaises(ValueError):read_full_control_transition(record,review,sampled,terminal,bad)
        bad=copy.deepcopy(record);bad['prefix'][5]['physics']['trace']['ctrl'][0]=.001
        with self.assertRaises(ValueError):read_full_control_transition(bad,review,sampled,terminal,transition)
        with self.assertRaises(ValueError):read_full_control_transition(dict(record,stage=7,integrations=4),review,sampled,terminal,transition)
        # WP4 explicit dual terminal view with actual WP3 endpoint quaternion
        # bits, but SYNTHETIC policy/observation/reward/density (not an actual rollout).
        rawq=endq.copy();evalq=endq.copy()
        rawq[3:7]=np.array([1056386136,991352962,999775846,1063268435],np.uint32).view(np.float32)
        evalq[3:7]=np.array([1056386138,991352963,999775847,1063268437],np.uint32).view(np.float32)
        rr=copy.deepcopy(record);rr['prefix'][-1]['physics']['trace'].update(post_qpos=rawq,post_qvel=endv)
        rr['endpoint']['qpos']=evalq
        logits=np.zeros(58,np.float32);target_logits=logits.copy();target_logits[0]=.01
        raw=np.full(29,.1,np.float32);act=np.tanh(raw)
        req=(abs(act)*np.float32(.3)).astype(np.float32)
        ss=dict(sampled,action=act,requested_target=req,policy_extras=dict(raw_action=raw,
            log_prob=np.asarray(density_reference(np,raw,logits),np.float32)))
        tt=dict(terminal,qpos=evalq,raw_qpos=rawq,raw_qvel=endv)
        rv=copy.deepcopy(review);rv['reports'][0].update(requested_target_sha256=digest(req),
            terminal_qpos_sha256=digest(evalq),raw_terminal_qpos_sha256=digest(rawq),
            raw_terminal_qvel_sha256=digest(endv),endpoint_normalized=True,raw_carry_lineage_verified=True,
            canonical_forward_relation_verified=True,canonical_endpoint_relation_verified=True)
        tx=dict(transition,action=act,extras=dict(policy_extras=ss['policy_extras'],
            state_extras=dict(truncation=np.asarray(1.,np.float32),lf0_target=req,lf0_applied_target=u)))
        den=dict(behavior_logits=logits,target_logits=target_logits,
            target_log_prob=np.asarray(density_reference(np,raw,target_logits),np.float32))
        kw=dict(canonical=True,model=m,limits=dict(reset_quat_error=1e-5,action_abs=1e-6,logprob_abs=1e-4),density=den)
        checked=read_full_control_transition(rr,rv,ss,tt,tx,**kw)
        self.assertTrue(checked['transport_valid'] and checked['raw_evaluated_terminal_bound'] and checked['behavior_density_recomputed'])
        self.assertFalse(checked['actual_collector_verified'] or checked['actual_ppo_loss_verified'])
        for bad in (dict(tt,raw_qpos=evalq),dict(tt,qpos=rawq),dict(tt,raw_qvel=endv+1)):
            with self.assertRaises(ValueError):read_full_control_transition(rr,rv,ss,bad,tx,**kw)
        bad=copy.deepcopy(tx);bad['extras']['state_extras']['lf0_applied_target']=req
        with self.assertRaises(ValueError):read_full_control_transition(rr,rv,ss,tt,bad,**kw)
        bad=dict(den,target_log_prob=np.asarray(0.,np.float32))
        with self.assertRaises(ValueError):read_full_control_transition(rr,rv,ss,tt,tx,**dict(kw,density=bad))
        from .lf1_r4_solver_exit_witness import read_wp3_pass_archive
        with self.assertRaises(ValueError):read_wp3_pass_archive(b'',retained_root='.',inputs={},limits={},metadata={})
        # The offline fixed-state reference must re-solve each new target.
        # Synthetic identity mass/zero constraints: no simulator dispatch.
        from .lf1_r4_solver_exit_witness import reference_target_step
        orig=np.full(29,.2,np.float32)
        tau=75.*orig.astype(np.float64);joint=np.clip(tau,-10.,10.)
        force=np.r_[np.zeros(6),joint];smooth=force.copy();smooth[6]-=1010.
        mass=np.eye(35,dtype=np.float64)
        trace=dict(ctrl=orig,qpos=np.zeros(36,np.float32),qvel=np.zeros(35,np.float32),
            qacc=smooth.copy(),qacc_smooth=smooth.copy(),qfrc_smooth=smooth.copy(),
            actuator_moment=np.eye(35,dtype=np.float64)[6:],actuator_length=q.copy(),
            actuator_force=tau,qfrc_actuator=force,efc_J=np.zeros((96,35),np.float64),
            efc_aref=np.zeros(96,np.float64))
        witness=dict(efc_D=np.zeros(96,np.float64),efc_frictionloss=np.zeros(96,np.float64),
            meaninertia=np.asarray(1.,np.float32),tolerance=np.asarray(1e-8,np.float32))
        metadata=dict(ne=np.asarray(0,np.int32),nf=np.asarray(0,np.int32),
            cone=np.asarray(0,np.int32),friction_enabled=np.asarray(True,np.bool_))
        ref=reference_target_step(m,mass,trace,witness,metadata)
        self.assertTrue(ref['fixed_point_found'])
        self.assertGreater(len(ref['history']),1)
        self.assertFalse(ref['history'][0]['gate']['applied_in_conditional_interval'])
        self.assertTrue(ref['history'][-1]['gate']['applied_in_conditional_interval'])
        self.assertEqual(ref['actual_candidate_forward_calls']+ref['actual_integrations'],0)
        # A full-control forecast is held and can reject an impossible hull.
        zero=np.zeros(29,np.float32);zero35=np.zeros(35,np.float64)
        quiet=dict(trace,ctrl=zero,actuator_force=zero.astype(np.float64),
            qfrc_actuator=zero35,qacc=zero35,qacc_smooth=zero35,qfrc_smooth=zero35)
        whole=reference_target_step(m,mass,quiet,witness,metadata,horizon=10)
        self.assertTrue(whole['fixed_point_found'])
        self.assertEqual(whole['history'][-1]['forecast_step_accepted'],(True,)*10)
        self.assertFalse(whole['reachability_certified'] or whole['runtime_authorized'])
        self.assertEqual(whole['actual_candidate_forward_calls']+whole['actual_integrations'],0)
        fast=zero35.copy();fast[6]=-10000.
        impossible=dict(quiet,qacc=fast,qacc_smooth=fast,qfrc_smooth=fast)
        stopped=reference_target_step(m,mass,impossible,witness,metadata,horizon=10)
        self.assertFalse(stopped['fixed_point_found'])
        self.assertIsNone(stopped['candidate_target'])
        self.assertEqual(stopped['forecast_stop'],'R4 conditional joint hull outside')
        changed=np.zeros(29,np.float32)
        alternate=reference_target_step(m,mass,trace,witness,metadata,requested_target=changed)
        self.assertTrue(alternate['fixed_point_found'])
        np.testing.assert_array_equal(alternate['candidate_target'],changed)
        np.testing.assert_array_equal(trace['ctrl'],np.full(29,.2,np.float32))
        with self.assertRaises(ValueError):
            reference_target_step(m,mass,dict(trace,actuator_moment=np.zeros((29,35),np.float64)),witness,metadata)
        # Separate FP32 products plus subtraction must stay in the force box.
        for edge in (p['motion']['reach_lo'],p['motion']['reach_hi']):
            force=np.float32(75)*p['applied']-np.float32(75)*edge.astype(np.float32)
            self.assertTrue(np.all(abs(force)<=10.))
        import copy
        bad=copy.deepcopy(p);bad['force_rounding_bound'][0]=0.
        with self.assertRaises(ValueError):
            read_projection(np,m,a,q,q,None,None,bad,archived_target=True,motion_bounds=motion)
        bad=copy.deepcopy(p);bad['motion']['reach_hi'][0]=0.
        with self.assertRaises(ValueError):
            read_projection(np,m,a,q,q,None,None,bad,archived_target=True,motion_bounds=motion)
        big=np.full_like(z,2.)
        with self.assertRaisesRegex(ValueError,'R4 empty interval'):
            project_c1(np,m,a,q,q,None,None,archived_target=True,motion_bounds=(-big,big,z,z))
        outside=np.full_like(q,.299);vel=np.ones_like(q)
        with self.assertRaisesRegex(ValueError,'R4 conditional joint hull outside'):
            project_c1(np,m,a,outside,vel,None,None,archived_target=True,motion_bounds=(z,z,z,z))
        # No action/logprob rewrite: projection consumes the separately stored
        # target; the original stochastic sample and density remain identical.
        raw=np.linspace(-2,2,29,dtype=np.float32);logits=np.zeros(58,np.float32)
        action=np.tanh(raw);before=(raw.tobytes(),action.tobytes(),density_reference(np,raw,logits).tobytes())
        target=project_c1(np,m,action,q,q,q,q)['requested']
        project_c1(np,m,target,q,q,None,None,archived_target=True,motion_bounds=motion)
        self.assertEqual(before,(raw.tobytes(),action.tobytes(),density_reference(np,raw,logits).tobytes()))
    def test_neutral_conflict(self):
        q=np.full(29,.2,np.float32);a=np.zeros_like(q);p=project_c1(np,model(),a,q,a,q,q)
        self.assertTrue(p['neutral_conflict'].all());self.assertTrue((p['applied']>0).all())
    def test_empty_interval(self):
        q=np.zeros(29,np.float32)
        with self.assertRaises(ValueError):project_c1(np,model(),q,q,q,q-.2,q+.2)
        with self.assertRaises(ValueError):project_c1(np,model(),q,q,q,q+.1,q+.2)
    def test_mutated_target(self):
        q=np.zeros(29,np.float32);p=project_c1(np,model(),q,q,q,q,q);p['applied'][0]=.01
        with self.assertRaises(ValueError):read_projection(np,model(),q,q,q,q,q,p)
    def test_transmission_rejection(self):
        from .lf1_r4_candidate import one_step_viability
        from .lf1_r4_solver_exit_witness import read_one_step_viability
        # Same six-element gear as the actual archived G1 model. Exercise
        # both reader routes, not an abbreviated copy of the force arithmetic.
        import copy
        for mode,dtype in (('M1',np.float32),('M2',np.float64)):
            m=model();q=np.zeros(29,dtype);u=np.zeros(29,np.float32)
            acc=np.zeros(29,np.float64)
            gate=one_step_viability(np,m,u,u,q,q,acc,research_carry=mode)
            for supplied in (gate,None):
                self.assertTrue(read_one_step_viability(m,u,u,q,q,acc,supplied,
                                    research_carry=mode)['applied_in_conditional_interval'])
            for axis in (0,28):
                for gear in ([1.,0.,0.,0.,0.],[1.,0.,0.,0.,0.,0.,0.],
                             [1.,0.,0.,0.,0.,1.],[2.,0.,0.,0.,0.,0.]):
                    bad=copy.deepcopy(m);bad['rows'][axis]['gear']=gear
                    with self.assertRaises(ValueError):
                        one_step_viability(np,bad,u,u,q,q,acc,research_carry=mode)
                    for supplied in (gate,None):
                        with self.assertRaises(ValueError):
                            read_one_step_viability(bad,u,u,q,q,acc,supplied,research_carry=mode)
        m=model();m['rows'][0]['bias'][2]=-1.;q=np.zeros(29,np.float32)
        with self.assertRaises(ValueError):project_c1(np,m,q,q,q,q,q)
    def test_substep_crossing(self):
        q=np.zeros((11,29),np.float32);v=q.copy();u=q[0].copy();q[-1,0]=.4;r=np.zeros((10,29),np.float32)
        p=substep_screen(np,model(),u,q,v,r,r,r,r,r,u,u)
        self.assertEqual(p['new_crossing'],1);self.assertFalse(p['strict_range_screen_pass']);self.assertFalse(p['physical_safety_qualified'])
        z=np.zeros((10,29),np.float64);q.fill(0);v.fill(0)
        from .lf1_r4_candidate import conditional_motion_envelope
        motion=conditional_motion_envelope(np,q[0],v[0],z,z,z,z)
        lo,hi=motion['reach_lo'],motion['reach_hi']
        p=substep_screen(np,model(),u,q,v,r,r,r,r,r,lo,hi,motion_bounds=(z,z,z,z),motion_packet=motion)
        self.assertTrue(p['strict_range_screen_pass'])
        # Velocity increment violates the supplied bound without position escape.
        v[1,0]=.01
        p=substep_screen(np,model(),u,q,v,r,r,r,r,r,lo,hi,motion_bounds=(z,z,z,z),motion_packet=motion)
        self.assertFalse(p['strict_range_screen_pass'])
        self.assertGreater(p['motion_trace']['velocity_increment_violations'],0)
        # Alternate state-feedback treatment, still offline. Every packet is
        # independently replayed; endpoint must keep the last actual target.
        m=model();m['actuator_gravity_compensation']=False
        q.fill(0);v.fill(0)
        req=np.full(29,.2,np.float32)
        q[:10,0]=np.linspace(0,.09,10,dtype=np.float32);q[10]=q[9]
        packets=tuple(project_c1(np,m,req,q[i],v[i],None,None,archived_target=True,point_feedback=True)
                      for i in range(10))
        targets=np.stack([x['applied'] for x in packets]+[packets[-1]['applied']])
        force=75.*(targets.astype(np.float64)-q)
        p=substep_screen(np,m,targets,q,v,targets,force,force,force,force,None,None,
            feedback_requested=req,feedback_packets=packets)
        self.assertTrue(p['strict_range_screen_pass'])
        self.assertIsNone(p['reach_escape']);self.assertFalse(p['reachability_certified'])
        # Last integrated target cannot be changed at endpoint to pass.
        bad=targets.copy();bad[-1]=q[-1]
        with self.assertRaisesRegex(ValueError,'R4 feedback endpoint target identity'):
            substep_screen(np,m,bad,q,v,bad,force,force,force,force,None,None,
                feedback_requested=req,feedback_packets=packets)
        q[-1,0]=-.1;force=75.*(targets.astype(np.float64)-q)
        p=substep_screen(np,m,targets,q,v,targets,force,force,force,force,None,None,
            feedback_requested=req,feedback_packets=packets)
        self.assertFalse(p['strict_range_screen_pass'])
        q.fill(0);v.fill(0)
        q[:,0]=np.arange(11,dtype=np.float32)*np.float32(2**-10)
        step_zero=np.zeros((1,29),np.float64)
        defect=step_zero.copy();defect[0,0]=2**-10
        step_bounds=(step_zero,step_zero,defect,defect)
        packets=tuple(project_c1(np,m,req,q[i],v[i],None,None,archived_target=True,
                                point_feedback=True,motion_bounds=step_bounds) for i in range(10))
        targets=np.stack([x['applied'] for x in packets]+[packets[-1]['applied']])
        force=75.*(targets.astype(np.float64)-q)
        p=substep_screen(np,m,targets,q,v,targets,force,force,force,force,None,None,
            feedback_requested=req,feedback_packets=packets,feedback_bounds=(step_bounds,)*10)
        self.assertTrue(p['strict_range_screen_pass'])
        self.assertEqual(len(p['conditional_feedback_trace']),10)
        self.assertTrue(all(x['samples']==29 for x in p['conditional_feedback_trace']))
        self.assertFalse(p['reachability_certified'])
        with self.assertRaisesRegex(ValueError,'R4 motion input'):
            project_c1(np,m,req,q[0],v[0],None,None,archived_target=True,motion_bounds=step_bounds)
    def test_substep_target_identity(self):
        q=np.zeros((11,29),np.float32);u=q[0].copy();r=np.zeros((10,29),np.float32);c=r.copy();c[3,0]=.01
        with self.assertRaises(ValueError):substep_screen(np,model(),u,q,q,c,r,r,r,r,u,u)
    def test_density_reference(self):
        z=np.zeros((2,29),np.float32);p=np.zeros((2,58),np.float32)
        np.testing.assert_allclose(density_reference(np,z,p),29*(-.5*np.log(2*np.pi)-np.log(np.log(2)+.001)),rtol=0,atol=1e-12)
        p[0,0]=np.nan
        with self.assertRaises(ValueError):density_reference(np,z,p)
    def test_cast_operand(self):
        p=warning_operand(np,np.array([1e100],np.float64),np.float32,active=True,site='synthetic')
        self.assertFalse(p['valid']);self.assertFalse(p['actual_r2_warning_origin_verified'])
    def test_actor_cpu_gradient(self):
        import jax
        import jax.numpy as j
        from jax.experimental import enable_x64
        self.assertEqual(jax.default_backend(),'cpu');original=jax.config.x64_enabled
        with enable_x64():
            Norm=namedtuple('Norm','mean std');norm=Norm({'state':j.zeros(103,j.float32)},{'state':j.ones(103,j.float32)})
            params={'params':{'hidden_'+str(i):{'kernel':j.zeros((n,k),j.float32),'bias':j.zeros(k,j.float32)}
                              for i,(n,k) in enumerate(zip((103,512,256,64),(512,256,64,58)))}}
            fn=actor_apply(jax,j);obs={'state':j.ones((2,103),j.float32)}
            out=fn(norm,params,obs);self.assertEqual(out.dtype,j.float32);np.testing.assert_array_equal(out,np.zeros((2,58)))
            grad=jax.grad(lambda p:j.sum(fn(norm,p,obs)))(params)
            np.testing.assert_array_equal(grad['params']['hidden_3']['bias'],np.full(58,2,np.float32))
            self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(grad)))
        self.assertEqual(jax.config.x64_enabled,original)

    def test_forward_bootstrap_rejects_preimport(self):
        import os,sys
        from unittest.mock import patch
        from .lf1_r4_cpu import bootstrap_cpu
        with patch.dict(os.environ,{'JAX_PLATFORMS':'cpu','CUDA_VISIBLE_DEVICES':''}),patch.dict(sys.modules,{'jax':None}):
            self.assertNotIn('LF0_NATIVE_ROLE',os.environ)
            with self.assertRaisesRegex(ValueError,'fresh JAX process'):
                bootstrap_cpu('/nonexistent')
    def test_forward_bootstrap_rejects_bad_shim(self):
        import tempfile
        from pathlib import Path
        from .lf1_r4_cpu import read_pinned_shim
        from .native_qualification import NVCC_REL
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'repo';root.mkdir()
            shim=Path(tmp)/NVCC_REL;shim.parent.mkdir(parents=True)
            shim.write_bytes(b'raise AssertionError("must never execute")')
            with self.assertRaisesRegex(ValueError,'exact digest'):
                read_pinned_shim(root)

    def test_candidate_actual_production_factory_binding(self):
        import jax
        import jax.numpy as j
        from jax.experimental import enable_x64
        from brax.training.agents.ppo import networks
        from brax.training.acme import running_statistics as stats
        from .lf1_p1_learner import make_production_network
        from .lf1_r4_candidate import bind_candidate_network
        from .behavior_numerics import StableDensity
        self.assertEqual(jax.default_backend(),'cpu')
        original=jax.config.x64_enabled
        with enable_x64():
            base=make_production_network(jax,j,networks,stats)
            candidate=bind_candidate_network(jax,j,base)
            d=base.parametric_action_distribution
            self.assertIs(type(d),StableDensity)
            self.assertIs(candidate.parametric_action_distribution,d)
            self.assertIs(candidate.value_network,base.value_network)
            self.assertIs(candidate.policy_network.init,base.policy_network.init)
            self.assertIsNot(candidate.policy_network.apply,base.policy_network.apply)
            Norm=namedtuple('Norm','mean std')
            norm=Norm({'state':j.zeros(103,j.float32)},{'state':j.ones(103,j.float32)})
            params={'params':{'hidden_'+str(i):{'kernel':j.zeros((n,k),j.float32),
                        'bias':j.full((k,),.1 if i==3 else 0.,j.float32)}
                        for i,(n,k) in enumerate(zip((103,512,256,64),(512,256,64,58)))}}
            logits=candidate.policy_network.apply(norm,params,{'state':j.ones((2,103),j.float32)})
            raw=j.full((2,29),.3,j.float32)
            lp,action=map(np.asarray,jax.device_get((d.log_prob(logits,raw),d.postprocess(raw))))
            logits,raw=map(np.asarray,jax.device_get((logits,raw)))
            self.assertEqual(logits.dtype,np.float32)
            self.assertEqual(lp.dtype,np.float32)
            self.assertEqual(action.dtype,np.float32)
            self.assertEqual(lp.shape,(2,))
            self.assertTrue(np.isfinite(lp).all())
            self.assertLessEqual(float(np.max(abs(lp-density_reference(np,raw,logits)))),1e-4)
            np.testing.assert_array_equal(action,np.asarray(jax.device_get(base.parametric_action_distribution.postprocess(j.asarray(raw)))))
            # Pinned default normal uses x64-dependent dtype. Only WP4 binds
            # an explicit FP32 normal draw; historical binder remains identical.
            wp4=bind_candidate_network(jax,j,base,wp4_sampling=True)
            wd=wp4.parametric_action_distribution
            self.assertIsNot(wd,d)
            self.assertIs(wd._base._postprocessor,d._base._postprocessor)
            sample_key=jax.random.PRNGKey(71)
            logits32=j.asarray(logits[:1],dtype=j.float32)
            with enable_x64(False):
                expected=np.asarray(d.sample_no_postprocessing(logits32,sample_key))
            actual=np.asarray(wd.sample_no_postprocessing(logits32,sample_key))
            self.assertEqual(actual.dtype,np.float32)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(wd.entropy(logits32,sample_key).dtype,j.float32)
            self.assertEqual(jax.grad(lambda x:j.sum(wd.entropy(x,sample_key)))(logits32).dtype,j.float32)
            candidate=wp4;d=wd
            # Pinned distribution and exact collector split order; synthetic
            # observations only, no native step or real environment provenance.
            from .lf1_r4_solver_exit_witness import read_wp4_sampling
            from types import SimpleNamespace
            import copy
            limits=dict(action_abs=1e-6,range_abs=1e-6,logprob_abs=1e-4,
                        critic_abs=1e-4,gae_abs=1e-4,euler_abs=1e-6)
            root=jax.random.PRNGKey(101);_,key=jax.random.split(root)
            rows=[]
            for tick in range(2):
                key,draw=jax.random.split(key)
                obs={'state':j.full((1,103),tick,j.float32),
                     'privileged_state':j.full((1,216),tick,j.float32)}
                logit=candidate.policy_network.apply(norm,params,obs)
                z=d.sample_no_postprocessing(logit,draw)
                row=dict(obs=obs,key=draw,logits=logit,action=d.postprocess(z),
                         extras=dict(raw_action=z,log_prob=d.log_prob(logit,z)))
                rows.append(jax.tree_util.tree_map(np.asarray,row))
            data=SimpleNamespace(observation={k:np.stack([r['obs'][k] for r in rows],axis=1)
                             for k in rows[0]['obs']},
                action=np.stack([r['action'] for r in rows],axis=1),
                extras={'policy_extras':{k:np.stack([r['extras'][k] for r in rows],axis=1)
                                         for k in rows[0]['extras']}})
            self.assertTrue(read_wp4_sampling(jax,np,candidate,root,data,rows,limits)['pinned_rng_replay'])
            bad=copy.deepcopy(rows);bad[0]['key']=bad[0]['key'].astype(np.float32)
            with self.assertRaises(ValueError):read_wp4_sampling(jax,np,candidate,root,data,bad,limits)
            bad=copy.deepcopy(rows);bad[1]['extras']['raw_action'][0,0]+=np.float32(.1)
            with self.assertRaises(ValueError):read_wp4_sampling(jax,np,candidate,root,data,bad,limits)
        # Exercise the same real initialization helper used before the
        # physical worker's first forward; no mock network or native reset.
        from brax.training.acme import specs
        from .behavior_numerics import capture_inference
        from .lf1_r4_candidate import wp5_c2_fresh_policy_init
        from .lf1_p1_transaction import FRESH_TRAIN_ROOT
        with enable_x64(False):
            with self.assertRaisesRegex(ValueError,'fresh policy outer precision'):
                wp5_c2_fresh_policy_init(jax,j,networks,stats,specs,0xC2000001)
        with enable_x64():
            fresh,parameters,reset_key,collector_key=wp5_c2_fresh_policy_init(
                jax,j,networks,stats,specs,0xC2000001)
            self.assertTrue(jax.config.x64_enabled)
            self.assertTrue(all(v.dtype==j.float32 for v in jax.tree_util.tree_leaves(parameters[1:])))
            with enable_x64(False):
                qual=jax.random.fold_in(jax.random.PRNGKey(FRESH_TRAIN_ROOT),0xC2000001)
                _,_,rk,ck,_=jax.random.split(qual,5)
                _,ck=jax.random.split(ck)
            np.testing.assert_array_equal(np.asarray(reset_key),np.asarray(rk))
            np.testing.assert_array_equal(np.asarray(collector_key),np.asarray(ck))
            obs={'state':j.broadcast_to(j.linspace(-.1,.1,103,dtype=j.float32),(64,103)),
                 'privileged_state':j.zeros((64,216),j.float32)}
            # Separate probe key: never advance the actual collector key.
            draw=jax.random.fold_in(collector_key,0xF001)
            captured=[]
            policy=capture_inference(fresh,networks.make_inference_fn,captured)(parameters)
            action,extra=policy(obs,draw)
            jax.block_until_ready((action,extra))
            self.assertEqual(len(captured),1)
            logit=captured[0];raw=extra['raw_action'];lp=extra['log_prob']
            for v,shape in ((logit,(64,58)),(raw,(64,29)),(action,(64,29)),(lp,(64,))):
                self.assertEqual(v.shape,shape)
                self.assertEqual(v.dtype,j.float32)
                self.assertTrue(np.isfinite(np.asarray(v)).all())
            with enable_x64(False):
                expected=base.parametric_action_distribution.sample_no_postprocessing(logit,draw)
            np.testing.assert_array_equal(np.asarray(raw),np.asarray(expected))
            np.testing.assert_array_equal(np.asarray(action),
                np.asarray(fresh.parametric_action_distribution.postprocess(raw)))
            self.assertLessEqual(float(np.max(abs(np.asarray(lp)-density_reference(
                np,np.asarray(raw),np.asarray(logit))))),limits['logprob_abs'])
            from .fullstate import leaf_packet,decode_leaf_packet
            from .lf1_r4_solver_exit_witness import read_wp5_c2_fresh_actor
            frozen=leaf_packet(jax,np,dict(normalizer=parameters[0],policy=parameters[1]),16777216)
            weights=decode_leaf_packet(np,frozen)[1]
            pre={"['state'].obs["+repr(k)+"]":np.asarray(x) for k,x in obs.items()}
            row={".observation["+repr(k)+"]":np.asarray(x) for k,x in obs.items()}
            extra_path=".extras['policy_extras']"
            row.update({'.action':np.asarray(action),extra_path+"['raw_action']":np.asarray(raw),
                        extra_path+"['log_prob']":np.asarray(lp)})
            self.assertEqual(read_wp5_c2_fresh_actor(np,weights,pre,row,limits)['rows'],64)
            bad=dict(row)
            bad[extra_path+"['log_prob']"]=row[extra_path+"['log_prob']"]+np.float32(.01)
            with self.assertRaisesRegex(ValueError,'independent fresh Actor action/density'):
                read_wp5_c2_fresh_actor(np,weights,pre,bad,limits)
            bad=dict(row)
            bad[".observation['state']"]=row[".observation['state']"]+np.float32(.01)
            with self.assertRaisesRegex(ValueError,'fresh Actor observation lineage'):
                read_wp5_c2_fresh_actor(np,weights,pre,bad,limits)
            value=fresh.value_network.apply(parameters[0],parameters[2],obs)
            self.assertEqual(value.shape,(64,))
            self.assertEqual(value.dtype,j.float32)
            self.assertTrue(np.isfinite(np.asarray(value)).all())
        self.assertEqual(jax.config.x64_enabled,original)

    def test_candidate_rejects_unbound_or_wrong_distribution(self):
        from dataclasses import replace
        import jax
        import jax.numpy as j
        from jax.experimental import enable_x64
        from brax.training.agents.ppo import networks
        from brax.training.acme import running_statistics as stats
        from .lf1_p1_learner import make_production_network
        from .lf1_r4_candidate import bind_candidate_network
        self.assertEqual(jax.default_backend(),'cpu')
        with enable_x64():
            base=make_production_network(jax,j,networks,stats)
            d=base.parametric_action_distribution
            for wrong in (d._base,object()):
                with self.assertRaisesRegex(ValueError,'exact production StableDensity'):
                    bind_candidate_network(jax,j,replace(base,parametric_action_distribution=wrong))


    def test_wp2_held_cpu_search_and_independent_reader(self):
        import jax
        import jax.numpy as j
        from jax.experimental import enable_x64
        from .lf1_r4_candidate import wp2_search
        from .lf1_r4_solver_exit_witness import reference_problem,reference_eval,read_wp2_search
        self.assertEqual(jax.default_backend(),'cpu')
        original=jax.config.x64_enabled
        a=np.zeros(35,np.float32);g=a.copy();g[0]=-1;v=-g
        m=np.eye(35,dtype=np.float32);jac=np.zeros((96,35),np.float32)
        r=np.zeros(96,np.float32);d=r.copy();fl=r.copy();bi=np.zeros(96,bool)
        args=(m,jac,r,v,d,fl,bi,bi,a,g,v)
        with enable_x64(False):
            with self.assertRaisesRegex(ValueError,'x64 required'):
                wp2_search(jax,j,*map(j.asarray,args))
        with enable_x64():
            fn=jax.jit(lambda *x:wp2_search(jax,j,*x))
            def run(xs):
                b,receipt=fn(*map(j.asarray,xs))
                return np.asarray(b),{k:np.asarray(x) for k,x in receipt.items()}
            b,receipt=run(args)
            self.assertEqual((receipt['status'].item(),receipt['count'].item()),(1,1))
            self.assertEqual(receipt['points'].dtype,np.float64)
            self.assertEqual(receipt['points'][0,1],-.5)
            self.assertEqual(b[0],1.)
            a2=a.copy();a2[0]=1.
            b2,rec2=run((*args[:8],a2,g,v*2**-26))
            self.assertEqual((rec2['status'].item(),rec2['count'].item()),(3,6))
            self.assertFalse(rec2['representable'].any())
            np.testing.assert_array_equal(rec2['points'][:,0],np.array([1.,.5,.25,.125,.0625,.03125],np.float64))
            np.testing.assert_array_equal(b2,a2)
            # The same bounded search can accept a sub-FP32-ULP descent in
            # explicit wide research mode; default producer/reader reject it.
            wide_args=tuple(x.astype(np.float64) if x.dtype==np.float32 else x
                            for x in (*args[:3],v*2,*args[4:8],a2,g,v*2**-26))
            pw=reference_problem(m,dict(qfrc_smooth=v*2,qacc_smooth=v*2,efc_J=jac,efc_aref=r),
                dict(efc_D=d,efc_frictionloss=fl),
                dict(ne=np.array(0,np.int32),nf=np.array(0,np.int32),cone=np.array(0,np.int32),
                     friction_enabled=np.array(True,np.bool_)))
            wide_fn=jax.jit(lambda *x:wp2_search(jax,j,*x,research_wide=True))
            bw,rw=wide_fn(*map(j.asarray,wide_args))
            bw=np.asarray(bw);rw={k:np.asarray(x) for k,x in rw.items()}
            self.assertEqual((rw['status'].item(),rw['count'].item()),(1,1))
            self.assertEqual(bw.dtype,np.float64)
            self.assertEqual(bw[0],1.+2**-26)
            self.assertEqual(rw['trials'].dtype,np.float64)
            tiny=list(wide_args);tiny[-1]=wide_args[-1]*2.**-40
            _,tiny_receipt=wide_fn(*map(j.asarray,tiny))
            self.assertEqual((int(tiny_receipt['status']),int(tiny_receipt['count'])),(3,6))
            np.testing.assert_array_equal(np.asarray(tiny_receipt['points'])[:,0],
                np.array([1.,.5,.25,.125,.0625,.03125],np.float64))
            review=read_wp2_search(pw,*wide_args[-3:],bw,rw,research_wide=True)
            self.assertTrue(review['measurement_valid'] and review['decision_agreement'])
            self.assertFalse(review['runtime_authorized'] or review['scientific_acceptance'])
            with self.assertRaises(ValueError):
                read_wp2_search(pw,*wide_args[-3:],bw,rw)
            with self.assertRaises(ValueError):
                wp2_search(jax,j,*map(j.asarray,wide_args))
            with self.assertRaises(ValueError):
                wp2_search(jax,j,*map(j.asarray,args),research_wide=True)
            # Reproduce the failed active-set crossing mechanism.
            am=np.eye(35,dtype=np.float64);aj=np.zeros((96,35),np.float64)
            ar=np.zeros(96,np.float64);ad=ar.copy();af=ar.copy()
            az=np.zeros(35,np.float64);av=az.copy();av[0]=1.
            aj[0,0]=-1.;ar[0]=-.001;ad[0]=256.
            ab=np.zeros(96,bool)
            ap=reference_problem(am,dict(qfrc_smooth=av,qacc_smooth=av,efc_J=aj,efc_aref=ar),
                dict(efc_D=ad,efc_frictionloss=af),
                dict(ne=np.array(0,np.int32),nf=np.array(0,np.int32),cone=np.array(0,np.int32),
                     friction_enabled=np.array(True,np.bool_)),research_wide=True)
            ax=(am,aj,ar,av,ad,af,ab,ab,az,-av,av)
            old_b,old_r=wide_fn(*map(j.asarray,ax))
            self.assertEqual((int(old_r['status']),int(old_r['count'])),(3,6))
            adaptive_fn=jax.jit(lambda *x:wp2_search(jax,j,*x,research_wide=True,adaptive=True))
            new_b,new_r=adaptive_fn(*map(j.asarray,ax))
            new_b=np.asarray(new_b);new_r={k:np.asarray(x) for k,x in new_r.items()}
            self.assertEqual((int(new_r['status']),int(new_r['count'])),(1,6))
            np.testing.assert_array_equal(new_r['points'][:5,0],np.array([1.,.5,.25,.125,.0625]))
            self.assertLess(new_r['points'][5,0],.03125)
            # Held R5: solve the active-set crossing in the first trial.
            rule='CONSTRAINT_PIECEWISE_QUADRATIC_V1'
            r5_fn=jax.jit(lambda *x:wp2_search(jax,j,*x,research_wide=True,search_rule=rule))
            r5_b,r5_r=r5_fn(*map(j.asarray,ax))
            r5_b=np.asarray(r5_b);r5_r={k:np.asarray(x) for k,x in r5_r.items()}
            self.assertEqual((int(r5_r['status']),int(r5_r['count'])),(1,1))
            self.assertAlmostEqual(float(r5_r['points'][0,0]),(1.+256.*.001)/257.,places=12)
            r5_report=read_wp2_search(ap,*ax[-3:],r5_b,r5_r,research_wide=True,search_rule=rule)
            self.assertTrue(r5_report['measurement_valid'] and r5_report['decision_agreement'])
            self.assertFalse(r5_report['runtime_authorized'] or r5_report['scientific_acceptance'])
            bad_r5={**r5_r,'points':r5_r['points'].copy()}
            bad_r5['points'][0,0]*=.5
            with self.assertRaisesRegex(ValueError,'alpha oracle disagreement'):
                read_wp2_search(ap,*ax[-3:],r5_b,bad_r5,research_wide=True,search_rule=rule)
            # Deterministic cancellation at the originating alpha-reader boundary.
            # (1+2^-52)^2 rounds to 1+2^-51, hiding the exact +2^-104
            # residual. Coordinate 1 still moves, so the trial is representable.
            cm=np.eye(35,dtype=np.float64);cm[0,0]=1.+2.**-52
            ca=np.zeros(35,np.float64);ca[0]=1.+2.**-52
            tiny=2.**-104
            cv=np.zeros(35,np.float64);cv[:2]=[-tiny,tiny]
            cf=np.zeros(35,np.float64);cf[:2]=[1.+2.**-51,tiny]
            cj=np.zeros((96,35),np.float64);cz=np.zeros(96,np.float64)
            cp=reference_problem(cm,dict(qfrc_smooth=cf,qacc_smooth=np.linalg.solve(cm,cf),
                efc_J=cj,efc_aref=cz),dict(efc_D=cz,efc_frictionloss=cz),
                dict(ne=np.array(0,np.int32),nf=np.array(0,np.int32),cone=np.array(0,np.int32),
                     friction_enabled=np.array(True,np.bool_)),research_wide=True)
            self.assertEqual(float((cm@ca-cf)[0]),0.)
            def cancellation_trial(alpha):
                trial=ca+alpha*cv
                points=np.zeros((6,3),np.float64)
                points[0]=[alpha,(.5*alpha**2-alpha)*tiny**2,-alpha*tiny**2]
                trials=np.zeros((6,35),np.float64);trials[0]=trial
                moved=np.zeros(6,np.bool_);moved[0]=True
                return trial,dict(status=np.array(1,np.int32),count=np.array(1,np.int32),
                    points=points,representable=moved,trials=trials)
            cb,cr=cancellation_trial(1.)
            self.assertTrue(read_wp2_search(cp,ca,-cv,cv,cb,cr,
                research_wide=True,search_rule=rule)['decision_agreement'])
            # A genuinely wrong root, with internally consistent Armijo and
            # trial bytes, must still STOP after exact sign reconstruction.
            cb,cr=cancellation_trial(.25)
            with self.assertRaisesRegex(ValueError,'alpha oracle disagreement'):
                read_wp2_search(cp,ca,-cv,cv,cb,cr,research_wide=True,search_rule=rule)
            # FP64 cancellation makes 0.5 look stationary, so the old
            # reject-only fallback would let this genuine wrong root pass.
            linear=float(cv@(cm@ca-cf));curvature=float(cv@(cm@cv))
            self.assertLessEqual(linear+(.5-1e-10)*curvature,0.)
            self.assertGreaterEqual(linear+(.5+1e-10)*curvature,0.)
            cb,cr=cancellation_trial(.5)
            with self.assertRaisesRegex(ValueError,'alpha oracle disagreement'):
                read_wp2_search(cp,ca,-cv,cv,cb,cr,research_wide=True,search_rule=rule)
            # Execute the repaired producer on the same original operands.
            cb,cr=r5_fn(*map(j.asarray,(cm,cj,cz,cf,cz,cz,ab,ab,ca,-cv,cv)))
            cb=np.asarray(cb);cr={k:np.asarray(x) for k,x in cr.items()}
            self.assertEqual((int(cr['status']),int(cr['count'])),(1,1))
            # The exact unconstrained root is just below one, not bitwise one.
            self.assertAlmostEqual(float(cr['points'][0,0]),1.,places=14)
            self.assertTrue(read_wp2_search(cp,ca,-cv,cv,cb,cr,
                research_wide=True,search_rule=rule)['decision_agreement'])
            with self.assertRaisesRegex(ValueError,'held search scope'):
                wp2_search(jax,j,*map(j.asarray,ax),research_wide=True,adaptive=True,search_rule=rule)
            with self.assertRaisesRegex(ValueError,'held reader scope'):
                read_wp2_search(ap,*ax[-3:],r5_b,r5_r,research_wide=True,adaptive=True,search_rule=rule)
            # Non-dyadic alpha exposes CPU JIT FMA contraction. Construct
            # the exact fused alternative, independent of compiler choice,
            # and reject a different adjacent value (not an error tolerance).
            from fractions import Fraction
            fa=az.copy();fa[0]=-.003
            fv=av.copy();fv[0]=.123456789
            fr=ar.copy();fr[0]=-fa[0]-.001
            fs=fa+av
            fp=reference_problem(am,dict(qfrc_smooth=fs,qacc_smooth=fs,efc_J=aj,efc_aref=fr),
                dict(efc_D=ad,efc_frictionloss=af),
                dict(ne=np.array(0,np.int32),nf=np.array(0,np.int32),cone=np.array(0,np.int32),
                     friction_enabled=np.array(True,np.bool_)),research_wide=True)
            fb,freceipt=r5_fn(*map(j.asarray,(am,aj,fr,fs,ad,af,ab,ab,fa,-av,fv)))
            fb=np.asarray(fb);freceipt={k:np.asarray(x) for k,x in freceipt.items()}
            self.assertEqual((int(freceipt['status']),int(freceipt['count'])),(1,1))
            self.assertTrue(read_wp2_search(fp,fa,-av,fv,fb,freceipt,
                                            research_wide=True,search_rule=rule)['decision_agreement'])
            alpha=float(freceipt['points'][0,0])
            fused=float(Fraction.from_float(float(fa[0]))+
                        Fraction.from_float(alpha)*Fraction.from_float(float(fv[0])))
            split=float(fa[0]+alpha*fv[0])
            ftrial=fb.copy();ftrial[0]=fused
            fpacket={**freceipt,'trials':freceipt['trials'].copy()}
            fpacket['trials'][0]=ftrial
            self.assertTrue(read_wp2_search(fp,fa,-av,fv,ftrial,fpacket,
                                            research_wide=True,search_rule=rule)['decision_agreement'])
            bad=ftrial.copy();bad[0]=np.nextafter(max(split,fused),np.inf)
            bpacket={**fpacket,'trials':fpacket['trials'].copy()}
            bpacket['trials'][0]=bad
            self.assertFalse(read_wp2_search(fp,fa,-av,fv,bad,bpacket,
                                             research_wide=True,search_rule=rule)['decision_agreement'])
            scalar=read_wp2_search(ap,*ax[-3:],new_b,new_r,research_wide=True,adaptive=True)
            self.assertTrue(scalar['decision_agreement'])
            self.assertEqual(scalar,read_wp2_search(ap,*ax[-3:],new_b,new_r,research_wide=True,
                                                   adaptive=True,vectorized=True))
            with self.assertRaises(ValueError):
                read_wp2_search(ap,*ax[-3:],new_b,new_r,research_wide=True)
            tampered={**new_r,'points':new_r['points'].copy()}
            tampered['points'][5,0]=.03125
            with self.assertRaises(ValueError):
                read_wp2_search(ap,*ax[-3:],new_b,tampered,research_wide=True,adaptive=True)
            with self.assertRaises(ValueError):
                wp2_search(jax,j,*map(j.asarray,args),adaptive=True)
            self.assertEqual(run((*args[:-1],-v))[1]['status'].item(),2)
            bad=d.copy();bad[0]=-1.
            self.assertEqual(run((m,jac,r,v,bad,fl,bi,bi,a,g,v))[1]['status'].item(),4)
            lanes=jax.jit(jax.vmap(lambda *x:wp2_search(jax,j,*x)))
            out,rec=lanes(*[j.stack((j.asarray(x),j.asarray(y))) for x,y in zip(args,(*args[:-1],v*4))])
            np.testing.assert_array_equal(rec['count'],[1,3])
            np.testing.assert_array_equal(out[:,0],[1.,1.])
            # Small representable FP32 step lost by subtraction of FP64 row totals.
            a=np.zeros(35,np.float32);a[:2]=[1024,2**-20]
            g=np.zeros_like(a);g[1]=1.;v=np.zeros_like(a)
            v[1]=np.nextafter(a[1],np.float32(-np.inf))-a[1]
            jac[0,:2]=1.;d[0]=2.;fl[0]=1.;bi[0]=True
            p=reference_problem(m,dict(qfrc_smooth=a,qacc_smooth=a,efc_J=jac,efc_aref=r),
                dict(efc_D=d,efc_frictionloss=fl),
                dict(ne=np.array(0,np.int32),nf=np.array(1,np.int32),cone=np.array(0,np.int32),
                     friction_enabled=np.array(True,np.bool_)))
            b,receipt=run((m,jac,r,a,d,fl,bi,bi,a,g,v))
            self.assertEqual(receipt['status'].item(),1)
            self.assertLess(receipt['points'][0,1],0.)
            report=read_wp2_search(p,a,g,v,b,receipt)
            self.assertTrue(report['measurement_valid'] and report['decision_agreement'])
            self.assertFalse(report['scientific_acceptance'])
            # Same solve: keep actual transport dtypes and distinguish the three residuals.
            ev=reference_eval(p,b)
            self.assertNotIn('boundary',ev)
            ef=ev['force'];fc=ev['constraint_force']
            for ad in (np.float32,np.float64):
                for ed in (np.float32,np.float64):
                    for fd in (np.float32,np.float64):
                        av=b.astype(ad);rv=ef.astype(ed);fv=fc.astype(fd)
                        out=reference_eval(p,av,returned=dict(efc_force=rv,qfrc_constraint=fv))
                        r=out['boundary']
                        self.assertEqual(r['dtypes'],tuple(str(v.dtype) for v in (av,rv,fv)))
                        np.testing.assert_array_equal(r['returned_balance'],p['m']@av.astype(np.float64)-p['fs']-fv)
                        np.testing.assert_array_equal(r['transmission_error'],p['j'].T@rv.astype(np.float64)-fv)
                        np.testing.assert_array_equal(r['constitutive_error'],rv.astype(np.float64)-out['force'])
                        self.assertFalse(r['runtime_authorized'] or r['scientific_acceptance'])
            for av,rv,fv in ((b.tolist(),ef,fc),(b.astype(np.float16),ef,fc),
                (b,ef[:-1],fc),(b,ef.astype(np.int32),fc),(b,ef,np.full(35,np.nan)),(b,ef,fc[:-1])):
                with self.assertRaises(ValueError):
                    reference_eval(p,av,returned=dict(efc_force=rv,qfrc_constraint=fv))
            with self.assertRaises(ValueError):
                reference_eval(p,b,returned=dict(efc_force=ef,qfrc_constraint=fc,extra=0))
            receipt['points']=receipt['points'].copy();receipt['points'][0,1]=1.
            with self.assertRaises(ValueError):read_wp2_search(p,a,g,v,b,receipt)
        self.assertEqual(jax.config.x64_enabled,original)

    def test_wp4_actual_guard_order_before_dynamics(self):
        # Exercise the real nq==36 branch with a host-only model shape and
        # an explicit mock of the already-reviewed live context. No actual
        # authority, model construction, forward or integration is executed.
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from .lf1_r4_candidate import wp2_control_capture,WP2OperationJournal,WP4_SCOPE,WP4_RETAINED_SCOPE
        from . import lf1_r4_candidate as candidate
        jax=NS(config=NS(x64_enabled=True))
        m=NS(nq=36,opt=NS(disableflags=16384,integrator=0,timestep=np.asarray(.002,np.float32)))
        q=np.zeros(36,np.float32);v=np.zeros(35,np.float32);u=np.zeros(29,np.float32)
        d=NS(qpos=q,qvel=v,ctrl=u,**{k:np.zeros(1,np.float64) for k in
            ('qacc','qacc_warmstart','efc_force','qfrc_constraint')})
        calls=[]
        # No smooth binding in this callable's globals: the existing
        # pinned-kinematics check must reject it AFTER both authority gates.
        def no_forward(*args):
            calls.append('unexpected native call')
            raise AssertionError('native callback in host fixture')
        with TemporaryDirectory() as tmp:
            slot=Path(tmp);out=slot/'physical'/'controls'/'00'/'operations'
            out.mkdir(parents=True)
            journal=WP2OperationJournal(out,'b'*64,0,full_control=True,wp4=True)
            context=(None,None,slot,None,dict(plan_sha256='b'*64,scope=WP4_SCOPE),None,None)
            def capture(**overrides):
                kwargs=dict(research_carry='M1',strict_physical=True,operation=journal,
                    horizon=10,viability_model={},requested_target=u,full_control=True,terminal_views=True)
                kwargs.update(overrides)
                return wp2_control_capture(jax,np,no_forward,no_forward,no_forward,no_forward,
                    no_forward,m,d,u,**kwargs)
            with patch.object(candidate,'model_arrays',return_value=None):
                with self.assertRaisesRegex(ValueError,'WP4 actual worker context required'):
                    capture()
                with patch.object(candidate,'wp4_live_worker',return_value=context) as live:
                    # Regression for the contradictory late guard at R1 line 809:
                    # the valid simulated authority must reach the NEXT pin gate.
                    with self.assertRaisesRegex(ValueError,'WP3 actual kinematics binding'):
                        capture()
                    live.assert_called_once_with()
                    self.assertEqual(journal.next,0)
                    self.assertFalse(journal.pending)
                    self.assertEqual(list(out.iterdir()),[])
                    with self.assertRaisesRegex(ValueError,'WP4 actual dispatch requires'):
                        capture(terminal_views=False)
                    with self.assertRaisesRegex(ValueError,'WP3 viability capture scope'):
                        capture(strict_physical=False)
                    # Full-control with no journal retains the historical WP3
                    # denial. One-step with no journal retains the WP2 denial.
                    with self.assertRaisesRegex(ValueError,'WP3 full-control native HELD'):
                        capture(operation=None)
                    with self.assertRaisesRegex(ValueError,'WP2 actual physical gate'):
                        capture(operation=None,full_control=False,terminal_views=False,horizon=1)
                    with self.assertRaisesRegex(ValueError,'WP4 actual dispatch requires'):
                        capture(full_control=False,terminal_views=False,horizon=1)
                    legacy=WP2OperationJournal(out,'b'*64,0)
                    with self.assertRaisesRegex(ValueError,'WP3 full-control native HELD'):
                        capture(operation=legacy)
                    live.assert_called_once_with()
                    self.assertEqual(list(out.iterdir()),[])
                with patch.object(candidate,'wp4_live_worker',return_value=(
                        None,None,slot,None,dict(plan_sha256='c'*64,scope=WP4_SCOPE),None,None)):
                    with self.assertRaisesRegex(ValueError,'WP4 physical dispatch exact live reservation'):
                        capture()
                with patch.object(candidate,'wp4_live_worker',return_value=(
                        None,None,slot,None,dict(plan_sha256='b'*64,scope=WP4_RETAINED_SCOPE),None,None)):
                    with self.assertRaisesRegex(ValueError,'retained authority prohibits physical dispatch'):
                        capture()
        self.assertEqual(calls,[])

    def test_wp4_distinct_runtime_budget_and_stop_prefix(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .lf1_r4_candidate import wp4_native_grant,WP4_SCOPE,WP4_RETAINED_SCOPE,WP4_SEAL,WP4_GRANT,WP3_CANON_GRANT
        from .lf1_r4_solver_exit_witness import read_wp4_stop,wp4_artifact_total
        from .lf1_r4_diagnostic_binding import canon,sha
        p=dict(search_rule='DYADIC_FIRST_FIVE_PREDICTED_LAST_TRIAL_V1',
            learner_packet_rule='EXACT_HOST_INT_COUNTER_AND_TYPED_ARRAY_V1',
            retained_learning={'scope':WP4_RETAINED_SCOPE},proposed_caps=dict(controls=0,forwards=0,integrations=0,solver_attempts=0,
            positive_trials=0,policy_draws=0,rng_replay_draws=0,backward_attempts=1,resets=0,
            optimizer_updates=0,committed_training_transitions=0))
        seal=dict(schema='LF1_WP4_PRE_SGD_STATIC_SEAL_1',scope=WP4_RETAINED_SCOPE,native_authorized=False,
            production_authorized=False,plan=p,plan_sha256=sha(canon(p)),acceptance={},resources={})
        grant=wp4_native_grant('a'*40,seal)
        self.assertEqual(grant['scope'],WP4_RETAINED_SCOPE)
        self.assertFalse(grant['retry_allowed'] or grant['production_authorized'])
        self.assertNotEqual(WP4_GRANT,WP3_CANON_GRANT)
        from .lf1_r4_candidate import WP4_R1_SEAL,WP4_R1_GRANT,WP4_R2_SEAL,WP4_R2_GRANT,WP4_R3_SEAL,WP4_R3_GRANT
        self.assertNotEqual(WP4_SEAL,WP4_R1_SEAL)
        self.assertNotEqual(WP4_GRANT,WP4_R1_GRANT)
        self.assertNotEqual(WP4_SEAL,WP4_R2_SEAL)
        self.assertNotEqual(WP4_GRANT,WP4_R2_GRANT)
        self.assertNotEqual(WP4_SEAL,WP4_R3_SEAL)
        self.assertNotEqual(WP4_GRANT,WP4_R3_GRANT)
        held=dict(p,retained_learning={'scope':WP4_SCOPE})
        with self.assertRaisesRegex(ValueError,'learning-only grant required'):
            wp4_native_grant('a'*40,dict(seal,plan=held,plan_sha256=sha(canon(held))))
        with self.assertRaises(ValueError):
            wp4_native_grant('a'*40,dict(seal,scope=WP4_SCOPE))
        for field in ('controls','forwards','integrations','solver_attempts','positive_trials','policy_draws','rng_replay_draws','resets'):
            altered=dict(p,proposed_caps=dict(p['proposed_caps'],**{field:1}))
            with self.assertRaises(ValueError):
                wp4_native_grant('a'*40,dict(seal,plan=altered,plan_sha256=sha(canon(altered))))
        bool_cap=dict(p,proposed_caps=dict(p['proposed_caps'],controls=False))
        with self.assertRaises(ValueError):
            wp4_native_grant('a'*40,dict(seal,plan=bool_cap,plan_sha256=sha(canon(bool_cap))))
        bad_rule=dict(p,learner_packet_rule='LEGACY')
        with self.assertRaises(ValueError):
            wp4_native_grant('a'*40,dict(seal,plan=bad_rule,plan_sha256=sha(canon(bad_rule))))
        with self.assertRaises(ValueError):wp4_native_grant('a'*40,dict(seal,scope='WP3'))
        bad=dict(p,proposed_caps=dict(p['proposed_caps'],optimizer_updates=1))
        with self.assertRaises(ValueError):
            wp4_native_grant('a'*40,dict(seal,plan=bad,plan_sha256=sha(canon(bad))))
        # Full-sized synthetic derivative comparison: no JAX or native call.
        from .lf1_r4_solver_exit_witness import wp4_gradient_reference
        P="['learner']['params']";N="['learner']['normalizer']";D="['data']"
        E=D+".extras['policy_extras']";a={}
        for branch,q,sizes in (('policy','state',(103,512,256,64,58)),
                               ('value','privileged_state',(216,256,256,256,256,1))):
            a[N+".mean['"+q+"']"]=np.zeros(sizes[0],np.float32)
            a[N+".std['"+q+"']"]=np.ones(sizes[0],np.float32)
            a[D+".observation['"+q+"']"]=np.zeros((1,2,sizes[0]),np.float32)
            for i,(n,k) in enumerate(zip(sizes,sizes[1:])):
                prefix=P+'.'+branch+"['params']['hidden_"+str(i)+"']"
                a[prefix+"['kernel']"]=np.zeros((n,k),np.float32)
                a[prefix+"['bias']"]=np.zeros(k,np.float32)
        a[D+".next_observation['privileged_state']"]=np.zeros((1,2,216),np.float32)
        a[D+'.reward']=np.array([[1.,2.]],np.float32);a[D+'.discount']=np.ones((1,2),np.float32)
        a[D+".extras['state_extras']['truncation']"]=np.zeros((1,2),np.float32)
        raw=np.zeros((1,2,29),np.float32);a[E+"['raw_action']"]=raw
        a[E+"['log_prob']"]=density_reference(np,raw,np.zeros((1,2,58),np.float32)).astype(np.float32)
        report,grad=wp4_gradient_reference(np,a)
        self.assertEqual((report['gradient_leaves'],report['gradient_elements']),(18,457979))
        actual={"['gradient']"+k[len(P):]:v.astype(np.float32) for k,v in grad.items()}
        measured,_=wp4_gradient_reference(np,a,actual)
        self.assertTrue(measured['comparison']['comparison_complete'])
        self.assertIsNone(measured['comparison']['acceptance_gate'])
        key=next(iter(actual));changed=dict(actual);changed[key]=actual[key]+np.float32(1.)
        measured,_=wp4_gradient_reference(np,a,changed)
        self.assertGreater(measured['comparison']['max_abs_error'],.99)
        self.assertFalse(measured['independent_gradient_origin_verified'])
        for bad in (actual[key].astype(np.float64),np.full_like(actual[key],np.nan),
                    actual[key].reshape(-1)[:1]):
            with self.assertRaises(ValueError):wp4_gradient_reference(np,a,dict(actual,**{key:bad}))
        missing=dict(actual);del missing[key]
        with self.assertRaises(ValueError):wp4_gradient_reference(np,a,missing)
        # Preserve the historical arithmetic; repeat rows into a different
        # shape and compare the mean detached objective, not a new rollout.
        expanded={k:(np.tile(v,(3,2)+(1,)*(v.ndim-2))
                     if k.startswith(D) and v.ndim>=2 and v.shape[:2]==(1,2) else v)
                  for k,v in a.items()}
        vs=np.tile(np.array([[.2862],[.2]],np.float32),(2,3))
        adv=np.tile(np.array([[.296],[.2]],np.float32),(2,3))
        normalized=((adv.astype(np.float64)-float(adv.astype(np.float64).mean()))/
                    (float(adv.astype(np.float64).std())+1e-8)).astype(np.float32)
        detached=dict(vs=vs,raw_advantages=adv,advantages=normalized,
                      ratio=np.ones((4,3),np.float32),
                      target_logp=expanded[E+"['log_prob']"].T.copy())
        critic_out=np.empty((3,4),np.float64)
        batched,_=wp4_gradient_reference(np,expanded,actual,detached=detached,critic_out=critic_out)
        from .lf1_p1 import critic_reference,replay_gae
        weights={k[len("['learner']"):]:v for k,v in expanded.items()
                 if k.startswith(P) or k.startswith(N)}
        obs=expanded[D+".observation['privileged_state']"]
        np.testing.assert_array_equal(critic_out,critic_reference(np,weights,obs))
        z=np.zeros((3,4),np.float32)
        gae=dict(obs=obs,last_obs=obs[:,-1],reward=z.copy(),discount=np.ones_like(z),
                 truncation=z.copy(),values=z.copy(),bootstrap=np.zeros(3,np.float32),
                 vs=z.copy(),advantages=z.copy())
        limits=dict(critic_abs=1e-4,gae_abs=1e-4)
        self.assertEqual(replay_gae(np,weights,gae,3,4,limits),
                         replay_gae(np,weights,gae,3,4,limits,_reference_values=critic_out))
        gae['values'][0,0]=.01
        self.assertFalse(replay_gae(np,weights,gae,3,4,limits,_reference_values=critic_out)['pass_gate'])
        with self.assertRaises(ValueError):
            wp4_gradient_reference(np,expanded,actual,detached=detached,critic_out=np.empty((4,3),np.float64))
        self.assertEqual((batched['rows'],batched['gradient_elements']),(12,457979))
        self.assertLess(batched['comparison']['max_abs_error'],1e-6)
        self.assertEqual(batched['clip_tie_rows'],0)
        bad=dict(detached,ratio=detached['ratio'].copy());bad['ratio'][0,0]=np.float32(.8)
        report,_=wp4_gradient_reference(np,expanded,actual,detached=bad)
        self.assertEqual(report['clip_tie_rows'],1)
        self.assertIsNone(report['numerical_gate'])
        tamper,_=wp4_gradient_reference(np,expanded,changed,detached=detached)
        self.assertGreater(tamper['comparison']['max_abs_error'],.99)
        with self.assertRaises(ValueError):
            wp4_gradient_reference(np,expanded,actual,detached=dict(detached,vs=vs.T))
        from .lf1_r4_candidate import wp4_live_worker
        with self.assertRaises(ValueError):wp4_live_worker()
        with TemporaryDirectory() as tmp:
            slot=Path(tmp)
            self.assertFalse(read_wp4_stop(slot,'b'*64,retained=True)['activity_complete'])
            activity=slot/'activity';activity.mkdir()
            for i,phase in enumerate(('begin','end')):
                (activity/('%02d.json'%i)).write_bytes(canon(dict(plan_sha256='b'*64,kind='backward',index=0,phase=phase)))
                r=read_wp4_stop(slot,'b'*64,retained=True)
                self.assertEqual(r['activity_complete'],i==1)
                self.assertEqual(r['backward_completed'],i)
                self.assertFalse(any(r['completed_counts'].values()))
            (slot/'physical').mkdir()
            with self.assertRaisesRegex(ValueError,'prohibits new physical'):
                read_wp4_stop(slot,'b'*64,retained=True)
        with TemporaryDirectory() as tmp:
            slot=Path(tmp)
            self.assertFalse(read_wp4_stop(slot,'b'*64)['activity_complete'])
            activity=slot/'activity';activity.mkdir()
            raw=canon(dict(plan_sha256='b'*64,kind='policy',index=0,phase='begin'))
            (activity/'00.json').write_bytes(raw)
            r=read_wp4_stop(slot,'b'*64)
            self.assertEqual(r['pending_activity'],['policy',0,'begin'])
            self.assertFalse(r['actual_completion_known'])
            self.assertEqual(wp4_artifact_total(slot,len(raw)),len(raw))
            with self.assertRaises(ValueError):wp4_artifact_total(slot,len(raw)-1)
            (activity/'02.json').write_bytes(raw)
            with self.assertRaises(ValueError):read_wp4_stop(slot,'b'*64)
            (activity/'02.json').unlink()
            (slot/'link').symlink_to(activity/'00.json')
            with self.assertRaises(ValueError):wp4_artifact_total(slot,10000)

    def test_wp4_integrated_cpu_independent_receipts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from .lf1_r4_diagnostic_binding import canon,sha
        from .lf1_r4_solver_exit_witness import read_wp4_cpu_admission
        source='a'*40;tree='b'*40
        plan=dict(schema='LF1_WP4_HELD_PROPOSAL_2',source=source,tree=tree,contract_sha256='c'*64,
            search_rule='DYADIC_FIRST_FIVE_PREDICTED_LAST_TRIAL_V1',
            learner_packet_rule='EXACT_HOST_INT_COUNTER_AND_TYPED_ARRAY_V1',
            final_static_admission=False,numerical_approved=False,runtime_authorized=False,
            production_authorized=False,scientific_acceptance=False)
        seed=dict(synthetic=True)
        def marker(tag,x):return tag.encode()+b' '+canon(x)+b'\n'
        host=(marker('WP4_HELD_PLAN',plan)+marker('LF0_HISTORICAL_SEED_RECEIPT',seed)+
              marker('LF0_STATIC_ADMISSION_PASS',dict(source_head=source,source_tree=tree,
                   contract_sha256=plan['contract_sha256'],focused_count=1))+
              marker('WP4_HELD_STATIC_RECEIPT',dict(plan,integrated_static_regression=True,
                   seed_receipt_sha256=sha(canon(seed))))+b'Ran 1 test in 0.01s\nOK\n')
        a=dict(schema='LF1_WP4_ABSTRACT_BOUNDARY_3',source=source,tree=tree,plan_sha256=sha(canon(plan)),
            host_log_sha256=sha(host),model_constructions=1,
            observation_schema={'state':dict(shape=[103],dtype='float32'),
                'privileged_state':dict(shape=[216],dtype='float32')})
        a.update({k:True for k in ('actual_policy_abstract_schema','actual_m1_abstract_schema',
            'actual_projected_environment_binding','actual_collector_interface','observation_fp32','reward_fp32',
            'actual_learner_packet_roundtrip')})
        a.update({k:False for k in ('actual_collector_execution','rounding_values_qualified',
            'actual_reward_qualified','dynamic_provider_authorized','final_static_admission',
            'runtime_authorized','production_authorized','scientific_acceptance')})
        a.update({k:0 for k in ('reset','actual_forward_calls','actual_integrations',
            'actual_policy_draws','backward_attempts','optimizer_updates')})
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'checkout';root.mkdir()
            out=Path(tmp)/'evidence';out.mkdir()
            argv={k:['python3',k] for k in ('static','abstract')};reports={}
            def stage(k,log):
                p=out/k;p.mkdir(exist_ok=True)
                resource=b''.join(canon(dict(elapsed=t,sample=dict(free_bytes=100,cpu_only=True)))+b'\n'
                    for t in (0.1,0.2))
                (p/'worker.log').write_bytes(log);(p/'resource.jsonl').write_bytes(resource)
                (p/'dispatch.json').write_bytes(canon(dict(schema='LF1_HELD_CHILD_1',
                    argv_sha256=sha(canon(argv[k])),supervisor_pid=123,runtime_authorized=False)))
                artifacts={n:dict(bytes=len(raw),sha256=sha(raw)) for n,raw in
                    (('worker.log',log),('resource.jsonl',resource))}
                reports[k]=dict(schema='LF1_HELD_CHILD_RESULT_2',status='CHILD_EXIT_ZERO',worker_rc=0,error=None,
                    samples=2,artifacts=artifacts,group_quiescent=True,cleanup_error=None,
                    committed=False,runtime_authorized=False)
                (p/'child_result.json').write_bytes(canon(reports[k]))
            stage('static',host);stage('abstract',marker('WP4_ABSTRACT_BOUNDARY',a))
            with patch('research.locomotion_foundation.lf1_p1_transaction.gradient_test_inventory',return_value=1):
                def review():return read_wp4_cpu_admission(root,out,source,tree,argv,reports)
                result=review()
                self.assertTrue(result['cpu_boundaries_verified'])
                self.assertFalse(result['final_static_admission'] or result['runtime_authorized'])
                # Zero exit and correctly rehashed packets are not sufficient.
                for bad in (dict(a,actual_integrations=1),dict(a,host_log_sha256='d'*64),
                            dict(a,actual_projected_environment_binding=False),
                            dict(a,actual_learner_packet_roundtrip=False)):
                    stage('abstract',marker('WP4_ABSTRACT_BOUNDARY',bad))
                    with self.assertRaises(ValueError):review()
                stage('abstract',marker('WP4_ABSTRACT_BOUNDARY',a))
                (out/'abstract'/'worker.log').write_bytes(b'tampered')
                with self.assertRaises(ValueError):review()
                stage('abstract',marker('WP4_ABSTRACT_BOUNDARY',a))
                (out/'abstract'/'dispatch.json').write_bytes(canon(dict(schema='LF1_HELD_CHILD_1',
                    argv_sha256='e'*64,supervisor_pid=123,runtime_authorized=False)))
                with self.assertRaises(ValueError):review()

    def test_wp2_pinned_solver_projection(self):
        import ast
        from importlib.metadata import distribution
        from .lf1_r4_candidate import project_wp2_solver,wp4_static_plan
        from .lf1_r4_r3_held import project_forward
        # Regression at the actual STOP origin: WP4 must construct its
        # historical make_data template before entering scoped x64, and
        # pass that same template to the canonical archived interface.
        import inspect
        tree=ast.parse(inspect.getsource(wp4_static_plan))
        parents={child:node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)
               and isinstance(n.func,ast.Attribute) and n.func.attr=='make_data']
        self.assertEqual(len(calls),1)
        n=calls[0]
        while n in parents:
            n=parents[n]
            if isinstance(n,ast.With):
                self.assertFalse(any(isinstance(item.context_expr,ast.Call)
                    and isinstance(item.context_expr.func,ast.Name)
                    and item.context_expr.func.id=='enable_x64' for item in n.items))
        wide=[n for n in ast.walk(tree) if isinstance(n,ast.With) and
              any(isinstance(item.context_expr,ast.Call)
                  and isinstance(item.context_expr.func,ast.Name)
                  and item.context_expr.func.id=='enable_x64' for item in n.items)]
        self.assertEqual(len(wide),1)
        self.assertLess(calls[0].lineno,wide[0].lineno)
        self.assertTrue(any(isinstance(n,ast.Call) and n.args and
            isinstance(n.func,ast.Subscript) and isinstance(n.func.slice,ast.Constant)
            and n.func.slice.value=='archived_interface' and isinstance(n.args[0],ast.Name)
            and n.args[0].id=='data_template' for n in ast.walk(wide[0])))
        # The canonical CPU loader requires a fresh interpreter for the
        # pinned shim. Trace the installed projection through the actual
        # historical fullstate template, with x64 still disabled.
        import subprocess,sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        root=Path(__file__).resolve().parents[2]
        with TemporaryDirectory() as out:
            child=subprocess.run([sys.executable,'-B','-c',"""
import os,sys
from contextlib import ExitStack
from pathlib import Path
from research.locomotion_foundation import model_binding as mb, native_qualification as nq
from research.locomotion_foundation.lf1_p1_learner import make_production_network, training_fullstate_template
from research.locomotion_foundation.lf1_r4_candidate import _cpu_abstract_loader
from research.locomotion_foundation.lf1_r4_diagnostic_binding import bind_sources
root=Path.cwd()
def guard():
    assert os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert 'LF0_NATIVE_ROLE' not in os.environ
bind_sources(root/'research/locomotion_foundation',crb_binding=True)
contract=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
api=_cpu_abstract_loader(guard)(root,contract,Path(sys.argv[1]))
jax,jp=api['jax'],api['jp']
import jaxlib
assert jax.__version__==jaxlib.__version__=='0.4.35' and not jax.config.x64_enabled
with ExitStack() as stack:
    os.environ['LF0_NATIVE_ROLE']='worker'
    try:
        for install in (mb.install_plane_box_adapter,mb.install_cpu_style_solver_adapter):
            _,undo=install(root,contract,api)
            stack.callback(undo)
        _,undo=mb.install_spatial_force_adapter(root,contract,api,deterministic_crb=True)
        stack.callback(undo)
    finally:
        del os.environ['LF0_NATIVE_ROLE']
    guard()
    network=make_production_network(jax,jp,api['networks'],api['stats'])
    template=training_fullstate_template(jax,jp,api['optax'],network,api['losses'],
        api['stats'],api['specs'],api['env'],qualification_only=True,lanes=16)
    state=template['environment']['state']
    assert state.data.efc_J.shape==(16,96,35) and state.data.efc_D.shape==(16,96)
    assert state.data.efc_J.dtype==state.data.efc_D.dtype==jp.float32
    assert state.obs['state'].dtype==state.obs['privileged_state'].dtype==jp.float32
    assert not jax.config.x64_enabled and template['optimizer_updates']==0
""",out],cwd=root,capture_output=True,text=True,timeout=60)
        self.assertEqual(child.returncode,0,child.stdout+child.stderr)
        # Same-scope callable rebinding caused the R6 sparse-reset STOP.
        # Walk this scope only: inner callable bodies own independent names.
        from .lf1_r4_candidate import bind_wp2_model
        model_tree=ast.parse(inspect.getsource(bind_wp2_model))
        interface=next(n for n in ast.walk(model_tree) if isinstance(n,ast.FunctionDef)
                       and n.name=='wp5_abstract_interface')
        nodes=[interface]
        for n in nodes:
            if n is interface or not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda)):
                nodes.extend(ast.iter_child_nodes(n))
        defined={n.name for n in nodes if isinstance(n,ast.FunctionDef) and n is not interface}
        stores={n.id for n in nodes if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
        self.assertFalse(defined & stores,'WP5 abstract callable rebound in same scope')
        package=distribution('mujoco-mjx')
        raw=package.locate_file('mujoco/mjx/_src/solver.py').read_bytes()
        projected=project_wp2_solver(raw)
        expanded=project_wp2_solver(raw,research_cap=12)
        self.assertEqual(expanded,projected.replace('ctx.solver_niter < 3','ctx.solver_niter < 12')
            .replace('m.opt.iterations!=3','m.opt.iterations!=12').replace('jp.zeros((3,','jp.zeros((12,'))
        for invalid_cap in (True,0,6,13):
            with self.assertRaises(ValueError):project_wp2_solver(raw,research_cap=invalid_cap)
        project_forward(package.locate_file('mujoco/mjx/_src/forward.py').read_bytes())
        calls=[ast.unparse(n.func) for n in ast.walk(ast.parse(projected)) if isinstance(n,ast.Call)]
        self.assertNotIn('_linesearch',calls)
        self.assertEqual(calls.count('wp2_linesearch'),1)
        self.assertEqual(calls.count('support.mul_m'),1)
        self.assertEqual(calls.count('_update_constraint'),1)
        self.assertEqual(calls.count('_update_gradient'),1)
        with self.assertRaises(ValueError):project_wp2_solver(raw+b' ')

        # Execute the actual pinned solve projection on synthetic arrays only.
        # No model construction, simulator forward, reset, Euler or policy call.
        import copy
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from collections import namedtuple
        import jax
        import jax.numpy as j
        from jax.experimental import enable_x64
        from mujoco.mjx._src import solver,forward
        from mujoco.mjx._src.types import JacobianType
        from . import model_binding
        from .lf1_r4_candidate import bind_wp2_forward
        from .lf1_r4_r3_held import pack_exit
        from .lf1_r4_solver_exit_witness import read_wp2_solve,read_wp2_control,project_alpha_adapter
        # The new CRB blob has a separate exact pin; historical R15 callers
        # remain strict and even a one-byte edit must be rejected.
        adapter_raw=Path(model_binding.__file__).read_bytes()
        self.assertIn('make_cpu_style_linesearch_with_alpha',project_alpha_adapter(adapter_raw,crb_binding=True))
        with self.assertRaisesRegex(ValueError,'pinned adapter blob'):
            project_alpha_adapter(adapter_raw)
        with self.assertRaisesRegex(ValueError,'pinned adapter blob'):
            project_alpha_adapter(adapter_raw+b'\n',crb_binding=True)
        self.assertEqual(jax.default_backend(),'cpu')
        class FrozenData(namedtuple('FrozenData','qacc qacc_smooth qacc_warmstart qfrc_smooth qfrc_constraint efc_force efc_J efc_aref efc_D efc_frictionloss qM')):
            __slots__=()
            ne=0;nf=1;nefc=96
            def replace(self,**kw):return self._replace(**kw)
        original_linesearch=solver._linesearch;original_x64=jax.config.x64_enabled
        with enable_x64():
            z=lambda *shape:j.zeros(shape,j.float32)
            solver_model=NS(nv=35,opt=NS(iterations=3,ls_iterations=5,cone=solver.ConeType.PYRAMIDAL,
                solver=solver.SolverType.NEWTON,disableflags=16384,jacobian=JacobianType.DENSE,
                tolerance=j.asarray(1e-6,j.float32)),stat=NS(meaninertia=j.asarray(1.,j.float32)),
                dof_hasfrictionloss=np.array([True]),tendon_hasfrictionloss=np.array([False]))
            def data(a,fs,jac,aref,d,fl):
                a=z(35).at[0].set(a)
                return FrozenData(a,a,a,z(35).at[0].set(fs),z(35),z(96),z(96,35).at[0,0].set(jac),
                    z(96).at[0].set(aref),z(96).at[0].set(d),z(96).at[0].set(fl),j.eye(35,dtype=j.float32))
            # The temporary patch is a test fixture for the already-installed
            # historical R15 callable identity, never a candidate worker patch.
            historical=model_binding.make_cpu_style_linesearch(jax,j,solver,original_linesearch,35)
            with patch.object(solver,'_linesearch',historical):
                f=bind_wp2_forward(solver,forward,Path(model_binding.__file__).read_bytes(),
                    raw,Path(forward.__file__).read_bytes(),jax,j,historical)
                private=f.__globals__['solve_with_witness']
                fn=jax.jit(lambda d:private(solver_model,d))
                cases=[(data(3,3,1,0,2,1),1,1,1,2.),
                    (data(0,0,0,0,0,0),1,0,0,0.),
                    (data(1024,1023,1,1024,2**24,0),4,1,0,1024.),
                    (data(0,0,0,0,-1,0),5,0,0,0.)]
                fixtures=[]
                for d,term,attempts,updates,acc in cases:
                    out,ex,meta,history=fn(d)
                    self.assertEqual((int(history['termination']),int(history['attempts']),int(ex['solver_niter']),float(out.qacc[0])),
                                     (term,attempts,updates,acc))
                    self.assertEqual(bool(j.isposinf(ex['prev_cost'])),updates==0)
                    packet=jax.tree_util.tree_map(np.asarray,dict(exit=pack_exit(j,ex),metadata=meta,history=history))
                    trace={k:np.asarray(getattr(out,k)) for k in ('qacc','qacc_smooth','qfrc_smooth','qfrc_constraint','efc_force','efc_J','efc_aref')}
                    mass=np.asarray(d.qM)
                    report=read_wp2_solve(packet,mass,trace)
                    self.assertEqual(report['measurement_valid'],term!=5)
                    self.assertEqual(report['decision_agreement'],term!=5)
                    if term!=5:
                        self.assertEqual((report['attempts'],report['accepted_steps'],report['termination']),(attempts,updates,term))
                    fixtures.append((packet,mass,trace))
                batch=jax.tree_util.tree_map(lambda *xs:j.stack(xs),*(x[0] for x in cases))
                _,ex,_,history=jax.jit(jax.vmap(lambda d:private(solver_model,d)))(batch)
                np.testing.assert_array_equal(history['termination'],[1,1,4,5])
                np.testing.assert_array_equal(history['attempts'],[1,0,1,0])
                np.testing.assert_array_equal(ex['solver_niter'],[1,0,0,0])
                self.assertIs(solver._linesearch,historical)
                # Research-only budget extension, no new forward binding.
                scope=dict(private.__globals__)
                exec(compile(expanded,'<WP2 cap12 research>','exec'),scope)
                research_model=NS(**vars(solver_model))
                research_model.opt=NS(**vars(solver_model.opt));research_model.opt.iterations=12
                out,ex,meta,history=jax.jit(lambda d:scope['solve_with_wp2'](research_model,d))(cases[0][0])
                packet=jax.tree_util.tree_map(np.asarray,dict(exit=pack_exit(j,ex),metadata=meta,history=history))
                trace={k:np.asarray(getattr(out,k)) for k in ('qacc','qacc_smooth','qfrc_smooth','qfrc_constraint','efc_force','efc_J','efc_aref')}
                mass=np.asarray(cases[0][0].qM)
                review=read_wp2_solve(packet,mass,trace,research_cap=12)
                self.assertTrue(review['measurement_valid'] and review['decision_agreement'])
                self.assertEqual((review['attempts'],review['accepted_steps']),(1,1))
                self.assertEqual(packet['history']['history']['points'].shape,(12,6,3))
                with self.assertRaises(ValueError):read_wp2_solve(packet,mass,trace)
                for k,v in fixtures[0][0]['history']['history'].items():
                    np.testing.assert_array_equal(packet['history']['history'][k][:3],v)
                # Wide context on the exact pinned Newton implementation,
                # not a second solver or simulator rollout.
                wide_forward=bind_wp2_forward(solver,forward,Path(model_binding.__file__).read_bytes(),
                    raw,Path(forward.__file__).read_bytes(),jax,j,historical,research_wide=True,research_cap=12)
                wide_solve=wide_forward.__globals__['solve_with_witness']
                wide_fn=jax.jit(lambda d:wide_solve(research_model,d))
                for i in (0,1):
                    source=cases[i][0]
                    out,ex,meta,history=wide_fn(source)
                    for k in ('qacc','qacc_warmstart','efc_force','qfrc_constraint'):
                        self.assertEqual(getattr(out,k).dtype,j.float64)
                    for k in ('qM','qacc_smooth','qfrc_smooth','efc_J','efc_aref','efc_D','efc_frictionloss'):
                        self.assertEqual(getattr(out,k).dtype,j.float32)
                        np.testing.assert_array_equal(getattr(out,k),getattr(source,k))
                    packet=jax.tree_util.tree_map(np.asarray,dict(exit=pack_exit(j,ex),metadata=meta,history=history))
                    trace={k:np.asarray(getattr(out,k)) for k in ('qacc','qacc_smooth','qfrc_smooth','qfrc_constraint','efc_force','efc_J','efc_aref')}
                    mass=np.asarray(source.qM)
                    review=read_wp2_solve(packet,mass,trace,research_cap=12,research_wide=True)
                    self.assertTrue(review['measurement_valid'] and review['decision_agreement'])
                    self.assertEqual((review['termination'],review['accepted_steps']),(1,1-i))
                    self.assertFalse(review['runtime_authorized'] or review['scientific_acceptance'])
                    self.assertEqual(packet['history']['history']['trials'].dtype,np.float64)
                    with self.assertRaises(ValueError):read_wp2_solve(packet,mass,trace,research_cap=12)
                    bad=copy.deepcopy(packet)
                    bad['history']['history']['trials']=bad['history']['history']['trials'].astype(np.float32)
                    with self.assertRaises(ValueError):read_wp2_solve(bad,mass,trace,research_cap=12,research_wide=True)
                # Cap12 must not be accepted by the ordinary cap3 projection.
                with self.assertRaisesRegex(ValueError,'outside held R15 model scope'):
                    private(research_model,cases[0][0])
            p,m,t=fixtures[2]
            for mutate in (lambda p:p['history'].__setitem__('attempts',np.array(0,np.int32)),
                           lambda p:p['history']['history']['result'].__setitem__((0,0),np.float32(0)),
                           lambda p:p['exit'].__setitem__('prev_cost_initial_inf',np.array(False)),
                           lambda p:p['history'].__setitem__('termination',np.array(1,np.int32))):
                bad=copy.deepcopy(p);mutate(bad)
                with self.assertRaises(ValueError):read_wp2_solve(bad,m,t)
            a,m,t=fixtures[0];e,em,et=fixtures[2]
            stack=lambda x:jax.tree_util.tree_map(lambda v:np.stack([v]*10),x)
            record=dict(physics={'trace':{'mass':stack(m),'trace':stack(t)}},solver=stack(a),
                        endpoint_solver=e,endpoint_mass=em,endpoint_trace=et)
            # Isolate solver-accounting reader from physical native measurements.
            with patch('research.locomotion_foundation.lf1_r4_serial_measurement.serial_measurement',
                       return_value={'serial_measurement_valid':True}) as physical:
                report=read_wp2_control(record,None,0,0,None,None,None,None)
                self.assertEqual((report['logical_solve_records'],report['logical_attempts'],report['logical_positive_trials']),(11,11,16))
                self.assertTrue(report['measurement_valid'])
                physical.assert_called_once()
                record['endpoint_solver']=fixtures[3][0];physical.reset_mock()
                self.assertFalse(read_wp2_control(record,None,0,0,None,None,None,None)['measurement_valid'])
                physical.assert_not_called()
            # Regression at the failure-packet boundary: NumPy byte-order-neutral
            # dtypes contain the same delimiter as the path/dtype separator.
            typed=dict(mode=np.array(1,np.int32),stage=np.array(1,np.int32),
                forwards=np.array(1,np.int32),integrations=np.array(0,np.int32),
                prefix=(),endpoint={},failed={})
            for i,dt in enumerate((np.bool_,np.int8,np.uint8,np.int32,np.uint32,np.float32,np.float64)):
                v=np.array([0,1],dtype=dt)
                if v.dtype.kind=='f':v[1]=np.nan
                key=("['solver']" if i%2 else "['data']")+f"['leaf{i}']|"+v.dtype.str
                typed['failed'][key]=v.view(np.dtype('u'+str(v.dtype.itemsize))) if v.dtype.kind=='f' else v
            rep=read_wp2_control(typed,None,0,0,None,None,None,None,research_carry='M1')
            self.assertEqual((rep['failure_leaf_count'],rep['failure_nonfinite_count']),(7,2))
            self.assertFalse(rep['accepted_control'] or rep['measurement_valid'])
            key=next(k for k in typed['failed'] if k.endswith('||b1'))
            for wrong in (key.replace('||b1','|b1'),key.replace('||b1','|not_a_dtype'),key+'|<i4'):
                bad=copy.deepcopy(typed);bad['failed'][wrong]=bad['failed'].pop(key)
                with self.assertRaises(ValueError):
                    read_wp2_control(bad,None,0,0,None,None,None,None,research_carry='M1')
            bad=copy.deepcopy(typed);bad['failed'][key]=bad['failed'][key].astype(np.uint8)
            with self.assertRaises(ValueError):
                read_wp2_control(bad,None,0,0,None,None,None,None,research_carry='M1')
            # Reproduce actual 122-leaf drift without numeric MJX execution.
            from .lf1_r4_candidate import wp2_prepare_carry
            common=('act_dot actuator_force actuator_moment actuator_velocity cacc cdof cdof_dot '
                'cfrc_ext cfrc_int cinert crb cvel efc_D efc_J efc_aref efc_frictionloss efc_pos '
                'qLD qM qacc_smooth qfrc_actuator qfrc_bias qfrc_gravcomp qfrc_passive qfrc_smooth '
                'xanchor xaxis qacc qacc_warmstart efc_force qfrc_constraint sensordata').split()
            extra=('actuator_length cam_xpos geom_xmat geom_xpos site_xmat site_xpos subtree_com '
                'ten_velocity ximat xipos xmat xpos xquat qpos qvel').split()
            contact_fields='dist frame pos geom geom1 geom2'.split()
            fields=common+extra+['ctrl']+['unused'+str(i) for i in range(122-len(common)-len(extra)-len(contact_fields)-1)]
            MockContact=namedtuple('MockContact',contact_fields)
            MockData=namedtuple('MockData',fields+['contact'])
            value=j.asarray([-0.,1.],j.float32);ids=j.asarray([-1,71],j.int32)
            data=MockData(*([value]*len(fields)),MockContact(value,value,value,ids,ids,ids))
            for mode in ('M1','M2'):
                wide=wp2_prepare_carry(jax,j,np,data,research_carry=mode)
                old,tree=jax.tree_util.tree_flatten_with_path(data)
                new,other=jax.tree_util.tree_flatten_with_path(wide)
                self.assertEqual(tree,other);self.assertEqual(len(new),122)
                changed={jax.tree_util.keystr(p) for (p,a),(q,b) in zip(old,new) if a.dtype!=b.dtype}
                expected={'.'+k for k in common+(extra if mode=='M2' else [])}
                expected.update('.contact.'+k for k in contact_fields)
                self.assertEqual(changed,expected)
                self.assertEqual(len(changed),38 if mode=='M1' else 53)
                for (p,a),(q,b) in zip(old,new):
                    self.assertEqual(p,q)
                    self.assertEqual(np.asarray(a).tobytes(),np.asarray(b).astype(a.dtype).tobytes())
            for bad in (data._replace(qacc=value.astype(j.float64)),
                        data._replace(contact=data.contact._replace(geom=ids.astype(j.int64)))):
                with self.assertRaisesRegex(ValueError,'WP2 carry source dtype'):
                    wp2_prepare_carry(jax,j,np,bad,research_carry='M1')
            # Scalar host lifecycle: mock dynamics only, no MJX execution.
            from .lf1_r4_candidate import wp2_control_capture
            from .fullstate import TypedLeafSerializer
            class Carry(namedtuple('Carry','qpos qvel ctrl qacc qacc_warmstart efc_force qfrc_constraint qM qacc_smooth qfrc_smooth efc_J efc_aref time qfrc_actuator actuator_force efc_type')):
                __slots__=()
                def replace(self,**kw):return self._replace(**kw)
            cm=NS(opt=NS(disableflags=16384,integrator=0,timestep=j.asarray(.002,j.float32)))
            for mode,dtype in (('M1',j.float32),('M2',j.float64)):
                z=lambda n,d=j.float64:j.zeros(n,dtype=d)
                initial=Carry(z(36,dtype).at[3].set(1.),z(35,dtype),z(29,j.float32),
                    z(35),z(35),z(96),z(35),j.eye(35,dtype=j.float32),z(35,j.float32),
                    z(35,j.float32),z((96,35),j.float32),z(96,j.float32),j.asarray(0.,j.float32),
                    z(35,j.float32),z(29,j.float32),z(96,j.int32))
                target=j.ones(29,j.float32)
                for bf,be,wanted in ((None,None,(0,11,10,10)),(1,None,(1,1,0,0)),
                        (4,None,(1,4,3,3)),(11,None,(3,11,10,10)),(None,3,(2,3,3,2))):
                    calls=[0,0]
                    def f(m,d):
                        calls[0]+=1;ok=calls[0]!=bf
                        a=j.ones(35,j.float64)
                        return d.replace(qacc=a,qacc_warmstart=a),dict(
                            solver_niter=j.asarray(1,j.int32),prev_cost=j.asarray(1.,j.float64),
                            scaled_improvement=j.asarray(1.,j.float64),gradient_stop=j.asarray(ok),
                            scaled_gradient=j.asarray(0. if ok else 1.,j.float64),tolerance=j.asarray(1e-8,j.float32)),{},dict(
                            termination=j.asarray(1 if ok else 2,j.int32),status=j.asarray(1,j.int32))
                    def e(m,d):
                        calls[1]+=1
                        self.assertEqual(d.qpos.dtype,j.float64);self.assertEqual(d.qvel.dtype,j.float64)
                        v=d.qvel+d.qacc*m.opt.timestep
                        q=d.qpos.at[:3].add(v[:3]*m.opt.timestep).at[7:].add(v[6:]*m.opt.timestep)
                        q=q.at[3:7].set(solver.math.quat_integrate(d.qpos[3:7],v[3:6],m.opt.timestep))
                        if calls[1]==be:q=q.at[0].set(j.nan)
                        return d.replace(qpos=q,qvel=v)
                    out,packet=wp2_control_capture(jax,j,f,e,lambda m,d:d.qM,
                        lambda d:{'qpos':d.qpos},lambda d:{},cm,initial,target,research_carry=mode)
                    actual=(int(packet['stage']),int(packet['forwards']),int(packet['integrations']),len(packet['prefix']))
                    self.assertEqual(actual,wanted);self.assertEqual(calls,list(wanted[1:3]))
                    host=jax.tree_util.tree_map(np.asarray,packet)
                    if wanted[0]:
                        self.assertIs(out,initial)
                        report=read_wp2_control(host,None,0,0,None,None,None,None,research_carry=mode)
                        self.assertFalse(report['accepted_control'] or report['operation_complete'])
                        bad=copy.deepcopy(host);bad['forwards']=np.array(0,np.int32)
                        with self.assertRaises(ValueError):read_wp2_control(bad,None,0,0,None,None,None,None,research_carry=mode)
                    else:
                        self.assertEqual(out.qpos.dtype,dtype);self.assertEqual(out.qvel.dtype,dtype)
                        self.assertEqual(out.qacc.dtype,j.float64)
                        with patch('research.locomotion_foundation.lf1_r4_solver_exit_witness.read_wp2_solve',
                                return_value=dict(measurement_valid=True,decision_agreement=True,frozen_gradient_comparison=True)):
                            start={'qpos':np.asarray(initial.qpos),'qvel':np.asarray(initial.qvel)}
                            report=read_wp2_control(host,None,0,0,start,None,None,None,research_carry=mode)
                            self.assertTrue(report['measurement_valid'] and report['frozen_gradient_comparison'])
                            self.assertFalse(report['accepted_control'] or report['physical_safety_qualified'])
                            self.assertTrue(report['quaternion_reference_evaluated'])
                            self.assertTrue(np.isfinite(report['quaternion_rounding_residual_max']))
                            self.assertTrue(report['forward_state_identity'] and report['endpoint_state_identity'])
                            for key in ('qpos','qvel'):
                                bad=copy.deepcopy(host)
                                bad['prefix'][0]['physics']['trace']['pre_'+key]=bad['prefix'][0]['physics']['trace']['pre_'+key].copy()
                                bad['prefix'][0]['physics']['trace']['pre_'+key][0]+=0.01
                                with self.assertRaisesRegex(ValueError,'WP2 forward state identity'):
                                    read_wp2_control(bad,None,0,0,start,None,None,None,research_carry=mode)
                                bad=copy.deepcopy(host);bad['endpoint'][key]=bad['endpoint'][key].copy()
                                bad['endpoint'][key][0]+=0.01
                                with self.assertRaisesRegex(ValueError,'WP2 endpoint state identity'):
                                    read_wp2_control(bad,None,0,0,start,None,None,None,research_carry=mode)
                        serializer=TypedLeafSerializer(jax,np,4*1024*1024)
                        raw=serializer.to_bytes(out);restored=serializer.from_bytes(out,raw)
                        for x,y in zip(jax.tree_util.tree_leaves(out),jax.tree_util.tree_leaves(restored)):
                            self.assertEqual(np.asarray(x).dtype,np.asarray(y).dtype)
                            self.assertEqual(np.asarray(x).tobytes(),np.asarray(y).tobytes())
                        wrong=out.replace(qpos=out.qpos.astype(j.float64 if mode=='M1' else j.float32))
                        with self.assertRaises(ValueError):serializer.from_bytes(wrong,raw)
            # Exercise the actual shared host coordinator with an M1-only
            # synthetic ten-step physical fixture, including late STOPs.
            # No compiled G1 forward, solver or integration is dispatched.
            from .native_binding import SUBSTEP_EXCESS_FIELDS
            m=model()
            cm.jnt_range=j.asarray([[-1.,1.]]+[r['joint_range'] for r in m['rows']],j.float32)
            z=lambda n,d=j.float64:j.zeros(n,dtype=d)
            init=Carry(z(36,j.float32).at[3].set(1.),z(35,j.float32),z(29,j.float32),
                z(35),z(35),z(96),z(35),j.eye(35,dtype=j.float32),z(35,j.float32),
                z(35,j.float32),z((96,35),j.float32),z(96,j.float32),j.asarray(0.,j.float32),
                z(35,j.float32),z(29,j.float32),z(96,j.int32))
            u=np.zeros(29,np.float32)
            row=dict(lane=4,index=0,extras=dict(lf0_target=u.tolist()))
            start=dict(qpos=np.asarray(init.qpos),qvel=np.asarray(init.qvel))
            def sample(d):
                return {**{k:z(29) for k in SUBSTEP_EXCESS_FIELDS},
                    'non_foot_floor_contacts':j.asarray(0,j.int32),'foot_foot_contact':j.asarray(0,j.int32)}
            for stage,expected in ((0,(0,11,10,10)),(7,(7,4,3,3)),(8,(8,4,4,3))):
                calls=[0,0]
                def f(m,d):
                    calls[0]+=1
                    acc=z(35).at[6].set(-1e6 if stage==7 and calls[0]==4 else .1*calls[0])
                    return d.replace(qacc=acc,qacc_warmstart=acc),dict(
                        solver_niter=j.asarray(1,j.int32),prev_cost=j.asarray(1.,j.float64),
                        scaled_improvement=j.asarray(1.,j.float64),gradient_stop=j.asarray(True),
                        scaled_gradient=j.asarray(0.,j.float64),tolerance=j.asarray(1e-8,j.float32)),{},dict(
                        termination=j.asarray(1,j.int32),status=j.asarray(1,j.int32))
                def e(m,d):
                    calls[1]+=1
                    v=d.qvel+d.qacc*m.opt.timestep
                    q=d.qpos.at[:3].add(v[:3]*m.opt.timestep).at[7:].add(v[6:]*m.opt.timestep)
                    if stage==8 and calls[1]==4:v=v.at[6].add(.001)
                    return d.replace(qpos=q,qvel=v)
                out,p=wp2_control_capture(jax,j,f,e,lambda m,d:d.qM,sample,lambda d:{},
                    cm,init,j.asarray(u),research_carry='M1',strict_physical=True,
                    viability_model=m,requested_target=u,full_control=True)
                self.assertEqual((int(p['stage']),int(p['forwards']),int(p['integrations']),len(p['prefix'])),expected)
                self.assertEqual(calls,list(expected[1:3]))
                if stage:self.assertIs(out,init)
                calls[:]=[0,0]
                views,vpacket=wp2_control_capture(jax,j,f,e,lambda m,d:d.qM,sample,lambda d:{},
                    cm,init,j.asarray(u),research_carry='M1',strict_physical=True,
                    viability_model=m,requested_target=u,full_control=True,terminal_views=True)
                self.assertEqual(calls,list(expected[1:3]))
                self.assertEqual(int(vpacket['stage']),stage)
                if stage:
                    self.assertIs(views['raw'],init);self.assertIsNone(views['evaluated'])
                else:
                    np.testing.assert_array_equal(views['raw'].qpos,out.qpos)
                    np.testing.assert_array_equal(views['evaluated'].qpos,vpacket['endpoint']['qpos'])
                host=jax.tree_util.tree_map(np.asarray,p)
                with patch('research.locomotion_foundation.lf1_r4_solver_exit_witness.read_wp2_solve',
                        return_value=dict(measurement_valid=True,decision_agreement=True,frozen_gradient_comparison=True)), \
                     patch('research.locomotion_foundation.lf1_r4_solver_exit_witness.read_wp2_physical',
                        return_value=dict(force_error_max=0.)):
                    args=(row,4,0,start,m,dict(reset_quat_error=1e-5),dict(layout={}))
                    kw=dict(research_carry='M1',candidate_target=u,full_control=True)
                    result=read_wp2_control(host,*args,**kw)
                    self.assertEqual(result['full_control_prefix_replayed'],expected[3])
                    self.assertFalse(result['transition_committable'])
                    # Same synthetic numeric packet, explicit dynamic target and current start.
                    dynamic=read_wp2_control(host,None,4,1,start,m,dict(reset_quat_error=1e-5),dict(layout={}),
                        dynamic_requested=u,**kw)
                    self.assertEqual(dynamic,result)
                    with self.assertRaises(ValueError):read_wp2_control(host,row,4,1,start,m,
                        dict(reset_quat_error=1e-5),dict(layout={}),dynamic_requested=u,**kw)
                    if stage:self.assertTrue(result['independent_physical_stop_replayed'])
                    bad=copy.deepcopy(host)
                    bad['prefix'][0]['physics']['trace']['pre_qpos']=bad['prefix'][0]['physics']['trace']['pre_qpos'].copy()
                    bad['prefix'][0]['physics']['trace']['pre_qpos'][7]+=.001
                    with self.assertRaisesRegex(ValueError,'WP2 forward state identity'):
                        read_wp2_control(bad,*args,**kw)
            with self.assertRaisesRegex(ValueError,'WP3 full-control native HELD'):
                wp2_control_capture(jax,j,f,e,lambda m,d:d.qM,sample,lambda d:{},
                    NS(nq=36),init,j.asarray(u),research_carry='M1',strict_physical=True,
                    viability_model=m,requested_target=u,full_control=True)
            batch=jax.tree_util.tree_map(lambda x:j.stack((x,x)),init)
            ub=np.stack((u,u))
            with self.assertRaisesRegex(ValueError,'WP5 actual batch full-control dispatch HELD'):
                wp2_control_capture(jax,j,f,e,lambda m,d:d.qM,sample,lambda d:{},
                    NS(nq=36),batch,j.asarray(ub),research_carry='M1',research_batch=True,
                    strict_physical=True,viability_model=m,requested_target=ub,full_control=True)
            for fail in (False,True):
                bstart=batch.replace(qpos=batch.qpos.at[1,0].set(1.))
                def bf(m,d):
                    acc=z(35).at[6].set(j.where((d.qpos[0]>0)&fail,-1e6,.1))
                    return d.replace(qacc=acc,qacc_warmstart=acc),dict(
                        solver_niter=j.asarray(1,j.int32),prev_cost=j.asarray(1.,j.float64),
                        scaled_improvement=j.asarray(1.,j.float64),gradient_stop=j.asarray(True),
                        scaled_gradient=j.asarray(0.,j.float64),tolerance=j.asarray(1e-8,j.float32)),{},dict(
                        termination=j.asarray(1,j.int32),status=j.asarray(1,j.int32))
                def be(m,d):
                    v=d.qvel+d.qacc*m.opt.timestep
                    q=d.qpos.at[:3].add(v[:3]*m.opt.timestep).at[7:].add(v[6:]*m.opt.timestep)
                    return d.replace(qpos=q,qvel=v)
                views,packet=wp2_control_capture(jax,j,bf,be,lambda m,d:d.qM,sample,lambda d:{},
                    cm,bstart,j.asarray(ub),research_carry='M1',research_batch=True,
                    strict_physical=True,viability_model=m,requested_target=ub,
                    full_control=True,terminal_views=True)
                self.assertEqual((int(packet['stage']),int(packet['forwards']),int(packet['integrations'])),
                                 (7,1,0) if fail else (0,11,10))
                if fail:
                    self.assertIs(views['raw'],bstart)
                    self.assertIsNone(views['evaluated'])
                else:
                    self.assertEqual(views['raw'].qpos.shape,(2,36))
                    self.assertEqual(len(packet['prefix']),10)
            # C2 held coordinator: a constant raw request, but independent
            # per-substep projection. Negative acceleration pushes the
            # first point target outside its next-step force hull.
            from .lf1_r4_solver_exit_witness import read_c2_held_capture
            request=np.zeros(29,np.float32);request[0]=.2
            q0=np.asarray(init.qpos)[7:];v0=np.asarray(init.qvel)[6:]
            first=project_c1(np,m,request,q0,v0,q0,q0,archived_target=True)['applied']
            counts=[0,0]
            def cf(m,d):
                counts[0]+=1
                acc=z(35).at[6].set(-100.)
                return d.replace(qacc=acc,qacc_warmstart=acc),dict(
                    warm_input=d.qacc_warmstart,solver_niter=j.asarray(1,j.int32),prev_cost=j.asarray(1.,j.float64),
                    scaled_improvement=j.asarray(1.,j.float64),gradient_stop=j.asarray(True),
                    scaled_gradient=j.asarray(0.,j.float64),tolerance=j.asarray(1e-8,j.float32)),{},dict(
                    termination=j.asarray(1,j.int32),status=j.asarray(1,j.int32),
                    attempts=j.asarray(1,j.int32),history=dict(count=j.ones(1,j.int32)))
            def ce(m,d):
                counts[1]+=1
                return be(m,d)
            views,packet=wp2_control_capture(jax,j,cf,ce,lambda m,d:d.qM,sample,lambda d:{},
                cm,init,j.asarray(first),research_carry='M1',strict_physical=True,
                viability_model=m,requested_target=request,full_control=True,terminal_views=True,c2_held=True)
            self.assertEqual((int(packet['stage']),int(packet['integrations'])),(0,10))
            self.assertEqual(counts,[int(packet['forwards']),10])
            report=read_c2_held_capture(m,request,init,packet)
            self.assertGreater(report['correction_forwards'],0)
            for group in packet['c2_attempts']:
                attempts=group['attempts']
                first_warm=attempts[0]['input_warmstart']
                for attempt in attempts[1:]:
                    warm=attempt['input_warmstart']
                    self.assertEqual((warm.shape,warm.dtype,warm.tobytes()),
                                     (first_warm.shape,first_warm.dtype,first_warm.tobytes()))
                    self.assertFalse(np.shares_memory(warm,first_warm))
            self.assertFalse(report['runtime_authorized'])
            self.assertEqual(report['applied_targets'].shape,(10,29))
            self.assertGreater(np.ptp(report['applied_targets'][:,0]),0.)
            wrong=dict(packet,endpoint=dict(packet['endpoint'],trace=dict(packet['endpoint']['trace'],ctrl=j.asarray(request))))
            with self.assertRaisesRegex(ValueError,'endpoint identity'):
                read_c2_held_capture(m,request,init,wrong)
            # Every extra solve is counted and retained; a changed
            # rejected target or silently omitted forward is rejected.
            wrong=dict(packet,forwards=packet['forwards']-1)
            with self.assertRaisesRegex(ValueError,'endpoint identity/count'):
                read_c2_held_capture(m,request,init,wrong)
            import copy
            wrong=copy.deepcopy(packet)
            attempt=wrong['c2_attempts'][0]['attempts'][0]
            attempt['observation']['trace']['ctrl']=j.asarray(request)
            with self.assertRaisesRegex(ValueError,'evaluated input/target identity'):
                read_c2_held_capture(m,request,init,wrong)
            wrong=copy.deepcopy(packet)
            wrong['c2_attempts'][0]['attempts'][1]['input_warmstart']=np.ones(35,np.float64)
            with self.assertRaisesRegex(ValueError,'same-prestate warmstart identity'):
                read_c2_held_capture(m,request,init,wrong)
            wrong=copy.deepcopy(packet)
            wrong['c2_attempts'][0]['attempts'][0]['observation']['solver']['exit']['warm_input']=np.ones(35,np.float64)
            with self.assertRaisesRegex(ValueError,'solver warmstart input identity'):
                read_c2_held_capture(m,request,init,wrong)
            wrong=copy.deepcopy(packet)
            wrong['prefix'][0]['solver']['exit']['warm_input']=np.ones(35,np.float64)
            with self.assertRaisesRegex(ValueError,'solver warmstart input identity'):
                read_c2_held_capture(m,request,init,wrong)
            wrong=copy.deepcopy(packet)
            wrong['endpoint']['solver']['exit']['warm_input']=np.ones(35,np.float64)
            with self.assertRaisesRegex(ValueError,'endpoint solver warmstart input identity'):
                read_c2_held_capture(m,request,init,wrong)
            # Same input, impossible acceleration: no Euler and no successor.
            def impossible(m,d):
                solved,ex,meta,h=cf(m,d)
                acc=z(35).at[6].set(-1e6)
                return solved.replace(qacc=acc,qacc_warmstart=acc),ex,meta,h
            counts[:]=[0,0]
            views,stop=wp2_control_capture(jax,j,impossible,ce,lambda m,d:d.qM,sample,lambda d:{},
                cm,init,j.asarray(first),research_carry='M1',strict_physical=True,
                viability_model=m,requested_target=request,full_control=True,terminal_views=True,c2_held=True)
            self.assertEqual((int(stop['stage']),int(stop['forwards']),int(stop['integrations'])),(7,1,0))
            self.assertIs(views['raw'],init);self.assertIsNone(views['evaluated'])
            self.assertEqual(counts,[1,0])
            from .fullstate import leaf_packet
            from .lf1_r4_solver_exit_witness import decode_wp2_packet
            stop_raw=leaf_packet(jax,np,stop,268435456)
            stop_decoded=decode_wp2_packet(stop_raw,c2_held=True)
            self.assertEqual(int(stop_decoded['stage']),7)
            self.assertFalse(stop_decoded['c2_attempts'][0]['attempts'][0]['gate'])
            with self.assertRaisesRegex(ValueError,'C2 held complete capture'):
                read_c2_held_capture(m,request,init,stop)
            # Exercise two-lane vectorization with one unchanged safe
            # request and one lane requiring correction at the first step.
            requests=np.stack((np.zeros(29,np.float32),request))
            firsts=np.stack((np.zeros(29,np.float32),first))
            import tempfile
            from pathlib import Path
            from .lf1_r4_candidate import WP2OperationJournal
            from .lf1_r4_solver_exit_witness import read_wp2_operations
            # Exercise the canonical coordinator itself with a shrinking
            # active set. Synthetic accelerations are not G1 qualification.
            from .lf1_r4_candidate import wp4_substeps
            def lane_forward(m,d):
                solved,ex,meta,h=cf(m,d)
                acceleration=z(35).at[6].set(j.where(d.qpos[0]>0.,100.,0.))
                return solved.replace(qacc=acceleration,qacc_warmstart=acceleration),ex,meta,h
            def lane_sample(d):
                return dict(sample(d),qpos=d.qpos[7:],qvel=d.qvel[6:],ctrl=d.ctrl,
                    requested_force=z(29),actuator_force=z(29),joint_applied_force=z(29),
                    transmission_force=z(29),foot_foot_contact=j.asarray(False))
            for all_closed in (False,True):
                with tempfile.TemporaryDirectory() as td:
                    path=Path(td);plan='c'*64
                    q=batch.qpos.at[1,0].set(1.).at[1,7].set(.2965)
                    if all_closed:q=q.at[:,0].set(1.).at[:,7].set(.2998)
                    local_start=batch.replace(qpos=q)
                    request=np.zeros((2,29),np.float32)
                    qn,vn=np.asarray(q[:,7:]),np.asarray(local_start.qvel[:,6:])
                    initial_target=project_c1(np,m,request,qn,vn,qn,qn,archived_target=True)['applied']
                    journal=WP2OperationJournal(path,plan,0,full_control=True,wp5_lanes=2,
                        compact=True,c2_held=True,lane_local=True)
                    local_views,local_packet=wp2_control_capture(jax,j,lane_forward,ce,
                        lambda m,d:d.qM,lane_sample,lambda d:{},cm,local_start,j.asarray(initial_target),
                        research_carry='M1',research_batch=True,strict_physical=True,
                        viability_model=m,requested_target=request,full_control=True,
                        terminal_views=True,c2_held=True,operation=journal,c2_compact_capture=True)
                    self.assertEqual(int(local_packet['stage']),0)
                    expected=[0,0] if all_closed else [10,3]
                    expected_terminal=[0,0] if all_closed else [-1,3]
                    self.assertEqual(local_packet['lane_local']['accepted_substeps'].tolist(),expected)
                    self.assertEqual(local_packet['lane_local']['terminal_at'].tolist(),expected_terminal)
                    local_ops=read_wp2_operations(path,plan,0,full_control=True,wp5_lanes=2,
                        c2_held=True,lane_local=True)
                    self.assertTrue(local_ops['operation_sequence_complete'])
                    self.assertEqual(local_ops['lane_integrations'],sum(expected))
                    self.assertEqual(local_ops['accepted_substeps'],expected)
                    self.assertEqual(local_ops['terminal_at'],expected_terminal)
                    local_raw=leaf_packet(jax,np,local_packet,268435456)
                    with self.assertRaisesRegex(ValueError,'lane-local packet decoder scope'):
                        decode_wp2_packet(local_raw,batch=True,wp5_batch=True,c2_held=True)
                    with self.assertRaisesRegex(ValueError,'completed journal required'):
                        decode_wp2_packet(local_raw,batch=True,wp5_batch=True,c2_held=True,lane_local=True)
                    local_wire=decode_wp2_packet(local_raw,batch=True,wp5_batch=True,c2_held=True,
                        lane_local=True,lane_local_operations=local_ops)
                    for key,value in (('lane_integrations',sum(expected)+1),
                                      ('forward_lane_ids',local_ops['forward_lane_ids'][:-1])):
                        with self.assertRaisesRegex(ValueError,'packet/journal chronology mismatch'):
                            decode_wp2_packet(local_raw,batch=True,wp5_batch=True,c2_held=True,
                                lane_local=True,lane_local_operations=dict(local_ops,**{key:value}))
                    # Exercise the existing segmented writer on ragged and zero-duration controls.
                    from .lf1_p1_transaction import WP5EvidenceCapture
                    from .lf1_p1_chain import read_wp5_packet
                    sink_dir=path/'segmented';sink_dir.mkdir()
                    budget=dict(limit=80,charged=0,pending=None)
                    sink=WP5EvidenceCapture(sink_dir,jax,np,attempt_bytes=1<<30,
                        reserve_bytes=1,packet_cap=268435456,compact=True,c2_segmented=True,c2_budget=budget)
                    sink('physical_pre',0,dict(state=local_start))
                    replay_journal=sink.operation_journal(0,plan,2,c2_held=True,lane_local=True)
                    import json
                    for event in map(json.loads,(path/'events.jsonl').read_bytes().splitlines()):
                        replay_journal(event['phase'],event['kind'],event['index'],event['lanes'],
                            event['detail'],lane_ids=event['lane_ids'])
                    sink('physical_packet',0,local_packet)
                    self.assertIsNone(budget['pending'])
                    self.assertEqual(budget['charged'],local_ops['correction_lane_forwards'])
                    name='physical_packet_00.leaf'
                    raw=read_wp5_packet(sink_dir/name,sink.receipts[name],268435456)
                    persisted=decode_wp2_packet(raw,batch=True,wp5_batch=True,c2_held=True,
                        lane_local=True,lane_local_operations=local_ops,
                        segment_context=(sink_dir,0,sink.receipts))
                    self.assertEqual(leaf_packet(jax,np,persisted,268435456),
                                     leaf_packet(jax,np,local_wire,268435456))
                    streamed=decode_wp2_packet(raw,batch=True,wp5_batch=True,c2_held=True,
                        lane_local=True,lane_local_operations=local_ops,stream_c2=True,
                        segment_context=(sink_dir,0,sink.receipts))
                    self.assertEqual(streamed['c2_attempts'].stats['groups_loaded'],0)
                    replay=read_c2_held_capture(m,request,local_start,streamed,
                        operations=local_ops,lane_local=True)
                    self.assertEqual(replay['streaming']['groups_loaded'],len(streamed['c2_attempts']))
                    eager=read_c2_held_capture(m,request,local_start,persisted,
                        operations=local_ops,lane_local=True)
                    np.testing.assert_array_equal(replay['applied_targets'],eager['applied_targets'])
                    self.assertEqual(replay['correction_lane_forwards'],eager['correction_lane_forwards'])
                    self.assertEqual(replay['accepted_substeps'],expected)
                    self.assertEqual(replay['terminal_at'],expected_terminal)
                    self.assertEqual(replay['lane_integrations'],sum(expected))
                    self.assertFalse(replay['independent_solver_replay_verified'])
                    self.assertFalse(replay['runtime_authorized'])
                    bad=copy.deepcopy(local_wire)
                    bad['c2_attempts'][0]['attempts'][0]['input_warmstart'][0,0]+=1.
                    with self.assertRaisesRegex(ValueError,'same-prestate warmstart identity'):
                        read_c2_held_capture(m,request,local_start,bad,operations=local_ops,lane_local=True)
                    sub=wp4_substeps(j,local_start,j.asarray(request),local_views,local_wire,
                        research_batch=True,c2_held=True,lane_local=True)
                    self.assertEqual(sub['count'].tolist(),expected)
                    self.assertEqual(sub['terminal_at'].tolist(),expected_terminal)
                    np.testing.assert_array_equal(np.asarray(sub['accepted_mask']).sum(axis=0),expected)
                    np.testing.assert_allclose(sub['elapsed_seconds'],np.asarray(expected)*.002,rtol=1e-6)
                    with self.assertRaisesRegex(ValueError,'lane-local substep transport scope'):
                        wp4_substeps(j,local_start,j.asarray(request),local_views,local_wire,
                            research_batch=True,c2_held=True)
                    if all_closed:
                        for x,y in zip(jax.tree_util.tree_leaves(local_views['raw']),
                                       jax.tree_util.tree_leaves(local_start)):
                            self.assertEqual(np.asarray(x).tobytes(),np.asarray(y).tobytes())
                    else:
                        for k in ('qpos','qvel'):
                            frozen=local_wire['prefix'][2]['physics']['trace']['post_'+k][1]
                            self.assertEqual(np.asarray(getattr(local_views['raw'],k)[1]).tobytes(),frozen.tobytes())
                        self.assertEqual([r['physics']['trace']['ctrl'].shape[0] for r in local_wire['prefix']],
                                         [2]*3+[1]*7)
                    wrong=dict(local_wire,lane_local=dict(local_wire['lane_local'],
                        accepted_substeps=np.asarray([10,10],np.int32)))
                    with self.assertRaisesRegex(ValueError,'lane-local duration'):
                        wp4_substeps(j,local_start,j.asarray(request),local_views,wrong,
                            research_batch=True,c2_held=True,lane_local=True)
            with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as compact_tmp:
                path=Path(tmp);plan='a'*64
                journal=WP2OperationJournal(path,plan,0,full_control=True,wp5_lanes=2,compact=True,c2_held=True)
                views,bpacket=wp2_control_capture(jax,j,cf,ce,lambda m,d:d.qM,sample,lambda d:{},
                    cm,batch,j.asarray(firsts),research_carry='M1',research_batch=True,strict_physical=True,
                    viability_model=m,requested_target=requests,full_control=True,terminal_views=True,
                    c2_held=True,operation=journal)
                ops=read_wp2_operations(path,plan,0,full_control=True,wp5_lanes=2,c2_held=True)
                from .fullstate import leaf_packet
                from .lf1_r4_solver_exit_witness import decode_wp2_packet
                payload=leaf_packet(jax,np,bpacket,268435456)
                decoded=decode_wp2_packet(payload,batch=True,wp5_batch=True,c2_held=True)
                self.assertEqual(decoded['prefix'][0]['physics']['contact'],{})
                self.assertEqual(decoded['prefix'][0]['solver']['metadata'],{})
                br=read_c2_held_capture(m,requests,batch,decoded,operations=ops)
                # Exercise the actual durable capture path, not just the delta helper.
                from .lf1_p1_transaction import WP5EvidenceCapture,wp5_c2_compact_observation
                from .lf1_p1_chain import read_wp5_packet
                from .lf1_r4_solver_exit_witness import wp5_c2_accepted_observation,wp5_c2_expand_observation
                compact_dir=Path(compact_tmp)
                sink=WP5EvidenceCapture(compact_dir,jax,np,attempt_bytes=268435456,
                    reserve_bytes=1,packet_cap=268435456,compact=True)
                sink('physical_packet',0,bpacket)
                name='physical_packet_00.leaf'
                compact_raw=read_wp5_packet(compact_dir/name,sink.receipts[name],268435456)
                compact_decoded=decode_wp2_packet(compact_raw,batch=True,wp5_batch=True,c2_held=True)
                self.assertEqual(leaf_packet(jax,np,compact_decoded,268435456),
                                 leaf_packet(jax,np,decoded,268435456))
                np.testing.assert_array_equal(read_c2_held_capture(m,requests,batch,compact_decoded,
                    operations=ops)['applied_targets'],br['applied_targets'])
                # Geometry fields must survive the existing numeric packet
                # codec, and independent replay must reject tampering/missing
                # reference. Constant safe geometry isolates wire verification.
                from .lf1_r4_candidate import wp5_c2_geometry_viability
                geometry_model=dict(m,reset_geometry=dict(collision_pose=dict(
                    pairs=[[8,55],[22,71],[17,31]],ids=[8,55,22,71,17,31],clearance=1e-6)))
                def safe_gap(q):return np.full((len(q),3),.1,np.float64)
                geometry_packet=copy.deepcopy(decoded)
                for gi,group in enumerate(geometry_packet['c2_attempts']):
                    for at in group['attempts']:
                        ob=wp5_c2_accepted_observation(geometry_packet['prefix'][gi]) if int(at['source']) else at['observation']
                        at['geometry']=wp5_c2_geometry_viability(np,geometry_model,safe_gap,
                            ob['qpos'],ob['qvel'],ob['trace']['qacc'],ob['mass'],ob['trace']['ctrl'],at['gate'])
                geometry_wire=decode_wp2_packet(leaf_packet(jax,np,geometry_packet,268435456),
                    batch=True,wp5_batch=True,c2_held=True)
                self.assertTrue(read_c2_held_capture(geometry_model,requests,batch,geometry_wire,
                    operations=ops,geometry_reference=safe_gap)['geometry_replayed'])
                with self.assertRaisesRegex(ValueError,'geometry witness required'):
                    read_c2_held_capture(geometry_model,requests,batch,geometry_wire,operations=ops)
                wrong=copy.deepcopy(geometry_wire)
                wrong['c2_attempts'][0]['attempts'][0]['geometry']['forecast_gap']=np.zeros((2,3),np.float64)
                with self.assertRaisesRegex(ValueError,'independent geometry proposal identity'):
                    read_c2_held_capture(geometry_model,requests,batch,wrong,operations=ops,geometry_reference=safe_gap)
                del geometry_packet,geometry_wire,wrong,ob
                coupled_dir=Path(compact_tmp)/'coupled';coupled_dir.mkdir()
                coupled_journal=WP2OperationJournal(coupled_dir,plan,0,full_control=True,
                                                   wp5_lanes=2,compact=True,c2_held=True)
                coupled_start=batch.replace(qM=j.broadcast_to(j.eye(35,dtype=j.float64),(2,35,35)),
                                            efc_J=j.zeros((2,96,35),batch.efc_J.dtype))
                def tangent_forward(m,d):
                    solved,ex,meta,h=cf(m,d)
                    return solved,dict(ex,meaninertia=j.float32(1),efc_D=j.zeros(96,j.float32),active=j.zeros(96,j.bool_)),meta,h
                sample_calls=[0,0]
                def counted_sample(d):
                    sample_calls[0]+=1
                    return sample(d)
                def counted_contact(d):
                    sample_calls[1]+=1
                    return {}
                _,coupled_packet=wp2_control_capture(jax,j,tangent_forward,ce,lambda m,d:d.qM,counted_sample,counted_contact,
                    cm,coupled_start,j.asarray(firsts),research_carry='M1',research_batch=True,strict_physical=True,
                    viability_model=geometry_model,requested_target=requests,full_control=True,terminal_views=True,
                    c2_held=True,c2_geometry=safe_gap,c2_profile=set(),c2_coupled=True,operation=coupled_journal,
                    force_only_first=True,recover_closing_gap=True)
                self.assertEqual(sample_calls,[int(coupled_packet['forwards'])]*2)
                coupled_ops=read_wp2_operations(coupled_dir,plan,0,full_control=True,wp5_lanes=2,c2_held=True)
                coupled_wire=decode_wp2_packet(leaf_packet(jax,np,coupled_packet,268435456),batch=True,
                                               wp5_batch=True,c2_held=True)
                self.assertTrue(read_c2_held_capture(geometry_model,requests,coupled_start,coupled_wire,
                    operations=coupled_ops,geometry_reference=safe_gap,coupled_projection=True,
                    force_only_first=True,recover_closing_gap=True)['geometry_replayed'])
                from .lf1_r4_candidate import _WP5CompiledForward
                scan_model=NS(opt=NS(**vars(cm.opt),tolerance=j.float32(1e-8)),stat=NS(meaninertia=j.float32(1)),
                              jnt_range=cm.jnt_range)
                provider=_WP5CompiledForward(jax,scan_model,tangent_forward,euler=ce)
                scan=provider.control_scan(geometry_model,sample,lambda d:dict(valid=j.asarray(True)),
                    lambda q:j.full((len(q),3),.1,j.float64),lambda q:q,capture=True)
                executor=scan.lower(coupled_start,j.asarray(requests),j.int32(0)).compile()
                hybrid_dir=Path(compact_tmp)/'hybrid';hybrid_dir.mkdir()
                hybrid_store=WP5EvidenceCapture(hybrid_dir,jax,np,attempt_bytes=268435456,
                    reserve_bytes=1,packet_cap=268435456,compact=True)
                hybrid_store('physical_pre',0,dict(initial=coupled_start,requested=requests))
                hybrid_journal=hybrid_store.operation_journal(0,plan,2,c2_held=True,scan_held=True)
                _,hybrid=wp2_control_capture(jax,j,tangent_forward,ce,lambda m,d:d.qM,sample,lambda d:{},
                    scan_model,coupled_start,j.asarray(firsts),research_carry='M1',research_batch=True,strict_physical=True,
                    viability_model=geometry_model,requested_target=requests,full_control=True,terminal_views=True,
                    c2_held=True,c2_geometry=safe_gap,c2_profile=set(),c2_coupled=True,operation=hybrid_journal,
                    force_only_first=True,recover_closing_gap=True,held_scan=executor)
                hybrid_ops=read_wp2_operations(hybrid_journal.out,plan,0,full_control=True,wp5_lanes=2,
                                               c2_held=True,scan_held=True)
                self.assertEqual({k:v for k,v in hybrid_ops.items() if k!='scan_segments'},coupled_ops)
                self.assertGreater(len(hybrid_ops['scan_segments']),1)
                self.assertGreater(hybrid_ops['scan_segments'][-1]['start'],0)
                # A scan may conservatively reject a point interval without
                # dispatch. A valid host recheck must preserve the sequential
                # packet and operation counts, then resume at the next step.
                point_dir=Path(compact_tmp)/'scan_point_recheck';point_dir.mkdir()
                point_journal=WP2OperationJournal(point_dir,plan,0,full_control=True,
                    wp5_lanes=2,compact=True,c2_held=True,scan_held=True)
                invalid_point=coupled_start.replace(qpos=coupled_start.qpos.at[1,7].set(j.float32(100)))
                def conservative_scan(pre,req,start):
                    if int(start)==0:return executor(invalid_point,req,start)
                    return executor(pre,req,start)
                _,point_packet=wp2_control_capture(jax,j,tangent_forward,ce,lambda m,d:d.qM,sample,lambda d:{},
                    scan_model,coupled_start,j.asarray(firsts),research_carry='M1',research_batch=True,strict_physical=True,
                    viability_model=geometry_model,requested_target=requests,full_control=True,terminal_views=True,
                    c2_held=True,c2_geometry=safe_gap,c2_profile=set(),c2_coupled=True,operation=point_journal,
                    force_only_first=True,recover_closing_gap=True,held_scan=conservative_scan,scan_point_recheck=True)
                point_ops=read_wp2_operations(point_dir,plan,0,full_control=True,wp5_lanes=2,c2_held=True,scan_held=True)
                self.assertEqual(point_ops['scan_segments'][0]['rows'][0],[0,0,0,0,7])
                self.assertEqual(point_ops['scan_segments'][1]['start'],1)
                self.assertEqual({k:v for k,v in point_ops.items() if k!='scan_segments'},coupled_ops)
                point_wire=decode_wp2_packet(leaf_packet(jax,np,point_packet,268435456),batch=True,wp5_batch=True,c2_held=True)
                self.assertEqual(leaf_packet(jax,np,point_wire,268435456),leaf_packet(jax,np,coupled_wire,268435456))
                self.assertTrue(read_c2_held_capture(geometry_model,requests,coupled_start,point_wire,
                    operations=point_ops,geometry_reference=safe_gap,coupled_projection=True,
                    force_only_first=True,recover_closing_gap=True)['geometry_replayed'])
                hybrid_store('physical_packet',0,hybrid)
                hybrid_raw=read_wp5_packet(hybrid_dir/name,hybrid_store.receipts[name],268435456)
                hybrid_wire=decode_wp2_packet(hybrid_raw,batch=True,wp5_batch=True,c2_held=True)
                self.assertEqual(leaf_packet(jax,np,hybrid_wire,268435456),
                                 leaf_packet(jax,np,coupled_wire,268435456))
                self.assertTrue(read_c2_held_capture(geometry_model,requests,coupled_start,hybrid_wire,
                    operations=hybrid_ops,geometry_reference=safe_gap,coupled_projection=True,
                    force_only_first=True,recover_closing_gap=True)['geometry_replayed'])
                post_dir=Path(compact_tmp)/'scan_post_recheck';post_dir.mkdir()
                post_journal=WP2OperationJournal(post_dir,plan,0,full_control=True,
                    wp5_lanes=2,compact=True,c2_held=True,scan_held=True,lane_local=True)
                safe_start=coupled_start.replace(qpos=coupled_start.qpos.at[:,7:].set(0),
                                                qvel=j.zeros_like(coupled_start.qvel))
                safe_request=np.zeros_like(requests)
                def stationary_forward(m,d):
                    solved,ex,meta,h=tangent_forward(m,d)
                    zero=j.zeros_like(solved.qacc)
                    return solved.replace(qacc=zero,qacc_warmstart=zero),ex,meta,h
                safe_scan=_WP5CompiledForward(jax,scan_model,stationary_forward,euler=ce).control_scan(
                    geometry_model,sample,lambda d:dict(valid=j.asarray(True)),
                    lambda q:j.full((len(q),3),.1,j.float64),lambda q:q,capture=True)
                def post_blocked(pre,req,start):
                    result=safe_scan(pre,req,start)
                    ticks=result['substeps']
                    if int(start)==0:
                        self.assertEqual(ticks['integrations'][0].tolist(),[1,1])
                        self.assertEqual(ticks['code'][0].tolist(),[0,0])
                        # Preserve the Euler frame and model a conservative
                        # device-only enclosure stop before the next step.
                        for name in ('code','forwards','integrations','attempts','positive_trials','post_failure'):
                            ticks[name]=ticks[name].at[1:].set(0)
                            result['endpoint'][name]=j.zeros_like(result['endpoint'][name])
                        ticks['code']=ticks['code'].at[0,0].set(8)
                        ticks['post_failure']=ticks['post_failure'].at[0,0].set(1)
                    return result
                _,post_packet=wp2_control_capture(jax,j,stationary_forward,ce,lambda m,d:d.qM,lane_sample,lambda d:{},
                    scan_model,safe_start,j.asarray(safe_request),research_carry='M1',research_batch=True,strict_physical=True,
                    viability_model=geometry_model,requested_target=safe_request,full_control=True,terminal_views=True,
                    c2_held=True,c2_geometry=safe_gap,c2_profile=set(),c2_coupled=True,operation=post_journal,
                    force_only_first=True,recover_closing_gap=True,held_scan=post_blocked,scan_point_recheck=True)
                post_ops=read_wp2_operations(post_dir,plan,0,full_control=True,wp5_lanes=2,c2_held=True,
                                             scan_held=True,lane_local=True)
                blocked,resumed=post_ops['scan_segments']
                self.assertEqual(blocked['blocking'],(0,8))
                self.assertEqual(blocked['post']['flags'],[1,0])
                self.assertEqual(resumed['start'],1)
                self.assertEqual((post_ops['lane_integrations'],post_ops['correction_lane_forwards']),(20,0))
                post_wire=decode_wp2_packet(leaf_packet(jax,np,post_packet,268435456),batch=True,
                    wp5_batch=True,c2_held=True,lane_local=True,lane_local_operations=post_ops)
                self.assertEqual(read_c2_held_capture(geometry_model,safe_request,safe_start,post_wire,
                    operations=post_ops,geometry_reference=safe_gap,coupled_projection=True,lane_local=True,
                    force_only_first=True,recover_closing_gap=True)['accepted_substeps'],[10,10])
                operand_file=post_dir/'scan_00.post'
                operand_bytes=operand_file.read_bytes()
                operand_file.write_bytes(bytes([operand_bytes[0]^1])+operand_bytes[1:])
                try:
                    with self.assertRaisesRegex(ValueError,'artifact digest'):
                        read_wp2_operations(post_dir,plan,0,full_control=True,wp5_lanes=2,c2_held=True,
                                            scan_held=True,lane_local=True)
                finally:operand_file.write_bytes(operand_bytes)
                blocked['post']['receipt']['sha256']='0'*64
                with self.assertRaisesRegex(ValueError,'same-frame post-Euler operands'):
                    read_c2_held_capture(geometry_model,safe_request,safe_start,post_wire,
                        operations=post_ops,geometry_reference=safe_gap,coupled_projection=True,lane_local=True,
                        force_only_first=True,recover_closing_gap=True)
                changed_scan=copy.deepcopy(hybrid_ops)
                changed_scan['scan_segments'][-1]['input_sha256']='0'*64
                with self.assertRaisesRegex(ValueError,'scan pre-state and warmstart identity'):
                    read_c2_held_capture(geometry_model,requests,coupled_start,hybrid_wire,
                        operations=changed_scan,geometry_reference=safe_gap,coupled_projection=True,
                        force_only_first=True,recover_closing_gap=True)
                interrupted=Path(compact_tmp)/'scan_interrupted';interrupted.mkdir()
                pending=WP2OperationJournal(interrupted,plan,0,full_control=True,
                                            wp5_lanes=2,compact=True,c2_held=True,scan_held=True)
                pending.scan(0,binding='b'*64)
                cold=read_wp2_operations(interrupted,plan,0,full_control=True,wp5_lanes=2,c2_held=True,scan_held=True)
                self.assertFalse(cold['actual_completion_known'])
                self.assertEqual(cold['pending'],dict(sequence=0,kind='scan',lanes=2,start=0))
                self.assertEqual((cold['lane_forwards'],cold['lane_integrations']),(0,0))
                blocked_dir=Path(compact_tmp)/'scan_blocked_point';blocked_dir.mkdir()
                point_journal=WP2OperationJournal(blocked_dir,plan,0,full_control=True,
                    wp5_lanes=2,compact=True,c2_held=True,scan_held=True)
                invalid=coupled_start.replace(qpos=coupled_start.qpos.at[1,7].set(j.float32(100)))
                with self.assertRaisesRegex(ValueError,'scan point interval STOP before forward'):
                    wp2_control_capture(jax,j,tangent_forward,ce,lambda m,d:d.qM,sample,lambda d:{},
                        scan_model,invalid,j.asarray(firsts),research_carry='M1',research_batch=True,
                        strict_physical=True,viability_model=geometry_model,requested_target=requests,
                        full_control=True,terminal_views=True,c2_held=True,c2_geometry=safe_gap,
                        c2_profile=set(),c2_coupled=True,operation=point_journal,held_scan=executor)
                cold=read_wp2_operations(blocked_dir,plan,0,full_control=True,wp5_lanes=2,
                    c2_held=True,scan_held=True)
                self.assertTrue(cold['actual_completion_known'])
                self.assertFalse(cold['operation_sequence_complete'])
                self.assertEqual((cold['lane_forwards'],cold['lane_integrations']),(0,0))
                self.assertEqual(cold['scan_segments'][0]['lane_codes'][0],[0,7])
                invalid_dir=Path(compact_tmp)/'scan_invalid_recheck';invalid_dir.mkdir()
                invalid_journal=WP2OperationJournal(invalid_dir,plan,0,full_control=True,
                    wp5_lanes=2,compact=True,c2_held=True,scan_held=True)
                with self.assertRaisesRegex(ValueError,'scan point interval STOP before forward'):
                    wp2_control_capture(jax,j,tangent_forward,ce,lambda m,d:d.qM,sample,lambda d:{},
                        scan_model,invalid,j.asarray(firsts),research_carry='M1',research_batch=True,
                        strict_physical=True,viability_model=geometry_model,requested_target=requests,
                        full_control=True,terminal_views=True,c2_held=True,c2_geometry=safe_gap,
                        c2_profile=set(),c2_coupled=True,operation=invalid_journal,held_scan=executor,scan_point_recheck=True)
                invalid_ops=read_wp2_operations(invalid_dir,plan,0,full_control=True,wp5_lanes=2,
                    c2_held=True,scan_held=True)
                self.assertEqual((invalid_ops['lane_forwards'],invalid_ops['lane_integrations']),(0,0))
                with self.assertRaisesRegex(ValueError,'held reader proposal mode'):
                    read_c2_held_capture(geometry_model,requests,coupled_start,coupled_wire,
                        operations=coupled_ops,geometry_reference=safe_gap,coupled_projection=True,
                        recover_closing_gap=True)
                changed=copy.deepcopy(coupled_wire)
                changed['c2_attempts'][0]['attempts'][0]['geometry']['replacement'][1,0]=requests[1,0]
                with self.assertRaisesRegex(ValueError,'independent geometry proposal identity'):
                    read_c2_held_capture(geometry_model,requests,coupled_start,changed,operations=coupled_ops,
                                         geometry_reference=safe_gap,coupled_projection=True,
                                         force_only_first=True,recover_closing_gap=True)
                # Same held actual fixture, now with independent durable groups.
                # Reuse the exact previously captured operation events to test
                # reservation/settlement; this host replay dispatches no solve.
                import json
                segmented_dir=compact_dir/'segmented';segmented_dir.mkdir()
                budget_ledger=dict(limit=80,charged=0,pending=None)
                segmented=WP5EvidenceCapture(segmented_dir,jax,np,attempt_bytes=1<<30,
                    reserve_bytes=1,packet_cap=268435456,compact=True,c2_segmented=True,
                    c2_budget=budget_ledger)
                segmented('physical_pre',0,dict(qpos=batch.qpos))
                replay_journal=segmented.operation_journal(0,plan,2,c2_held=True)
                self.assertEqual(budget_ledger['charged'],80)
                for row in map(json.loads,(path/'events.jsonl').read_bytes().splitlines()):
                    replay_journal(row['phase'],row['kind'],row['index'],row['lanes'],
                                   row['detail'],lane_ids=row['lane_ids'])
                # Same canonical held fixture, with early producer compaction
                # enabled. No extra actual G1 dynamics or dispatch authority.
                _,compact_capture=wp2_control_capture(jax,j,cf,ce,lambda m,d:d.qM,sample,lambda d:{},
                    cm,batch,j.asarray(firsts),research_carry='M1',research_batch=True,strict_physical=True,
                    viability_model=m,requested_target=requests,full_control=True,terminal_views=True,
                    c2_held=True,c2_compact_capture=True)
                self.assertIn('wire',compact_capture['c2_attempts'][0]['attempts'][0]['observation'])
                restored_capture=decode_wp2_packet(leaf_packet(jax,np,compact_capture,268435456),
                    batch=True,wp5_batch=True,c2_held=True)
                self.assertEqual(leaf_packet(jax,np,restored_capture,268435456),
                                 leaf_packet(jax,np,decoded,268435456))
                segmented('physical_packet',0,compact_capture)
                self.assertIsNone(budget_ledger['pending'])
                self.assertEqual(budget_ledger['charged'],br['correction_lane_forwards'])
                root_raw=read_wp5_packet(segmented_dir/name,segmented.receipts[name],268435456)
                def reopen(*,stream=False):
                    return decode_wp2_packet(root_raw,batch=True,wp5_batch=True,c2_held=True,
                        segment_context=(segmented_dir,0,segmented.receipts),stream_c2=stream)
                self.assertEqual(leaf_packet(jax,np,reopen(),268435456),
                                 leaf_packet(jax,np,decoded,268435456))
                np.testing.assert_array_equal(read_c2_held_capture(m,requests,batch,reopen(),
                    operations=ops)['applied_targets'],br['applied_targets'])
                with self.assertRaisesRegex(ValueError,'segment context required'):
                    decode_wp2_packet(root_raw,batch=True,wp5_batch=True,c2_held=True)
                # The production reconciler must load each authenticated group
                # only once; eager decode is retained solely for parity fixtures.
                import weakref,gc
                streamed_record=reopen(stream=True)
                streamed_groups=streamed_record['c2_attempts']
                self.assertEqual(streamed_groups.stats['groups_loaded'],0)
                streamed_review=read_c2_held_capture(m,requests,batch,streamed_record,operations=ops)
                np.testing.assert_array_equal(streamed_review['applied_targets'],br['applied_targets'])
                self.assertEqual(streamed_review['correction_lane_forwards'],br['correction_lane_forwards'])
                self.assertEqual(streamed_review['streaming']['groups_loaded'],10)
                self.assertLessEqual(streamed_review['streaming']['max_changed_dense_bytes'],64<<20)
                self.assertGreater(streamed_review['streaming']['reader_process_peak_rss_bytes'],0)
                group0=streamed_groups[0]
                self.assertEqual(leaf_packet(jax,np,group0,268435456),
                                 leaf_packet(jax,np,decoded['c2_attempts'][0],268435456))
                released=weakref.ref(group0['attempts'][0]['lane_ids'])
                del group0
                gc.collect()
                self.assertIsNone(released())
                side=segmented_dir/'c2_group_00_00.leaf.receipt';saved=side.read_bytes()
                lazy=reopen(stream=True)
                try:
                    side.write_bytes(saved[:-1])
                    with self.assertRaises(ValueError):reopen()
                    with self.assertRaises(ValueError):lazy['c2_attempts'][0]
                finally:side.write_bytes(saved)
                del lazy,streamed_record,streamed_groups
                self.assertEqual(leaf_packet(jax,np,reopen(),268435456),
                                 leaf_packet(jax,np,decoded,268435456))
                segmented('physical_pre',1,dict(qpos=batch.qpos))
                with self.assertRaisesRegex(ValueError,'correction resource reservation STOP'):
                    segmented.operation_journal(1,plan,2,c2_held=True)
                self.assertFalse((segmented_dir/'control_01.operations').exists())
                self.assertTrue(segmented.failed)
                # A too-small shard reservation stops before any journal BEGIN.
                small_dir=compact_dir/'small';small_dir.mkdir()
                small=WP5EvidenceCapture(small_dir,jax,np,attempt_bytes=1<<20,reserve_bytes=1,
                    packet_cap=268435456,compact=True,c2_segmented=True,
                    c2_budget=dict(limit=80,charged=0,pending=None))
                small('physical_pre',0,dict(qpos=batch.qpos))
                with self.assertRaisesRegex(ValueError,'full-control STOP reservation'):
                    small.operation_journal(0,plan,2,c2_held=True)
                self.assertFalse((small_dir/'control_00.operations').exists())
                anchor=wp5_c2_accepted_observation(decoded['prefix'][0])
                rejected=decoded['c2_attempts'][0]['attempts'][0]['observation']
                wire=wp5_c2_compact_observation(np,rejected,anchor)
                self.assertTrue(len(wire['lane_ids'])>0)
                wrong_wire=copy.deepcopy(wire);wrong_wire['dense_sha256'][0]^=np.uint8(1)
                with self.assertRaisesRegex(ValueError,'compact dense identity'):
                    wp5_c2_expand_observation(wrong_wire,anchor)
                with self.assertRaisesRegex(ValueError,'reconstruction allocation cap'):
                    wp5_c2_expand_observation(wire,anchor,remaining=[0])
                # Evidence capture must never pollute the exclusive journal namespace.
                self.assertEqual({x.name for x in path.iterdir()},{'events.jsonl'})
                self.assertEqual(read_wp2_operations(path,plan,0,full_control=True,wp5_lanes=2,c2_held=True),ops)
                self.assertTrue(br['held_operation_counts_verified'])
                self.assertEqual(br['correction_lane_forwards'],br['correction_forwards'])
                self.assertEqual(ops['lane_forwards'],22+br['correction_forwards'])
                from .lf1_r4_candidate import wp5_contract
                budget=wp5_contract(c2_held=True)
                self.assertEqual(budget['baseline_lane_forwards'],wp5_contract()['max_lane_forwards'])
                self.assertEqual(budget['worst_case_lane_forwards'],13639680)
                self.assertFalse(budget['numerical_approved'] or budget['runtime_authorized'])
                self.assertTrue(all(ids in ([0,1],[1]) for ids in ops['forward_lane_ids']))
                # Independent durable reader must reject a substituted lane
                # between BEGIN and END, even when event counts are equal.
                import json
                events=path/'events.jsonl';original_event_bytes=events.read_bytes()
                rows=[json.loads(line) for line in original_event_bytes.splitlines()]
                chosen=next(x for x in rows if x['kind']=='forward' and x['phase']=='BEGIN' and x['lane_ids']==[1])
                chosen['lane_ids']=[0]
                try:
                    events.write_bytes(b''.join(json.dumps(x,sort_keys=True,separators=(',',':')).encode()+b'\n' for x in rows))
                    with self.assertRaisesRegex(ValueError,'operation event identity'):
                        read_wp2_operations(path,plan,0,full_control=True,wp5_lanes=2,c2_held=True)
                finally:events.write_bytes(original_event_bytes)
                self.assertEqual(read_wp2_operations(path,plan,0,full_control=True,wp5_lanes=2,c2_held=True),ops)
                wrong=copy.deepcopy(decoded)
                wrong['c2_attempts'][0]['attempts'][1]['lane_ids']=np.array([0],np.int32)
                with self.assertRaisesRegex(ValueError,'selective lane identity'):
                    read_c2_held_capture(m,requests,batch,wrong,operations=ops)
                wrong=copy.deepcopy(decoded)
                # The first accepted lane may not be silently replaced in
                # the final merged solve even when its target is unchanged.
                wrong['prefix'][0]['solver']['exit']['warm_input']=wrong['prefix'][0]['solver']['exit']['warm_input'].copy()
                wrong['prefix'][0]['solver']['exit']['warm_input'][0,0]=1.
                with self.assertRaisesRegex(ValueError,'retained accepted solve identity'):
                    read_c2_held_capture(m,requests,batch,wrong,operations=ops)
                self.assertEqual(br['correction_target_changes_by_lane'],[0,br['correction_forwards']])
                from unittest.mock import patch
                from .lf1_r4_candidate import WP5_R5_SEARCH_RULE
                ctx=dict(limits={},metadata=dict(layout={}),search_rule=WP5_R5_SEARCH_RULE,tolerance=np.float32(1e-8))
                mod='research.locomotion_foundation.lf1_r4_solver_exit_witness.'
                with patch(mod+'read_wp2_solve',return_value={}) as solver_reader, \
                     patch(mod+'read_wp2_physical',return_value=[{}]) as physical_reader:
                    replay=read_c2_held_capture(m,requests,batch,decoded,operations=ops,physical_context=ctx)
                    self.assertEqual(solver_reader.call_count,br['correction_forwards'])
                    self.assertEqual(physical_reader.call_count,br['correction_forwards'])
                    self.assertEqual(len(replay['rejected_physical_reports']),br['correction_forwards'])
                    physical_reader.return_value=[]
                    with self.assertRaisesRegex(ValueError,'rejected physical lane coverage'):
                        read_c2_held_capture(m,requests,batch,decoded,operations=ops,physical_context=ctx)
                # Prefix-only reader unit test: the outer C2 reader owns
                # rejected-solve evidence. Exercise zero and one real fixture
                # integration; mock the independent solve/contact reports
                # only because this synthetic dynamics fixture has no G1 model.
                from .lf1_r4_solver_exit_witness import _wp5_shared_select
                prefix_limits=dict(reset_quat_error=1e-5,euler_abs=1e-5,
                                   range_abs=1e-5,force_abs=1e-5)
                solver_report=dict(measurement_valid=True,decision_agreement=True,
                    frozen_gradient_comparison=True,frozen_returned_balance_comparison=True,
                    boundary_residual_max={'returned_balance':0.})
                physical_report=dict(contact_measurement_valid=True,range_error_max=0.,
                    force_error_max=0.,strict_contact_screen=True,range_excess_max={'joint_excess':0.})
                start_lane=dict(qpos=np.asarray(batch.qpos[0]),qvel=np.asarray(batch.qvel[0]))
                for n in (0,1):
                    prefix_record=dict(mode=np.asarray(1,np.int32),stage=np.asarray(7,np.int32),
                        forwards=np.asarray(n+1,np.int32),integrations=np.asarray(n,np.int32),
                        prefix=_wp5_shared_select(decoded['prefix'][:n],0,None),
                        failed={'outer_reader_owned':np.asarray(1,np.int32)},endpoint={})
                    target_rows=br['applied_targets'][:n,0]
                    def prefix_read(record):
                        return read_wp2_control(record,None,0,0,start_lane,m,prefix_limits,dict(layout={}),
                            research_carry='M1',research_cap=12,candidate_target=target_rows,
                            full_control=True,dynamic_requested=requests[0],wp5_batch_lane=True,
                            search_rule=WP5_R5_SEARCH_RULE,c2_held=True,partial_prefix=True)
                    with patch(mod+'read_wp2_solve',return_value=solver_report) as sr, \
                         patch(mod+'read_wp2_physical',return_value=physical_report) as pr:
                        report=prefix_read(prefix_record)
                        self.assertTrue(report['prefix_independent_full_replay_verified'])
                        self.assertFalse(report['transition_committable'])
                        self.assertEqual(sr.call_count,n)
                        self.assertEqual(pr.call_count,n)
                        with self.assertRaisesRegex(ValueError,'partial lane chronology'):
                            prefix_read(dict(prefix_record,integrations=np.asarray(n+1,np.int32)))
                        if n:
                            wrong=copy.deepcopy(prefix_record)
                            wrong['prefix'][0]['physics']['input_qpos'][7]+=.01
                            with self.assertRaisesRegex(ValueError,'carry lineage'):
                                prefix_read(wrong)
                np.testing.assert_array_equal(br['applied_targets'],
                    read_c2_held_capture(m,requests,batch,bpacket,operations=ops)['applied_targets'])
                with self.assertRaisesRegex(ValueError,'C2 packet scope'):
                    decode_wp2_packet(payload,batch=True,wp5_batch=True)
                with self.assertRaisesRegex(ValueError,'journal/attempt count binding'):
                    read_c2_held_capture(m,requests,batch,bpacket,operations=dict(ops,host_forwards=0))
                with self.assertRaisesRegex(ValueError,'journal/attempt count binding'):
                    read_c2_held_capture(m,requests,batch,bpacket,operations=dict(ops,forwards_per_step=[1]*10))
                with self.assertRaises(ValueError):
                    read_wp2_operations(path,plan,0,full_control=True,wp5_lanes=2)
                with self.assertRaisesRegex(ValueError,'C2 operation order'):
                    journal('BEGIN','forward',ops['host_forwards'],2,{})
            self.assertEqual(br['applied_targets'].shape,(10,2,29))
            self.assertGreater(br['correction_forwards'],0)
            self.assertTrue(np.all(br['applied_targets'][:,0]==0.))
            with self.assertRaisesRegex(ValueError,'C2 actual runtime HELD'):
                wp2_control_capture(jax,j,cf,ce,lambda m,d:d.qM,sample,lambda d:{},
                    NS(nq=36),init,j.asarray(request),research_carry='M1',strict_physical=True,
                    viability_model=m,requested_target=request,full_control=True,c2_held=True)
            # Actual consumed M1 forward-5 quaternion bits, not a new dynamics solve.
            from .lf1_r4_solver_exit_witness import read_wp3_normalized_carry
            raw=np.zeros(36,np.float32)
            raw[3:7]=np.array([1056343599,3120944546,985995475,1063280370],np.uint32).view(np.float32)
            normalized=raw.copy()
            normalized[3:7]=np.array([1056343601,3120944547,985995477,1063280372],np.uint32).view(np.float32)
            self.assertTrue(read_wp3_normalized_carry(raw,normalized))
            bad_raw=raw.copy();bad_raw[3:7]*=np.float32(1.01)
            self.assertFalse(read_wp3_normalized_carry(bad_raw,normalized))
            bad_raw=raw.copy();bad_raw[3:7]=0
            self.assertFalse(read_wp3_normalized_carry(bad_raw,normalized))
            for i in (0,7):
                bad=normalized.copy();bad[i]=np.float32(1e-8)
                self.assertFalse(read_wp3_normalized_carry(raw,bad))
            bad=normalized.copy();bad[3:7]*=-1
            self.assertFalse(read_wp3_normalized_carry(raw,bad))
            bad=normalized.copy();bad[4]=np.nextafter(bad[4],np.float32(-np.inf))
            self.assertFalse(read_wp3_normalized_carry(raw,bad))
            # Reuse the exclusive durable writer; independent prefix reader
            # must not infer completion or permit retry after a pending BEGIN.
            from tempfile import TemporaryDirectory
            from .lf1_r4_candidate import WP2OperationJournal
            from .lf1_r4_solver_exit_witness import read_wp2_operations
            with TemporaryDirectory() as td:
                journal=WP2OperationJournal(td,'a'*64,3)
                journal('BEGIN','forward',0,3,{})
                pending=read_wp2_operations(td,'a'*64,3)
                self.assertFalse(pending['actual_completion_known'])
                self.assertEqual(pending['host_forwards'],0)
                journal('END','forward',0,3,dict(attempts=3,positive_trials=5))
                journal('BEGIN','euler',0,3,{})
                journal('END','euler',0,3,{})
                got=read_wp2_operations(td,'a'*64,3)
                self.assertEqual((got['host_forwards'],got['lane_forwards'],got['lane_integrations'],
                                  got['solver_attempts'],got['positive_trials']),(1,3,3,3,5))
                self.assertFalse(got['operation_sequence_complete'] or got['retry_allowed'])
                with self.assertRaises(ValueError):WP2OperationJournal(td,'a'*64,3)
                with self.assertRaises(ValueError):read_wp2_operations(td,'b'*64,3)
                with self.assertRaises(ValueError):journal('BEGIN','euler',1,3,{})
            from .lf1_r4_solver_exit_witness import read_wp2_cpu_evidence
            for invalid in (b'',b'0'*31364,bytearray(31364)):
                with self.assertRaisesRegex(ValueError,'WP2 actual CPU ZIP identity'):
                    read_wp2_cpu_evidence(invalid)
            from .lf1_r4_candidate import wp2_native_grant
            from .lf1_r4_diagnostic_binding import canon,sha
            plan=dict(research_cap=12,host_controls=8,lane_controls=12,host_forwards=88,lane_forwards=132,
                host_integrations=80,lane_integrations=120,solver_attempts=1584,positive_trials=9504)
            prospective=dict(schema='LF1_WP2_NATIVE_STATIC_SEAL_1',native_authorized=False,
                scope='MATCHED_CANONICAL_TEMPLATE_RECONSTRUCTION',acceptance={'scope':'DIAGNOSTIC_ONLY'},
                review=dict(plan=plan,plan_sha256=sha(canon(plan))))
            grant=wp2_native_grant('b'*40,prospective)
            self.assertEqual((grant['host_controls'],grant['lane_forwards'],grant['solver_attempts']),(8,132,1584))
            self.assertFalse(grant['retry_allowed'] or grant['production_authorized'] or grant['historical_fullstate_restored'])
            with self.assertRaises(ValueError):wp2_native_grant('b'*40,dict(prospective,native_authorized=True))
            bad=dict(plan,host_controls=9)
            with self.assertRaises(ValueError):wp2_native_grant('b'*40,dict(prospective,
                review=dict(plan=bad,plan_sha256=sha(canon(bad)))))
            from .lf1_r4_candidate import wp3_plan,WP3_SEAL,WP3_GRANT,WP2_SEAL,WP2_GRANT,_wp2_argv
            from .lf1_r4_solver_exit_witness import read_wp3_stop_archive,WP3_TARGET_SHA
            base=dict(plan,schema='LF1_WP2_MATCHED_STATIC_2',modes=['M1','M2'],lane_order=[4,5,7],
                      tick=0,proposed_resource_ceiling={'packet_total_bytes':41943040})
            short_plan=wp3_plan(base)
            seal=dict(schema='LF1_WP3_NATIVE_STATIC_SEAL_1',native_authorized=False,
                scope='MATCHED_ONE_STEP_CANONICAL_TEMPLATE_RECONSTRUCTION',
                review=dict(plan=short_plan,plan_sha256=sha(canon(short_plan))),
                acceptance=dict(same_solve_viability=True,immutable_candidate_target=True,endpoint_reprojection=False))
            grant=wp2_native_grant('b'*40,seal)
            self.assertEqual((grant['host_controls'],grant['host_forwards'],grant['host_integrations'],
                              grant['solver_attempts'],grant['positive_trials']),(2,4,2,48,288))
            self.assertNotEqual(WP3_SEAL,WP2_SEAL);self.assertNotEqual(WP3_GRANT,WP2_GRANT)
            self.assertNotEqual(_wp2_argv('wp2_native_worker'),_wp2_argv('wp2_native_worker',horizon=1))
            self.assertEqual(sha(bytes.fromhex(short_plan['candidate_target_hex'])),WP3_TARGET_SHA)
            invalid=dict(short_plan,host_integrations=3)
            with self.assertRaises(ValueError):
                wp2_native_grant('b'*40,dict(seal,review=dict(plan=invalid,plan_sha256=sha(canon(invalid)))))
            from .lf1_r4_solver_exit_witness import WP3_M1_NATIVE_SHA,WP3_M1_NATIVE_GRANT
            from .lf1_r4_candidate import wp3_plan
            base_full=dict(schema='LF1_WP2_MATCHED_STATIC_2',research_cap=12,modes=['M1','M2'],
                lane_order=[4,5,7],proposed_resource_ceiling={})
            full_plan=wp3_plan(base_full,full_control=True)
            self.assertEqual((full_plan['modes'],full_plan['horizon'],full_plan['host_controls'],
                full_plan['host_forwards'],full_plan['host_integrations'],full_plan['solver_attempts'],
                full_plan['positive_trials']),(['M1'],10,1,11,10,132,792))
            self.assertEqual(full_plan['prior_matched_native_sha256'],WP3_M1_NATIVE_SHA)
            self.assertEqual(full_plan['prior_matched_grant_sha256'],WP3_M1_NATIVE_GRANT)
            from .lf1_r4_candidate import WP3_FULL_SEAL,WP3_FULL_GRANT,WP3_FULL_SCOPE
            self.assertEqual(len({WP2_SEAL,WP2_GRANT,WP3_SEAL,WP3_GRANT,WP3_FULL_SEAL,WP3_FULL_GRANT}),6)
            self.assertNotEqual(_wp2_argv('wp2_native_worker',full_control=True),_wp2_argv('wp2_native_worker'))
            with self.assertRaises(ValueError):_wp2_argv('wp2_native_worker',horizon=1,full_control=True)
            full_plan['tick']=0
            full_accept=dict(same_solve_viability=True,immutable_candidate_target=True,endpoint_reprojection=False,
                complete_substeps=10,partial_control_commit=False)
            full_seal=dict(schema='LF1_WP3_M1_FULL_STATIC_SEAL_1',scope=WP3_FULL_SCOPE,native_authorized=False,
                review=dict(plan=full_plan,plan_sha256=sha(canon(full_plan))),acceptance=full_accept)
            full_grant=wp2_native_grant('b'*40,full_seal)
            self.assertEqual(full_grant['schema'],'LF1_WP3_M1_FULL_OWNER_ONCE_1')
            self.assertEqual((full_grant['host_controls'],full_grant['host_forwards'],full_grant['host_integrations']),(1,11,10))
            self.assertFalse(full_grant['production_authorized']);self.assertFalse(full_grant['retry_allowed'])
            for key,value in (('host_controls',2),('modes',['M1','M2']),('horizon',1),('prior_matched_grant_sha256','0'*64)):
                invalid=dict(full_plan,**{key:value})
                with self.assertRaises(ValueError):wp2_native_grant('b'*40,dict(full_seal,review=dict(plan=invalid,plan_sha256=sha(canon(invalid)))))
            from .lf1_r4_candidate import WP3_CANON_SEAL,WP3_CANON_GRANT,WP3_CANON_SCOPE,WP3_CANON_TRANSPORT
            from .lf1_r4_solver_exit_witness import WP3_FULL_STOP_SHA,WP3_FULL_STOP_GRANT,read_wp3_full_stop_archive
            self.assertEqual(len({WP2_SEAL,WP2_GRANT,WP3_SEAL,WP3_GRANT,WP3_FULL_SEAL,WP3_FULL_GRANT,WP3_CANON_SEAL,WP3_CANON_GRANT}),8)
            cp=wp3_plan(base_full,full_control=True,canonical=True);cp['tick']=0
            self.assertEqual((cp['prior_full_stop_sha256'],cp['prior_full_grant_sha256']),(WP3_FULL_STOP_SHA,WP3_FULL_STOP_GRANT))
            ca=dict(full_accept,canonical_quaternion_transport=WP3_CANON_TRANSPORT,
                alpha_representation='EXACT_SIX_DYADIC_CONSTANTS',state_identity='RAW_CARRY_BYTE_EXACT_EVALUATED_QUATERNION_REPLAY',
                quaternion_norm_error=1e-5,quaternion_scope='RAW_EVALUATED_AND_ALL_POST_EULER',
                terminal_transport='RAW_AND_EVALUATED_DISTINCT_WP4_HOLD')
            cs=dict(full_seal,schema='LF1_WP3_M1_FULL_STATIC_SEAL_2',scope=WP3_CANON_SCOPE,
                acceptance=ca,review=dict(plan=cp,plan_sha256=sha(canon(cp))))
            cg=wp2_native_grant('b'*40,cs)
            self.assertEqual(cg['schema'],'LF1_WP3_M1_FULL_OWNER_ONCE_2')
            self.assertEqual(cg['host_controls'],1)
            self.assertFalse(cg['retry_allowed'] or cg['production_authorized'])
            with self.assertRaises(ValueError):wp3_plan(base_full,canonical=True)
            with self.assertRaises(ValueError):wp2_native_grant('b'*40,dict(cs,acceptance=dict(ca,canonical_quaternion_transport='allclose')))
            with self.assertRaises(ValueError):read_wp3_full_stop_archive(b'',np.zeros(29,np.float32),retained_root='.')
            self.assertEqual(wp3_plan(base_full)['horizon'],1)
            with self.assertRaises(ValueError):wp3_plan(base_full,full_control=1)
            with self.assertRaises(ValueError):read_wp3_stop_archive(b'0'*68741)
            # Outer prefix and binary packet checks use synthetic CPU-only
            # callbacks, not a native worker or a new authorization.
            from pathlib import Path
            from .fullstate import leaf_packet
            from .lf1_r4_candidate import wp2_execute_prefix
            from .lf1_r4_solver_exit_witness import decode_wp2_packet,read_wp2_prefix
            with TemporaryDirectory() as td:
                path=Path(td)/'controls';seen=[]
                def step(i,journal):
                    seen.append(i)
                    journal('BEGIN','forward',0,journal.lanes,{})
                    journal('END','forward',0,journal.lanes,dict(attempts=1,positive_trials=1))
                    counter=lambda n:np.asarray(n,np.int32)
                    raw=dict(mode=counter(1),stage=counter(1),forwards=counter(1),integrations=counter(0),
                        prefix=(),failed={"['solver']['x']|<f8":np.asarray([0],np.uint64),
                                          "['data'].qpos|<f8":np.asarray([0],np.uint64)},endpoint={})
                    return leaf_packet(jax,np,raw,4194304)
                def validate(i,raw,ops):
                    packet=decode_wp2_packet(raw)
                    self.assertEqual(packet['prefix'],())
                    self.assertEqual(packet['endpoint'],{})
                    self.assertEqual(int(packet['forwards']),ops['host_forwards'])
                    self.assertEqual(len(packet['failed']),2)
                    return dict(accepted_control=False,index=i)
                result=wp2_execute_prefix(path,'a'*64,step,validate)
                self.assertEqual(seen,[0]);self.assertFalse(result['matched_inventory_complete'])
                self.assertEqual(result['counts']['lane_forwards'],1)
                self.assertEqual(result,read_wp2_prefix(path,'a'*64,validate))
                short=Path(td)/'one-step'
                self.assertEqual(wp2_execute_prefix(short,'b'*64,step,validate,horizon=1)['counts']['host_forwards'],1)
                from .lf1_r4_candidate import WP2OperationJournal
                from .lf1_r4_solver_exit_witness import read_wp2_operations
                events=Path(td)/'one-journal';events.mkdir()
                journal=WP2OperationJournal(events,'c'*64,1,horizon=1)
                for kind,index in (('forward',0),('euler',0),('forward',1)):
                    journal('BEGIN',kind,index,1,{})
                    journal('END',kind,index,1,dict(attempts=12,positive_trials=72) if kind=='forward' else {})
                counts=read_wp2_operations(events,'c'*64,1,horizon=1)
                self.assertTrue(counts['operation_sequence_complete'])
                self.assertEqual((counts['host_forwards'],counts['host_integrations'],counts['solver_attempts'],counts['positive_trials']),(2,1,24,144))
                with self.assertRaises(ValueError):journal('BEGIN','euler',1,1,{})
                with self.assertRaises(ValueError):WP2OperationJournal(Path(td),'c'*64,2,horizon=1)
                with self.assertRaises(FileExistsError):wp2_execute_prefix(path,'a'*64,step,validate)
                (path/'01').mkdir()
                with self.assertRaises(ValueError):read_wp2_prefix(path,'a'*64,validate)
                # Held M1-only scheduling and durable accounting, not dynamics.
                full=Path(td)/'full-control'
                def full_step(i,journal):
                    self.assertEqual((i,journal.lanes),(0,1))
                    for seq in range(21):
                        kind='forward' if seq%2==0 else 'euler'
                        journal('BEGIN',kind,seq//2,1,{})
                        journal('END',kind,seq//2,1,dict(attempts=12,positive_trials=72) if kind=='forward' else {})
                    return b'held synthetic packet'
                def full_validate(i,raw,ops):
                    self.assertEqual(i,0)
                    self.assertEqual(raw,b'held synthetic packet')
                    self.assertTrue(ops['operation_sequence_complete'])
                    return dict(accepted_control=True,index=i)
                complete=wp2_execute_prefix(full,'d'*64,full_step,full_validate,limits={},full_control=True)
                self.assertTrue(complete['full_control_complete'])
                self.assertFalse(complete['matched_inventory_complete'])
                self.assertFalse(complete['matched_parity_verified'])
                self.assertEqual(complete['counts'],dict(host_forwards=11,host_integrations=10,
                    lane_forwards=11,lane_integrations=10,solver_attempts=132,positive_trials=792))
                self.assertEqual(complete,read_wp2_prefix(full,'d'*64,full_validate,limits={},full_control=True))
                failed=Path(td)/'full-stop'
                rejected=wp2_execute_prefix(failed,'e'*64,step,validate,full_control=True)
                self.assertFalse(rejected['full_control_complete'])
                self.assertEqual(rejected['counts']['host_forwards'],1)
                with self.assertRaises(ValueError):
                    wp2_execute_prefix(Path(td)/'false-accept','f'*64,step,
                        lambda i,raw,ops:dict(accepted_control=True),full_control=True)
                with self.assertRaises(ValueError):
                    wp2_execute_prefix(Path(td)/'bad-scope','d'*64,full_step,full_validate,horizon=1,full_control=True)
                with self.assertRaises(ValueError):
                    WP2OperationJournal(Path(td),'d'*64,1,full_control=True)
                with self.assertRaises(ValueError):
                    read_wp2_operations(full/'00'/'operations','d'*64,1,full_control=True)
                # Explicit WP4 journal profile is distinct from consumed WP3.
                dynamic_totals=[0,0,0,0]
                from .lf1_p1_chain import write_packet
                dynamic_root=Path(td)/'wp4-prefix';dynamic_root.mkdir()
                def dynamic_validate(i,raw,ops):
                    self.assertEqual(raw,b'held synthetic dynamic packet')
                    self.assertEqual(ops['scope'],'WP4_DYNAMIC_M1')
                    return dict(scope='WP4_DYNAMIC_M1',accepted_control=True,
                        archive_initial_qpos_qvel_bound=i==0,raw_start_qpos_sha256=str(i)*64,
                        raw_start_qvel_sha256=str(i)*64,
                        reports=[dict(raw_terminal_qpos_sha256=str(i+1)*64,
                                      raw_terminal_qvel_sha256=str(i+1)*64)])
                for i in range(2):
                    control=dynamic_root/('%02d'%i);control.mkdir()
                    events=control/'operations';events.mkdir()
                    journal=WP2OperationJournal(events,'d'*64,i,full_control=True,wp4=True)
                    for seq in range(21):
                        kind='forward' if seq%2==0 else 'euler'
                        journal('BEGIN',kind,seq//2,1,{})
                        journal('END',kind,seq//2,1,dict(attempts=12,positive_trials=72) if kind=='forward' else {})
                    counts=read_wp2_operations(events,'d'*64,i,full_control=True,wp4=True)
                    self.assertEqual(counts['scope'],'WP4_DYNAMIC_M1')
                    self.assertTrue(counts['operation_sequence_complete'])
                    for count_index,k in enumerate(('host_forwards','host_integrations','solver_attempts','positive_trials')):
                        dynamic_totals[count_index]+=counts[k]
                    with self.assertRaises(ValueError):read_wp2_operations(events,'d'*64,i,full_control=True)
                    raw=b'held synthetic dynamic packet'
                    receipt=write_packet(control/'packet.leaf',raw,4194304)
                    write_packet(control/'receipt.json',canon(receipt),4096)
                    report=dynamic_validate(i,raw,counts)
                    write_packet(control/'decision.json',canon(dict(plan_sha256='d'*64,index=i,
                        packet=receipt,report_sha256=sha(canon(report)),accepted=True)),4096)
                dynamic_read=read_wp2_prefix(dynamic_root,'d'*64,dynamic_validate,full_control=True,wp4=True)
                self.assertTrue(dynamic_read['two_control_physical_prefix_complete'])
                self.assertTrue(dynamic_read['qpos_qvel_continuity_verified'])
                self.assertFalse(dynamic_read['fullstate_continuity_verified'])
                def wrong_start(i,raw,ops):
                    row=dynamic_validate(i,raw,ops)
                    if i:row['raw_start_qpos_sha256']='f'*64
                    return row
                with self.assertRaisesRegex(ValueError,'WP4 raw terminal to next input continuity'):
                    read_wp2_prefix(dynamic_root,'d'*64,wrong_start,full_control=True,wp4=True)
                self.assertEqual(dynamic_totals,[22,20,264,1584])
                with self.assertRaises(ValueError):WP2OperationJournal(Path(td),'d'*64,2,full_control=True,wp4=True)
                with self.assertRaises(ValueError):read_wp2_operations(full/'00'/'operations','d'*64,0,full_control=True,wp4=True)
                (full/'01').mkdir()
                with self.assertRaises(ValueError):
                    read_wp2_prefix(full,'d'*64,full_validate,full_control=True)
                from .lf1_r4_solver_exit_witness import WP2_PACKET_CAPS
                self.assertEqual(WP2_PACKET_CAPS,(4194304,8388608))
                x=decode_wp2_packet((path/'00'/'packet.leaf').read_bytes())
                x['failed']['large']=np.zeros(4500000,np.uint8)
                big=leaf_packet(jax,np,x,WP2_PACKET_CAPS[1])
                with self.assertRaises(ValueError):decode_wp2_packet(big)
                self.assertEqual(decode_wp2_packet(big,batch=True)['failed']['large'].size,4500000)
            # A converged numerical solve does not permit Euler when the
            # strict physical screen reports a pre-clamp demand violation.
            from .native_binding import SUBSTEP_EXCESS_FIELDS
            for mode,dt in (('M1',j.float32),('M2',j.float64)):
                start=initial.replace(qpos=initial.qpos.astype(dt),qvel=initial.qvel.astype(dt))
                for batched in (False,True):
                    data=jax.tree_util.tree_map(lambda x:j.stack((x,x)),start) if batched else start
                    calls=[0]
                    def physical_forward(m,d):
                        a=j.ones(35,j.float64)
                        return d.replace(qacc=a,qacc_warmstart=a),dict(
                            solver_niter=j.asarray(1,j.int32),prev_cost=j.asarray(1.,j.float64),
                            scaled_improvement=j.asarray(1.,j.float64),gradient_stop=j.asarray(True),
                            scaled_gradient=j.asarray(0.,j.float64),tolerance=j.asarray(1e-8,j.float32)),{},dict(
                            termination=j.asarray(1,j.int32),status=j.asarray(1,j.int32))
                    def forbidden_euler(m,d):
                        calls[0]+=1
                        raise AssertionError('physical gate dispatched Euler')
                    def physical_sample(d):
                        out={k:j.zeros(29,j.float64) for k in SUBSTEP_EXCESS_FIELDS}
                        out['transmission_force_excess']=out['transmission_force_excess'].at[0].set(1.)
                        out.update(non_foot_floor_contacts=j.asarray(0,j.int32),foot_foot_contact=j.asarray(False))
                        return out
                    out,packet=wp2_control_capture(jax,j,physical_forward,forbidden_euler,
                        lambda m,d:d.qM,physical_sample,lambda d:{},cm,data,data.ctrl,
                        research_carry=mode,research_batch=batched,strict_physical=True)
                    self.assertIs(out,data);self.assertEqual(calls,[0])
                    self.assertEqual((int(packet['stage']),int(packet['forwards']),int(packet['integrations'])),(4,1,0))
                    host=jax.tree_util.tree_map(np.asarray,packet)
                    review=read_wp2_control(host,None,0,0,None,None,None,None,research_carry=mode)
                    self.assertTrue(review['physical_screen_stop'])
                    self.assertFalse(review['accepted_control'])
            # Explicit WP3 branch: mock dynamics, no native model. Same
            # target must survive pre-Euler viability, wide/carry and endpoint.
            cm.jnt_range=j.broadcast_to(j.asarray([-.3,.3],j.float32),(30,2))
            for mode,dt in (('M1',j.float32),('M2',j.float64)):
                start=initial.replace(qpos=initial.qpos.astype(dt),qvel=initial.qvel.astype(dt))
                # The earlier fixture may be batched; use one scalar lane.
                if start.qpos.ndim==2:start=jax.tree_util.tree_map(lambda x:x[0],start)
                req=np.full(29,.2,np.float32)
                point=project_c1(np,model(),req,np.zeros(29,np.float32),np.zeros(29,np.float32),
                                 None,None,archived_target=True,point_feedback=True)['applied']
                for outcome in ('unsafe','post','endpoint','complete'):
                    calls=[0,0]
                    def f(m,d):
                        calls[0]+=1
                        acc=j.zeros(35,j.float64).at[6].set(-1000.)
                        return d.replace(qacc=acc,qacc_warmstart=acc),dict(
                            solver_niter=j.asarray(1,j.int32),prev_cost=j.asarray(1.,j.float64),
                            scaled_improvement=j.asarray(1.,j.float64),gradient_stop=j.asarray(True),
                            scaled_gradient=j.asarray(0.,j.float64),tolerance=j.asarray(1e-8,j.float32)),{},dict(
                            termination=j.asarray(1,j.int32),status=j.asarray(1,j.int32))
                    def e(m,d):
                        calls[1]+=1;vel=d.qvel+d.qacc*m.opt.timestep
                        q=d.qpos.at[:3].add(vel[:3]*m.opt.timestep).at[7:].add(vel[6:]*m.opt.timestep)
                        if outcome=='post':q=q.at[7].add(.001)
                        return d.replace(qpos=q,qvel=vel)
                    def sample(d):
                        out={k:j.zeros(29,j.float64) for k in SUBSTEP_EXCESS_FIELDS}
                        if outcome=='endpoint' and calls[0]==2:
                            out['transmission_force_excess']=out['transmission_force_excess'].at[0].set(1.)
                        out.update(non_foot_floor_contacts=j.asarray(0,j.int32),foot_foot_contact=j.asarray(False))
                        return out
                    # Neutral target is valid for initial and successor;
                    # point-limit target is not. No substitute after solve.
                    target=j.asarray(point if outcome=='unsafe' else np.zeros(29,np.float32))
                    out,packet=wp2_control_capture(jax,j,f,e,lambda m,d:d.qM,sample,lambda d:{},
                        cm,start,target,research_carry=mode,strict_physical=True,horizon=1,
                        viability_model=model(),requested_target=req)
                    expected={'unsafe':(7,1,0),'post':(8,1,1),'endpoint':(6,2,1),'complete':(0,2,1)}[outcome]
                    self.assertEqual((int(packet['stage']),int(packet['forwards']),int(packet['integrations'])),expected)
                    self.assertEqual(tuple(calls),expected[1:])
                    if outcome=='complete':
                        self.assertEqual(len(packet['prefix']),1)
                        self.assertIn('wide_post_qvel',packet['prefix'][0]['physics'])
                        np.testing.assert_array_equal(np.asarray(packet['endpoint']['trace']['ctrl']),np.asarray(target))
                    else:self.assertIs(out,start)
            # Abstract preflight must exercise the same substep/endpoint
            # capture boundary, not just the solver Data shape. Mock callbacks.
            from types import FunctionType
            def shape_forward(m,d):
                if m.drift:d=d.replace(time=j.zeros((),j.float64))
                ex=dict(solver_niter=j.asarray(1,j.int32),prev_cost=j.asarray(1.,j.float64),
                        scaled_improvement=j.asarray(1.,j.float64))
                return d,ex,{},{}
            def shape_euler(m,d):
                return d.replace(qvel=d.qvel+d.qacc*m.opt.timestep)
            def shape_mass(m,d):return d.qM
            bound=FunctionType(shape_forward.__code__,dict(euler=shape_euler,
                solver=NS(support=NS(full_m=shape_mass))), 'forward_with_witness',
                closure=shape_forward.__closure__)
            cm_shape=NS(nq=36,nv=35,nu=29,na=0,opt=cm.opt,drift=False)
            for mode,dt in (('M1',j.float32),('M2',j.float64)):
                scalar=initial.replace(qpos=initial.qpos.astype(dt),qvel=initial.qvel.astype(dt))
                for batch in (False,True):
                    start=jax.tree_util.tree_map(lambda x:j.stack((x,x)),scalar) if batch else scalar
                    for drift in (False,True):
                        cm_shape.drift=drift
                        out,report=wp2_control_capture(jax,j,bound,shape_euler,shape_mass,
                            lambda d:{'qpos':d.qpos},lambda d:{'geom':d.efc_type},
                            cm_shape,start,start.ctrl,research_carry=mode,research_batch=batch,interface_only=True)
                        self.assertIs(out,start)
                        self.assertEqual(report['fixed_schema'],not drift)
                        self.assertEqual(report['actual_forward_calls']+report['actual_integrations'],0)
                        self.assertEqual(report['abstract_capture_schema']['endpoint']["['contact']['geom']"][0],
                                         (2,96) if batch else (96,))
                        self.assertEqual(report['abstract_capture_schema']['substep']["['physics']['physical']['qpos']"][1],
                                         str(np.dtype(dt)))
                        if drift:self.assertTrue(report['differences']['endpoint'])
                with self.assertRaisesRegex(ValueError,'WP2 pinned interface identity'):
                    wp2_control_capture(jax,j,lambda m,d:bound(m,d),shape_euler,shape_mass,
                        lambda d:{},lambda d:{},cm_shape,scalar,scalar.ctrl,
                        research_carry=mode,interface_only=True)
            # Whole-batch gate: lane 1 alone fails; no Euler dispatch may
            # occur for either lane after that forward. Use mock callbacks.
            for mode,dtype in (('M1',j.float32),('M2',j.float64)):
                z=lambda n,d=j.float64:j.zeros(n,dtype=d)
                single=Carry(z(36,dtype).at[3].set(1.),z(35,dtype),z(29,j.float32),
                    z(35),z(35),z(96),z(35),j.eye(35,dtype=j.float32),z(35,j.float32),
                    z(35,j.float32),z((96,35),j.float32),z(96,j.float32),j.asarray(0.,j.float32),
                    z(35,j.float32),z(29,j.float32),z(96,j.int32))
                initial=jax.tree_util.tree_map(lambda x:j.stack((x,x)),single)
                target=j.stack((z(29,j.float32),j.ones(29,j.float32)))
                for bf,be,wanted in ((None,None,(0,11,10,10)),(1,None,(1,1,0,0)),
                        (4,None,(1,4,3,3)),(11,None,(3,11,10,10)),(None,3,(2,3,3,2))):
                    calls=[0,0]
                    def f(m,d):
                        calls[0]+=1
                        ok=~((d.ctrl[0]==1)&(calls[0]==bf))
                        a=j.ones(35,j.float64)
                        return d.replace(qacc=a,qacc_warmstart=a),dict(
                            solver_niter=j.asarray(1,j.int32),prev_cost=j.asarray(1.,j.float64),
                            scaled_improvement=j.asarray(1.,j.float64),gradient_stop=ok,
                            scaled_gradient=j.where(ok,j.asarray(0.,j.float64),j.asarray(1.,j.float64)),
                            tolerance=j.asarray(1e-8,j.float32)),{},dict(
                            termination=j.where(ok,1,2).astype(j.int32),status=j.asarray(1,j.int32))
                    def e(m,d):
                        calls[1]+=1;v=d.qvel+d.qacc*m.opt.timestep
                        q=d.qpos.at[:3].add(v[:3]*m.opt.timestep).at[7:].add(v[6:]*m.opt.timestep)
                        q=q.at[3:7].set(solver.math.quat_integrate(d.qpos[3:7],v[3:6],m.opt.timestep))
                        q=q.at[0].set(j.where((d.ctrl[0]==1)&(calls[1]==be),j.nan,q[0]))
                        return d.replace(qpos=q,qvel=v)
                    out,packet=wp2_control_capture(jax,j,f,e,lambda m,d:d.qM,
                        lambda d:{'qpos':d.qpos},lambda d:{},cm,initial,target,
                        research_carry=mode,research_batch=True)
                    actual=(int(packet['stage']),int(packet['forwards']),int(packet['integrations']),len(packet['prefix']))
                    self.assertEqual(actual,wanted);self.assertEqual(calls,list(wanted[1:3]))
                    self.assertEqual(out is initial,bool(wanted[0]))
                    host=jax.tree_util.tree_map(np.asarray,packet)
                    if wanted[0]:
                        report=read_wp2_control(host,None,0,0,None,None,None,None,research_carry=mode)
                        self.assertFalse(report['accepted_control'])
                        self.assertGreater(report['failure_leaf_count'],0)
                        self.assertEqual(report['failure_nonfinite_count'],int(be is not None))
                        raw=TypedLeafSerializer(jax,np,4*1024*1024).to_bytes(host)
                        restored=TypedLeafSerializer(jax,np,4*1024*1024).from_bytes(host,raw)
                        self.assertEqual(restored['failed'].keys(),host['failed'].keys())
                        for k,x in host['failed'].items():self.assertEqual(x.tobytes(),restored['failed'][k].tobytes())
                    else:
                        start={'qpos':np.asarray(initial.qpos),'qvel':np.asarray(initial.qvel)}
                        with patch('research.locomotion_foundation.lf1_r4_solver_exit_witness.read_wp2_solve',
                                return_value=dict(measurement_valid=True,decision_agreement=True,frozen_gradient_comparison=True)):
                            for lane in (0,1):
                                report=read_wp2_control(host,None,lane,0,start,None,None,None,research_carry=mode,research_lane=lane)
                                self.assertTrue(report['measurement_valid'])
                                self.assertFalse(report['accepted_control'])
                            with self.assertRaises(ValueError):
                                read_wp2_control(host,None,2,0,start,None,None,None,research_carry=mode,research_lane=2)
        self.assertIs(solver._linesearch,original_linesearch)
        self.assertEqual(jax.config.x64_enabled,original_x64)

        # Exact historical contact projection; baseline bytes remain immutable.
        from . import native_binding,learning_contract
        from .lf1_r4_candidate import project_wp2_contact,wp2_r3_archive
        native_raw=Path(native_binding.__file__).read_bytes()
        slip_raw=Path(learning_contract.__file__).read_bytes()
        contact_src,slip_src=project_wp2_contact(native_raw,slip_raw)
        # WP4 must preserve both R15 whole-file pins and compile the existing
        # host collector projection without granting native/reset authority.
        from .lf1_r4_candidate import wp4_host_projection
        from .lf1_r4_diagnostic_binding import bind_sources,R15_BLOBS
        from tempfile import TemporaryDirectory
        source_dir=Path(native_binding.__file__).parent
        self.assertEqual(bind_sources(source_dir,crb_binding=True)['source_blobs'],len(R15_BLOBS))
        with self.assertRaisesRegex(ValueError,'R15 source digest model_binding.py'):
            bind_sources(source_dir)
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            for name in R15_BLOBS:(tmp/name).write_bytes((source_dir/name).read_bytes())
            for name in ('model_binding.py','native_binding.py'):
                original=(tmp/name).read_bytes();(tmp/name).write_bytes(original+b'\n')
                with self.assertRaisesRegex(ValueError,'R15 source digest '+name):
                    bind_sources(tmp,crb_binding=True)
                (tmp/name).write_bytes(original)
            self.assertEqual(bind_sources(tmp,crb_binding=True)['source_blobs'],len(R15_BLOBS))
        projected=wp4_host_projection(native_raw)['binding']
        compile(projected,'<WP4 static host projection>','exec')
        self.assertIn("'lf0_applied_target':applied",projected)
        self.assertIn("terminal.data.ctrl==applied",projected)
        self.assertIn('canonical_control(initial,target,proposal["applied"],dynamic=dynamic)',projected)
        self.assertEqual(projected.count('w=canonical_contact(data)'),2)
        self.assertIn('evidence("pre",tick,',projected)
        self.assertIn('evidence("post",tick,',projected)
        self.assertIn('evidence("transition",tick,samples[-1])',projected)
        self.assertLess(projected.index('evidence("pre",tick,'),projected.index('action,extras=policy(state.obs,draw)'))
        self.assertLess(projected.index('evidence("transition",tick,samples[-1])'),projected.index('data=jax.tree_util.tree_map'))
        self.assertNotIn("jax.vmap(env.step)",projected)
        self.assertNotIn("reset_closed(",projected)
        self.assertIn("WP4 fresh reset HELD",projected)
        with self.assertRaises(ValueError):wp4_host_projection(native_raw+b' ')
        # Exact same pinned collector body, held batch control provider.
        batch=wp4_host_projection(native_raw,research_batch=True)['binding']
        compile(batch,'<WP5 held batch collector>','exec')
        pilot=wp4_host_projection(native_raw,research_batch=True,pilot_held=True)['binding']
        elapsed=wp4_host_projection(native_raw,research_batch=True,pilot_held=True,lane_local=True)['binding']
        self.assertIn('ACCEPTED_PREFIX_EVENT_V1',elapsed)
        self.assertIn('accepted_substeps=substeps["count"]',elapsed)
        self.assertNotIn('ACCEPTED_PREFIX_EVENT_V1',pilot)
        with self.assertRaisesRegex(ValueError,'lane-local held projection scope'):
            wp4_host_projection(native_raw,research_batch=True,lane_local=True)
        self.assertIn('wp5_contract(pilot_held=True)["lanes"]',pilot)
        with self.assertRaisesRegex(ValueError,'viability terminal projection scope'):
            wp4_host_projection(native_raw,research_batch=True,viability_terminal=True)
        # Binding-only projection remains identical; policy is in the private joystick.
        self.assertEqual(pilot,wp4_host_projection(native_raw,research_batch=True,pilot_held=True,
                         viability_terminal=True)['binding'])
        self.assertIn('width=8192 if lanes==WP5_SHARD else lanes',batch)
        with self.assertRaisesRegex(ValueError,'pilot collector projection scope'):
            wp4_host_projection(native_raw,pilot_held=True)
        self.assertEqual(projected,wp4_host_projection(native_raw,research_batch=False)['binding'])
        self.assertIn('1<=lanes<=16',batch)
        self.assertIn('canonical_control(state.data,requested,proposal["applied"],dynamic=dynamic)',batch)
        self.assertEqual(batch.count('canonical_control('),1)
        self.assertIn('wp4_substeps(jp,state.data,requested,views,packet,research_batch=True,c2_held=c2_held)',batch)
        self.assertIn("'lf0_wp5_target':target_evidence",batch)
        self.assertIn('WP5 exact lane pre-control carry identity',batch)
        self.assertIn('WP5 terminal full Data transport',batch)
        self.assertIn('deliver=jax.jit(',batch)
        self.assertIn('jax.random.randint(k_kind, (), jp.int32(0), jp.int32(5), dtype=jp.int32)',batch)
        self.assertIn('jp.where(kind == 0, jp.int32(steady.shape[0]), jp.int32(transitions.shape[0]))',batch)
        self.assertNotIn('with jax.experimental.disable_x64():',batch)
        self.assertNotIn('jp.int32(steady.shape[0])',projected)
        self.assertIn('terminal,delivery_valid=deliver(',batch)
        self.assertNotIn('terminals.append(terminal)',batch)
        self.assertIn('physical_finalize(evidence,tick)',batch)
        self.assertIn('learner_evidence=terminal_info.pop(',batch)
        self.assertLess(batch.index('evidence("physical_pre"'),batch.index('canonical_control(state.data'))
        self.assertLess(batch.index('evidence("physical_packet"'),batch.index('review=physical_accept(evidence,tick)'))
        self.assertLess(batch.index('review=physical_accept(evidence,tick)'),batch.index('substeps=wp4_substeps'))
        self.assertLess(batch.index('WP5 independent physical preaccept STOP'),batch.index('terminal,delivery_valid=deliver('))
        self.assertNotIn('physical_accept',projected)
        self.assertNotIn('jax.vmap(env.step)',batch)
        self.assertNotIn('WP4 fresh reset HELD',batch)
        self.assertNotIn('WP4 natural closure: fresh reset HELD',batch)
        self.assertIn('WP5 canonical reset provider HELD',batch)
        self.assertIn('pairs=jax.vmap(jax.random.split)(keys[ids])',batch)
        self.assertIn('state=reset_batch(seeds,evidence)',batch)
        self.assertIn('evidence("reset_delivery",reset_ordinal,',batch)
        self.assertIn('evidence("initial_reset_pre",-1,',batch)
        self.assertIn('evidence("initial_reset_post",-1,',batch)
        self.assertLess(batch.index('evidence("terminal",tick,'),batch.index('evidence("fresh_reset_pre",tick,'))
        self.assertIn('evidence("fresh_reset_post",tick,',batch)
        self.assertIn('assert_lifecycle_schema(jax,jp,selected,successor)',batch)
        self.assertNotIn('jax.vmap(env.reset)',batch)
        self.assertNotIn('WP5 canonical reset provider HELD',projected)
        self.assertIn('WP5 evidence input carry/target mutation',batch)
        self.assertIn('WP5 input carry/target mutation',batch)
        with self.assertRaises(ValueError):wp4_host_projection(native_raw,research_batch=1)
        # Independent reader fixture: no actual G1, Actor or backward call.
        from tempfile import TemporaryDirectory
        from .fullstate import leaf_packet
        from .lf1_p1_chain import write_packet
        from .lf1_r4_diagnostic_binding import canon
        from .lf1_r4_solver_exit_witness import read_wp4_carry,read_wp4_backward
        D=namedtuple('WP4Data','qpos qvel ctrl')
        S=namedtuple('WP4State','data obs reward done')
        T=namedtuple('WP4Transition','observation action reward discount next_observation extras')
        def carry(i):
            obs={k:np.full((1,n),i,np.float32) for k,n in (('state',103),('privileged_state',216))}
            s=S(D(np.full((1,36),i,np.float32),np.zeros((1,35),np.float32),
                  np.full((1,29),i,np.float32)),obs,np.full(1,i,np.float32),np.zeros(1,np.float32))
            return dict(state=s,reset_keys=np.zeros((1,2),np.uint32),episodes=np.zeros(1,np.int32))
        carries=[carry(i) for i in range(3)]
        rows=[];samples=[]
        learner=dict(params={'weight':np.ones(2,np.float32)},optimizer={'step':np.array(0,np.int32)})
        for t in range(2):
            a,z=carries[t]['state'],carries[t+1]['state']
            extras=dict(raw_action=np.zeros((1,29),np.float32),log_prob=np.zeros(1,np.float32))
            rows.append(T(a.obs,np.zeros((1,29),np.float32),z.reward,np.ones(1,np.float32),z.obs,
                dict(policy_extras=extras,state_extras={'lf0_applied_target':z.data.ctrl})))
            samples.append(dict(obs=a.obs,action=rows[-1].action,extras=extras))
        stacked=jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=1),*rows)
        with TemporaryDirectory() as td:
            def emit(root,values,manifest):
                root.mkdir()
                receipts={k:write_packet(root/k,leaf_packet(jax,np,v,16777216),16777216) for k,v in values.items()}
                return receipts,write_packet(root/'manifest.json',canon(dict(manifest,artifacts=receipts)),65536)
            root=Path(td)/'collection'
            values={'learner_before.leaf':learner,'learner_after.leaf':learner,
                    'transition.leaf':stacked,'successor.leaf':carries[2]}
            for t in range(2):
                for name,value in (('pre',carries[t]),('post',carries[t+1]),('transition',rows[t]),('sample',samples[t])):
                    values['%s_%02d.leaf'%(name,t)]=value
            _,receipt=emit(root,values,dict(schema='LF1_WP4_COLLECTION_1'))
            self.assertTrue(read_wp4_carry(root,receipt)['environment_byte_chain_verified'])
            self.assertFalse(read_wp4_carry(root,receipt)['archived_initial_source_verified'])
            bad=Path(td)/'bad-carry'
            _,bad_receipt=emit(bad,dict(values,**{'pre_01.leaf':carries[0]}),dict(schema='LF1_WP4_COLLECTION_1'))
            with self.assertRaisesRegex(ValueError,'full environment byte continuity'):read_wp4_carry(bad,bad_receipt)
            # Persist a mixed closed/open edge without native physics.
            from .lf1_r4_solver_exit_witness import read_wp5_reset_edge
            FS=namedtuple('WP5ResetState','data obs reward done info')
            obs={k:np.ones((2,n),np.float32) for k,n in (('state',103),('privileged_state',216))}
            keys=np.asarray(jax.random.split(jax.random.PRNGKey(17),2))
            ep=np.array([0,3],np.int32);closed=np.array([True,False])
            q=np.zeros((2,36),np.float32);q[:,3]=1
            v=np.zeros((2,35),np.float32);v[0,0]=1
            terminal=FS(D(q,v,q[:,7:].copy()),obs,np.ones(2,np.float32),
                        closed.astype(np.float32),dict(step=np.array([12,9],np.int32)))
            post_keys=keys.copy();post_keys[0]=np.asarray(jax.random.split(keys[0])[0])
            post_obs={k:x.copy() for k,x in obs.items()}
            for x in post_obs.values():x[0]=0
            fresh=FS(D(q,np.zeros_like(v),q[:,7:].copy()),post_obs,np.array([0,1],np.float32),
                     np.zeros(2,np.float32),dict(step=np.array([0,9],np.int32)))
            edge_row=T(obs,np.zeros((2,29),np.float32),terminal.reward,(~closed).astype(np.float32),obs,
                dict(state_extras=dict(lf0_closed=closed,lf0_terminal=closed,truncation=np.zeros(2,np.float32),
                     lf0_episode=ep,lf0_successor_episode=ep+closed.astype(np.int32))))
            edge={'terminal_00.leaf':dict(state=terminal,reset_keys=keys,episodes=ep,closed=closed),
                  'post_00.leaf':dict(state=fresh,reset_keys=post_keys,episodes=ep+closed.astype(np.int32)),
                  'transition_00.leaf':edge_row}
            edge_out=Path(td)/'reset-edge'
            edge_receipts,_=emit(edge_out,edge,dict(schema='WP5_RESET_EDGE_FIXTURE'))
            er=read_wp5_reset_edge(jax,np,edge_out,0,edge_receipts)
            self.assertEqual(er['closed_lanes'],1)
            self.assertTrue(er['reset_rng_episode_continuity'])
            self.assertFalse(er['canonical_reset_physics_verified'])
            for kind in ('open_key','closed_key','episode','terminal_obs'):
                bad_edge=dict(edge)
                if kind=='terminal_obs':
                    bad_edge['transition_00.leaf']=edge_row._replace(next_observation=post_obs)
                else:
                    item=dict(edge['post_00.leaf'])
                    if kind=='episode':item['episodes']=ep.copy()
                    else:
                        changed=post_keys.copy();changed[1 if kind=='open_key' else 0,0]^=np.uint32(1)
                        item['reset_keys']=changed
                    bad_edge['post_00.leaf']=item
                eo=Path(td)/('reset-'+kind)
                rr,_=emit(eo,bad_edge,dict(schema='WP5_RESET_EDGE_FIXTURE'))
                with self.assertRaises(ValueError):read_wp5_reset_edge(jax,np,eo,0,rr)
            def backward_fixture(name,input_data):
                out=Path(td)/name
                fields={'input.leaf':dict(data=input_data,sampling=samples,learner=learner,key=np.zeros(2,np.uint32)),
                    'gae.leaf':dict(value=np.ones((1,2),np.float32)),
                    'output.leaf':dict(learner=learner,gradient={'weight':np.ones(2,np.float32)})}
                artifacts,identity=emit(out,fields,dict(schema='LF1_WP4_BACKWARD_1',collection=receipt,
                    backward_attempts=1,optimizer_updates=0,independent_gradient_origin_verified=False))
                write_packet(out/'backward.begin',canon(dict(attempt=0,input=artifacts['input.leaf'])),4096)
                write_packet(out/'backward.end',canon(dict(attempt=0,completed=True)),4096)
                return out,identity
            out,identity=backward_fixture('backward',stacked)
            checked=read_wp4_backward(out,identity,root,receipt)
            pending=Path(td)/'pending';pending.mkdir()
            input_raw=(out/'input.leaf').read_bytes()
            pi=write_packet(pending/'input.leaf',input_raw,16777216)
            pre=read_wp4_backward(pending,None,root,receipt,retained_input=pi)
            self.assertEqual(pre['backward_attempts'],0)
            self.assertTrue(pre['collection_inputs_verified'] and pre['frozen_learner_verified'])
            self.assertFalse(pre['independent_gradient_origin_verified'])
            with self.assertRaises(ValueError):
                read_wp4_backward(pending,None,root,receipt,retained_input=dict(pi,sha256='0'*64))
            (pending/'backward.begin').write_bytes(b'not a pending input')
            with self.assertRaisesRegex(ValueError,'retained pre-backward inventory'):
                read_wp4_backward(pending,None,root,receipt,retained_input=pi)
            self.assertTrue(checked['collection_inputs_verified'])
            self.assertFalse(checked['independent_gradient_origin_verified'])
            out,identity=backward_fixture('bad-backward',stacked._replace(reward=stacked.reward+1))
            with self.assertRaisesRegex(ValueError,'retained backward input transition'):
                read_wp4_backward(out,identity,root,receipt)
        from .lf1_r4_candidate import wp4_learner_boundary
        from .lf1_r4_solver_exit_witness import read_wp4_learner_boundary
        limits=dict(action_abs=1e-6,range_abs=1e-6,logprob_abs=1e-4,
                    critic_abs=1e-4,gae_abs=1e-4,euler_abs=1e-6,reward_abs=1e-5)
        with enable_x64():
            obs={'state':j.linspace(-1,1,103,dtype=j.float64),
                 'privileged_state':j.linspace(-1,1,216,dtype=j.float64)}
            raw={'torques':j.array(.123456789,j.float64),'termination':j.array(False)}
            scaled={'torques':j.array(-.0123456789,j.float64),'termination':j.array(0.,j.float64)}
            reward=sum(scaled.values())*.02
            done=j.array(False)
            d=wp4_learner_boundary(j,obs,raw,scaled,reward,done)
            def review(x,*,research_batch=False):
                return read_wp4_learner_boundary(np,x['evidence'],x['observation'],
                            x['raw'],x['scaled'],x['reward'],x['done'],limits,
                            research_batch=research_batch)
            self.assertTrue(review(d)['exact_rounding'])
            self.assertEqual(d['evidence']['observation']['state'].dtype,j.float64)
            shape=jax.eval_shape(lambda a,b,c,d,e:wp4_learner_boundary(j,a,b,c,d,e),
                                 obs,raw,scaled,reward,done)
            self.assertEqual(shape['observation']['state'].dtype,j.float32)
            self.assertEqual(shape['reward'].dtype,j.float32)
            bad=dict(d,reward=d['reward']+j.float32(.001))
            with self.assertRaises(ValueError):review(bad)
            bad=dict(d,observation=dict(d['observation'],state=d['observation']['state'].at[0].set(0.)))
            with self.assertRaises(ValueError):review(bad)
            bad=wp4_learner_boundary(j,dict(obs,state=obs['state'].at[0].set(j.float64(1e100))),
                                     raw,scaled,reward,done)
            with self.assertRaises(ValueError):review(bad)
            args=jax.tree_util.tree_map(lambda v:j.stack((v,v)),(obs,raw,scaled,reward,done))
            bd=wp4_learner_boundary(j,*args,research_batch=True)
            self.assertEqual(review(bd,research_batch=True)['wide_reward_sum']['rows'],2)
            with self.assertRaises(ValueError):
                review(dict(bd,reward=bd['reward'].at[1].add(.001)),research_batch=True)
            with self.assertRaises(ValueError):
                review(wp4_learner_boundary(j,*args[:3],args[3].at[1].add(.001),
                           args[4],research_batch=True),research_batch=True)
            with self.assertRaises(ValueError):
                review(wp4_learner_boundary(j,*args[:4],j.array([0.,2.],j.float32),
                           research_batch=True),research_batch=True)
            with self.assertRaises(ValueError):wp4_learner_boundary(j,*args)
            from .lf1_p0 import LANES
            full=jax.tree_util.tree_map(lambda v:jax.ShapeDtypeStruct((LANES,)+v.shape[1:],v.dtype),args)
            abstract=jax.eval_shape(lambda *a:wp4_learner_boundary(j,*a,research_batch=True),*full)
            self.assertEqual(abstract['observation']['state'].shape,(LANES,103))
            self.assertEqual(abstract['reward'].dtype,j.float32)
        from .lf1_r4_candidate import wp4_substeps
        from types import SimpleNamespace
        with enable_x64():
            from .native_binding import SUBSTEP_EXCESS_FIELDS
            q=np.zeros(36,np.float32);q[3]=1
            v=np.zeros(35,np.float32);u=np.full(29,.125,np.float32)
            requested=np.full(29,.25,np.float32);initial=SimpleNamespace(qpos=q.copy(),qvel=v.copy())
            prefix=[]
            for _ in range(10):
                nxt=q.copy();nxt[0]+=np.float32(.01)
                row={k:np.zeros(29,np.float32) for k in SUBSTEP_EXCESS_FIELDS+
                     ('requested_force','actuator_force','joint_applied_force','transmission_force')}
                row.update(qpos=q[7:].copy(),qvel=v[6:].copy(),ctrl=u.copy(),
                           foot_foot_contact=np.array(False),non_foot_floor_contacts=np.array(0,np.int32))
                prefix.append(dict(physics=dict(input_qpos=q.copy(),input_qvel=v.copy(),
                    trace=dict(ctrl=u.copy(),pre_qpos=q.copy(),pre_qvel=v.copy(),
                               post_qpos=nxt.copy(),post_qvel=v.copy()),physical=row)))
                q=nxt
            views={k:SimpleNamespace(qpos=q.copy(),qvel=v.copy(),ctrl=u.copy())
                   for k in ('raw','evaluated')}
            packet=dict(mode=1,stage=0,forwards=11,integrations=10,prefix=prefix,failed={},
                        endpoint=dict(qpos=q.copy(),qvel=v.copy(),trace=dict(ctrl=u.copy())))
            summary=wp4_substeps(j,initial,requested,views,packet)
            self.assertEqual(int(summary['count']),10)
            np.testing.assert_array_equal(np.asarray(summary['trace']['ctrl']),np.tile(u,(10,1)))
            import copy
            stack=lambda x:np.stack((x,x))
            bi=SimpleNamespace(qpos=stack(initial.qpos),qvel=stack(initial.qvel))
            bv={k:SimpleNamespace(qpos=stack(x.qpos),qvel=stack(x.qvel),ctrl=stack(x.ctrl))
                for k,x in views.items()}
            bp=dict(packet,prefix=jax.tree_util.tree_map(stack,packet['prefix']),
                    endpoint=jax.tree_util.tree_map(stack,packet['endpoint']))
            bs=wp4_substeps(j,bi,stack(requested),bv,bp,research_batch=True)
            np.testing.assert_array_equal(np.asarray(bs['count']),[10,10])
            np.testing.assert_array_equal(np.asarray(bs['trace']['ctrl']),np.stack(
                (np.asarray(summary['trace']['ctrl']),)*2,axis=1))
            bad=copy.deepcopy(bp)
            bad['prefix'][2]['physics']['physical']['joint_excess'][1,0]=.01
            with self.assertRaises(ValueError):
                wp4_substeps(j,bi,stack(requested),bv,bad,research_batch=True)
            # Matched lane 0 remains intact; lane 1 cannot forge a solved
            # pose/twist by changing physical and trace fields together.
            for mutate in ('solved_pose','solved_twist','endpoint_pose','endpoint_quat'):
                bad=copy.deepcopy(bp);bad_views=copy.deepcopy(bv)
                if mutate=='solved_pose':
                    p=bad['prefix'][2]['physics']
                    p['trace']['pre_qpos'][1,7]=np.float32(.125)
                    p['physical']['qpos'][1,0]=np.float32(.125)
                elif mutate=='solved_twist':
                    p=bad['prefix'][2]['physics']
                    p['trace']['pre_qvel'][1,6]=np.float32(.125)
                    p['physical']['qvel'][1,0]=np.float32(.125)
                elif mutate=='endpoint_pose':
                    bad['endpoint']['qpos'][1,7]=np.float32(.125)
                    bad_views['evaluated'].qpos[1,7]=np.float32(.125)
                else:
                    bad['endpoint']['qpos'][1,3]=np.float32(2.)
                    bad_views['evaluated'].qpos[1,3]=np.float32(2.)
                with self.assertRaises(ValueError):
                    wp4_substeps(j,bi,stack(requested),bad_views,bad,research_batch=True)
            for mutate in ('incomplete','carry','ctrl','joint_excess'):
                bad=copy.deepcopy(packet)
                if mutate=='incomplete':bad['integrations']=9
                elif mutate=='carry':bad['prefix'][0]['physics']['input_qpos'][0]=1
                elif mutate=='ctrl':bad['prefix'][4]['physics']['trace']['ctrl'][0]=.2
                else:bad['prefix'][2]['physics']['physical']['joint_excess'][0]=.01
                with self.assertRaises(ValueError):wp4_substeps(j,initial,requested,views,bad)
        for nr,sr in ((native_raw+b' ',slip_raw),(native_raw,slip_raw+b' ')):
            with self.assertRaises(ValueError):project_wp2_contact(nr,sr)
        with self.assertRaises(ValueError):wp2_r3_archive(b'')
        scope=dict(vars(learning_contract))
        exec(compile(slip_src,'<WP2 slip fixture>','exec'),scope)
        with enable_x64():
            active=j.array([[True,False],[True,True]])
            for ld in (j.float32,j.float64):
                for vd in (j.float32,j.float64):
                    for nd in (j.float32,j.float64):
                        load=j.array([[2.,0.],[1.,3.]],ld)
                        f=j.array([[[2.,0.,9.],[0.,0.,0.]],[[1.,0.,0.],[3.,0.,0.]]],vd)
                        args=(active,load,f,j.zeros_like(f),
                              j.broadcast_to(j.array([0.,0.,1.],nd),f.shape),j.array(True))
                        result=jax.jit(lambda *x:scope['contact_slip_array'](j,*x,per_foot=True))(*args)
                        cost,valid,average=result
                        self.assertTrue(bool(valid))
                        # The preserved slip formula scales load by its maximum:
                        # weights [1/3, 1] are not binary-exact. Load normalization
                        # may be FP32 even when the final average is FP64.
                        # This bound is for this positive, cancellation-free
                        # analytic fixture only, not a physical gate tolerance.
                        eps=max(np.finfo(dt).eps for dt in (ld,vd,nd))
                        np.testing.assert_allclose(np.asarray(average),[2.,2.5],
                                                   rtol=8*eps,atol=0)
                        np.testing.assert_allclose(float(cost),4.5,rtol=8*eps,atol=0)
                        self.assertEqual(cost.dtype,j.result_type(ld,vd,nd))
                        self.assertEqual(average.dtype,cost.dtype)
                        if ld==vd==nd==j.float32:
                            # Exact historical parity must compare like execution
                            # contexts; eager and compiled arithmetic may differ.
                            baseline=jax.jit(lambda *x:learning_contract.contact_slip_array(
                                j,*x,per_foot=True))(*args)
                            for x,y in zip(result,baseline):
                                self.assertEqual(np.asarray(x).dtype,np.asarray(y).dtype)
                                self.assertEqual(np.asarray(x).tobytes(),np.asarray(y).tobytes())
                        else:
                            with self.assertRaises(ValueError):learning_contract.contact_slip_array(j,*args)
            cs=dict(vars(native_binding),contact_slip_array=scope['contact_slip_array'])
            exec(compile(contact_src,'<WP2 contact fixture>','exec'),cs)
            cm=NS(ngeom=3,opt=NS(cone=0,gravity=j.array([0.,0.,-9.81],j.float32)),
                body_mass=j.ones(3,j.float32),geom_bodyid=np.array([0,1,2]))
            c=NS(geom=j.array([[0,1],[0,2]],j.int32),dist=j.array([-.01,.01],j.float32),
                includemargin=j.zeros(2,j.float32),efc_address=(0,4),dim=(3,3),
                pos=j.zeros((2,3),j.float32),frame=j.broadcast_to(
                    j.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]],j.float32),(2,3,3)))
            sup=NS(contact_force=lambda m,d,i:j.sum(d.efc_force[i*4:i*4+4])[None],
                jac=lambda m,d,p,body:(j.ones((35,3),j.float32)*body,None))
            for dt in (j.float32,j.float64):
                def sample(qvel):
                    d=NS(contact=c,ncon=2,efc_force=j.ones(8,j.float64),efc_type=j.full((8,),6,j.int32),
                         efc_J=j.zeros((8,35),j.float32),efc_aref=j.zeros(8,j.float32),
                         qacc=j.zeros(35,j.float64),qvel=qvel,qpos=j.zeros(36,dt),
                         ctrl=j.zeros(29,j.float32),time=j.zeros((),j.float32))
                    return cs['mjx_contact_witness'](jax,j,sup,cm,d,
                         dict(left_foot=1,right_foot=2,floor=0))
                w=jax.jit(sample)(j.ones(35,dt))
                self.assertTrue(bool(w['valid']))
                self.assertEqual(w['foot_velocity'].dtype,dt)
                self.assertEqual(w['load'].dtype,j.float64)
                self.assertEqual(np.asarray(w['active_count']).tolist(),[1,0])
                self.assertEqual(np.asarray(w['contact_state']).tolist(),[1,0])
        self.assertEqual(jax.config.x64_enabled,original_x64)

        # Full 14-slot/96-row receipt; synthetic model, not actual G1.
        # Preserve a sub-FP32 joint excess and reject unrelated row evidence.
        from .lf1_r4_solver_exit_witness import read_wp2_physical
        with enable_x64():
            addresses=[58,59,60,61,62,63,64,68,72,76,80,84,88,92]
            dims=[1]*6+[3]*8
            types=[1]*29+[3]*29+[5]*6+[6]*32
            layout=dict(address=addresses,dim=dims,types=types)
            bounds=j.tile(j.array([[-1.,1.]],j.float32),(29,1))
            gain=j.zeros((29,10),j.float32).at[:,0].set(1.)
            bias=j.zeros_like(gain)
            m=NS(ngeom=3,opt=NS(cone=0,gravity=j.array([0.,0.,-9.81],j.float32)),
                body_mass=j.ones(3,j.float32),geom_bodyid=np.array([0,1,2]),
                actuator_ctrlrange=bounds,actuator_biasprm=bias,actuator_gainprm=gain,
                actuator_forcerange=bounds,actuator_forcelimited=j.ones(29,j.bool_),
                jnt_range=j.concatenate([j.zeros((1,2),j.float32),bounds]),
                jnt_actfrcrange=j.concatenate([j.zeros((1,2),j.float32),bounds]))
            rows=[dict(gear=[1.,0.,0.,0.,0.,0.],joint=i+1,actuator=i,
                control_range=[-1.,1.],joint_range=[-1.,1.],
                actuator_force_range=[-1.,1.],joint_force_range=[-1.,1.],
                actuator_force_limited=True,gain=[1.]+[0.]*9,bias=[0.]*10) for i in range(29)]
            ids=dict(left_foot=1,right_foot=2,floor=0)
            witness=dict(rows=rows,actuator_gravity_compensation=False,
                geom_count=3,geom_ids=ids,mass=3.,gravity=[0.,0.,-9.81])
            limits=dict(range_abs=1e-6,force_abs=.001,contact_tangent=.01,contact_load_bw=.05)
            c=NS(geom=j.tile(j.array([[0,1]],j.int32),(14,1)),
                dist=j.ones(14,j.float32).at[6].set(-.001),
                includemargin=j.zeros(14,j.float32),efc_address=tuple(addresses),dim=tuple(dims),
                pos=j.zeros((14,3),j.float32),frame=j.broadcast_to(
                    j.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]],j.float32),(14,3,3)))
            sup=NS(contact_force=lambda m,d,i:j.sum(d.efc_force[addresses[i]:
                   addresses[i]+(1 if dims[i]==1 else 4)])[None],
                jac=lambda m,d,p,body:(j.zeros((35,3),j.float32),None))
            for dt in (j.float32,j.float64):
                q=j.zeros(36,dt).at[3].set(1.).at[7].set(j.asarray(1.+2.**-30,dt))
                v=j.zeros(35,dt)
                d=NS(contact=c,ncon=14,efc_force=j.zeros(96,j.float64).at[64:68].set(1.),
                    efc_type=j.asarray(types,j.int32),efc_J=j.zeros((96,35),j.float32),
                    efc_aref=j.zeros(96,j.float32),qacc=j.zeros(35,j.float64),
                    qvel=v,qpos=q,ctrl=j.zeros(29,j.float32),time=j.zeros((),j.float32),
                    actuator_length=q[7:],actuator_velocity=v[6:],actuator_force=j.zeros(29,dt),
                    qfrc_actuator=j.zeros(35,dt),actuator_moment=j.zeros((29,35),j.float32))
                p=native_binding.physical_sample(j,m,d,ids,raw_trace=True)
                w=cs['mjx_contact_witness'](jax,j,sup,m,d,ids,raw_trace=True)
                trace={k:getattr(d,k) for k in ('ctrl','actuator_force','qfrc_actuator','qacc',
                       'efc_force','efc_type','efc_J','efc_aref','time')}
                p,w,trace=jax.tree_util.tree_map(np.asarray,(p,w,trace))
                q,v=np.asarray(q),np.asarray(v)
                report=read_wp2_physical(p,w,q,v,trace,witness,limits,layout)
                self.assertEqual(report['range_excess_max']['joint_excess'],2.**-30 if dt==j.float64 else 0.)
                self.assertEqual(report['force_error_max'],0.)
                self.assertEqual(report['slip']['contact_state'],[1,0])
                batch=jax.tree_util.tree_map(lambda a:np.stack([a]*11),(p,w,q,v,trace))
                def review():return read_wp2_physical(*batch,witness,limits,layout)
                self.assertEqual(review(),[report]*11)
                for field,index in ((batch[0]['joint_excess'],(10,0)),
                                    (batch[1]['pyramid_velocity'],(7,6,0)),
                                    (batch[1]['pyramid_J'],(2,6,0,0))):
                    before=field[index]
                    field[index]+=1
                    with self.assertRaises(ValueError):review()
                    field[index]=before
                self.assertFalse(report['physical_safety_qualified'])
                for key,index in (('pyramid_J',(6,0,0)),('qacc',(0,)),('time',())):
                    bad=copy.deepcopy(w);bad[key][index]+=1
                    with self.assertRaises(ValueError):
                        read_wp2_physical(p,bad,q,v,trace,witness,limits,layout)
                bad=copy.deepcopy(p);bad['joint_excess'][0]+=1.
                with self.assertRaises(ValueError):
                    read_wp2_physical(bad,w,q,v,trace,witness,limits,layout)
        self.assertEqual(jax.config.x64_enabled,original_x64)
