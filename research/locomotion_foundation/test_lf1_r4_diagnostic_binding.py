import unittest
import numpy as np
from .lf1_r4_diagnostic_binding import (HeldLedger, ROWS, check_reference_schema,
    bind_template, compare_restored, compare_effective_binding, assemble_control,
    exact_physical, read_control, lane_digest, DAMPING, restore_candidate, sha)
from .test_lf1_r4_lineage import normalized_fixture


def leaves():
    a={str(i):np.zeros((2,),np.float32) for i in range(121)}
    a['.efc_type']=np.array([1,2],np.int32)
    return a


def receipts():
    return {k:{'exact':k} for k in ('config_sha256','projection_sha256','reset_projection',
        'model_copy','collision_adapter','solver_adapter','spatial_force_adapter')}


class R4DiagnosticBindingTest(unittest.TestCase):
    def test_unbatched_reference_metadata_and_rejection(self):
        a=leaves();b={k:v.copy() for k,v in a.items()};b['.efc_type']=b['.efc_type'].astype(np.int64)
        self.assertEqual(check_reference_schema(a,b),['.efc_type'])
        b['.efc_type'][0]=2
        with self.assertRaises(ValueError):check_reference_schema(a,b)
        b=leaves();b['0']=b['0'].astype(np.float64)
        with self.assertRaises(ValueError):check_reference_schema(a,b)

    def test_static_template_mismatch_and_no_authority(self):
        a=leaves();h='a'*64
        r=bind_template(a,a,h,h,a)
        self.assertFalse(r['fullstate_restored']);self.assertFalse(r['runtime_authorized'])
        with self.assertRaises(ValueError):bind_template(a,a,h,'b'*64,a)

    def test_roundtrip_signed_zero_and_digest(self):
        a=leaves();b={k:v.copy() for k,v in a.items()}
        self.assertEqual(lane_digest(a),lane_digest(b));self.assertTrue(compare_restored(a,b)['dynamic_leaf_identity'])
        b['0'][0]=-0.
        self.assertNotEqual(lane_digest(a),lane_digest(b))
        with self.assertRaises(ValueError):compare_restored(a,b)

    def test_typed_reconstruction_mock(self):
        a=leaves();names=list(a);h=sha(b'template')
        class Tree:
            def tree_flatten_with_path(self,x):return [(k,x[k]) for k in names],'template'
            def keystr(self,k):return k
            def tree_unflatten(self,structure,values):return dict(zip(names,values))
        out,r=restore_candidate(Tree(),lambda x:x,lambda x:x,a,a,a,h)
        self.assertEqual(lane_digest(out),lane_digest(a));self.assertTrue(r['dynamic_leaf_identity'])
        self.assertFalse(r['fullstate_restored'])
        def corrupt(x):x['0'][0]=-0.;return x
        with self.assertRaises(ValueError):restore_candidate(Tree(),corrupt,lambda x:x,a,a,a,h)

    def test_lane_scalar_exact_rank_dtype_bytes(self):
        from .lf1_r4_lineage import extract_lane
        batched={'.solver_niter':np.arange(16,dtype=np.int32),
                 '.signed_zero':np.full((16,),-0.,np.float32),
                 '.vector':np.arange(32,dtype=np.int32).reshape(16,2)}
        for lane in (4,5,7):
            extracted=extract_lane(batched,lane)
            for name,value in extracted.items():
                self.assertIsInstance(value,np.ndarray)
                self.assertEqual(value.shape,batched[name].shape[1:])
                self.assertEqual(value.dtype,batched[name].dtype)
                self.assertEqual(value.tobytes(),batched[name][lane].tobytes())
            self.assertEqual(extracted['.solver_niter'].shape,())
            self.assertTrue(np.signbit(extracted['.signed_zero']))
        with self.assertRaises(ValueError):extract_lane(batched,16)
        with self.assertRaises(ValueError):extract_lane({'.bad':np.zeros(15)},4)

    def test_actual_cpu_jax_typed_scalar_roundtrip(self):
        import os,jax
        from collections import namedtuple
        from .lf1_r4_lineage import extract_lane
        self.assertEqual(os.environ.get('JAX_PLATFORMS'),'cpu')
        self.assertEqual(jax.default_backend(),'cpu')
        self.assertFalse(jax.config.jax_enable_x64)
        names=['solver_niter','signed_zero','efc_type']+['f'+str(i) for i in range(119)]
        data=namedtuple('ScalarFixture',names)
        batched={'.'+name:np.zeros((16,2),np.float32) for name in names}
        batched['.solver_niter']=np.arange(16,dtype=np.int32)
        batched['.signed_zero']=np.full((16,),-0.,np.float32)
        batched['.efc_type']=np.zeros((16,2),np.int32)
        for lane in (4,5,7):
            candidate=extract_lane(batched,lane)
            template=data(*(candidate['.'+n].copy() for n in names))
            pairs,structure=jax.tree_util.tree_flatten_with_path(template)
            reference={jax.tree_util.keystr(p):np.asarray(v) for p,v in pairs}
            restored,receipt=restore_candidate(jax.tree_util,jax.device_put,jax.block_until_ready,
                template,candidate,reference,sha(str(structure).encode()))
            self.assertTrue(receipt['dynamic_leaf_identity'])
            self.assertEqual(np.asarray(restored.solver_niter).shape,())
            self.assertEqual(np.asarray(restored.solver_niter).dtype,np.int32)
            self.assertEqual(int(restored.solver_niter),lane)
            self.assertTrue(np.signbit(np.asarray(restored.signed_zero)))
            for bad in (np.asarray([lane],np.int32),np.asarray(lane,np.int64),np.asarray(lane+1,np.int32)):
                corrupted=dict(candidate,**{'.solver_niter':bad})
                with self.assertRaisesRegex(ValueError,'solver_niter'):
                    compare_restored(candidate,corrupted)

    def test_effective_binding_drift(self):
        a=receipts();b=receipts()
        self.assertFalse(compare_effective_binding(a,b)['effective_adapters_verified'])
        b['solver_adapter']['exact']='other'
        with self.assertRaises(ValueError):compare_effective_binding(a,b)

    def test_exact_physical_fp32_and_bool(self):
        a={'x':np.array([0.,-0.],np.float32),'flag':np.array(True),'count':np.array(3,np.int32)}
        b={k:v.tolist() for k,v in a.items()};exact_physical(a,b)
        b['x'][1]=0.
        with self.assertRaises(ValueError):exact_physical(a,b)
        b={k:v.tolist() for k,v in a.items()};b['flag']=1
        with self.assertRaises(ValueError):exact_physical(a,b)

    def test_fixed_reservations_and_stop_no_reuse(self):
        l=HeldLedger();r=l.begin(4,0);self.assertEqual(r['reserved_forwards'],11)
        self.assertEqual(r['completed_controls'],0)
        with self.assertRaises(ValueError):l.begin(4,1)
        l.stop()
        with self.assertRaises(ValueError):l.end(4,0)
        self.assertFalse(l.receipt()['ledger_coverage_complete']);self.assertEqual(l.receipt()['reserved_integrations'],10)

    def test_exact_full_budget(self):
        l=HeldLedger()
        for lane,tick in ROWS:l.begin(lane,tick);r=l.end(lane,tick)
        self.assertEqual((r['completed_controls'],r['completed_integrations'],r['completed_forwards']),(49,490,539))
        self.assertTrue(r['ledger_coverage_complete']);self.assertFalse(r['runtime_authorized'])
        with self.assertRaises(ValueError):l.begin(7,19)

    def test_assembled_control_reader_and_tamper(self):
        p,a,lineage=normalized_fixture();t=p['trace']
        t.update(efc_J=np.zeros((10,96,35),np.float32),efc_force=np.zeros((10,96),np.float32),
                 efc_aref=np.zeros((10,96),np.float32),efc_type=np.zeros((10,96),np.int32))
        tr=dict(trace=t,input_qpos=a['input_qpos'],input_qvel=a['input_qvel'],mass=a['mass'],
                raw_mass=a['mass'],physical=a['physical'],contact={})
        pack,aux,lin=assemble_control(tr,p['start_qpos'],p['start_qvel'],p['terminal_qpos'],p['terminal_qvel'],
                                      lineage['endpoint_qpos'],lineage['endpoint_qvel'],p['target'])
        endpoint={k:v[-1].copy() for k,v in aux['physical'].items()}
        row=dict(lane=4,index=0,extras=dict(lf0_episode=0,lf0_tick=0,lf0_closed=False,
                 lf0_target=p['target'].tolist(),lf0_substeps=dict(trace={k:v.tolist() for k,v in aux['physical'].items()}),
                 lf0_physical={k:v.tolist() for k,v in endpoint.items()},lf0_successor_qpos=p['successor_qpos'].tolist(),
                 lf0_successor_qvel=p['successor_qvel'].tolist()))
        args=(pack,aux,lin,tr['raw_mass'],endpoint,row,4,0,np.array((0.,)*6+DAMPING,np.float32),16384,16384,{}, {},lambda *x:0.)
        r=read_control(*args);self.assertTrue(r['historical_physical_identity']);self.assertFalse(r['exact_replay_verified'])
        self.assertTrue(r['eulerdamp_disabled'])
        for bad in (1,8192,32768,True,16384.0):
            altered=list(args);altered[10]=bad
            with self.assertRaisesRegex(ValueError,'compiled flag witness'):read_control(*altered)
        altered=list(args);altered[8]=args[8].copy();altered[8][0]=1.
        with self.assertRaisesRegex(ValueError,'compiled damping'):read_control(*altered)
        row['extras']['lf0_physical']['requested_force'][0]=1.
        with self.assertRaises(ValueError):read_control(*args)


class R4RuntimeTest(unittest.TestCase):
    def batch_rows(self,closures):
        rows=[]
        for lane in range(16):
            episode=tick=0
            for control in range(32):
                closed=(lane,control) in closures
                ex=dict(lf0_episode=episode,lf0_tick=tick,lf0_closed=closed)
                episode,tick=(episode+1,0) if closed else (episode,tick+1)
                ex.update(lf0_successor_episode=episode,lf0_successor_tick=tick)
                rows.append(dict(lane=lane,index=control,extras=ex))
        return rows

    def test_batch_context_full_cohort_reset_accounting(self):
        from .lf1_r4_diagnostic_binding import batch_context_audit
        for closures,prior,through,first in ((set(),0,0,None),
            ({(0,3),(15,3),(1,28),(2,31)},2,3,3),({(0,28)},0,1,28)):
            r=batch_context_audit(self.batch_rows(closures))
            self.assertEqual(r['fresh_resets_before_last_selected_tick'],prior)
            self.assertEqual(r['fresh_resets_through_last_selected_tick'],through)
            self.assertEqual(r['first_closure_tick'],first)
            self.assertEqual(r['original_fresh_resets_total'],len(closures))
            self.assertEqual(r['reset_free_full_cohort_prefix_possible'],prior==0)
            self.assertEqual((r['hypothetical_batch_lane_controls'],r['hypothetical_batch_integrations'],
                              r['hypothetical_batch_forwards']),(464,4640,5104))
            self.assertFalse(r['batch_context_parity_verified'])
            self.assertFalse(r['runtime_authorized'])

    def test_batch_context_rejects_lifecycle_tampering(self):
        from .lf1_r4_diagnostic_binding import batch_context_audit
        for key,value in (('lf0_closed',1),('lf0_tick',99),
                          ('lf0_successor_episode',3),('lf0_successor_tick',True)):
            rows=self.batch_rows({(0,0)})
            rows[0]['extras'][key]=value
            with self.assertRaises(ValueError):batch_context_audit(rows)
        rows=self.batch_rows(set());rows[0],rows[1]=rows[1],rows[0]
        with self.assertRaises(ValueError):batch_context_audit(rows)
        with self.assertRaises(ValueError):batch_context_audit(rows[:-1])

    def test_serial_scope_exact_actual_census(self):
        from . import lf1_r4_diagnostic_runtime as r
        from .lf1_r4_diagnostic_binding import batch_context_audit
        census=batch_context_audit(self.batch_rows({(12,5),(5,14)}))
        scope=r.serial_scope(census)
        self.assertEqual(scope['historical_closures'],[[12,5],[5,14]])
        self.assertFalse(scope['batch_context_parity_verified'])
        self.assertFalse(scope['full_batch_replay_authorized'])
        self.assertFalse(r.proposal()['runtime_authorized'])
        with self.assertRaisesRegex(ValueError,'census drift'):
            r.serial_scope(batch_context_audit(self.batch_rows({(12,6),(5,14)})))

    def test_independent_binding_receipt_rejects_drift(self):
        from . import lf1_r4_diagnostic_runtime as r
        from types import SimpleNamespace as N
        ident={k:{'exact':k} for k in r.IDENTITY_FIELDS}
        model={'model':'R15'}
        api=dict(ident,env=N(lf0_model_witness=model,_config=N(to_dict=lambda:ident['config'])))
        inputs=dict(model=model,identity=ident)
        record=r.binding_record(inputs,api)
        self.assertFalse(r.inspect_binding(record,inputs)['effective_dispatch_verified'])
        for key in r.IDENTITY_FIELDS:
            modified=dict(record,identity=dict(record['identity'],**{key:'wrong'}))
            with self.assertRaisesRegex(ValueError,'receipt drift'):r.inspect_binding(modified,inputs)

    def test_stop_prefix_charge_and_pending_packet(self):
        import tempfile
        from pathlib import Path
        from . import lf1_r4_diagnostic_runtime as r
        for failure in ('dispatch','validation'):
            with tempfile.TemporaryDirectory() as d:
                root=Path(d)
                def step(lane,tick):
                    if tick==1 and failure=='dispatch':raise OSError('simulated dispatch STOP')
                    return bytes((lane,tick))
                def validate(i,raw):
                    if i==1:raise ValueError('simulated historical mismatch')
                with self.assertRaises((OSError,ValueError)):r.execute_prefix(root,step,validate)
                report=r.read_stop_prefix(root)
                self.assertEqual(report['counts']['reserved_controls'],2)
                self.assertEqual(report['producer_validated_packets'],1)
                self.assertFalse(report['actual_dispatch_proven'])
                self.assertFalse(report['retry_allowed'])
                self.assertEqual(report['pending_packet'] is not None,failure=='validation')
                (root/'04.begin').write_bytes(b'bad')
                with self.assertRaises(ValueError):r.read_stop_prefix(root)

    def test_distinct_stop_bound_requalification(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from . import lf1_r4_diagnostic_runtime as r
        self.assertEqual(len(r.PRIOR_FILES),21)
        self.assertNotEqual('m463_runs/'+r.SLOT,r.PRIOR_SLOT)
        self.assertTrue(r.proposal()['prior_reservation_consumed'])
        self.assertFalse(r.proposal()['retry_allowed'])
        self.assertEqual(r.proposal()['prior_stop_sha256'],r.PRIOR_STOP_SHA)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);slot=root/'old';slot.mkdir()
            raw=b'{}';(slot/'stop.json').write_bytes(raw)
            pins={'old/stop.json':(len(raw),sha(raw))}
            with patch.object(r,'PRIOR_SLOT','old'),patch.object(r,'PRIOR_FILES',pins):
                self.assertEqual(r.prior_stop_metadata(root),{'old/stop.json':raw})
                (slot/'unexpected.json').write_bytes(raw)
                with self.assertRaises(ValueError):r.prior_stop_metadata(root)
                (slot/'unexpected.json').unlink()
                (slot/'stop.json').write_bytes(b'[]')
                with self.assertRaises(ValueError):r.prior_stop_metadata(root)

    def test_admission_seal_and_grant_exact_scope(self):
        from . import lf1_r4_diagnostic_runtime as r
        p=r.admission_plan('a'*40,'b'*40)
        static=dict(source=p['source'],tree=p['tree'],tests=400,log_bytes=100,
                    log_sha256='c'*64,archived_behavior_rows=262656,runtime_authorized=False)
        capture=r.STATIC_PREFIX+p['source'][:12]+'_1234abcd'
        seal=r.seal_body(p,capture,static)
        grant=r.grant_body('d'*40,seal)
        self.assertEqual((grant['controls'],grant['integrations'],grant['forwards']),(49,490,539))
        self.assertEqual((grant['resets'],grant['actor_calls'],grant['optimizer_updates']),(0,0,0))
        self.assertFalse(grant['full_batch_replay_authorized'])
        self.assertFalse(grant['production_authorized'])
        with self.assertRaises(ValueError):r.seal_body(p,capture,dict(static,runtime_authorized=True))
        with self.assertRaises(ValueError):r.grant_body('d'*40,dict(seal,runtime_authorized=True))
        with self.assertRaises(ValueError):r.seal_body(p,'../'+capture,static)
        with self.assertRaises(ValueError):r.admission_plan('a'*40,'b'*40,'relative.zip')

    def test_admission_git_edge_rejects_extra_changes(self):
        from . import lf1_r4_diagnostic_runtime as r
        parent,child='a'*40,'b'*40;value={'x':1};path=r.SEAL
        rows={('rev-list','--parents','-n','1',child):(child+' '+parent+'\n').encode(),
              ('diff','--no-renames','--name-status',parent,child,'--'):('A\t'+path+'\n').encode(),
              ('ls-tree',child,'--',path):b'100644 blob '+b'a'*40+b'\t'+path.encode()+b'\n',
              ('show',child+':'+path):r.b.canon(value)}
        r.verify_git_edge(lambda *a:rows[a],parent,child,path,value)
        for key in rows:
            altered=dict(rows);altered[key]+=b'extra'
            if key[0]=='ls-tree':altered[key]=b'120000 blob '+b'a'*40
            with self.assertRaises(ValueError):
                r.verify_git_edge(lambda *a:altered[a],parent,child,path,value)

    def test_admission_static_log_rejects_drift(self):
        from . import lf1_r4_diagnostic_runtime as r,lf1_p1_transaction as txn
        from unittest.mock import patch
        p=r.admission_plan('a'*40,'b'*40)
        c=r.b.canon
        v=dict(violations=0,nonfinite=0,first_failures=[],max_error=0.)
        archived={key:dict(rows=n,pass_=True,invalid_flat_ids=[],action_domain=True,action_max_error=0.,
                           independent=v,matched=v,stacked=v) for key,n in [('N4',512),('N5',262144)]}
        for row in archived.values():row['pass']=row.pop('pass_')
        lines=[b'R4_ADMISSION_PLAN '+c(p),b'R4_ADMISSION_PROPOSAL '+c(r.proposal()),
               b'R4_PRIOR_STOP_REFERENCE '+c(r.prior_stop_receipt()),
               b'R4_HISTORICAL_TYPED_READBACK '+c(r.typed_readback_receipt()),
               b'Ran 400 tests in 1.0s',b'OK',
               b'LF0_STATIC_ADMISSION_PASS '+c(dict(source_head=p['source'],source_tree=p['tree'],
                   contract_sha256=r.CONTRACT_SHA,focused_count=400)),
               b'LF0_R15_ARCHIVED_CPU_REPLAY '+c(archived),
               b'R4_ADMISSION_INPUTS '+c(dict(historical_controls=49,selected_lanes=[4,5,7],
                   proposal_sha256=r.ACCEPTED_PROPOSAL_SHA,batch_context_parity_verified=False,runtime_authorized=False)),
               b'STATUS=COMPLETE',b'ZERO_NEW_NATIVE=1 ZERO_FIT=1 ZERO_PPO_SGD=1',b'BODY_RC=0 TEE_RC=0']
        log=b'\n'.join(lines)+b'\n'
        with patch.object(txn,'gradient_test_inventory',return_value=400):
            self.assertEqual(r.static_review('.',log,p)['tests'],400)
            for changed in (log.replace(b'TEE_RC=0',b'TEE_RC=1'),
                            log.replace(b'Ran 400',b'Ran 399'),
                            log+lines[0]+b'\n',
                            log.replace(b'"rows":512',b'"rows":511'),
                            log.replace(b'"leaves":366',b'"leaves":365'),
                            log.replace(b'"reservation_consumed":true',b'"reservation_consumed":false')):
                with self.assertRaises(ValueError):r.static_review('.',changed,p)

    def test_held_loader_and_entrypoints(self):
        from . import lf1_r4_diagnostic_runtime as r
        source=r._loader_source()
        self.assertIn('qualification_only=True,raw_trace=True',source)
        self.assertIn('require_grant()',source)
        self.assertNotIn('authorize(root)',source)
        for f in (r.worker,r.supervise):
            with self.assertRaisesRegex(RuntimeError,'HELD'):f()
        self.assertFalse(r.proposal()['runtime_authorized'])

    def test_durable_prefix_and_independent_replay(self):
        import tempfile
        from pathlib import Path
        from . import lf1_r4_diagnostic_runtime as r
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def step(lane,tick):return bytes((lane,tick))
            def check(i,raw):self.assertEqual(raw,bytes(ROWS[i]))
            self.assertTrue(r.execute_prefix(root,step,check)['ledger_coverage_complete'])
            self.assertEqual(r.read_prefix(root,check)['forwards'],539)
            for name in ('00.begin','17.leaf','48.end'):
                p=root/name
                raw=p.read_bytes()
                p.write_bytes(raw+b' ')
                with self.assertRaises(ValueError):r.read_prefix(root,check)
                p.write_bytes(raw)
            with self.assertRaises(ValueError):r.execute_prefix(root,step,check)

    def test_interrupted_control_never_reusable(self):
        import tempfile
        from pathlib import Path
        from . import lf1_r4_diagnostic_runtime as r
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def stop(lane,tick):
                self.assertTrue((root/'00.begin').is_file())
                raise OSError('simulated dispatch interruption')
            with self.assertRaises(OSError):r.execute_prefix(root,stop,None)
            self.assertEqual([x.name for x in root.iterdir()],['00.begin'])
            with self.assertRaises(ValueError):r.execute_prefix(root,stop,None)
            with self.assertRaises(ValueError):r.read_prefix(root,None)
        with self.assertRaises(ValueError):HeldLedger().begin(4,False)

    def contacts(self):
        z=lambda *s:np.zeros(s,np.float32)
        layout=dict(types=np.zeros(96,np.int32),address=np.arange(40,96,4,dtype=np.int32),
                    dim=np.full(14,3,np.int32))
        layout['types'][40:]=6
        contact=dict(geom=np.zeros((10,14,2),np.int32),dist=z(10,14),margin=z(10,14))
        contact['dist'][:,:4]=-1.
        contact['geom'][:,:4]=[(0,1),(2,0),(3,0),(1,2)]
        for k in ('address','dim'):contact[k]=np.tile(layout[k],(10,1))
        physical={'contact_'+k:contact[k].copy() for k in ('geom','dist','margin')}
        tr=dict(efc_type=np.tile(layout['types'],(10,1)),efc_J=z(10,96,35),
                efc_force=z(10,96),qfrc_constraint=z(10,35))
        tr['efc_J'][:,:,7]=1
        tr['efc_force'][:,[0,40,44,48,52,56]]=[1,2,3,4,5,6]
        tr['qfrc_constraint'][:,7]=21
        return tr,physical,contact,layout,dict(floor=0,left_foot=1,right_foot=2)

    def test_same_solve_generalized_force_partition(self):
        from . import lf1_r4_diagnostic_runtime as r
        report=r.contact_attribution(*self.contacts())
        self.assertEqual(report['contact_rows'],56)
        self.assertFalse(report['residual'].any())
        self.assertFalse(report['causal_attribution_verified'])
        for k,v in dict(noncontact=1,left_floor=2,right_floor=3,other_floor=4,self=5,inactive=6).items():
            self.assertTrue(np.all(report['generalized'][k][:,7]==v))

    def test_contact_alias_and_drift_rejection(self):
        from . import lf1_r4_diagnostic_runtime as r
        for i in range(5):
            tr,p,c,l,ids=self.contacts()
            if i==0:c['geom'][0,1,0]=3
            if i==1:c['address'][:,1]=l['address'][1]=40
            if i==2:tr['efc_type'][1,47]=1
            if i==3:c['address'][:,-1]=l['address'][-1]=95
            if i==4:tr['efc_type'][:,0]=l['types'][0]=6
            with self.assertRaises(ValueError):r.contact_attribution(tr,p,c,l,ids)

    def setup_fixture(self):
        _,_,_,layout,_=self.contacts()
        metadata=dict(layout={k:v.tolist() for k,v in layout.items()},
                      damping=np.asarray((0.,)*6+DAMPING,np.float32).tolist(),
                      disableflags=16384,eulerdamp_bit=16384,
                      restored={str(l):dict(dynamic_leaf_identity=True,
                          static_aux_identity_verified=False,axis0_semantics_verified=False,
                          fullstate_restored=False,runtime_authorized=False,
                          template_structure_match=True) for l in (4,5,7)})
        inputs=dict(model=dict(disableflags=16384),
                    reference_leaves={'.efc_type':layout['types']})
        return metadata,inputs

    def test_setup_exact_eulerdamp_enum(self):
        from . import lf1_r4_diagnostic_runtime as r
        metadata,inputs=self.setup_fixture()
        r.inspect_setup(metadata,inputs)
        for bit in (1,8192,32768,True,16384.0):
            metadata['eulerdamp_bit']=bit
            with self.assertRaisesRegex(ValueError,'integrator flags'):r.inspect_setup(metadata,inputs)

    def test_setup_contact_topology_rejection(self):
        from . import lf1_r4_diagnostic_runtime as r
        for key,index,value in (('dim',0,2),('dim',0,True),('address',1,40),
                                ('address',0,-1),('address',13,95),('dim',0,1)):
            metadata,inputs=self.setup_fixture()
            metadata['layout'][key][index]=value
            with self.assertRaises(ValueError):r.inspect_setup(metadata,inputs)
        metadata,inputs=self.setup_fixture()
        metadata['layout']['types'][0]=6
        inputs['reference_leaves']['.efc_type'][0]=6
        with self.assertRaisesRegex(ValueError,'unmapped'):r.inspect_setup(metadata,inputs)

    def test_kernel_carries_integrated_not_endpoint(self):
        from types import SimpleNamespace as N
        from . import lf1_r4_diagnostic_runtime as r
        from .lf1_r4_solver_attribution import FIELDS
        calls=[]
        class State(N):
            def replace(self,**kw):return State(**(vars(self)|kw))
        def f(m,x):calls.append('F');return x
        def e(m,x):calls.append('E');return x.replace(qvel=x.qvel+1)
        def end(x):calls.append('V');return x.replace(qvel=x.qvel+100)
        def scan(body,x,unused,length):
            for _ in range(length):x,y=body(x,None)
            return x,y
        env=N(mjx_model=N(opt=N(cone=0,timestep=.002)),n_substeps=10,lf0_raw_trace=True,
              _lf0_forward_view=end,_lf0_physical_sample=lambda x:{})
        api=dict(env=env,jax=N(jit=lambda f:f,lax=N(scan=scan)),jp=np,forward=N(forward=f,euler=e),
                 support=N(full_m=lambda m,d:d.qM))
        c=N(geom=0,dist=0,includemargin=0,efc_address=0,dim=0)
        state=State(contact=c,qpos=1,qvel=0,qM=0,**{k:0 for k in FIELDS})
        carry,record=r._control_kernel(api)(state,2)
        self.assertEqual(calls,['F','E']*10+['V'])
        self.assertEqual((carry.qvel,record['endpoint_qvel']),(10,110))

    def test_coupled_velocity_decomposition_and_residual(self):
        from . import lf1_r4_diagnostic_runtime as r
        trace,physical,contact,layout,ids=self.contacts()
        forces=r.contact_attribution(trace,physical,contact,layout,ids)
        mass=np.tile(np.eye(35,dtype=np.float32),(10,1,1))
        mass[:,7,8]=mass[:,8,7]=.5
        for key in ('pre_qvel','post_qvel','qfrc_actuator','qfrc_smooth'):
            trace[key]=np.zeros((10,35),np.float32)
        trace['qfrc_actuator'][:,7]=2
        trace['qfrc_smooth'][:,7]=3
        d=np.ones(35,np.float32)
        raw=r.velocity_partition(trace,mass,forces,d,True)
        implicit=r.velocity_partition(trace,mass,forces,d,False)
        self.assertAlmostEqual(raw['delta']['left_floor'][0,8],-.002*2*.5/.75)
        self.assertNotEqual(raw['delta']['left_floor'][0,8],implicit['delta']['left_floor'][0,8])
        self.assertAlmostEqual(raw['residual'][0,8],.002*24*.5/.75)
        self.assertFalse(raw['causal_attribution_verified'])
        self.assertEqual(mass[0,7,7],1.)

    def test_binary_control_to_joint_report(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from . import lf1_r4_diagnostic_runtime as r, qualification_reader
        from .fullstate import leaf_packet
        def flatten(x,path=''):
            if isinstance(x,dict):
                for k,v in x.items():yield from flatten(v,path+"['"+k+"']")
            else:yield path,x
        tree=SimpleNamespace(tree_flatten_with_path=lambda x:(list(flatten(x)),'mock'),keystr=str)
        p,a,lineage=normalized_fixture()
        t,physical,contacts,layout,ids=self.contacts()
        p['trace'].update(t,efc_aref=np.zeros((10,96),np.float32))
        a['physical'].update(physical)
        endpoint={k:v[-1].copy() for k,v in a['physical'].items()}
        record=dict(trace=dict(**a,trace=p['trace'],raw_mass=a['mass'],contact=contacts),
                    start_qpos=p['start_qpos'],start_qvel=p['start_qvel'],target=p['target'],
                    integrated_qpos=p['terminal_qpos'],integrated_qvel=p['terminal_qvel'],
                    endpoint_qpos=lineage['endpoint_qpos'],endpoint_qvel=lineage['endpoint_qvel'],
                    endpoint_physical=endpoint)
        row=dict(lane=4,index=0,extras=dict(lf0_episode=0,lf0_tick=0,lf0_closed=False,
                 lf0_target=p['target'].tolist(),lf0_substeps=dict(trace={k:v.tolist() for k,v in a['physical'].items()}),
                 lf0_physical={k:v.tolist() for k,v in endpoint.items()},lf0_successor_qpos=p['successor_qpos'].tolist(),
                 lf0_successor_qvel=p['successor_qvel'].tolist()))
        data=dict(selected_rows=[row],model=dict(geom_ids=ids,rows=[{}]*29),
                  candidates={4:{'.qpos':p['start_qpos'],'.qvel':p['start_qvel']}})
        meta=dict(layout=layout,damping=(0.,)*6+DAMPING,disableflags=16384,eulerdamp_bit=16384)
        raw=leaf_packet(SimpleNamespace(tree_util=tree),np,record,r.CAP)
        with patch.object(qualification_reader,'replay_physical_sample',return_value=0.) as sample:
            validate,reports=r._validator(data,dict(limits={}),meta)
            with self.assertRaises(ValueError):validate(0,raw+b'x')
            validate(0,raw)
            self.assertEqual(sample.call_count,11)
            self.assertEqual(reports[0]['constraint_residual_max'],0.)
            self.assertTrue(reports[0]['eulerdamp_disabled'])
            self.assertFalse(reports[0]['causal_attribution_verified'])
            r.b.canon(reports)
