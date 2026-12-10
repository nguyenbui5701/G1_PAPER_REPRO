"""Held native data adapters; dependency injection, no dispatch/import at module load."""
from .learning_contract import contact_slip_array, command_hooks, residual_array, rollout_shape, evidence_mode
from .foundation_contract import cells, transition_cases


def zero_load_contact_proof(jp,active,row_ok,rows,residual,row_mean,normal_velocity):
    """R8 separating proof plus a distinct R11 approaching certificate."""
    base=row_ok&jp.all(rows==0,axis=-1)&jp.all(residual>=0,axis=-1)
    valid=active&base[None,:]&jp.isfinite(normal_velocity)&jp.isfinite(row_mean[None,:])
    return (valid&(normal_velocity>=0)&(row_mean[None,:]>=0),
            valid&(normal_velocity<0)&(row_mean[None,:]<0))


def classify_foot_contact(jp,active,total,proof,approach,valid):
    """Per-foot support is positive measured load only, never class 2/4."""
    any_active=jp.any(active,axis=-1)
    all_zero=jp.all(~active|proof|approach,axis=-1)
    zero_class=jp.where(jp.all(~active|proof,axis=-1),2,
                        jp.where(all_zero&jp.any(approach,axis=-1),4,3))
    state=jp.where(~any_active,0,jp.where(total>0,1,zero_class))
    return jp.where(valid,state,3).astype(jp.int32)


def mjx_contact_witness(jax, jp, support, model, data, geom_ids, *, raw_trace=True):
    """Extract flat-foot solver loads and same-point relative velocities.

    Requires data returned by a SAME-STATE forward, not raw post-Euler data.
    Contact slots are static, constraint activity is dist < includemargin
    (pinned MJX 3.2.7). R8 separates support from measurement validity.
    Reset validity retains R0's positive-load requirement on every active foot.
    """
    c=data.contact
    if data.ncon!=c.geom.shape[0] or data.ncon<1:
        raise ValueError('contact slot inventory')
    ids=(geom_ids['left_foot'],geom_ids['right_foot'])
    floor=geom_ids['floor']
    if len(set((*ids,floor)))!=3 or min(*ids,floor)<0 or max(*ids,floor)>=model.ngeom:
        raise ValueError('contact geom binding')
    geom_ok=jp.all((c.geom>=0)&(c.geom<model.ngeom),axis=1)
    g=jp.where(geom_ok[:,None],c.geom,0)
    active_geom=c.dist<c.includemargin
    finite_geom=jp.isfinite(c.dist)&jp.isfinite(c.includemargin)
    mask=jp.stack([((g[:,0]==i)&(g[:,1]==floor))|((g[:,1]==i)&(g[:,0]==floor)) for i in ids])
    active=mask&active_geom[None,:]&geom_ok[None,:]
    addresses=tuple(int(a) for a in c.efc_address)
    dims=tuple(int(a) for a in c.dim)
    if len(addresses)!=data.ncon or len(dims)!=data.ncon:
        raise ValueError('contact address inventory')
    # Static address range/overlap checks: never rely on JAX clamped indexing.
    used=set()
    address_ok=[]
    for a,dim in zip(addresses,dims):
        if dim not in (1,3,4,6): raise ValueError('contact dim')
        n=1 if dim==1 else 2*(dim-1) if int(model.opt.cone)==0 else dim
        ok=0<=a and a+n<=data.efc_force.shape[0]
        if ok:
            if used.intersection(range(a,a+n)): raise ValueError('overlapping contact rows')
            used.update(range(a,a+n))
        address_ok.append(ok)
    if int(model.opt.cone)!=0:
        raise ValueError('LF0 flat pyramidal cone required')
    loads=jp.stack([support.contact_force(model,data,i)[0] if ok else jp.float32(0)
                    for i,ok in enumerate(address_ok)])
    bodies=jp.asarray(model.geom_bodyid)[g]
    # Avoid Jacobian construction on inactive slots with potentially bad geometry.
    def velocity(p,b,valid):
        def yes(args):
            point,body=args
            jac,_=support.jac(model,data,point,body)
            return data.qvel@jac
        return jax.lax.cond(valid,yes,lambda _:jp.zeros(3,dtype=jp.float32),(p,b))
    use=jp.any(active,axis=0)
    v0=jax.vmap(velocity)(c.pos,bodies[:,0],use)
    v1=jax.vmap(velocity)(c.pos,bodies[:,1],use)
    foot_first=jp.stack([g[:,0]==i for i in ids])
    f=jp.where(foot_first[...,None],v0[None,:,:],v1[None,:,:])
    s=jp.where(foot_first[...,None],v1[None,:,:],v0[None,:,:])
    normal=jp.broadcast_to(c.frame[:,0,:],f.shape)
    frame=c.frame.reshape((data.ncon,3,3))
    orthogonal=jp.all(jp.abs(frame@jp.swapaxes(frame,1,2)-jp.eye(3,dtype=jp.float32))<1e-4,axis=(1,2))
    normal_up=jp.where(g[:,0]==floor,frame[:,0,2],-frame[:,0,2])
    complete=(jp.all(~use|(orthogonal&(normal_up>.99)))&jp.all(finite_geom)&jp.all(~active_geom|geom_ok)
              &jp.all(~use|jp.asarray(address_ok))
              &jp.all(~use|jp.all(jp.isfinite(c.pos),axis=1))
              &jp.all(~use|(jp.asarray(dims)==3)))
    load=jp.broadcast_to(loads,active.shape)
    # True endpoint constraint rows, not carried pre-Euler or pre-solver force.
    # For zero multiplier the regularized unilateral residual is J*qacc-aref
    # (R*lambda vanishes). Require finite nonnegative rows and separation
    # independently from the geometric point velocity and pyramid-row mean.
    # No numerical tolerance is enlarged; inconclusive signs fail closed.
    residual=data.efc_J@data.qacc-data.efc_aref
    row_velocity=data.efc_J@data.qvel
    def slot4(a,dim,ok,x):
        return x[a:a+4] if ok and dim==3 else jp.zeros((4,)+x.shape[1:],dtype=x.dtype)
    rows=jp.stack([slot4(a,d,ok,data.efc_force) for a,d,ok in zip(addresses,dims,address_ok)])
    rr=jp.stack([slot4(a,d,ok,residual) for a,d,ok in zip(addresses,dims,address_ok)])
    rv=jp.stack([slot4(a,d,ok,row_velocity) for a,d,ok in zip(addresses,dims,address_ok)])
    oriented=jp.where(foot_first[...,None],-normal,normal)
    separation=jp.sum((f-s)*oriented,axis=-1)
    row_sep=jp.mean(rv,axis=-1)
    typ=jp.asarray(data.efc_type)
    if typ.shape!=data.efc_force.shape:raise ValueError('contact constraint type inventory')
    types=jp.stack([slot4(a,d,ok,typ) for a,d,ok in zip(addresses,dims,address_ok)])
    row_ok=(jp.all(jp.isfinite(rows)&(rows>=0),axis=-1)
            &jp.all(types==6,axis=-1)&jp.all(jp.isfinite(rr)&jp.isfinite(rv),axis=-1))
    proof,approach=zero_load_contact_proof(jp,active,row_ok,rows,rr,row_sep,separation)
    # Preserve original reset gate independently of the dynamics proof.
    slip,reset_valid,by_foot=contact_slip_array(jp,active,load,f,s,normal,complete,per_foot=True)
    dyn_complete=complete&jp.all(~use|row_ok)
    slip,valid,by_foot=contact_slip_array(jp,active,load,f,s,normal,dyn_complete,
                                        per_foot=True,unloaded_ok=proof|approach)
    mass=jp.sum(jp.asarray(model.body_mass))
    gravity=jp.asarray(model.opt.gravity)
    bw=mass*jp.abs(gravity[2])
    gravity_ok=jp.isfinite(bw)&(bw>0)&(gravity[0]==0)&(gravity[1]==0)&(gravity[2]<0)
    valid=valid&gravity_ok
    reset_valid=reset_valid&gravity_ok&jp.all(~use|row_ok)
    load=jp.where(active,load,0)
    total=jp.sum(load,axis=1)
    any_active=jp.any(active,axis=-1)
    # 0 absent, 1 positive load, 2 R8 separating, 3 invalid,
    # 4 certified zero-load with at least one approaching point.
    state=classify_foot_contact(jp,active,total,proof,approach,valid)
    def min_active(x):
        return jp.where(any_active,jp.min(jp.where(active,x,jp.inf),axis=-1),0.)
    w=dict(load_bw=total/jp.where(bw>0,bw,1),slip=slip,slip_by_foot=by_foot,
           min_normal_velocity=min_active(separation),min_row_velocity=min_active(row_sep),
           min_residual=min_active(jp.min(rr,axis=-1)),
           valid=valid,reset_valid=reset_valid,contact_state=state,
           active_count=jp.sum(active,axis=-1,dtype=jp.int32),
           proof_count=jp.sum(proof,axis=-1,dtype=jp.int32),
           approach_count=jp.sum(approach,axis=-1,dtype=jp.int32))
    if raw_trace:
        w.update(active=active,load=load,foot_velocity=f,surface_velocity=s,normal=normal,
                 body_weight=bw,efc_force=data.efc_force,efc_type=typ,efc_address=jp.asarray(addresses,dtype=jp.int32),
                 dim=jp.asarray(dims,dtype=jp.int32),geom=c.geom,dist=c.dist,margin=c.includemargin,
                 frame=frame,point=c.pos,proof=proof,approach_proof=approach,normal_velocity=separation,
                 pyramid_J=jp.stack([slot4(a,d,ok,data.efc_J) for a,d,ok in zip(addresses,dims,address_ok)]),
                 pyramid_aref=jp.stack([slot4(a,d,ok,data.efc_aref) for a,d,ok in zip(addresses,dims,address_ok)]),
                 pyramid_residual=rr,pyramid_velocity=rv,row_mean_velocity=row_sep,qpos=data.qpos,qvel=data.qvel,
                 qacc=data.qacc,ctrl=data.ctrl,time=data.time)
    return w


def physical_sample(jp, model, data, geom_ids, *, raw_trace=False):
    """Same-state endpoint measurements, NOT an all-substep safety gate.

    Pinned MJX fwd_actuation clamps ctrl, then actuator force, then joint
    actuator force. Preserve pre-actuator-clamp demand and applied values.
    No new physical thresholds or hard-failure semantics are selected.
    """
    def excess(x, bounds):
        return jp.maximum(jp.maximum(bounds[:,0]-x,x-bounds[:,1]),0)
    ctrl_range=jp.asarray(model.actuator_ctrlrange)
    ctrl=jp.clip(data.ctrl,ctrl_range[:,0],ctrl_range[:,1])
    bias=jp.asarray(model.actuator_biasprm)
    demand=jp.asarray(model.actuator_gainprm)[:,0]*ctrl+bias[:,0]+bias[:,1]*data.actuator_length+bias[:,2]*data.actuator_velocity
    act_range=jp.asarray(model.actuator_forcerange)
    limited=jp.asarray(model.actuator_forcelimited)
    joint_range=jp.asarray(model.jnt_range)[1:]
    joint_force_range=jp.asarray(model.jnt_actfrcrange)[1:]
    applied=data.qfrc_actuator[6:]
    # Pre-joint clamp torque is not reconstructed if actuator gravity
    # compensation is present. Keep separate from raw actuator demand.
    pre_joint=(data.actuator_moment.T@data.actuator_force)[6:]
    c=data.contact
    g=c.geom
    floor=geom_ids['floor']
    foot_floor=jp.zeros((g.shape[0],),dtype=jp.bool_)
    for foot in (geom_ids['left_foot'],geom_ids['right_foot']):
        foot_floor=foot_floor|(((g[:,0]==floor)&(g[:,1]==foot))|((g[:,1]==floor)&(g[:,0]==foot)))
    active=c.dist<c.includemargin
    result=dict(qpos=data.qpos[7:],qvel=data.qvel[6:],ctrl=data.ctrl,
                ctrl_excess=excess(data.ctrl,ctrl_range),
                joint_excess=excess(data.qpos[7:],joint_range),
                requested_force=demand,actuator_force=data.actuator_force,
                requested_force_excess=jp.where(limited,excess(demand,act_range),0),
                applied_force_excess=jp.where(limited,excess(data.actuator_force,act_range),0),
                joint_applied_force=applied,joint_applied_excess=excess(applied,joint_force_range),
                transmission_force=pre_joint,transmission_force_excess=excess(pre_joint,joint_force_range),
                non_foot_floor_contacts=jp.sum(active&~foot_floor,dtype=jp.int32),
                nonfoot_floor_count=jp.sum(active&~foot_floor&jp.any(g==floor,axis=1),dtype=jp.int32),
                self_contact_count=jp.sum(active&~jp.any(g==floor,axis=1),dtype=jp.int32),
                foot_foot_contact=jp.any(active&(((g[:,0]==geom_ids['left_foot'])&(g[:,1]==geom_ids['right_foot']))|((g[:,1]==geom_ids['left_foot'])&(g[:,0]==geom_ids['right_foot'])))))

    if raw_trace:
        result.update(actuator_length=data.actuator_length,actuator_velocity=data.actuator_velocity,
                      contact_geom=g,contact_dist=c.dist,contact_margin=c.includemargin)
    return result


SUBSTEP_EXCESS_FIELDS=('ctrl_excess','joint_excess','requested_force_excess',
                       'applied_force_excess','joint_applied_excess','transmission_force_excess')


def empty_substep_evidence(jp, sample, *, qualification_only):
    """Reset records zero executed substeps, never ten fabricated observations."""
    result=dict(count=jp.int32(0),finite=jp.array(True),
                maxima={k:jp.zeros_like(sample[k]) for k in SUBSTEP_EXCESS_FIELDS},
                positive_counts={k:jp.zeros_like(sample[k],dtype=jp.int32) for k in SUBSTEP_EXCESS_FIELDS},
                foot_foot_ticks=jp.int32(0),other_contact_ticks=jp.int32(0))
    for key in ('nonfoot_floor','self_contact'):
        if key+'_count' in sample:result[key+'_ticks']=jp.int32(0)
    if qualification_only:
        result['trace']={k:jp.zeros((10,)+v.shape,dtype=v.dtype) for k,v in sample.items()}
    return result


def euler_step_evidence(jax,jp,forward,euler,model,data,target,n_substeps,sample,*,qualification_only):
    """Pinned MJX 3.2.7 Euler step = forward then euler.

    Sample the very same solver state handed to the integrator. No extra
    forward/integration. Only qualification retains the raw substep trace;
    production carries maxima and positive counts. Endpoint forward remains
    a separate observation view. Exact native parity still required.
    """
    if n_substeps!=10:
        raise ValueError('LF0 exact substep count')
    # Template only; its values are never counted as actual substeps.
    template=sample(data)
    empty=empty_substep_evidence(jp,template,qualification_only=False)
    def body(carry,_):
        d,acc=carry
        solved=forward(model,d.replace(ctrl=target))
        row=sample(solved)
        nxt=euler(model,solved)
        finite=jp.all(jp.stack([jp.all(jp.isfinite(v)) for v in row.values()]))
        finite=finite&jp.all(jp.isfinite(nxt.qpos))&jp.all(jp.isfinite(nxt.qvel))
        acc=dict(count=acc['count']+jp.int32(1),finite=acc['finite']&finite,
                 maxima={k:jp.maximum(acc['maxima'][k],row[k]) for k in SUBSTEP_EXCESS_FIELDS},
                 positive_counts={k:acc['positive_counts'][k]+(row[k]>0).astype(jp.int32) for k in SUBSTEP_EXCESS_FIELDS},
                 foot_foot_ticks=acc['foot_foot_ticks']+row['foot_foot_contact'].astype(jp.int32),
                 other_contact_ticks=acc['other_contact_ticks']+(row['non_foot_floor_contacts']>0).astype(jp.int32))
        for key in ('nonfoot_floor','self_contact'):
            if key+'_count' in row:acc[key+'_ticks']=carry[1][key+'_ticks']+(row[key+'_count']>0).astype(jp.int32)
        return (nxt,acc),row if qualification_only else None
    (out,summary),trace=jax.lax.scan(body,(data,empty),None,length=n_substeps)
    if qualification_only:
        summary['trace']=trace
    return out,summary


def post_forward_witness(forward, model, integrated):
    """Separate observation/contact view; never feed changed warmstart to physics."""
    return forward(model,integrated)


def bind_command_and_targets(jax,jp,stage,tier,witness):
    """Actual array binding factory; compiled witness required, no dispatch."""
    if witness.get('compiled_schema_pass') is not True:
        raise ValueError('compiled witness')
    rows=witness['rows']
    if len(rows)!=29: raise ValueError('axis count')
    neutral=jp.asarray(witness['neutral'][7:],dtype=jp.float32)
    lo=jp.asarray([x['control_range'][0] for x in rows],dtype=jp.float32)
    hi=jp.asarray([x['control_range'][1] for x in rows],dtype=jp.float32)
    span=jp.full((29,),.5,dtype=jp.float32)
    assign,advance=command_hooks(jax,jp,cells(stage,tier),transition_cases(stage,tier))
    def targets(action):
        return residual_array(jp,action,neutral,lo,hi,span,span)
    return assign,advance,targets


# R10: typed raw reward evidence, not the physical reward computation.
BINARY_RAW_REWARDS=frozenset(('collision','termination'))


def typed_raw_reward(jp,raw,keys):
    """Scalar float32 witness; only pinned bool indicators may be converted."""
    if not isinstance(raw,dict) or set(raw)!=set(keys):
        raise ValueError('LF0 raw reward inventory')
    result={}
    for name,value in raw.items():
        a=jp.asarray(value)
        if a.shape!=() or (hasattr(value,'dtype') and value.dtype!=a.dtype):
            raise ValueError('LF0 raw reward shape/dtype '+name)
        if a.dtype==jp.bool_ and name in BINARY_RAW_REWARDS:
            a=a.astype(jp.float32)
        elif a.dtype!=jp.float32:
            raise ValueError('LF0 raw reward dtype '+name)
        result[name]=jp.asarray(a,dtype=jp.float32)
    return result


def assert_lifecycle_schema(jax,jp,terminal,successor):
    """Trace-time structure/shape/dtype guard, no physics or value masking.
    Weak scalar typing is left to lax.cond.
    """
    a,ta=jax.tree_util.tree_flatten_with_path(terminal)
    b,tb=jax.tree_util.tree_flatten_with_path(successor)
    if ta!=tb:
        raise ValueError('LF0 fresh reset pytree structure')
    for (path,x),(_,y) in zip(a,b):
        x,y=jp.asarray(x),jp.asarray(y)
        if x.shape!=y.shape or x.dtype!=y.dtype:
            raise ValueError('LF0 fresh reset leaf schema '+jax.tree_util.keystr(path))
    return True


def fresh_boundary(jax,jp,reset,terminal_state,key,episode,closed):
    """One lane: preserve terminal payload separately, fresh complete reset.

    Caller collects reward/done/truncation from terminal_state BEFORE reset,
    retains returned key/episode; use lax.map or bounded batching on target.
    """
    def yes(args):
        state,rng,ep=args
        rng,reset_key=jax.random.split(rng)
        successor=reset(reset_key)
        assert_lifecycle_schema(jax,jp,state,successor)
        return successor,rng,ep+jp.int32(1)
    return jax.lax.cond(closed,yes,lambda args:args,(terminal_state,key,episode))


def bound_class(projected_cls, jax, jp, mj, mjx, support, stage, tier, *, asset_root, base_env_cls, mjx_forward_module, expected_config_sha256, qualification_only=True, raw_trace=False, reset_limits=None):
    """Return subclass of exact projected joystick. No construction here.

    Runtime loader/authority is deliberately absent. Constructor must use the
    pinned flat model and separately approved config. No upstream modification.
    """
    from .model_binding import compiled_witness, compile_flat_model
    from .reset_geometry import align_feasible_reset,geometry_scope,reset_witness,collision_pose_scope
    import numpy as np
    from .source_projection import config_digest
    from .source_inventory import PINS,file_witness
    if (type(expected_config_sha256) is not str or len(expected_config_sha256)!=64
        or any(c not in '0123456789abcdef' for c in expected_config_sha256)):
        raise ValueError('LF0 exact config digest required')
    if file_witness(mjx_forward_module.__file__,PINS['mujoco']['mjx/_src/forward.py'])['status']!='MATCH':
        raise ValueError('LF0 Euler source identity')
    evidence_mode(qualification_only,raw_trace)
    if projected_cls.__mro__[2] is not base_env_cls:
        raise ValueError('unexpected projected base hierarchy')

    class BoundLF0(projected_cls):
        def __init__(self, *, config, config_overrides=None):
            # Skip only the upstream unverified asset-loading constructor.
            base_env_cls.__init__(self, config, config_overrides)
            self.lf0_config_sha256=config_digest(self._config)
            if self.lf0_config_sha256!=expected_config_sha256:
                raise ValueError('LF0 effective config identity')
            if (self._config.restricted_joint_range or self._config.push_config.enable
                or self._config.sim_dt!=.002 or self._config.ctrl_dt!=.02
                or self._config.episode_length!=1000 or self._config.action_repeat!=1):
                raise ValueError('unqualified LF0 config before compile')
            self._mj_model=compile_flat_model(mj,asset_root)
            self._mj_model.vis.global_.offwidth=3840
            self._mj_model.vis.global_.offheight=2160
            self._xml_path='scene_mjx_feetonly_flat_terrain.xml'
            if self._mj_model.opt.integrator!=mj.mjtIntegrator.mjINT_EULER:
                raise ValueError('LF0 requires exact Euler integration')
            self._mjx_model=mjx.put_model(self._mj_model)
            self.lf0_qualification_only=qualification_only
            self.lf0_raw_trace=raw_trace
            self._post_init()

        def _post_init(self):
            super()._post_init()
            if (self.xml_path.split('/')[-1]!='scene_mjx_feetonly_flat_terrain.xml'
                or self._config.push_config.enable or self._config.restricted_joint_range
                or self._config.episode_length!=1000 or self._config.action_repeat!=1
                or self._config.ctrl_dt!=.02 or self._config.sim_dt!=.002):
                raise ValueError('unqualified LF0 config')
            self.lf0_stage,self.lf0_tier=stage,tier
            self.lf0_model_witness=compiled_witness(mj,self.mj_model)
            if reset_limits is not None:
                self.lf0_reset_scope=geometry_scope(mj,np,self.mj_model,self.mjx_model,
                                    self.lf0_model_witness['geom_ids'],reset_limits)
                self.lf0_reset_scope['collision_pose']=collision_pose_scope(mj,np,self.mj_model,self.mjx_model,
                                                            self.lf0_model_witness,reset_limits)
                self.lf0_model_witness['reset_geometry']=self.lf0_reset_scope
            self.lf0_assign,self.lf0_advance,self.lf0_target=bind_command_and_targets(
                jax,jp,stage,tier,self.lf0_model_witness)

        def _lf0_align_reset(self,qpos):
            return align_feasible_reset(jax,jp,mjx_forward_module.smooth.kinematics,self.mjx_model,qpos,
                               self.lf0_reset_scope['ids'],self.lf0_reset_scope['collision_pose'],
                               self.lf0_model_witness['neutral'])

        def _lf0_reset_geometry(self,data,pre,load):
            return reset_witness(jp,self.mjx_model,data,pre,self.lf0_reset_scope,reset_limits,load)

        def _lf0_assign(self,key):
            return self.lf0_assign(key)

        def _lf0_advance(self,info,closed):
            return self.lf0_advance(info,closed)

        def _lf0_targets(self,action):
            return self.lf0_target(action)[0]

        def _lf0_empty_substeps(self,sample):
            return empty_substep_evidence(jp,sample,qualification_only=self.lf0_raw_trace)

        def _lf0_step_evidence(self,data,target):
            return euler_step_evidence(jax,jp,mjx_forward_module.forward,mjx_forward_module.euler,
                                       self.mjx_model,data,target,self.n_substeps,self._lf0_physical_sample,
                                       qualification_only=self.lf0_raw_trace)

        def _lf0_forward_view(self,data):
            return post_forward_witness(mjx.forward,self.mjx_model,data)

        def _lf0_slip_witness(self,data):
            w=mjx_contact_witness(jax,jp,support,self.mjx_model,data,self.lf0_model_witness['geom_ids'],raw_trace=False)
            return w['slip'],w['valid'],w['load_bw'],w['slip_by_foot']

        def _lf0_slip_evidence(self,data):
            w=mjx_contact_witness(jax,jp,support,self.mjx_model,data,self.lf0_model_witness['geom_ids'],raw_trace=self.lf0_raw_trace)
            return w['slip'],w['valid'],w['load_bw'],w['slip_by_foot'],w

        def _lf0_physical_sample(self,data):
            return physical_sample(jp,self.mjx_model,data,self.lf0_model_witness['geom_ids'],raw_trace=self.lf0_raw_trace)

        def _lf0_contact_slip(self,data,contact):
            return self._lf0_slip_witness(data)[0]

        def reset(self,rng,fixture_scale=None):
            # Same projected reset, one forward, identical RNG/distribution.
            state=super().reset(rng,fixture_scale)
            info=dict(state.info)
            detail=info['lf0_contact_detail']
            info['lf0_contact_valid']=detail['reset_valid']
            info['lf0_reward_raw']=typed_raw_reward(jp,info['lf0_reward_raw'],self._config.reward_config.scales.keys())
            return state.replace(info=info)

        def step(self,state,action):
            # The collector must precheck every lane before this pure step.
            state=state.replace(info=dict(state.info),metrics=dict(state.metrics))
            terminal=super().step(state,action)
            info=dict(terminal.info)
            # Upstream already computed actual scaled terms and total reward.
            info['lf0_reward_raw']=typed_raw_reward(jp,info['lf0_reward_raw'],self._config.reward_config.scales.keys())
            return terminal.replace(info=info)

    return BoundLF0


def collector_factory(jax,jp,types,env,lanes=8192,unroll=32, *, qualification_only=False, operation=None, reset_failure=None, contact_failure=None):
    """Held single-device collector: actual source data, no train dispatch.

    Whole-batch host guards before native step, fresh reset on actual closure.
    No claim of VRAM or throughput feasibility. No cached first observation.
    """
    rollout_shape(lanes,unroll,qualification_only=qualification_only)
    evidence_mode(qualification_only,env.lf0_raw_trace)
    if env.lf0_raw_trace and lanes*unroll>512:
        raise ValueError('LF0 proposed raw trace shape bound')
    if env.lf0_qualification_only is not qualification_only:
        raise ValueError('collector/environment evidence mode mismatch')
    steady_table=jp.asarray([(c,c,c) for c in cells(env.lf0_stage,env.lf0_tier)],dtype=jp.int32)
    transition_table=jp.asarray(transition_cases(env.lf0_stage,env.lf0_tier),dtype=jp.int32)
    reset=jax.jit(jax.vmap(env.reset))
    step=jax.jit(jax.vmap(env.step))
    targets=jax.jit(jax.vmap(env.lf0_target))

    def finite(tree):
        return all(bool(jp.all(jp.isfinite(x))) for x in jax.tree_util.tree_leaves(tree)
                   if hasattr(x,'dtype') and jp.issubdtype(x.dtype,jp.inexact))

    def command_expected(assignment):
        plan=assignment['plan']
        tick=assignment['tick']
        a,b,c=plan[:,0],plan[:,1],plan[:,2]
        first=jp.clip(tick-99,0,25)[:,None]
        second=jp.clip(tick-299,0,25)[:,None]
        num=jp.where((tick<300)[:,None],(25-first)*a+first*b,(25-second)*b+second*c)
        return num.astype(jp.float32)/jp.float32(25000)

    def obs_ok(state):
        assignment=state.info['lf0_assignment']
        kind,slot,tick=assignment['kind'],assignment['slot'],assignment['tick']
        s=steady_table[jp.clip(slot,0,steady_table.shape[0]-1)]
        t=transition_table[jp.clip(slot,0,transition_table.shape[0]-1)]
        expected_plan=jp.where((kind==0)[:,None,None],s,t)
        count=jp.where(kind==0,steady_table.shape[0],transition_table.shape[0])
        plan_ok=((kind==0)|(kind==1))&(slot>=0)&(slot<count)&(tick>=0)&(tick<500)
        plan_ok=plan_ok&jp.all(assignment['plan']==expected_plan,axis=(1,2))
        expected=command_expected(assignment)
        return (plan_ok&jp.all(jp.abs(state.info['command']-expected)<=1e-7,axis=-1)
                &jp.all(state.obs['state'][:,9:12]==state.info['command'],axis=-1)
                &jp.all(state.obs['privileged_state'][:,9:12]==state.info['command'],axis=-1))

    def reset_ok(state):
        q=state.data.qpos
        return (jp.all(q[:,7:]>=jp.asarray([r['joint_range'][0] for r in env.lf0_model_witness['rows']]),axis=-1)
                &jp.all(q[:,7:]<=jp.asarray([r['joint_range'][1] for r in env.lf0_model_witness['rows']]),axis=-1)
                &jp.all(q[:,7:]>=jp.asarray([r['control_range'][0] for r in env.lf0_model_witness['rows']]),axis=-1)
                &jp.all(q[:,7:]<=jp.asarray([r['control_range'][1] for r in env.lf0_model_witness['rows']]),axis=-1)
                &jp.all(state.data.ctrl==q[:,7:],axis=-1)
                &jp.all(state.info['motor_targets']==state.data.ctrl,axis=-1)
                &jp.all(state.info['last_act']==0,axis=-1)
                &(state.info['lf0_substeps']['count']==0)
                &state.info['lf0_contact_valid']
                &state.info['lf0_reset_geometry']['valid']
                &jp.all(state.data.qvel==0,axis=-1)
                &(state.info['lf0_assignment']['tick']==0)&(state.info['step']==0)&obs_ok(state))

    def init(key):
        key,kr,kk=jax.random.split(key,3)
        if operation is not None: operation('reset',lanes,'begin')
        state=reset(jax.random.split(kr,lanes))
        if operation is not None:
            jax.block_until_ready(state)
            operation('reset',lanes,'end')
        valid=reset_ok(state)
        if not finite(state) or not bool(jp.all(valid)):
            if reset_failure is not None:
                reset_failure('initial',-1,state,jp.ones(lanes,dtype=jp.bool_),valid)
            raise ValueError('invalid initial reset')
        return dict(state=state,reset_keys=jax.random.split(kk,lanes),episodes=jp.zeros(lanes,jp.int32))

    def reset_closed(state,keys,episodes,closed):
        def one(args):
            s,k,e,d=args
            return fresh_boundary(jax,jp,env.reset,s,k,e,d)
        return jax.lax.map(one,(state,keys,episodes,closed))
    reset_closed=jax.jit(reset_closed)

    def collect(carry,policy,key):
        state,keys,episodes=carry['state'],carry['reset_keys'],carry['episodes']
        samples=[]
        witnesses=[]
        for tick in range(unroll):
            key,draw=jax.random.split(key)
            if 'lf0_fixture_terminal' in state.info and bool(jp.any(state.info['lf0_fixture_terminal'])):
                raise ValueError('injected terminal in natural rollout')
            if not finite(state) or not bool(jp.all(obs_ok(state))):
                raise ValueError('stale pre observation')
            action,extras=policy(state.obs,draw)
            requested,valid=targets(action)
            if not bool(jp.all(valid)) or not finite(extras):
                raise ValueError('invalid action before native')
            before=state.info['command']
            if operation is not None: operation('control',lanes,'begin')
            terminal=step(state,action)
            if operation is not None:
                jax.block_until_ready(terminal)
                operation('control',lanes,'end')
            timeout=(terminal.info['step']>=1000)&(terminal.done==0)
            closed=(terminal.done!=0)|timeout
            predicates=dict(contact=terminal.info['lf0_contact_valid'],
                substep_count=terminal.info['lf0_substeps']['count']==10,
                substep_finite=terminal.info['lf0_substeps']['finite'],
                command=jp.all(terminal.info['lf0_used_command']==before,axis=-1),
                ctrl=jp.all(terminal.data.ctrl==requested,axis=-1),
                motor_targets=jp.all(terminal.info['motor_targets']==requested,axis=-1),
                no_push=jp.all(terminal.info['push']==0,axis=-1),observation=obs_ok(terminal))
            witness=jp.all(jp.stack(tuple(predicates.values())),axis=0)
            if not finite(terminal) or not bool(jp.all(witness)):
                if contact_failure is not None:contact_failure(tick,terminal,witness,state,action,requested,predicates)
                raise ValueError('invalid native witness before SGD')
            witnesses.append(witness)
            # Preserve true terminal obs/reward and mask; never give reset as recovery.
            samples.append(types.Transition(observation=state.obs,action=action,
                         reward=terminal.reward,discount=(~closed).astype(jp.float32),
                         next_observation=terminal.obs,
                         extras={'policy_extras':extras,'state_extras':{'truncation':timeout.astype(jp.float32),
                                  'lf0_command':before,'lf0_kind':state.info['lf0_assignment']['kind'],
                                  'lf0_slot':state.info['lf0_assignment']['slot'],
                                  'lf0_episode':episodes,'lf0_tick':state.info['lf0_assignment']['tick'],
                                  'lf0_load_bw':terminal.info['lf0_load_bw'],
                                  'lf0_contact_state':terminal.info['lf0_contact_detail']['contact_state'],
                                  'lf0_contact_active_count':terminal.info['lf0_contact_detail']['active_count'],
                                  'lf0_contact_proof_count':terminal.info['lf0_contact_detail']['proof_count'],
                                  'lf0_contact_approach_count':terminal.info['lf0_contact_detail']['approach_count'],
                                  'lf0_slip_by_foot':terminal.info['lf0_slip_by_foot'],
                                  'lf0_target':requested,'lf0_valid':witness,
                                  'lf0_physical':terminal.info['lf0_physical'],
                                  'lf0_substeps':terminal.info['lf0_substeps'],
                                  'lf0_phase_before':state.info['phase'],'lf0_phase_after':terminal.info['phase'],
                                  'lf0_next_command':terminal.info['command'],
                                  'lf0_closed':closed,'lf0_terminal':terminal.done!=0,
                                  'lf0_reward_scaled_terms':{k:v for k,v in terminal.metrics.items() if k.startswith('reward/')}}}))
            expected_episodes=episodes+closed.astype(jp.int32)
            if bool(jp.any(closed)):
                nclosed=int(jp.sum(closed))
                if operation is not None: operation('reset',nclosed,'begin')
                state,keys,episodes=reset_closed(terminal,keys,episodes,closed)
                if operation is not None:
                    jax.block_until_ready(state)
                    operation('reset',nclosed,'end')
                valid=reset_ok(state)
                if not finite(state) or not bool(jp.all(~closed|valid)):
                    if reset_failure is not None:
                        reset_failure('fresh',tick,state,closed,valid)
                    raise ValueError('invalid fresh reset')
            else:
                state=terminal
            if not bool(jp.all(episodes==expected_episodes)):
                raise ValueError('episode counter continuity')
            # Terminal obs is not the reset successor. Record both explicitly.
            successor=samples[-1].extras['state_extras']
            successor['lf0_successor_episode']=episodes
            successor['lf0_successor_tick']=state.info['lf0_assignment']['tick']
            successor['lf0_successor_command']=state.info['command']
            geom=state.info['lf0_reset_geometry']
            successor['lf0_reset_clearance']=jp.min(geom['after_clearance'],axis=-1)
            successor['lf0_reset_load']=jp.sum(geom['load_bw'],axis=-1)
            successor['lf0_reset_valid']=geom['valid']
            successor['lf0_reset_sampled_base_twist']=geom['sampled_qvel'][...,:6]
            successor['lf0_reset_sampled_joint_max']=jp.max(jp.abs(geom['sampled_qvel'][...,6:]),axis=-1)
            successor['lf0_reset_max_abs_qvel']=jp.max(jp.abs(state.data.qvel),axis=-1)
            if 'pose_qpos' in geom:
                # All actual fresh resets retain sampled/effective joints and certificate.
                successor['lf0_reset_sampled_joints']=geom['sampled_qpos'][...,7:]
                successor['lf0_reset_effective_joints']=geom['pose_qpos'][...,7:]
                successor['lf0_reset_pose_index']=geom['pose_index']
                successor['lf0_reset_pose_gaps']=geom['pose_actual_gaps']
                if 'pose_actual_support_margin' in geom:
                    successor['lf0_reset_support_margin']=geom['pose_actual_support_margin']
            if env.lf0_raw_trace:
                if 'pose_qpos' in geom:
                    successor['lf0_reset_pose_witness']=geom
                    successor['lf0_successor_qpos']=state.data.qpos
                    successor['lf0_successor_qvel']=state.data.qvel
                successor['lf0_successor_observation']=state.obs
                if 'lf0_contact_detail' in terminal.info:
                    successor['lf0_contact_detail']=terminal.info['lf0_contact_detail']
                    successor['lf0_reward_raw']=terminal.info['lf0_reward_raw']
        data=jax.tree_util.tree_map(lambda *xs:jp.stack(xs,axis=1),*samples)
        return dict(state=state,reset_keys=keys,episodes=episodes),data,jp.stack(witnesses,axis=1)

    return init,collect


def paired_euler_states(jax,jp,mjx_step,forward,euler,model,start,target,sample):
    """N2 held primitive: two paths from ONE immutable full data pytree.

    20 integrations, 22 logical forwards total. No reset or CPU calls.
    Caller must bind pinned function origins and separate runtime authority.
    Return both actual trees; never infer parity from producer labels.
    """
    if target.shape!=(29,) or target.dtype!=jp.float32:
        raise ValueError('N2 target schema')
    if not bool(jp.all(jp.isfinite(target))):
        raise ValueError('N2 target finite')
    bounds=jp.asarray(model.actuator_ctrlrange)
    if not bool(jp.all((target>=bounds[:,0])&(target<=bounds[:,1]))):
        raise ValueError('N2 target range')
    # Independent pinned mjx.step reference in the same scan context as the
    # instrumented path. No leaf masking or normalization; R4 eager/scan
    # discrepancy remains historical evidence, not a proven parity result.
    # Canonicalize only the known static constraint-type metadata at the
    # common INPUT boundary. Some scan implementations forward an unused
    # NumPy leaf without canonicalizing it. Preserve the archived start and
    # reject any lossy conversion before either integration path.
    import numpy as np
    source_type=np.asarray(start.efc_type)
    if (source_type.dtype not in (np.dtype('int32'),np.dtype('int64'))
            or source_type.ndim!=1 or not np.array_equal(source_type,source_type.astype(np.int32))):
        raise ValueError('N2 constraint metadata boundary')
    start=start.replace(efc_type=jp.asarray(source_type,dtype=jp.int32))
    def reference_body(d,_):
        return mjx_step(model,d.replace(ctrl=target)),None
    original,_=jax.lax.scan(reference_body,start,None,length=10)
    measured,trace=euler_step_evidence(jax,jp,forward,euler,model,start,target,10,
                                       sample,qualification_only=True)
    view=jax.jit(lambda d:forward(model,d))
    return dict(original=original,instrumented=measured,
                original_view=view(original),
                instrumented_view=view(measured),substeps=trace)
