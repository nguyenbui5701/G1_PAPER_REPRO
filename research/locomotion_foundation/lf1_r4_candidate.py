"""Held LF1 R4 component candidates; no native, optimizer or production path."""
from dataclasses import replace
import math

SIZES=(103,512,256,64,58)
ROW_BLOCK=2048
WP5_SHARD=64  # Physical evidence stays bounded independently of the policy batch.
WP5_R5_SEARCH_RULE='CONSTRAINT_PIECEWISE_QUADRATIC_V1'
WP5_R5_PRECISION_RULE='SPLIT26_27_COMPENSATED_DERIVATIVE_V1'
WP5_M1_SCAN_CONTRACT=dict(rule='WP5_M1_GUARDED_SCAN_1',shard_lanes=WP5_SHARD,substeps=10)
SCHEMA='LF1_R4_C1_CONDITIONAL_1'

def need(ok,msg):
    if not ok: raise ValueError(msg)

def actor_apply(jax,jp):
    """Scoped FP64 arithmetic, FP32 layer outputs; no config mutation.
    Caller must scope x64 across tracing AND execution, including outer JIT.
    """
    def f32(x,shape):
        need(x.dtype==jp.float32 and x.shape==shape,'R4 FP32 schema')
    def wide(x):
        y=x.astype(jp.float64)
        need(y.dtype==jp.float64,'R4 FP64 unavailable')
        return y
    def apply(normalizer,params,obs):
        need(jax.config.x64_enabled,'R4 scoped x64 required')
        x=obs['state']
        need(x.dtype==jp.float32 and x.ndim>=1 and x.shape[-1]==103 and x.size>0,'R4 input')
        m=normalizer.mean['state'];s=normalizer.std['state']
        f32(m,(103,));f32(s,(103,))
        need(set(params)=={'params'} and set(params['params'])=={'hidden_'+str(i) for i in range(4)},'R4 params')
        x=((wide(x)-wide(m))/wide(s)).astype(jp.float32)
        layers=[]
        for i,(n,k) in enumerate(zip(SIZES,SIZES[1:])):
            p=params['params']['hidden_'+str(i)]
            need(set(p)=={'kernel','bias'},'R4 layer')
            f32(p['kernel'],(n,k));f32(p['bias'],(k,))
            layers.append((wide(p['kernel']),wide(p['bias'])))
        def run(y):
            for i,(w,b) in enumerate(layers):
                y=(jp.matmul(wide(y),w,precision=jax.lax.Precision.HIGHEST)+b).astype(jp.float32)
                if i!=3:
                    v=wide(y);y=(v*jp.exp(-jax.nn.softplus(-v))).astype(jp.float32)
            return y
        flat=x.reshape((-1,103));rows=flat.shape[0]
        if rows<=ROW_BLOCK:out=run(flat)
        else:
            pad=(-rows)%ROW_BLOCK
            chunks=jp.pad(flat,((0,pad),(0,0))).reshape((-1,ROW_BLOCK,103))
            out=jax.lax.map(jax.checkpoint(run),chunks).reshape((-1,58))[:rows]
        f32(out,(rows,58))
        return out.reshape(x.shape[:-1]+(58,))
    compiled=jax.jit(apply)
    def guarded(*args):
        need(jax.config.x64_enabled,'R4 scoped x64 required')
        return compiled(*args)
    return guarded

def bind_candidate_network(jax,jp,network,*,wp4_sampling=False):
    """Held candidate; optional exact FP32 sampling inside scoped FP64 physics.

    Keep the pinned density arithmetic, distribution and entropy objective.
    Only the default dtype of the normal draw is made explicit for WP4.
    """
    from .behavior_numerics import StableDensity
    need(jax.config.x64_enabled and type(wp4_sampling) is bool,'R4 scope')
    density=network.parametric_action_distribution
    need(type(density) is StableDensity,'R4 requires exact production StableDensity')
    if wp4_sampling:
        import ast,copy,hashlib,inspect,textwrap
        from pathlib import Path
        from types import MethodType
        base=density._base
        module=inspect.getmodule(type(base))
        raw=Path(module.__file__).read_bytes()
        need(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
             =='971a4a9abd0a9145eecec387a203ab7be8261a98','WP4 pinned Brax distribution')
        source=raw.decode('utf-8')
        nodes=ast.parse(source).body
        normal=[n for n in nodes if isinstance(n,ast.ClassDef) and n.name=='NormalDistribution']
        tanh=[n for n in nodes if isinstance(n,ast.ClassDef) and n.name=='NormalTanhDistribution']
        need(len(normal)==len(tanh)==1 and type(base) is module.NormalTanhDistribution,
             'WP4 distribution class identity')
        text=ast.get_source_segment(source,normal[0])
        old='jax.random.normal(seed, shape=self.loc.shape)'
        need(text.count(old)==1,'WP4 normal sampling anchor')
        text=text.replace(old,'jax.random.normal(seed, shape=self.loc.shape, dtype=self.loc.dtype)')
        scope=dict(vars(module))
        exec(compile(text,'<WP4 pinned normal FP32 draw>','exec'),scope)
        methods=[n for n in tanh[0].body if isinstance(n,ast.FunctionDef) and n.name=='create_dist']
        need(len(methods)==1 and not methods[0].decorator_list,'WP4 create_dist anchor')
        text=textwrap.dedent(ast.get_source_segment(source,methods[0]))
        exec(compile(text,'<WP4 pinned create_dist>','exec'),scope)
        base=copy.copy(base)
        base.create_dist=MethodType(scope['create_dist'],base)
        density=StableDensity(jax,jp,base)
        density._wp4_fp32_sampling=True
    return replace(network,policy_network=replace(network.policy_network,apply=actor_apply(jax,jp)),
                   parametric_action_distribution=density)

def density_reference(np,raw,logits):
    z=np.asarray(raw,np.float64);p=np.asarray(logits,np.float64)
    need(z.shape[-1:]==(29,) and p.shape==z.shape[:-1]+(58,) and np.isfinite(z).all() and np.isfinite(p).all(),'R4 density input')
    mu,s=np.split(p,2,axis=-1);sigma=np.logaddexp(0.,s)+.001
    result=(-.5*((z-mu)/sigma)**2-.5*math.log(2*math.pi)-np.log(sigma)-2*(math.log(2)-z-np.logaddexp(0.,-2*z))).sum(axis=-1)
    need(np.isfinite(result).all(),'R4 density nonfinite')
    return result

def model_arrays(np,model,*,device_bounds=False):
    need(type(device_bounds) is bool,'R4 device bounds scope')
    need(model.get('compiled_schema_pass') is True and len(model['rows'])==29 and len(model['neutral'])==36 and float(model['timestep'])==.002,'R4 model')
    n=np.asarray(model['neutral'][7:],np.float64);g=[];j=[];c=[];f=[]
    for i,r in enumerate(model['rows']):
        k=float(r['gain'][0])
        need((r['joint'],r['actuator'],r['qpos'],r['dof'])==(i+1,i,i+7,i+6) and tuple(r['gear'])==(1.,0.,0.,0.,0.,0.)
             and tuple(r['gain'])==(k,)+(0.,)*9 and k>0 and tuple(r['bias'])==(0.,-k)+(0.,)*8 and type(r['actuator_force_limited']) is bool,'R4 transmission')
        g.append(k);j.append(r['joint_range']);c.append(r['control_range'])
        lo,hi=r['joint_force_range']
        if r['actuator_force_limited']:
            a,b=r['actuator_force_range'];lo=max(lo,a);hi=min(hi,b)
        f.append((lo,hi))
    g,j,c,f=map(lambda a:np.asarray(a,np.float64),(g,j,c,f))
    if device_bounds:
        # R15 compiled device representation, independently bound by model_copy.
        n,g,j,c,f=(x.astype(np.float32).astype(np.float64) for x in (n,g,j,c,f))
    need(all(np.isfinite(x).all() for x in (n,g,j,c,f)) and all(x.shape==(29,2) and np.all(x[:,0]<x[:,1]) for x in (j,c,f)) and np.all(f[:,0]<0) and np.all(f[:,1]>0),'R4 bounds')
    lo=np.maximum(np.maximum(j[:,0],c[:,0]),n-.5);hi=np.minimum(np.minimum(j[:,1],c[:,1]),n+.5)
    need(np.all(lo<=hi),'R4 static interval')
    return n,g,j,c,f,lo,hi

def projection_inputs(np,action,q,v,reach_lo,reach_hi,*,archived_target=False):
    need(type(archived_target) is bool,'R4 projection source scope')
    a=np.asarray(action);q,v,l,h=(np.asarray(x,np.float64) for x in (q,v,reach_lo,reach_hi))
    need(a.dtype==np.float32 and a.shape[-1:]==(29,) and a.size>0 and np.isfinite(a).all() and (archived_target or np.all(abs(a)<=1)) and all(x.shape==a.shape and np.isfinite(x).all() for x in (q,v,l,h)) and np.all(l<=q) and np.all(q<=h),'R4 projection input')
    return a,q,v,l,h

def _target_interval(xp,g,f,slo,shi,x,y,guard):
    lo=xp.maximum(slo,y+(f[:,0]+guard)/g)
    hi=xp.minimum(shi,x+(f[:,1]-guard)/g)
    l=lo.astype(xp.float32);h=hi.astype(xp.float32)
    # CUDA R2 returned round-to-nearest on all retained operands. Preserve
    # the actual narrowing before widening for directed interval rounding.
    # No bound/tolerance change; the strict demand gate still decides.
    if xp.__name__=='jax.numpy':
        from jax import lax
        l,h=lax.optimization_barrier((l,h))
    l=xp.where(l.astype(xp.float64)<lo,xp.nextafter(l,xp.float32(xp.inf)),l)
    h=xp.where(h.astype(xp.float64)>hi,xp.nextafter(h,xp.float32(-xp.inf)),h)
    return l,h,lo<=hi

def _force_rounding_bound(xp,g,slo,shi,x,y):
    unit=2.**-24
    magnitude=xp.maximum(abs(slo),abs(shi))+xp.maximum(abs(x),abs(y))
    return xp.nextafter((4*unit/(1-4*unit))*g*magnitude+
                        4*float(xp.finfo(xp.float32).tiny),xp.inf)

def _force_feasible(g,f,applied,lo,hi,guard):
    value=applied.astype(guard.dtype)
    return ((g*(value-hi)-guard>=f[:,0]) & (g*(value-lo)+guard<=f[:,1]))


def _wp5_scan_interval(xp,g,joint,force,slo,shi,x,y):
    """Canonical scan arithmetic; per-joint operands stay on device."""
    guard=_force_rounding_bound(xp,g,slo,shi,x,y)
    lo,hi,ordered=_target_interval(xp,g,force,slo,shi,x,y,guard)
    valid=ordered&(lo<=hi)&(x>=joint[:,0])&(y<=joint[:,1])
    finite=xp.isfinite(lo)&xp.isfinite(hi)&xp.isfinite(guard)
    return lo,hi,guard,valid,finite


def _wp5_scan_point(xp,g,joint,force,slo,shi,q,requested):
    """Same decision as the original scan; detailed operands for point-only comparison.

    No dynamics or solver, no tolerance or target-policy change.
    Callers in the native scan consume only target and valid.
    """
    q=q.astype(xp.float64)
    lo,hi,guard,interval,finite=_wp5_scan_interval(xp,g,joint,force,slo,shi,q,q)
    target=xp.clip(requested,lo,hi)
    demand=_force_feasible(g,force,target,q,q,guard)
    request_finite=xp.isfinite(requested)
    valid=xp.all(interval&finite,axis=-1)&xp.all(request_finite&demand,axis=-1)
    return dict(target=target,valid=valid,lower=lo,upper=hi,guard=guard,
                interval=interval,finite=finite,demand=demand,request_finite=request_finite)

def _wp5_point_joint_risk(xp,joints,q,v,*,horizon=3./256.,acceleration=None,reserve=0.):
    """Scoped predictive warning, not a certified braking or invariant set.

    Default is the historical constant-velocity point rule. At a fully
    accepted pilot boundary, V2 also checks a one-substep acceleration
    forecast in both directions and an inward reserve. It does not widen
    joint/target limits or assume acceleration persists for a full control.
    """
    need(horizon in (3./256.,.02),'WP5 joint risk horizon')
    need((acceleration is None and reserve==0.) or
         (acceleration is not None and acceleration.shape==q.shape and
          horizon==.02 and reserve==.001),'WP5 joint risk acceleration scope')
    q,v=q.astype(xp.float64),v.astype(xp.float64)
    distance=xp.where(v<0,q-joints[:,0],joints[:,1]-q)
    if acceleration is None:
        return distance,(v!=0)&(distance<abs(v)*horizon)
    a=acceleration.astype(xp.float64)
    # Exact FP32 physics timestep promoted to FP64, as in the Euler gate.
    dt=0.0020000000949949026
    # The maximum of actual and one-step projected outward speed is a
    # warning heuristic. Opposite-direction motion is checked separately.
    next_v=v+dt*a
    lower_speed=xp.maximum(xp.maximum(-v,-next_v),0.)
    upper_speed=xp.maximum(xp.maximum(v,next_v),0.)
    lower=(lower_speed>0.)&(q-joints[:,0]<reserve+horizon*lower_speed)
    upper=(upper_speed>0.)&(joints[:,1]-q<reserve+horizon*upper_speed)
    return distance,lower|upper


def _wp5_c2_response(np,mass,jacobian,weight,gain):
    rows=jacobian.astype(np.float64)
    return np.linalg.solve(mass+(rows.T*weight)@rows,np.eye(35,dtype=np.float64)[:,6:]*gain)[6:]


def wp5_c2_braking_point(np,model,q,v,point,prior,*,allowed=None,multi_joint=False):
    """First target at a new substep, using the preceding accepted tangent."""
    need(type(multi_joint) is bool,'WP5 multi-joint proposal scope')
    _,gain,joints,_,forces,slo,shi=model_arrays(np,model,device_bounds=True)
    distance,risk=_wp5_point_joint_risk(np,joints,q,v)
    if allowed is not None:risk&=allowed[:,None]
    target=point['applied'].copy()
    trace=prior['trace'];ex=prior['solver']['exit']
    for lane in np.flatnonzero(risk.any(axis=1)):
        ids=np.flatnonzero(risk[lane])
        order=ids[np.argsort(distance[lane,ids]/abs(v[lane,ids]),kind='stable')]
        response=_wp5_c2_response(np,prior['mass'][lane],trace['efc_J'][lane],
                                  ex['efc_D'][lane]*ex['active'][lane],gain)
        previous=trace['ctrl'][lane].astype(np.float64)
        lower,upper=(point[k][lane].astype(np.float64) for k in ('lower','upper'))
        original=target[lane].copy()
        changed=False
        if multi_joint and len(order)>1:
            signs=np.where(v[lane,order]<0,1.,-1.)
            axes=signs[:,None]*response[order]
            initial_acc=signs*trace['qacc'][lane,order+6]
            required_all=np.array([float(v[lane,k])**2/(2.*float(distance[lane,k]))
                                   if distance[lane,k]>0 else np.inf for k in order])
            need(np.isfinite(axes).all() and np.isfinite(initial_acc).all(),'WP5 multi-joint tangent')
        for j in (order if multi_joint else order[:1]):
            direction=1. if v[lane,j]<0 else -1.
            axis=direction*response[j]
            need(np.isfinite(axis).all(),'WP5 early joint contact response')
            baseline=target[lane].astype(np.float64)
            initial=direction*trace['qacc'][lane,j+6]+axis@(baseline-previous)
            required=float(v[lane,j])**2/(2.*distance[lane,j]) if distance[lane,j]>0 else np.inf
            deficit=required-initial
            if deficit<=0:continue
            endpoint=np.where(axis>0,upper,np.where(axis<0,lower,baseline))
            scale=float(np.max(np.abs(axis)))
            if scale==0:continue
            if axis@(endpoint-baseline)<=deficit:
                candidate=endpoint.astype(np.float32)
            else:
                ray=axis/scale
                moving=ray!=0
                left,right=0.,float(np.max((endpoint-baseline)[moving]/ray[moving]))
                for _ in range(32):
                    mid=(left+right)*.5
                    if axis@(np.clip(baseline+mid*ray,lower,upper)-baseline)>=deficit:right=mid
                    else:left=mid
                candidate=np.clip(baseline+right*ray,lower,upper).astype(np.float32)
            if multi_joint and len(order)>1 and changed:
                before=initial_acc+axes@(baseline-previous)
                after=initial_acc+axes@(candidate.astype(np.float64)-previous)
                if np.any(after<np.minimum(before,required_all)):continue
            target[lane]=candidate
            changed=True
        if allowed is not None and changed:
            # Cross-control proposals can put other joints near their force
            # limits. Forecast a tighter box with the same prior tangent.
            dt=float(np.float32(model['timestep']))
            acc=trace['qacc'][lane,6:]+response@(target[lane].astype(np.float64)-previous)
            _,_,(x,y)=_euler_enclosure(np,dt,q[lane],v[lane],acc)
            guard=_force_rounding_bound(np,gain,slo,shi,x,y)
            lo,hi,ordered=_target_interval(np,gain,forces,slo,shi,x,y,guard)
            if multi_joint:
                # The prior-tangent force forecast must not open the actual
                # current point interval checked by the scan handoff.
                lo=np.maximum(lo,point['lower'][lane])
                hi=np.minimum(hi,point['upper'][lane])
            valid=ordered&(lo<=hi)&np.isfinite(lo)&np.isfinite(hi)
            target[lane]=np.where(valid,np.clip(target[lane],lo,hi),target[lane])
        if multi_joint and len(order)>1 and changed:
            before=initial_acc+axes@(original.astype(np.float64)-previous)
            after=initial_acc+axes@(target[lane].astype(np.float64)-previous)
            if np.any(after<np.minimum(before,required_all)):
                target[lane]=original
    return target


def project_c1(np,model,action,q,v,reach_lo,reach_hi,*,archived_target=False,motion_bounds=None,point_feedback=False,proposal_outside_joint=False):
    """Conditional constant target; no certified reachability or dispatch.

    archived_target is an offline evidence route: the input is the exact
    stored FP32 target, not a sampled action or an inferred inverse action.
    Use R15 device-typed coefficients and force rounding guard on every
    archived-target route. Historical action
    mapping and its existing callers are unchanged.
    """
    dynamic=motion_bounds is not None
    need(type(point_feedback) is bool and (not point_feedback or
         (archived_target and reach_lo is None and reach_hi is None)),
         'R4 point feedback scope')
    need(not dynamic or (archived_target and reach_lo is None and reach_hi is None
         and type(motion_bounds) is tuple and len(motion_bounds)==4),'R4 conditional motion scope')
    typed=archived_target
    if point_feedback and not dynamic:reach_lo=reach_hi=q
    n,g,j,c,f,slo,shi=model_arrays(np,model,device_bounds=archived_target)
    if typed:need(model.get('actuator_gravity_compensation') is False,'R4 dynamic transmission scope')
    if dynamic:
        motion=conditional_motion_envelope(np,q,v,*motion_bounds,horizon=1 if point_feedback else 10)
        reach_lo,reach_hi=motion['reach_lo'],motion['reach_hi']
    a,q,v,x,y=projection_inputs(np,action,q,v,reach_lo,reach_hi,archived_target=archived_target)
    if typed and not proposal_outside_joint:
        need(np.all(x>=j[:,0]) and np.all(y<=j[:,1]),'R4 conditional joint hull outside')
    if archived_target:
        req=a.copy()
    else:
        center=n.astype(np.float32);ctrl=c.astype(np.float32);w=abs(a)
        req=(np.float32(1)-w)*center+w*np.where(a>=0,np.minimum(ctrl[:,1],center+np.float32(.5)),np.maximum(ctrl[:,0],center-np.float32(.5)))
    # Conditional bound on PD arithmetic in FP32 or wider: at most four
    # roundings along either term (q representation, products, sum). This
    # shrinks the target set; it is not a force-limit or tolerance change.
    if typed:
        need(np.all(g*(np.maximum(abs(slo),abs(shi))+np.maximum(abs(x),abs(y)))
                    <float(np.finfo(np.float32).max)/4),'R4 typed force overflow scope')
        guard=_force_rounding_bound(np,g,slo,shi,x,y)
        need(np.isfinite(guard).all(),'R4 conditional force arithmetic')
    else:guard=0.
    l,h,ordered=_target_interval(np,g,f,slo,shi,x,y,guard)
    need(np.all(ordered),'R4 empty interval')
    need(np.isfinite(l).all() and np.isfinite(h).all() and np.all(l<=h),'R4 FP32 interval')
    u=np.minimum(np.maximum(req,l),h)
    if archived_target:
        # No tolerance waiver at either end of the assumed position box.
        need(np.all(_force_feasible(g,f,u,x,y,guard)),'R4 typed analytic demand')
    result=dict(schema=SCHEMA,requested=req,applied=u,lower=l,upper=h,correction=u.astype(np.float64)-req,
                neutral_conflict=(n<l)|(n>h),initial_outside=(q<j[:,0])|(q>j[:,1]),
                outward_risk=(q+.02*v<j[:,0])|(q+.02*v>j[:,1]),
                reach_within_joint=(x>=j[:,0])&(y<=j[:,1]),reachability_certified=False,runtime_authorized=False)
    if typed:result['force_rounding_bound']=guard
    if dynamic:result.update(motion=motion,conditional_interval_only=True)
    if point_feedback:result['point_feedback_only']=True
    return result

def read_projection(np,model,action,q,v,reach_lo,reach_hi,p,*,archived_target=False,motion_bounds=None,point_feedback=False,proposal_outside_joint=False,_scalar_reference=False):
    """Independent projection replay; scalar historical and vector typed batches.

    The batched path uses distinct NumPy operations in the original scalar
    order (no fused operations, no producer calls, no tolerance).
    """
    dynamic=motion_bounds is not None
    need(type(point_feedback) is bool and (not point_feedback or
         (archived_target and reach_lo is None and reach_hi is None)),
         'R4 read point feedback scope')
    need(not dynamic or (archived_target and reach_lo is None and reach_hi is None
         and type(motion_bounds) is tuple and len(motion_bounds)==4),'R4 read conditional motion scope')
    typed=archived_target
    if point_feedback and not dynamic:reach_lo=reach_hi=q
    n,g,j,c,f,slo,shi=model_arrays(np,model,device_bounds=archived_target)
    extra=set()
    if typed:need(model.get('actuator_gravity_compensation') is False,'R4 read dynamic transmission scope')
    if point_feedback:
        need(p.get('point_feedback_only') is True,'R4 read feedback disposition')
        extra={'point_feedback_only'}
    if dynamic:
        read_motion_envelope(np,q,v,*motion_bounds,p['motion'],horizon=1 if point_feedback else 10)
        reach_lo,reach_hi=p['motion']['reach_lo'],p['motion']['reach_hi']
        need(p['conditional_interval_only'] is True,'R4 conditional disposition')
        extra|={'motion','conditional_interval_only'}
    a,q,v,x,y=projection_inputs(np,action,q,v,reach_lo,reach_hi,archived_target=archived_target)
    if typed and not proposal_outside_joint:
        need(np.all(x>=j[:,0]) and np.all(y<=j[:,1]),'R4 read conditional joint hull outside')
    fields={'requested':np.float32,'applied':np.float32,'lower':np.float32,'upper':np.float32,'correction':np.float64,
            'neutral_conflict':np.bool_,'initial_outside':np.bool_,'outward_risk':np.bool_,'reach_within_joint':np.bool_}
    if typed:fields['force_rounding_bound']=np.float64
    need(set(p)==set(fields)|extra|{'schema','reachability_certified','runtime_authorized'} and p['schema']==SCHEMA and p['reachability_certified'] is False and p['runtime_authorized'] is False,'R4 packet')
    for k,d in fields.items():need(isinstance(p[k],np.ndarray) and p[k].shape==a.shape and p[k].dtype==d and np.isfinite(p[k]).all(),'R4 packet '+k)
    need(type(_scalar_reference) is bool,'R4 scalar reference scope')
    if typed and a.ndim==2 and not _scalar_reference:
        # Preserve the scalar operation order and directed FP32 rounding.
        magnitude=np.maximum(abs(slo),abs(shi))+np.maximum(abs(x),abs(y))
        need(np.all(g*magnitude<float(np.finfo(np.float32).max)/4),
             'R4 read typed force overflow scope')
        unit=math.ldexp(1.,-24)
        guard=np.nextafter((4*unit/(1-4*unit))*g*magnitude+4*math.ldexp(1.,-126),np.inf)
        need(np.array_equal(p['force_rounding_bound'],guard),'R4 read force rounding bound')
        low=np.maximum(slo,y+(f[:,0]+guard)/g)
        high=np.minimum(shi,x+(f[:,1]-guard)/g)
        l,h=low.astype(np.float32),high.astype(np.float32)
        l=np.where(l.astype(np.float64)<low,np.nextafter(l,np.float32(np.inf)),l)
        h=np.where(h.astype(np.float64)>high,np.nextafter(h,np.float32(-np.inf)),h)
        need(np.all(low<=high) and np.all(l<=h) and np.array_equal(p['lower'],l)
             and np.array_equal(p['upper'],h),'R4 read interval')
        u=np.minimum(np.maximum(a,l),h)
        value=u.astype(np.float64)
        need(np.all(f[:,0]<=g*(value-y)-guard) and np.all(g*(value-x)+guard<=f[:,1]),
             'R4 read typed analytic demand')
        need(np.array_equal(p['requested'],a) and np.array_equal(p['applied'],u)
             and np.array_equal(p['correction'],value-a.astype(np.float64)),'R4 read target')
        expected=dict(neutral_conflict=(n<l)|(n>h),initial_outside=(q<j[:,0])|(q>j[:,1]),
                      outward_risk=(q+.02*v<j[:,0])|(q+.02*v>j[:,1]),
                      reach_within_joint=(x>=j[:,0])&(y<=j[:,1]))
        need(all(np.array_equal(p[k],v) for k,v in expected.items()),'R4 read flags')
        return dict(measurement_valid=True,physical_safety_qualified=False,scientific_acceptance=False,runtime_authorized=False)
    for ix in np.ndindex(a.shape):
        i=ix[-1];guard=0.
        if typed:
            need(float(g[i])*(max(abs(float(slo[i])),abs(float(shi[i])))+
                max(abs(float(x[ix])),abs(float(y[ix]))))<float(np.finfo(np.float32).max)/4,
                'R4 read typed force overflow scope')
            # Scalar independent reconstruction of the stated arithmetic bound.
            unit=math.ldexp(1.,-24)
            guard=math.nextafter((4*unit/(1-4*unit))*float(g[i])*
                   (max(abs(float(slo[i])),abs(float(shi[i])))+max(abs(float(x[ix])),abs(float(y[ix]))))
                   +4*math.ldexp(1.,-126),math.inf)
            need(float(p['force_rounding_bound'][ix])==guard,'R4 read force rounding bound')
        low=max(float(slo[i]),float(y[ix])+(float(f[i,0])+guard)/float(g[i]))
        high=min(float(shi[i]),float(x[ix])+(float(f[i,1])-guard)/float(g[i]))
        l,h=map(np.float32,(low,high))
        if float(l)<low:l=np.nextafter(l,np.float32(np.inf))
        if float(h)>high:h=np.nextafter(h,np.float32(-np.inf))
        need(low<=high and l<=h and p['lower'][ix]==l and p['upper'][ix]==h,'R4 read interval')
        z=a[ix]
        if archived_target:
            req=z
        else:
            w=abs(z);m=np.float32(n[i])
            edge=min(np.float32(c[i,1]),m+np.float32(.5)) if z>=0 else max(np.float32(c[i,0]),m-np.float32(.5))
            req=(np.float32(1)-w)*m+w*edge
        u=min(max(req,l),h)
        if archived_target:
            need(float(f[i,0])<=float(g[i])*(float(u)-float(y[ix]))-guard and
                 float(g[i])*(float(u)-float(x[ix]))+guard<=float(f[i,1]),'R4 read typed analytic demand')
        need(p['requested'][ix]==req and p['applied'][ix]==u and p['correction'][ix]==float(u)-float(req),'R4 read target')
        need(p['neutral_conflict'][ix]==(n[i]<l or n[i]>h) and p['initial_outside'][ix]==(q[ix]<j[i,0] or q[ix]>j[i,1])
             and p['outward_risk'][ix]==(q[ix]+.02*v[ix]<j[i,0] or q[ix]+.02*v[ix]>j[i,1])
             and p['reach_within_joint'][ix]==(x[ix]>=j[i,0] and y[ix]<=j[i,1]),'R4 read flags')
    return dict(measurement_valid=True,physical_safety_qualified=False,scientific_acceptance=False,runtime_authorized=False)

def _euler_enclosure(xp,dt,q,v,acceleration):
    q64=q.astype(xp.float64);v64=v.astype(xp.float64)
    down=lambda x:xp.nextafter(x,-xp.inf)
    up=lambda x:xp.nextafter(x,xp.inf)
    vl=down(v64+down(dt*acceleration));vh=up(v64+up(dt*acceleration))
    ql=down(q64+down(dt*vl));qh=up(q64+up(dt*vh))
    cl,ch=ql.astype(q.dtype).astype(xp.float64),qh.astype(q.dtype).astype(xp.float64)
    cvl,cvh=vl.astype(v.dtype).astype(xp.float64),vh.astype(v.dtype).astype(xp.float64)
    return ((ql,qh,vl,vh),(cl,ch,cvl,cvh),
            (xp.minimum(q64,xp.minimum(ql,cl)),xp.maximum(q64,xp.maximum(qh,ch))))

def one_step_viability(np,model,requested,applied,q,v,acceleration,*,research_carry,research_batch=False,joint_proposal=False):
    """Held algebraic successor gate for a supplied solve, not a forward.

    The selected applied target is immutable. The separate proposal is only
    for offline research/re-solving; it must never replace an evaluated
    target before Euler. Uses the exact FP32 device timestep and encloses
    separate or fused FP64 semi-implicit Euler arithmetic and M1 rounding.
    Does not certify the solve, contact dynamics, or future viability.
    """
    need(research_carry in ('M1','M2'),'WP3 carry scope')
    dtype=np.float32 if research_carry=='M1' else np.float64
    need(type(research_batch) is bool and isinstance(q,np.ndarray),'WP5 viability scope')
    need(type(joint_proposal) is bool and
         (not joint_proposal or (research_batch and research_carry=='M1')),
         'WP5 same-state joint proposal scope')
    shape=q.shape
    need((len(shape)==2 and shape[1]==29 and 1<=shape[0]<=WP5_SHARD) if research_batch
         else shape==(29,),'WP3 one-step input')
    for x,dt in ((requested,np.float32),(applied,np.float32),(q,dtype),(v,dtype),(acceleration,np.float64)):
        need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype==dt and np.isfinite(x).all(),
             'WP3 one-step input')
    dt=float(np.float32(model['timestep']))
    need(dt==float(np.float32(.002)),'WP3 Euler timestep')
    with np.errstate(over='raise',invalid='raise'):
        (ql,qh,vl,vh),(cl,ch,cvl,cvh),(lo,hi)=_euler_enclosure(np,dt,q,v,acceleration)
    need(all(np.isfinite(x).all() for x in (ql,qh,vl,vh,cl,ch,cvl,cvh)),'WP3 successor finite')
    # Keep the force interval available for a same-state braking proposal
    # even if the evaluated successor lies outside the joint range.
    proposal=project_c1(np,model,requested,q,v,lo,hi,archived_target=True,
                        proposal_outside_joint=joint_proposal)
    _,g,_,_,forces,_,_=model_arrays(np,model,device_bounds=True)
    guard=proposal['force_rounding_bound']
    lane_feasible=np.all(proposal['reach_within_joint'] &
                        (applied>=proposal['lower']) & (applied<=proposal['upper']) &
                        _force_feasible(g,forces,applied,lo,hi,guard),axis=-1)
    feasible=bool(np.all(lane_feasible))
    result=dict(research_carry=research_carry,applied=applied.copy(),wide_q_lower=ql,wide_q_upper=qh,
        wide_v_lower=vl,wide_v_upper=vh,carry_q_lower=cl,carry_q_upper=ch,carry_v_lower=cvl,carry_v_upper=cvh,
        reach_lo=lo,reach_hi=hi,projection=proposal,applied_in_conditional_interval=feasible,
        actual_dynamics_verified=False,reachability_certified=False,runtime_authorized=False)
    if research_batch:result['lane_feasible']=lane_feasible
    return result


def _geometry_disposition(xp,g0,gw,gr,clearance):
    g1=xp.minimum(gw,gr)
    forecast=g1+4*xp.minimum(g1-g0,0.)
    worst=xp.minimum(xp.minimum(g0,g1),forecast)
    return g1,forecast,worst,xp.all(worst>=clearance,axis=-1)

def wp5_c2_geometry_viability(np,model,gap_fn,qpos,qvel,acceleration,mass,applied,gate,*,constraint=None,pose_cache=None,force_only_first=False,recover_closing_gap=False,closing_gap_steps=None,joint_reserve=0.,_serial_geometry_reference=False):
    """Held same-solve geometry guard and local target proposal, not a reachability proof.

    The LF0 three-pair geometry oracle is evaluated at current, wide and
    rounded predicted joint poses. Common root motion cannot change self-gap.
    The 10 ms linear closing screen is a braking heuristic, NOT a certified
    future gap. Any proposed target must be re-solved and pass all gates.
    force_only_first is a held counterfactual proposal mode: when the
    evaluated geometry already passes, defer geometry optimization until
    after a real same-state force-only re-solve. Never an acceptance waiver.
    recover_closing_gap changes the proposal for a closing pair that fails
    the original screen. In the direct pilot closing_gap_steps specifies
    a finite reserve in place of the held fixture's full closing arrest.
    Historical callers retain the original coupled proposal by default.
    """
    need(type(force_only_first) is bool and (not force_only_first or constraint is not None),
         'WP5 held force-only proposal scope')
    need(type(recover_closing_gap) is bool and (not recover_closing_gap or
         (constraint is not None and force_only_first)),
         'WP5 held closing-gap recovery scope')
    need(closing_gap_steps is None or
         (type(closing_gap_steps) is int and closing_gap_steps in (6,11) and recover_closing_gap),
         'WP5 pilot closing-gap proposal horizon')
    need(joint_reserve==0. or (joint_reserve==0.0004 and closing_gap_steps==11),
         'WP5 C2 joint proposal reserve')
    n=len(qpos);dt=float(np.float32(model['timestep']))
    need(1<=n<=WP5_SHARD and qpos.shape==(n,36) and qpos.dtype==np.float32 and
         qvel.shape==(n,35) and qvel.dtype==np.float32 and
         acceleration.shape==(n,35) and acceleration.dtype==np.float64 and
         mass.shape==(n,35,35) and applied.shape==(n,29) and
         applied.dtype==np.float32 and dt==float(np.float32(.002)),
         'WP5 C2 geometry input schema')
    need(all(np.isfinite(x).all() for x in (qpos,qvel,acceleration,mass,applied)),
         'WP5 C2 geometry finite')
    scope=model['reset_geometry']['collision_pose']
    need(scope['pairs']==[[8,55],[22,71],[17,31]] and
         scope['ids']==[8,55,22,71,17,31] and scope['clearance']==1e-6,
         'WP5 C2 LF0 geometry scope')
    clearance=float(scope['clearance'])
    current=qpos.astype(np.float64)
    wide=current.copy()
    wide[:,7:]+=dt*(qvel[:,6:].astype(np.float64)+dt*acceleration[:,6:])
    rounded=wide.astype(np.float32).astype(np.float64)
    need(pose_cache is None or (constraint is not None and type(pose_cache) is dict
         and len(pose_cache)<=1024),'WP5 C2 pose cache scope')
    def gaps(pose):
        if pose_cache is None:
            g=np.asarray(gap_fn(pose),np.float64)
        else:
            # The bound oracle evaluates each FP64 pose independently using
            # one fixed model. Cache only exact bytes within this substep.
            keys=[row.tobytes() for row in pose]
            missing={key:row for key,row in zip(keys,pose) if key not in pose_cache}
            fresh={}
            if missing:
                values=np.asarray(gap_fn(np.stack(tuple(missing.values()))),np.float64)
                need(values.shape==(len(missing),3) and np.isfinite(values).all(),
                     'WP5 C2 geometry oracle')
                fresh={key:value.copy() for key,value in zip(missing,values)}
                for key,value in fresh.items():
                    if len(pose_cache)>=1024:break
                    pose_cache[key]=value
            g=np.stack([pose_cache[key] if key in pose_cache else fresh[key] for key in keys])
        need(g.shape==(len(pose),3) and np.isfinite(g).all(),'WP5 C2 geometry oracle')
        return g
    need(type(_serial_geometry_reference) is bool,'WP5 geometry reference mode')
    if _serial_geometry_reference:
        g0,gw,gr=gaps(current),gaps(wide),gaps(rounded)
    else:
        # The bound FP64 FK oracle evaluates poses independently. Group the
        # three original inventories without changing pose arithmetic/order.
        g0,gw,gr=np.split(gaps(np.concatenate((current,wide,rounded),axis=0)),3)
    g1,forecast,worst,feasible=_geometry_disposition(np,g0,gw,gr,clearance)
    p=gate['projection'];lo,hi=p['lower'],p['upper']
    base=np.where(gate['lane_feasible'][:,None],applied,p['applied']).astype(np.float32)
    need(lo.shape==hi.shape==base.shape and np.all(lo<=hi) and
         np.all(base>=lo) and np.all(base<=hi),'WP5 C2 geometry force box')
    gain=np.asarray([r['gain'][0] for r in model['rows']],np.float32).astype(np.float64)
    replacement=base.copy()
    if constraint is not None:
        jacobian,stiffness,active=constraint
        need(jacobian.shape==(n,96,35) and stiffness.shape==active.shape==(n,96) and
             active.dtype==np.bool_ and np.isfinite(jacobian).all() and
             np.isfinite(stiffness).all() and np.all(stiffness>=0),'WP5 C2 contact tangent schema')
        # Reserve room on the violated side before attempting to open a gap.
        # Keep the evaluated target where it already lies inside this box.
        clipped=np.where(gate['lane_feasible'][:,None],applied,np.clip(applied,lo,hi))
        interior=wp5_c2_interior_target(np,applied,gate,dict(
            lane_feasible=feasible,replacement=clipped),coupled=True)
        lower=np.where(applied<lo,interior,lo)
        upper=np.where(applied>hi,interior,hi)
        replacement=interior.copy()
        # The original force-only path also computed a 29-coordinate
        # geometric derivative and shrank unrelated joint intervals.
        # In the held minimum-intervention proposal, only geometry-risk
        # lanes need that extra work. The force-only proposal still needs
        # a same-state forward and all original numerical/physical gates.
        joint_risk=~p['reach_within_joint'].all(axis=1)
        if np.any(joint_risk):
            # An interior FP32 successor leaves room for wide Euler enclosure.
            joint=np.asarray([r['joint_range'] for r in model['rows']],np.float32)
            joint_lo=np.nextafter(joint[:,0],joint[:,1]).astype(np.float64)
            joint_hi=np.nextafter(joint[:,1],joint[:,0]).astype(np.float64)
            if joint_reserve:
                excess_lo=np.maximum(joint[:,0].astype(np.float64)-gate['reach_lo'],0.)
                excess_hi=np.maximum(gate['reach_hi']-joint[:,1].astype(np.float64),0.)
        risk=~feasible|joint_risk if force_only_first else ~(feasible&gate['lane_feasible'])
        # Batch the same finite-difference poses for the eligible risk lanes.
        # Retain scalar response/target search and the independent reader.
        # Keep each batch <= 232 poses (eight 29-joint rows), no extra FK.
        gradients={}
        if not _serial_geometry_reference:
            eligible=np.flatnonzero(risk&np.all(g0>=clearance,axis=1))
            joints=np.arange(29)
            for start in range(0,len(eligible),8):
                ids=eligible[start:start+8]
                poses=np.repeat(wide[ids,None,:],29,axis=1)
                poses[:,joints,7+joints]+=1e-4
                vals=gaps(poses.reshape(-1,36)).reshape(len(ids),29,3)
                for i,vv in zip(ids,vals):gradients[int(i)]=((vv-gw[i])/1e-4).T
        for i in np.flatnonzero(risk):
            if np.any(g0[i]<clearance):
                replacement[i]=clipped[i]
                continue
            if _serial_geometry_reference:
                pose=np.repeat(wide[i:i+1],29,axis=0)
                j=np.arange(29)
                pose[j,7+j]+=1e-4
                grad=((gaps(pose)-gw[i])/1e-4).T
            else:grad=gradients[int(i)]
            # Fixed active-set tangent of the solved pyramidal objective.
            # Contact changes and FP32 rounding are checked on the next solve.
            response=dt*dt*_wp5_c2_response(np,mass[i],jacobian[i],stiffness[i]*active[i],gain)
            sensitivity=grad@response
            need(np.isfinite(sensitivity).all(),'WP5 C2 coupled sensitivity')
            l,h=lower[i].astype(np.float64),upper[i].astype(np.float64)
            u=applied[i].astype(np.float64)
            # Reserve the modeled excursion of the force interval over
            # this box. The affine response can move even other joints
            # whose target was initially at a valid bound.
            left_shift=response*(l-u)
            right_shift=response*(h-u)
            q0=wide[i,7:]
            qmin=q0+np.minimum(left_shift,right_shift).sum(axis=1)
            qmax=q0+np.maximum(left_shift,right_shift).sum(axis=1)
            old_min=np.minimum(current[i,7:],np.minimum(q0,rounded[i,7:]))
            old_max=np.maximum(current[i,7:],np.maximum(q0,rounded[i,7:]))
            decrease=np.minimum(np.minimum(qmin,qmin.astype(np.float32))-old_min,0.)
            increase=np.maximum(np.maximum(qmax,qmax.astype(np.float32))-old_max,0.)
            # Add just the extra modeled excursion on the original force
            # sides, then intersect with the reflected actuator interior.
            low=(lo[i].astype(np.float64)+increase).astype(np.float32)
            high=(hi[i].astype(np.float64)+decrease).astype(np.float32)
            l=np.maximum(l,np.where(increase>0,np.nextafter(low,np.float32(np.inf)),low))
            h=np.minimum(h,np.where(decrease<0,np.nextafter(high,np.float32(-np.inf)),high))
            if np.any(l>h):continue
            x=np.clip(interior[i],l,h).astype(np.float64)
            # Both branches of min(g1,5*g1-4*g0) must clear the proposal cushion.
            required=np.maximum(2*clearance,(2*clearance+4*g0[i])/5)
            if recover_closing_gap:
                # The old objective permits a near-20% loss of clearance
                # at each accepted 2 ms step. On an endangered closing
                # pair aim at its current gap, without changing the gate
                # or the force box. Best-effort remains only a proposal.
                closing=(g1[i]<g0[i])&(worst[i]<clearance)
                opening=g0[i]
                if closing_gap_steps is not None:
                    opening=(2*clearance+(closing_gap_steps-1)*g0[i])/closing_gap_steps
                    if closing_gap_steps==11:
                        # Bound extra braking over the 12 ms proposal on
                        # distant pairs. The original 10 ms predicate still
                        # decides whether the evaluated solve can integrate.
                        opening=np.minimum(opening,(2*clearance+5*g0[i])/6+0.0003)
                required=np.where(closing,np.maximum(required,opening),required)
            if joint_risk[i]:
                sensitivity=np.concatenate((sensitivity,response,-response))
                lower_goal,upper_goal=joint_lo,joint_hi
                if joint_reserve:
                    # Proposal slack covers a bounded contact-set response
                    # error only on the side missed by the evaluated solve.
                    lower_goal=joint_lo+np.minimum(joint_reserve,1.5*excess_lo[i])
                    upper_goal=joint_hi-np.minimum(joint_reserve,1.5*excess_hi[i])
            def deficits(target):
                pose=wide[i].copy()
                pose[7:]+=response@(target-u)
                rounded_pose=pose.astype(np.float32).astype(np.float64)
                gap=required-np.min(gaps(np.stack((pose,rounded_pose))),axis=0)
                if not joint_risk[i]:return gap
                return np.concatenate((gap,lower_goal-np.minimum(pose[7:],rounded_pose[7:]),
                    np.maximum(pose[7:],rounded_pose[7:])-upper_goal))
            best=x.copy()
            deficit=deficits(x)
            best_margin=-float(np.max(deficit))
            for _ in range(12):
                pair=int(np.argmax(deficit))
                if deficit[pair]<=0:break
                row=sensitivity[pair]
                scale=float(np.max(np.abs(row)))
                if not scale:break
                extreme=np.where(row>0,h,np.where(row<0,l,x))
                if row@(extreme-x)<=deficit[pair]:
                    x=extreme
                else:
                    direction=row/scale
                    moving=direction!=0
                    left=0.
                    right=float(np.max((extreme-x)[moving]/direction[moving]))
                    for _ in range(32):
                        mid=(left+right)*.5
                        if row@(np.clip(x+mid*direction,l,h)-x)>=deficit[pair]:right=mid
                        else:left=mid
                    x=np.clip(x+right*direction,l,h)
                x=x.astype(np.float32).astype(np.float64)
                deficit=deficits(x)
                margin=-float(np.max(deficit))
                if margin>best_margin:
                    best,best_margin=x.copy(),margin
                if np.array_equal(x,extreme) and deficit[pair]>0:break
            replacement[i]=best.astype(np.float32)
        need(np.all(replacement>=lo) and np.all(replacement<=hi),'WP5 C2 coupled target interval')
    # The unconstrained mass sensitivity is a proposal heuristic only.
    # Retain it for replay of historical packets.
    for i in np.flatnonzero(~feasible) if constraint is None else ():
        if np.any(g0[i]<clearance):continue  # no same-state target can change current geometry
        pair=int(np.argmin(worst[i]))
        pose=np.repeat(wide[i:i+1],58,axis=0)
        j=np.arange(29)
        h=1e-4
        pose[2*j,7+j]+=h;pose[2*j+1,7+j]-=h
        g=gaps(pose)[:,pair]
        grad=(g[0::2]-g[1::2])/(2*h)
        try:
            sensitivity=dt*dt*gain*np.linalg.solve(mass[i].T,np.r_[np.zeros(6),grad])[6:]
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(sensitivity).all():continue
        # Braking as early as the closing screen, not after penetration.
        if g1[i,pair]<g0[i,pair]:sensitivity*=5.
        b=base[i].astype(np.float64)
        lower,upper=lo[i].astype(np.float64),hi[i].astype(np.float64)
        # Clip the minimal linearized displacement; if infeasible choose
        # maximal opening in the existing force box and let the re-solve decide.
        extreme=np.where(sensitivity>0,upper,np.where(sensitivity<0,lower,b))
        required=max(2*clearance-worst[i,pair],0.)  # proposal cushion only, unchanged gate
        required-=float(sensitivity@(b-applied[i].astype(np.float64)))
        if required<=0:continue
        available=float(sensitivity@(extreme-b))
        if not np.isfinite(available) or available<=0:continue
        if available<=required:
            chosen=extreme
        else:
            # Scale by the largest sensitivity to keep the multiplier bounded.
            norm=float(np.max(np.abs(sensitivity)))
            direction=sensitivity/norm
            left=0.;right=max(float(np.max(upper-lower)),1.)
            for _ in range(64):
                if float(sensitivity@(np.clip(b+right*direction,lower,upper)-b))>=required:break
                right*=2.
            for _ in range(48):
                mid=(left+right)*.5
                if float(sensitivity@(np.clip(b+mid*direction,lower,upper)-b))>=required:right=mid
                else:left=mid
            chosen=np.clip(b+right*direction,lower,upper)
        replacement[i]=np.clip(chosen.astype(np.float32),lo[i],hi[i])
    result=dict(current_gap=g0,wide_gap=gw,carry_gap=gr,forecast_gap=forecast,
                lane_feasible=feasible,replacement=replacement)
    need(sum(x.nbytes for x in result.values())<=16384,'WP5 C2 geometry witness payload bound')
    return result


def wp5_c2_interior_target(np,applied,gate,geometry,*,coupled=False):
    """Strict same-state proposal only; never an acceptance or a new action.

    For a geometry-safe lane whose evaluated target lies outside the force
    interval, take the violated bound plus one inward correction distance
    (at least one representable FP32 step, if available). Clip to the same
    existing interval. Leave geometry-risk proposals and other joints intact.
    """
    p=gate['projection'];lo,hi=p['lower'],p['upper']
    base=geometry['replacement']
    need(applied.dtype==lo.dtype==hi.dtype==base.dtype==np.float32 and
         applied.shape==lo.shape==hi.shape==base.shape and applied.ndim==2 and
         applied.shape[1]==29 and np.all(lo<=hi) and np.all(base>=lo) and np.all(base<=hi),
         'WP5 C2 interior proposal schema')
    mask=~gate['lane_feasible'][:,None]
    if not coupled:mask=mask&geometry['lane_feasible'][:,None]
    lower=mask&(applied<lo);upper=mask&(applied>hi)
    l,h,u=(x.astype(np.float64) for x in (lo,hi,applied))
    inward_lo=np.maximum(np.nextafter(lo,hi),np.minimum(hi,(l+(l-u)).astype(np.float32)))
    inward_hi=np.minimum(np.nextafter(hi,lo),np.maximum(lo,(h-(u-h)).astype(np.float32)))
    out=np.where(lower,inward_lo,np.where(upper,inward_hi,base))
    need(np.all(out>=lo) and np.all(out<=hi),'WP5 C2 interior proposal interval')
    return out


class _WP5CompiledForward:
    """Model-lifetime compiled canonical forward, one exact ABI per width.

    No cache eviction, implicit recompilation, padding or altered solver.
    A new shape/dtype/weak-type/sharding at an existing width fails closed.
    """
    def __init__(self,jax,model,forward,*,euler=None):
        self.jax=jax;self.model=model;self.cache={}
        self.kernel=jax.jit(jax.vmap(lambda d:forward(model,d)))
        # Same canonical Euler as the scalar path, bound once to this model.
        # Keep it a separate executable: pre-Euler acceptance and the durable
        # operation BEGIN must occur before dispatch. The caller owns the
        # existing explicit FP64 qpos/qvel promotion and M1 carry rounding.
        self.integrate=None if euler is None else jax.jit(jax.vmap(lambda d:euler(model,d)))
        # Reuse the existing lane-axis primitive in model-lifetime compiled
        # tree kernels. No per-leaf host dispatch, no additional forward width.
        import jax.numpy as jp
        from .lf1_r4_r3_held import pack_exit
        self.gather=jax.jit(lambda data,ids:wp5_correction_lanes(
            jax,jp,data,ids,width=jax.tree_util.tree_leaves(data)[0].shape[0]))
        self.merge=jax.jit(lambda old,ids,new:wp5_correction_lanes(
            jax,jp,old,ids,width=jax.tree_util.tree_leaves(old)[0].shape[0],replacement=new))
        self.pack=jax.jit(lambda d,ex,meta,h:(d,dict(exit=pack_exit(jp,ex),metadata=meta,history=h)))
        self.counts=jax.jit(lambda h:(jp.sum(h['attempts']),jp.sum(h['history']['count'])))
        def finite(data):
            return jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(data)]))
        self.finite=jax.jit(finite)
        # Only combine exact boolean reductions over already evaluated leaves.
        # Never fuse force, contact, quaternion normalization or Euler arithmetic
        # into this kernel: their numerical contracts remain independent.
        self.solve_check_names=('qvel_identity','model_tolerance','model_meaninertia',
            'termination','status','gradient_stop','gradient_finite','gradient_below_tolerance',
            'finite_data','warmstart_identity','control_identity')
        def solve_fields(data,solved,ex,h,tolerance,meaninertia):
            need(data.qvel.shape==solved.qvel.shape and data.qvel.dtype==solved.qvel.dtype==jp.float32,
                 'WP5 compiled M1 velocity identity schema')
            qvel_exact=jp.array_equal(jax.lax.bitcast_convert_type(data.qvel,jp.uint32),
                                     jax.lax.bitcast_convert_type(solved.qvel,jp.uint32))
            return jp.stack((qvel_exact,jp.all(ex['tolerance']==tolerance),
                jp.all(ex['meaninertia']==meaninertia),jp.all(h['termination']==1),
                jp.all((h['status']==0)|(h['status']==1)),jp.all(ex['gradient_stop']),
                jp.all(jp.isfinite(ex['scaled_gradient'])),
                jp.all(ex['scaled_gradient']<ex['tolerance']),finite(solved),
                jp.array_equal(solved.qacc,solved.qacc_warmstart),
                jp.array_equal(solved.ctrl,data.ctrl)))
        def solve_checks(data,solved,ex,h,tolerance,meaninertia):
            return jp.all(solve_fields(data,solved,ex,h,tolerance,meaninertia))
        self.solve_checks=jax.jit(solve_checks)
        # Same predicates, no new dynamics. Used only for attribution on
        # failed solves; a successful control pays no extra transfer.
        self.solve_lane_fields=jax.jit(jax.vmap(solve_fields,in_axes=(0,0,0,0,None,None)))
        self.physical_checks=jax.jit(lambda excess,contact,flags:
            jp.all(jp.stack([jp.all(jp.isfinite(x))&jp.all(x==0) for x in excess]+
                            [jp.all(x==0) for x in contact]+[jp.all(x) for x in flags])))
        self.post_checks=jax.jit(lambda post,solved:
            finite(post)&jp.all(jp.stack([jp.array_equal(getattr(post,k),getattr(solved,k))
                for k in ('qacc','qacc_warmstart','efc_force','qfrc_constraint','ctrl')])))

    def control_scan(self,viability_model,sample,contact,geometry,normalize,*,capture=False,point_joint_braking=False):
        """M1 scan, with a bounded suffix witness for held host correction."""
        import jax.numpy as jp
        import numpy as np
        from .native_binding import SUBSTEP_EXCESS_FIELDS
        jax,model=self.jax,self.model
        need(self.integrate is not None and jax.config.x64_enabled,'WP5 M1 scan scope')
        need(viability_model.get('actuator_gravity_compensation') is False,'WP5 scan transmission')
        _,g,joint,_,force,slo,shi=map(jp.asarray,model_arrays(np,viability_model,device_bounds=True))
        dt=float(np.float32(viability_model['timestep']))
        clearance=viability_model['reset_geometry']['collision_pose']['clearance']
        need(dt==float(np.float32(.002)) and clearance==1e-6,'WP5 scan frozen limits')
        lane_solve=jax.vmap(self.solve_checks,in_axes=(0,0,0,0,None,None))
        lane_physical=jax.vmap(self.physical_checks)
        lane_post=jax.vmap(self.post_checks)

        def bits(a,b):
            return jax.lax.bitcast_convert_type(a,jp.uint32)==jax.lax.bitcast_convert_type(b,jp.uint32)

        def bounded_quaternion(q):
            return jp.abs(jp.linalg.norm(q.astype(jp.float64),axis=-1)-1.)<=1e-5

        def evaluate(pre):
            solved,ex,meta,history=self.kernel(pre)
            a,b=pre.qpos,solved.qpos
            q,z=a[:,3:7],b[:,3:7]
            quat_ok=jp.all(bits(q,z),axis=-1)|jp.all(bits(jax.vmap(normalize)(q),z),axis=-1)
            transport=(jp.all(bits(a[:,:3],b[:,:3]),axis=-1)&jp.all(bits(a[:,7:],b[:,7:]),axis=-1)&
                       bounded_quaternion(q)&bounded_quaternion(z)&quat_ok)
            solver=transport&lane_solve(pre,solved,ex,history,model.opt.tolerance,model.stat.meaninertia)
            physical=jax.vmap(sample)(solved)
            safe=lane_physical(tuple(physical[k] for k in SUBSTEP_EXCESS_FIELDS),
                (physical['non_foot_floor_contacts'],physical['foot_foot_contact']),
                (jax.vmap(contact)(solved)['valid'],))
            counts=(history['attempts'].astype(jp.int32),
                    jp.sum(history['history']['count'],axis=-1,dtype=jp.int32))
            return solved,solver,safe,counts,self.pack(solved,ex,meta,history)[1] if capture else None

        def interval(x,y):
            lo,hi,guard,valid,finite=_wp5_scan_interval(jp,g,joint,force,slo,shi,x,y)
            return lo,hi,guard,jp.all(valid&finite,axis=-1)

        def scan(initial,requested,start,first_changed=None):
            need(initial.qpos.dtype==initial.qvel.dtype==requested.dtype==jp.float32 and
                 initial.ctrl.shape==requested.shape and requested.shape[-1:]==(29,) and
                 requested.shape[0] in (64,16,8,4,2,1),'WP5 scan M1 operand ABI')
            lanes=len(requested)
            zeros=jp.zeros((lanes,),jp.int32)
            blank_packet=None
            if capture:
                shapes=jax.eval_shape(lambda d:evaluate(d)[-1],initial)
                blank_packet=jax.tree_util.tree_map(lambda x:jp.zeros(x.shape,x.dtype),shapes)
            blank_wide=(initial.qpos.astype(jp.float64),initial.qvel.astype(jp.float64))
            def row(code,*,forwards=zeros,integrations=zeros,attempts=zeros,trials=zeros,frame=None,post_failure=zeros):
                record=dict(code=code,forwards=forwards,integrations=integrations,
                            attempts=attempts,positive_trials=trials)
                if capture:
                    record['frame']=(initial,blank_packet,initial,blank_wide) if frame is None else frame
                    record['post_failure']=post_failure
                return record

            def step(pre,index):
                point=_wp5_scan_point(jp,g,joint,force,slo,shi,pre.qpos[:,7:],requested)
                target,valid=point['target'],point['valid']
                if point_joint_braking:
                    _,risk=_wp5_point_joint_risk(jp,joint,pre.qpos[:,7:],pre.qvel[:,6:])
                    valid=valid&~((index>0)&jp.any(risk,axis=-1))
                    if first_changed is not None:valid=valid&~((index==0)&first_changed)
                point_code=jp.where(valid,0,7).astype(jp.int32)

                def solve(_):
                    solved,solver,safe,(attempts,trials),packet=evaluate(pre.replace(ctrl=target))
                    q,v,acc=solved.qpos[:,7:],solved.qvel[:,6:],solved.qacc[:,6:]
                    wide,rounded,(x,y)=_euler_enclosure(jp,dt,q,v,acc)
                    lo,hi,guard,viable=interval(x,y)
                    actuator=viable&jp.all((target>=lo)&(target<=hi)&
                                           _force_feasible(g,force,target,x,y,guard),axis=-1)
                    current=solved.qpos.astype(jp.float64)
                    prediction=current.at[:,7:].set(q.astype(jp.float64)+dt*(v.astype(jp.float64)+dt*acc))
                    _,_,_,gap_ok=_geometry_disposition(jp,geometry(current),geometry(prediction),
                        geometry(prediction.astype(jp.float32).astype(jp.float64)),clearance)
                    code=jp.where(~solver,1,jp.where(~safe,4,jp.where(actuator&gap_ok,0,7))).astype(jp.int32)
                    forward_count=jp.ones_like(zeros)

                    def integrate(_):
                        post=self.integrate(solved.replace(qpos=current,qvel=solved.qvel.astype(jp.float64)))
                        carry=post.replace(qpos=post.qpos.astype(jp.float32),qvel=post.qvel.astype(jp.float32))
                        def within(values,bounds):
                            q,v=values;ql,qh,vl,vh=bounds
                            return jp.all((q>=ql)&(q<=qh)&(v>=vl)&(v<=vh),axis=-1)
                        enclosure=within((post.qpos[:,7:],post.qvel[:,6:]),wide)&within(
                            (carry.qpos[:,7:].astype(jp.float64),carry.qvel[:,6:].astype(jp.float64)),rounded)
                        gaps=jp.all((geometry(post.qpos)>=clearance)&
                                    (geometry(carry.qpos.astype(jp.float64))>=clearance),axis=-1)
                        valid=(lane_post(carry,solved)&bounded_quaternion(post.qpos[:,3:7])&
                               bounded_quaternion(carry.qpos[:,3:7]))
                        def joint_ok(data):
                            q=data.qpos[:,7:]
                            return jp.all((q>=joint[:,0])&(q<=joint[:,1]),axis=-1)
                        post_code=jp.where(~valid,2,jp.where(~(joint_ok(post)&joint_ok(carry)),5,
                            jp.where(enclosure&gaps,0,8))).astype(jp.int32)
                        # For code 8, bit 0 records enclosure and bit 1 geometry.
                        post_failure=jp.where(post_code==8,
                            (~enclosure).astype(jp.int32)+2*(~gaps).astype(jp.int32),0)
                        kept=jax.lax.cond(jp.any(post_code),lambda:pre,lambda:carry)
                        return kept,row(post_code,forwards=forward_count,integrations=forward_count,
                            attempts=attempts,trials=trials,frame=(solved,packet,carry,(post.qpos,post.qvel)),
                            post_failure=post_failure)

                    return jax.lax.cond(jp.any(code),
                        lambda _: (pre,row(code,forwards=forward_count,attempts=attempts,trials=trials,
                            frame=(solved,packet,pre,blank_wide))),
                        integrate,operand=None)

                return jax.lax.cond(jp.any(point_code),lambda _: (pre,row(point_code)),solve,operand=None)

            def body(carry,tick_index):
                pre,stopped=carry
                post,tick=jax.lax.cond(stopped|(tick_index<start),lambda d: (d,row(zeros)),
                                      lambda d:step(d,tick_index),pre)
                return (post,stopped|jp.any(tick['code'])),tick

            # LF0 uses scan with the same ten Euler substeps. Keep the
            # endpoint observation separate; it must not replace carry.
            (boundary,stopped),trace=jax.lax.scan(body,(initial,jp.asarray(False)),jp.arange(10,dtype=jp.int32))
            def endpoint(pre):
                solved,solver,safe,(attempts,trials),packet=evaluate(pre)
                code=jp.where(~solver,3,jp.where(safe,0,6)).astype(jp.int32)
                return solved,row(code,forwards=jp.ones_like(zeros),attempts=attempts,trials=trials,
                                  frame=(solved,packet,pre,blank_wide))
            evaluated,last=jax.lax.cond(stopped,lambda d: (d,row(zeros)),endpoint,boundary)
            aborted=stopped|jp.any(last['code'])
            raw=jax.lax.cond(aborted,lambda:initial,lambda:boundary)
            evaluated=jax.lax.cond(aborted,lambda:initial,lambda:evaluated)
            return dict(raw=raw,evaluated=evaluated,boundary=boundary,aborted=aborted,
                        substeps=trace,endpoint=last)

        if capture:return jax.jit(scan)
        return jax.jit(lambda initial,requested,first_changed=None:scan(initial,requested,0,first_changed))

    def __call__(self,data,*,require_cached=False):
        return self._execute(data,require_cached=require_cached,widths=(64,16,8,4,2,1))

    def grouped_forward(self,shards,*,require_cached=False,_profile_journals=None):
        """Exact shard split; native calls only in the distinct forward-only profile.

        The normal CPU fixture remains held. Actual G1 needs an approved
        monitored claim and all per-shard forward journals before launch.
        No Euler, control acceptance, terminal or production scheduler.
        """
        import jax.numpy as jp
        jax=self.jax
        live=_profile_journals is not None
        if live:
            need(jax.default_backend()=='gpu' and getattr(self.model,'nq',None)==36,
                 'WP5 grouped profile exact G1 backend')
            need(type(shards) is tuple and len(shards) in (1,2,4,8) and
                 type(_profile_journals) is tuple and len(_profile_journals)==len(shards),
                 'WP5 grouped profile journal inventory')
            _wp5_grouped_profile_reserve(_profile_journals)
        else:
            need(jax.default_backend()=='cpu' and getattr(self.model,'nq',None)!=36,
                 'WP5 grouped forward actual G1 HOLD')
            need(type(shards) is tuple and len(shards) in (2,4,8),
                 'WP5 grouped forward exact shard inventory')
        leaves,structure=jax.tree_util.tree_flatten(shards[0])
        signature=tuple((x.shape,x.dtype,getattr(x,'weak_type',False)) for x in leaves)
        need(bool(leaves) and all(x.ndim>0 and x.shape[0]==WP5_SHARD for x in leaves),
             'WP5 grouped forward evidence ABI')
        for shard in shards[1:]:
            xs,st=jax.tree_util.tree_flatten(shard)
            need(st==structure and tuple((x.shape,x.dtype,getattr(x,'weak_type',False)) for x in xs)==signature,
                 'WP5 grouped forward shard ABI mismatch')
        data=shards[0] if len(shards)==1 else jax.tree_util.tree_map(lambda *xs:jp.concatenate(xs,axis=0),*shards)
        if live:
            for journal in _profile_journals:journal('BEGIN','forward',0,WP5_SHARD,{})
        result,timing=self._execute(data,require_cached=require_cached,widths=(64,128,256,512) if live else (128,256,512))
        n=len(shards)*WP5_SHARD
        need(all(x.ndim>0 and x.shape[0]==n for x in jax.tree_util.tree_leaves(result)),
             'WP5 grouped forward output lane axis')
        parts=tuple(jax.tree_util.tree_map(lambda x:x[i*WP5_SHARD:(i+1)*WP5_SHARD],result)
                    for i in range(len(shards)))
        if live:
            counts=jax.device_get([self.counts(part[3]) for part in parts])
            for journal,(attempts,trials) in zip(_profile_journals,counts):
                journal('END','forward',0,WP5_SHARD,dict(attempts=int(attempts),positive_trials=int(trials)))
        return parts,dict(timing,evidence_shard_lanes=WP5_SHARD,execution_lanes=n,
                          actual_g1_dispatched=live,runtime_authorized=False)

    def _execute(self,data,*,require_cached,widths):
        import time
        jax=self.jax
        need(type(require_cached) is bool,'WP5 compiled forward cache policy')
        leaves,tree=jax.tree_util.tree_flatten(data)
        need(bool(leaves) and all(x.ndim>0 for x in leaves),'WP5 compiled Data lane axis')
        width=leaves[0].shape[0]
        need(width in widths and all(x.shape[0]==width for x in leaves),
             'WP5 compiled forward width')
        signature=(tree,tuple((x.shape,x.dtype,getattr(x,'weak_type',False),
                              getattr(x,'sharding',None)) for x in leaves))
        # Synchronize incoming gather/target updates outside execution timer.
        jax.block_until_ready(data)
        hit=width in self.cache;lower_ns=compile_ns=0
        if hit:
            expected,executable=self.cache[width]
            need(signature==expected,'WP5 compiled forward ABI drift width='+str(width))
        else:
            need(not require_cached,'WP5 C2 unqualified compiled executable')
            began=time.monotonic_ns();lowered=self.kernel.lower(data)
            lower_ns=time.monotonic_ns()-began
            began=time.monotonic_ns();executable=lowered.compile()
            compile_ns=time.monotonic_ns()-began
            self.cache[width]=(signature,executable)
        began=time.monotonic_ns()
        result=jax.block_until_ready(executable(data))
        return result,dict(width=width,cache_hit=hit,lower_ns=lower_ns,
                           compile_ns=compile_ns,execute_ns=time.monotonic_ns()-began)


def wp5_c2_forward_widths(n):
    """Unpadded deterministic correction partition; no extra evaluated lanes."""
    need(type(n) is int and 1<=n<=WP5_SHARD,'WP5 C2 forward width')
    if n==WP5_SHARD:return (n,)
    widths=[]
    for k in (16,8,4,2,1):
        count,n=divmod(n,k)
        widths.extend([k]*count)
    return tuple(widths)


def substep_screen(np,model,applied,q,v,ctrl,requested_force,actuator_force,joint_force,transmission,reach_lo,reach_hi,*,motion_bounds=None,motion_packet=None,feedback_requested=None,feedback_packets=None,feedback_bounds=None):
    """Independent raw 10-substep + endpoint screen; no provenance claim.
    Optional conditional bounds are checked on every actual trace increment.
    Passing a trace does not certify future states or authorize execution.
    """
    feedback=feedback_packets is not None
    need((feedback_requested is not None)==feedback and (motion_bounds is None)==(motion_packet is None)
         and not (feedback and motion_bounds is not None)
         and (feedback_bounds is None or (feedback and type(feedback_bounds) is tuple and len(feedback_bounds)==10)),
         'R4 trace treatment scope')
    _,g,j,c,f,_,_=model_arrays(np,model,device_bounds=motion_bounds is not None or feedback)
    u,q,v=map(np.asarray,(applied,q,v))
    values=list(map(np.asarray,(ctrl,requested_force,actuator_force,joint_force,transmission)))
    count=11 if feedback else 10
    need(u.shape==((11,29) if feedback else (29,)) and u.dtype==np.float32 and q.shape==v.shape==(11,29)
         and all(x.shape==(count,29) for x in values) and all(np.isfinite(x).all() for x in (u,q,v,*values)),
         'R4 substep inputs')
    if feedback:
        need(reach_lo is None and reach_hi is None and type(feedback_packets) is tuple and len(feedback_packets)==10
             and q.dtype==v.dtype==np.float32,'R4 feedback trace scope')
        feedback_trace=[]
        for i,packet in enumerate(feedback_packets):
            bounds=None if feedback_bounds is None else feedback_bounds[i]
            need(feedback_bounds is None or (type(bounds) is tuple and len(bounds)==4),'R4 feedback step bounds')
            read_projection(np,model,feedback_requested,q[i],v[i],None,None,packet,
                            archived_target=True,point_feedback=True,motion_bounds=bounds)
            need(packet['applied'].tobytes()==u[i].tobytes(),'R4 feedback target identity')
            if bounds is not None:
                feedback_trace.append(screen_motion_trace(np,q[i:i+2],v[i:i+2],*bounds,horizon=1))
        # Endpoint observes the last actual integrated target; do not
        # re-project at endpoint to hide a violation after integration.
        need(u[-1].tobytes()==u[-2].tobytes(),'R4 feedback endpoint target identity')
        need(values[0].dtype==u.dtype and values[0].tobytes()==u.tobytes(),'R4 feedback control identity')
        a=b=None
    else:
        a,b=map(np.asarray,(reach_lo,reach_hi))
        need(a.shape==b.shape==(29,) and np.isfinite(a).all() and np.isfinite(b).all()
             and np.all(a<=q[0]) and np.all(q[0]<=b),'R4 substep reach')
        need(np.array_equal(values[0],np.broadcast_to(u,(10,29))),'R4 constant target')
        if motion_bounds is not None:
            need(type(motion_bounds) is tuple and len(motion_bounds)==4,'R4 trace motion scope')
            read_motion_envelope(np,q[0],v[0],*motion_bounds,motion_packet)
            need(np.array_equal(a,motion_packet['reach_lo']) and np.array_equal(b,motion_packet['reach_hi'])
                 and np.all(a>=j[:,0]) and np.all(b<=j[:,1]),'R4 trace conditional hull identity')
    ab=np.asarray([r['actuator_force_range'] for r in model['rows']],np.float32);al=np.asarray([r['actuator_force_limited'] for r in model['rows']])
    jb=np.asarray([r['joint_force_range'] for r in model['rows']],np.float32)
    def bad(x,b):return (x<b[:,0])|(x>b[:,1])
    qb=bad(q,np.asarray(j,np.float32))
    counts=dict(ctrl=int(bad(values[0],np.asarray(c,np.float32)).sum()),joint=int(qb.sum()),
                requested=int((bad(values[1],ab)&al).sum()),applied=int((bad(values[2],ab)&al).sum()),
                joint_applied=int(bad(values[3],jb).sum()),transmission=int(bad(values[4],jb).sum()),
                analytic_demand=int(bad(g*(u-q[:count].astype(np.float64)),f).sum()))
    escape=None if feedback else int(((q<a)|(q>b)).sum())
    result=dict(measurement_valid=True,counts=counts,reach_escape=escape,new_crossing=int((~qb[:-1]&qb[1:]).sum()),initial_outside=int(qb[0].sum()),
                demand_model_max_error=float(np.max(abs(values[1]-g*(u-q[:count].astype(np.float64))))),
                strict_range_screen_pass=not any(counts.values()) and (escape is None or escape==0),
                physical_safety_qualified=False,scientific_acceptance=False,runtime_authorized=False)
    if feedback:
        result.update(feedback_trace_only=True,reachability_certified=False,
                      conditional_feedback_trace=feedback_trace if feedback_bounds is not None else None)
        if feedback_bounds is not None:
            result['strict_range_screen_pass']=result['strict_range_screen_pass'] and all(
                x['trace_within_supplied_bounds'] for x in feedback_trace)
    if motion_bounds is not None:
        report=screen_motion_trace(np,q,v,*motion_bounds)
        result['motion_trace']=report
        result['strict_range_screen_pass']=result['strict_range_screen_pass'] and report['trace_within_supplied_bounds']
    return result

def warning_operand(np,x,destination,*,active,site):
    from .lf1_p1 import cast_witness
    need(type(site) is str and 0<len(site)<=256 and isinstance(x,np.ndarray) and x.size<=65536,'R4 cast scope')
    r=cast_witness(np,x,destination,active=active)
    r.update(site=site,actual_r2_warning_origin_verified=False,runtime_authorized=False)
    return r


# Held dynamic envelope: bounds are explicit external assumptions, never a
# certificate of candidate dynamics. No bound inferred from old endpoints.
MOTION_SCHEMA='LF1_R4_CONDITIONAL_MOTION_1'

def motion_inputs(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi,*,horizon=10):
    need(type(horizon) is int and horizon in (1,10),'R4 motion horizon')
    q,v,dv_lo,dv_hi,defect_lo,defect_hi=map(np.asarray,(q,v,dv_lo,dv_hi,defect_lo,defect_hi))
    need(q.shape==v.shape==(29,) and q.dtype==v.dtype==np.float32
         and all(x.shape==(horizon,29) and x.dtype==np.float64
                 for x in (dv_lo,dv_hi,defect_lo,defect_hi))
         and all(np.isfinite(x).all() for x in (q,v,dv_lo,dv_hi,defect_lo,defect_hi))
         and np.all(dv_lo<=dv_hi) and np.all(defect_lo<=defect_hi),'R4 motion input')
    return q,v,dv_lo,dv_hi,defect_lo,defect_hi

def conditional_motion_envelope(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi,*,horizon=10):
    """Outward-rounded conditional box for one or ten 2 ms steps.

    Assumptions: each actual velocity increment is in supplied dv bounds
    and each actual q_next-q-dt*v_next in supplied defect bounds.
    They must hold for the selected target and coupled contact dynamics.
    This is not a controller, a source of bounds, or a safety certificate.
    """
    q,v,dl,dh,el,eh=motion_inputs(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi,horizon=horizon)
    ql=[q.astype(np.float64)];qh=[ql[0].copy()]
    vl=[v.astype(np.float64)];vh=[vl[0].copy()]
    def down(x):return np.nextafter(x,-np.inf)
    def up(x):return np.nextafter(x,np.inf)
    with np.errstate(over='raise',invalid='raise'):
        for k in range(horizon):
            vl.append(down(vl[-1]+dl[k]));vh.append(up(vh[-1]+dh[k]))
            ql.append(down(down(ql[-1]+down(.002*vl[-1]))+el[k]))
            qh.append(up(up(qh[-1]+up(.002*vh[-1]))+eh[k]))
    ql,qh,vl,vh=map(np.stack,(ql,qh,vl,vh))
    need(all(np.isfinite(x).all() for x in (ql,qh,vl,vh))
         and np.all(ql<=qh) and np.all(vl<=vh),'R4 motion arithmetic')
    return dict(schema=MOTION_SCHEMA,q_lower=ql,q_upper=qh,v_lower=vl,v_upper=vh,
                reach_lo=ql.min(axis=0),reach_hi=qh.max(axis=0),
                bounds_verified=False,reachability_certified=False,runtime_authorized=False)

def read_motion_envelope(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi,packet,*,horizon=10):
    """Independent scalar replay, including every intermediate state."""
    q,v,dl,dh,el,eh=motion_inputs(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi,horizon=horizon)
    fields=('q_lower','q_upper','v_lower','v_upper','reach_lo','reach_hi')
    need(type(packet) is dict and set(packet)==set(fields)|{'schema','bounds_verified','reachability_certified','runtime_authorized'}
         and packet['schema']==MOTION_SCHEMA and all(packet[k] is False for k in ('bounds_verified','reachability_certified','runtime_authorized')),'R4 motion packet')
    for k in fields:
        x=packet[k];shape=(29,) if k.startswith('reach_') else (horizon+1,29)
        need(isinstance(x,np.ndarray) and x.dtype==np.float64 and x.shape==shape and np.isfinite(x).all(),'R4 motion field '+k)
    for i in range(29):
        a=b=float(q[i]);c=d=float(v[i]);lower=a;upper=b
        def check(k):
            need(tuple(float(packet[n][k,i]) for n in fields[:4])==(a,b,c,d),'R4 motion scalar replay')
        check(0)
        for k in range(horizon):
            c=math.nextafter(c+float(dl[k,i]),-math.inf)
            d=math.nextafter(d+float(dh[k,i]),math.inf)
            a=math.nextafter(math.nextafter(a+math.nextafter(.002*c,-math.inf),-math.inf)+float(el[k,i]),-math.inf)
            b=math.nextafter(math.nextafter(b+math.nextafter(.002*d,math.inf),math.inf)+float(eh[k,i]),math.inf)
            check(k+1);lower=min(lower,a);upper=max(upper,b)
        need(packet['reach_lo'][i]==lower and packet['reach_hi'][i]==upper,'R4 motion hull')
    return dict(measurement_valid=True,bounds_verified=False,reachability_certified=False,
                physical_safety_qualified=False,runtime_authorized=False)

def screen_motion_trace(np,q_trace,v_trace,dv_lo,dv_hi,defect_lo,defect_hi,*,horizon=10):
    need(type(horizon) is int and horizon in (1,10),'R4 trace horizon')
    """Exact rational check of a supplied FP32 trace, not its native provenance."""
    from fractions import Fraction
    q,v=map(np.asarray,(q_trace,v_trace))
    need(q.shape==v.shape==(horizon+1,29) and q.dtype==v.dtype==np.float32
         and np.isfinite(q).all() and np.isfinite(v).all(),'R4 motion trace')
    _,_,dl,dh,el,eh=motion_inputs(np,q[0],v[0],dv_lo,dv_hi,defect_lo,defect_hi,horizon=horizon)
    def f(x):return Fraction.from_float(float(x))
    dt=f(.002);bad_v=bad_q=0
    for k in range(horizon):
        for i in range(29):
            delta=f(v[k+1,i])-f(v[k,i])
            defect=f(q[k+1,i])-f(q[k,i])-dt*f(v[k+1,i])
            bad_v+=int(not f(dl[k,i])<=delta<=f(dh[k,i]))
            bad_q+=int(not f(el[k,i])<=defect<=f(eh[k,i]))
    return dict(velocity_increment_violations=bad_v,position_defect_violations=bad_q,
                samples=29*horizon,trace_within_supplied_bounds=bad_v==bad_q==0,
                native_provenance_verified=False,bounds_verified=False,
                reachability_certified=False,physical_safety_qualified=False,runtime_authorized=False)


# WP2 held candidate; no worker, grant or global configuration mutation.
WP2_MODE='LF1_WP2_FACTORED_ARMIJO_V1'


def _wp2_input_valid(jax,jp,mass,jac,aref,fs,d,fl,bilateral,friction,a,g,p,*,research_wide=False):
    """Canonical input check, also used before a zero-iteration exit."""
    need(type(research_wide) is bool,'WP2 research precision mode')
    need(jax.config.x64_enabled,'WP2 scoped x64 required')
    dtype=jp.float64 if research_wide else jp.float32
    for x,shape in ((mass,(35,35)),(jac,(96,35)),(aref,(96,)),(fs,(35,)),
                    (d,(96,)),(fl,(96,)),(a,(35,)),(g,(35,)),(p,(35,))):
        need(x.dtype==dtype and x.shape==shape,'WP2 FP32 input schema' if not research_wide else 'WP2 FP64 research input schema')
    for x in (bilateral,friction):
        need(x.dtype==jp.bool_ and x.shape==(96,),'WP2 row schema')
    valid=jp.asarray(True)
    for x in (mass,jac,aref,fs,d,fl,a,g,p):valid=valid&jp.all(jp.isfinite(x))
    return valid&jp.all(d>=0)&jp.all(fl>=0)&jp.all(~(fl>0)|(friction&bilateral&(d>0)))&jp.all(mass==mass.T)


def wp2_search(jax,jp,mass,jac,aref,fs,d,fl,bilateral,friction,a,g,p,*,research_wide=False,adaptive=False,search_rule=None):
    """Bounded frozen-input search; status 1 accepted, 2 no descent,
    3 exhausted/no representable step, 4 invalid. All six trials are bounded.
    Explicit wide mode is offline only; default FP32 transport is unchanged.
    The separate NumPy reader/reference must not call this arithmetic.
    """
    need(type(adaptive) is bool and (not adaptive or research_wide),'WP4 adaptive search scope')
    need(search_rule is None or (type(search_rule) is str and
         search_rule==WP5_R5_SEARCH_RULE and research_wide and not adaptive),
         'WP5 R5 held search scope')
    valid=_wp2_input_valid(jax,jp,mass,jac,aref,fs,d,fl,bilateral,friction,a,g,p,research_wide=research_wide)
    m,j,r,f,k,l,z,grad,direction=(x.astype(jp.float64) for x in (mass,jac,aref,fs,d,fl,a,g,p))
    need(z.dtype==jp.float64,'WP2 FP64 delta unavailable')
    friction=l>0
    base=j@z-r
    smooth=m@z-f
    threshold=l/jp.where(friction&(k>0),k,1.)
    valid=valid&jp.all(jp.isfinite(base))&jp.all(jp.isfinite(smooth))
    direction_slope=grad@direction
    valid=valid&jp.isfinite(direction_slope)
    if search_rule is not None:
        # FP64 predictor of the convex piecewise-quadratic restriction to [0,1].
        # These are derivative breakpoints, not accepted objective trials.
        v=j@direction
        denom=jp.where(v!=0,v,1.)
        c1=jp.where(v!=0,jp.where(friction,(-threshold-base)/denom,
                    jp.where(~bilateral,-base/denom,1.)),1.)
        c2=jp.where(friction&(v!=0),(threshold-base)/denom,1.)
        knots=jp.sort(jp.concatenate((jp.array([0.,1.],dtype=jp.float64),
                     jp.clip(c1,0.,1.),jp.clip(c2,0.,1.))))
        y=base[None,:]+knots[:,None]*v[None,:]
        force=jp.where(friction,jp.clip(k*y,-l,l),
                       k*jp.where(bilateral,y,jp.minimum(y,0.)))
        curvature=direction@(m@direction)
        der=direction@smooth+knots*curvature+force@v
        idx=jp.clip(jp.sum(der<0,dtype=jp.int32),1,knots.shape[0]-1)
        lo,hi=knots[idx-1],knots[idx]
        dl,dh=der[idx-1],der[idx]
        alpha0=lo-dl*(hi-lo)/jp.where(dh>dl,dh-dl,1.)
        alpha0=jp.where(der[-1]<=0,1.,jp.clip(alpha0,lo,hi))
        # Compensated binary64 root refinement. Split each significand
        # into 26+27 bits by bitcast: the high-high and cross products
        # are representable, without a multiply/subtract cancellation.
        # No optimization_barrier (JAX 0.4.35 lacks its batching rule).
        def two_sum(a,b):
            s=a+b;t=s-a
            return s,(a-(s-t))+(b-t)
        def add(x,y):
            s,e=two_sum(x[0],y[0])
            return two_sum(s,(e+x[1])+y[1])
        def pair(x):return x,jp.zeros_like(x)
        def neg(x):return -x[0],-x[1]
        def split(x):
            bits=jax.lax.bitcast_convert_type(x,jp.uint64)
            h=jax.lax.bitcast_convert_type(bits&jp.uint64(0xfffffffff8000000),jp.float64)
            return h,x-h
        def mul(x,y):
            a,b=x[0],y[0];ah,al=split(a);bh,bl=split(b)
            prod=add(add(pair(ah*bh),pair(ah*bl)),add(pair(al*bh),pair(al*bl)))
            return add(prod,pair(a*y[1]+x[1]*b))
        def sum_pair(x):
            n=x[0].shape[-1];pad=2**(n-1).bit_length()-n
            pads=[(0,0)]*(x[0].ndim-1)+[(0,pad)]
            h,l=(jp.pad(t,pads) for t in x)
            while h.shape[-1]>1:
                h,l=add((h[...,::2],l[...,::2]),(h[...,1::2],l[...,1::2]))
            return h[...,0],l[...,0]
        def dot(x,y):return sum_pair(mul(x,y))
        def rounded(x):return x[0]+x[1]
        ex=add(dot(pair(j),pair(z)),neg(pair(r)))
        ev=dot(pair(j),pair(direction))
        el=dot(pair(direction),add(dot(pair(m),pair(z)),neg(pair(f))))
        ec=dot(pair(direction),dot(pair(m),pair(direction)))
        vv=rounded(ev);cc=rounded(ec)
        def stable_derivative(t):
            yy=add(ex,mul(pair(t),ev))
            ky=mul(pair(k),yy);yr=rounded(yy);kr=rounded(ky)
            active=jp.where(friction,jp.abs(kr)<l,bilateral|(yr<0.))
            sat=jp.where(kr<0.,-l,l)
            force=(jp.where(active,ky[0],jp.where(friction,sat,0.)),jp.where(active,ky[1],0.))
            der=rounded(add(add(el,mul(pair(t),ec)),dot(force,ev)))
            slope=cc+jp.sum(jp.where(active,k*vv*vv,0.))
            return der,slope
        d0,_=stable_derivative(jp.asarray(0.,jp.float64))
        d1,_=stable_derivative(jp.asarray(1.,jp.float64))
        def refine(_,t):
            dt,ct=stable_derivative(t)
            return jp.clip(t-dt/jp.where(ct>0.,ct,1.),0.,1.)
        alpha0=jax.lax.fori_loop(0,2,refine,alpha0)
        alpha0=jp.where(d1<=0.,1.,alpha0)
        def bracket(t):
            lo=jp.maximum(0.,t-1e-10);hi=jp.minimum(1.,t+1e-10)
            dl,_=stable_derivative(lo);dh,_=stable_derivative(hi)
            return (t>0.)&(t<=1.)&jp.isfinite(dl)&jp.isfinite(dh)&(dl<=0.)&((hi==1.)|(dh>=0.))
        # A bounded, derivative-only fallback for a segment crossing. Under
        # vmap the while-loop stops when all active lanes have a bracket.
        def pending(state):return (state[0]<36)&~state[4]&(direction_slope<0.)
        def bisect(state):
            i,lo,hi,_,_=state;mid=(lo+hi)*.5;dm,_=stable_derivative(mid)
            return i+1,jp.where(dm<0.,mid,lo),jp.where(dm<0.,hi,mid),mid,bracket(mid)
        _,_,_,alpha0,ok=jax.lax.while_loop(pending,bisect,
            (jp.asarray(0,jp.int32),jp.asarray(0.,jp.float64),jp.asarray(1.,jp.float64),alpha0,bracket(alpha0)))
        step_valid=jp.isfinite(d0)&jp.isfinite(d1)&jp.isfinite(cc)&(cc>0.)&(d0<0.)&ok
        valid=valid&((direction_slope>=0)|step_valid)
    status=jp.where(~valid,4,jp.where(direction_slope<0,0,2)).astype(jp.int32)
    # Fixed six slots, valid prefix; count includes only evaluated positive trials.
    initial=(jp.asarray(0,jp.int32),status,a,jp.zeros((6,3),jp.float64),jp.zeros((6,),jp.bool_),jp.zeros((6,35),a.dtype))
    def cond(state):return (state[0]<6)&(state[1]==0)
    def body(state):
        i,_,selected,trace,representable,trials=state
        alpha=jp.asarray((1.,.5,.25,.125,.0625,.03125),dtype=a.dtype)[i]
        if search_rule is not None:
            alpha=alpha*alpha0
        if adaptive:
            # Keep the first five trials; change only the final half-step
            # when the rejected point predicts Armijo failure.
            previous_change,previous_slope=trace[4,1],trace[4,2]
            denom=2.*(previous_change-previous_slope)
            valid_fit=(previous_slope<0)&(denom>0)&jp.isfinite(denom)
            estimate=(-previous_slope*.0625)/jp.where(valid_fit,denom,1.)
            grid=jp.asarray((.03125,.015625,.0078125,.00390625,.001953125,.0009765625),dtype=a.dtype)
            selected_alpha=jp.max(jp.where(grid<=estimate,grid,grid[-1]))
            fallback=valid_fit&((previous_change+previous_slope)>2e-4*previous_slope)
            alpha=jp.where((i==5)&fallback,selected_alpha,alpha)
        trial=a+alpha*p
        delta=trial.astype(jp.float64)-z
        dx=j@delta;y=base+dx
        c0=jp.where(bilateral,base,jp.minimum(base,0.))
        c1=jp.where(bilateral,y,jp.minimum(y,0.))
        cd=jp.where(bilateral|((base<0)&(y<0)),dx,c1-c0)
        penalty=.5*k*cd*(c0+c1)
        u0,u1=jp.abs(base),jp.abs(y)
        h0,h1=jp.minimum(u0,threshold),jp.minimum(u1,threshold)
        cross=.5*k*(h1-h0)*(h1+h0)+l*(jp.maximum(u1-threshold,0.)-jp.maximum(u0-threshold,0.))
        quadratic=(u0<=threshold)&(u1<=threshold)
        saturated=(u0>=threshold)&(u1>=threshold)&(jp.sign(base)==jp.sign(y))
        huber=jp.where(quadratic,.5*k*dx*(base+y),jp.where(saturated,l*jp.sign(base)*dx,cross))
        change=delta@smooth+.5*delta@(m@delta)+jp.sum(jp.where(friction,huber,penalty))
        slope=grad@delta
        moved=jp.any(trial!=a)
        finite=jp.all(jp.isfinite(trial))&jp.isfinite(change)&jp.isfinite(slope)
        accept=finite&moved&(slope<0)&(change<0)&(change<=1e-4*slope)
        next_status=jp.where(~finite,4,jp.where(accept,1,0)).astype(jp.int32)
        return i+1,next_status,jp.where(accept,trial,selected),trace.at[i].set(jp.stack((alpha.astype(jp.float64),change,slope))),representable.at[i].set(moved),trials.at[i].set(trial)
    count,status,selected,trace,moved,trials=jax.lax.while_loop(cond,body,initial)
    status=jp.where(status==0,3,status).astype(jp.int32)
    return selected,dict(status=status,count=count,points=trace,representable=moved,trials=trials)


def project_wp2_solver(raw, *, research_cap=3, research_wide=False):
    """Reuse the pinned WP1 projection. Cap12 is frozen-input research only.

    Wide context is explicit held research, not a physical carry or runtime grant.
    """
    need(type(research_cap) is int and research_cap in (3,12),'WP2 research budget')
    need(type(research_wide) is bool,'WP2 solver research precision mode')
    from .lf1_r4_solver_exit_witness import project_reference_solve
    out=project_reference_solve(raw)
    def rep(old,new):
        nonlocal out
        need(out.count(old)==1,'WP2 solver projection anchor');out=out.replace(old,new)
    rep('def solve_with_exit_witness(m: Model, d: Data):','def solve_with_wp2(m: Model, d: Data):')
    rep('''  def cond(ctx: _Context) -> jax.Array:
    improvement = _rescale(m, ctx.prev_cost - ctx.cost)
    gradient = _rescale(m, math.norm(ctx.grad))

    done = ctx.solver_niter >= m.opt.iterations
    done |= improvement < m.opt.tolerance
    done |= gradient < m.opt.tolerance

    return ~done''','''  def cond(carry):
    ctx, history, status = carry
    gradient = _rescale(m, math.norm(ctx.grad))
    need(gradient.dtype==jp.float32,'WP2 gradient scale dtype')
    return (ctx.solver_niter < 3) & jp.isfinite(gradient) & (gradient >= m.opt.tolerance) & (status <= 1)''')
    rep('  def body(ctx: _Context) -> _Context:\n    ctx = _linesearch(m, d, ctx)',
        '  def advance(ctx: _Context) -> _Context:')
    rep('    return ctx\n\n  # warmstart:', '''    return ctx

  def body(carry):
    ctx, history, status = carry
    i=ctx.solver_niter
    trial, receipt=wp2_linesearch(m,d,ctx)
    def accepted(c):
      # Reconstruct context from actual rounded acceleration, not alpha*p.
      return advance(c.replace(qacc=trial,Ma=support.mul_m(m,d,trial),
                              Jaref=d.efc_J@trial-d.efc_aref))
    updated=jax.lax.cond(receipt['status']==1,accepted,
                         lambda c:c,ctx)
    history={**{k:history[k].at[i].set(v) for k,v in receipt.items()},
             'start':history['start'].at[i].set(ctx.qacc),
             'grad':history['grad'].at[i].set(ctx.grad),
             'direction':history['direction'].at[i].set(ctx.search),
             'result':history['result'].at[i].set(updated.qacc),
             'scaled_gradient':history['scaled_gradient'].at[i].set(_rescale(m,math.norm(ctx.grad))),
             'post_Ma':history['post_Ma'].at[i].set(updated.Ma),
             'post_Jaref':history['post_Jaref'].at[i].set(updated.Jaref),
             'post_grad':history['post_grad'].at[i].set(updated.grad)}
    status=jp.where(wp2_context_valid(updated),receipt['status'],4).astype(jp.int32)
    return updated,history,status

  need(jax.config.x64_enabled,'WP2 scoped x64 required at solve trace')
  need(m.opt.tolerance.dtype==m.stat.meaninertia.dtype==jp.float32,'WP2 scale dtype')
  if (m.nv!=35 or d.nefc!=96 or m.opt.iterations!=3 or m.opt.ls_iterations!=5
      or m.opt.cone!=ConeType.PYRAMIDAL or m.opt.solver!=SolverType.NEWTON
      or int(m.opt.disableflags)!=16384 or support.is_sparse(m)
      or not (m.dof_hasfrictionloss.any() or m.tendon_hasfrictionloss.any())
      or not 0<=d.ne<=d.ne+d.nf<=96):
    raise ValueError('WP2 outside held R15 model scope; no fallback')
  # warmstart:''')
    rep('''  ctx = _Context.create(m, d)
  initial_ctx = ctx
  if m.opt.iterations == 1:
    ctx = body(ctx)
  else:
    ctx = jax.lax.while_loop(cond, body, ctx)''','''  ctx = _Context.create(m, d)
  need(warm.cost.dtype==smth.cost.dtype==jp.float32,'WP2 warmstart cost dtype')
  ctx=ctx.replace(solver_niter=jp.asarray(0,jp.int32),prev_cost=jp.asarray(ctx.prev_cost,jp.float32))
  initial_ctx = ctx
  history={'status':jp.zeros((3,),jp.int32),'count':jp.zeros((3,),jp.int32),
           'points':jp.zeros((3,6,3),jp.float64),'representable':jp.zeros((3,6),jp.bool_),
           'trials':jp.zeros((3,6,35),jp.float32),'scaled_gradient':jp.zeros((3,),jp.float32),
           'post_Jaref':jp.zeros((3,96),jp.float32),
           **{k:jp.zeros((3,35),jp.float32) for k in ('start','grad','direction','result','post_Ma','post_grad')}}
  status=jp.where(wp2_context_valid(ctx)&wp2_initial_valid(m,d,ctx,warm,smth),0,4).astype(jp.int32)
  ctx,history,status=jax.lax.while_loop(cond,body,(ctx,history,status))''')
    rep('  gradient = _rescale(m, math.norm(ctx.grad))\n  return d, dict(',
        '  gradient = _rescale(m, math.norm(ctx.grad))\n  status=jp.where(jp.isfinite(gradient),status,4).astype(jp.int32)\n  return d, dict(')
    rep('and not (m.opt.disableflags & DisableBit.FRICTIONLOSS),dtype=jp.bool_))',
        '''and not (m.opt.disableflags & DisableBit.FRICTIONLOSS),dtype=jp.bool_)), dict(
      history=history,termination=jp.where(status==4,5,jp.where(status==2,3,jp.where(status==3,4,
          jp.where(gradient<m.opt.tolerance,1,2)))).astype(jp.int32),
      status=status,attempts=jp.sum(history['status']!=0,dtype=jp.int32))''')
    if research_cap==12:
        # Only budget/receipt capacity change; all candidate arithmetic is shared.
        rep('ctx.solver_niter < 3','ctx.solver_niter < 12')
        rep('m.opt.iterations!=3','m.opt.iterations!=12')
        need(out.count('jp.zeros((3,')==8,'WP2 history capacity anchors')
        out=out.replace('jp.zeros((3,','jp.zeros((12,')
    if research_wide:
        # Widen local inputs before the pinned Context creates its Hessian,
        # cost and gradient. Retain the input Data outside this solve.
        rep('  # warmstart:', '''  source_data=d
  solve_fields=('qM','efc_J','efc_aref','qfrc_smooth','efc_D',
                'efc_frictionloss','qacc','qacc_smooth','qacc_warmstart',
                'efc_force','qfrc_constraint')
  for k in solve_fields:
    need(getattr(d,k).dtype in (jp.float32,jp.float64),'WP2 source precision '+k)
  d=d.replace(**{k:getattr(d,k).astype(jp.float64) for k in solve_fields})
  # warmstart:''')
        rep("need(gradient.dtype==jp.float32,'WP2 gradient scale dtype')",
            "need(gradient.dtype==jp.float64,'WP2 gradient scale dtype')")
        rep("need(warm.cost.dtype==smth.cost.dtype==jp.float32,'WP2 warmstart cost dtype')",
            "need(warm.cost.dtype==smth.cost.dtype==jp.float64,'WP2 warmstart cost dtype')")
        rep('prev_cost=jp.asarray(ctx.prev_cost,jp.float32)',
            'prev_cost=jp.asarray(ctx.prev_cost,jp.float64)')
        for suffix in ('6,35','96','35'):
            rep(f'jp.zeros(({research_cap},{suffix}),jp.float32)',
                f'jp.zeros(({research_cap},{suffix}),jp.float64)')
        rep(f"'scaled_gradient':jp.zeros(({research_cap},),jp.float32)",
            f"'scaled_gradient':jp.zeros(({research_cap},),jp.float64)")
        rep('  return d, dict(','''  returned=source_data.replace(qacc=d.qacc,qacc_warmstart=d.qacc_warmstart,
      efc_force=d.efc_force,qfrc_constraint=d.qfrc_constraint)
  return returned, dict(''')
    compile(out,'<WP2 held solver>','exec')
    return out


def bind_wp2_forward(solver,forward,adapter_raw,solver_raw,forward_raw,jax,jp,original_adapter,*,research_wide=False,research_cap=3,adaptive=False,search_rule=None):
    """Private held forward factory; no import of MJX, global patch or dispatch.
    Consumer must independently bind model provenance, resources and authority.
    Scoped x64 must surround trace and execution; unsupported dtype fails closed.
    """
    from pathlib import Path
    from .lf1_r4_solver_exit_witness import project_alpha_adapter,CRB_ADAPTER_BLOB
    import hashlib
    from .lf1_r4_r3_held import project_forward
    need(jax.config.x64_enabled,'WP2 scoped x64 required')
    need(solver._linesearch is original_adapter and forward.solver is solver
         and solver.solve.__globals__.get('_linesearch') is original_adapter,'WP2 live baseline binding')
    for path,raw in ((solver.__file__,solver_raw),(forward.__file__,forward_raw),
                     (original_adapter.__code__.co_filename,adapter_raw)):
        need(Path(path).read_bytes()==raw,'WP2 imported source origin')
    # CRB changes only the spatial suffix of model_binding.py. Retain the
    # original projection pin for historical sources; the reviewed CRB blob
    # is a separate exact pin, not an unrestricted function-only whitelist.
    crb_binding=hashlib.sha1(b'blob '+str(len(adapter_raw)).encode()+b'\0'+adapter_raw).hexdigest()==CRB_ADAPTER_BLOB
    project_alpha_adapter(adapter_raw,crb_binding=crb_binding)  # validate, never call
    need(type(research_wide) is bool,'WP2 forward research precision mode')
    need(type(research_cap) is int and (research_cap==3 or (research_wide and research_cap==12)),
         'WP2 forward research budget')
    need(type(adaptive) is bool and (not adaptive or (research_wide and research_cap==12)),'WP4 adaptive forward scope')
    need(search_rule is None or (search_rule==WP5_R5_SEARCH_RULE and research_wide and
         research_cap==12 and not adaptive),'WP5 R5 held forward scope')
    dtype=jp.float64 if research_wide else jp.float32
    def context_valid(ctx):
        valid=jp.asarray(True)
        for k in ('qacc','Ma','Jaref','grad','Mgrad','search','efc_force','qfrc_constraint','gauss','cost'):
            x=getattr(ctx,k)
            need(x.dtype==dtype,'WP2 context FP32 '+k if not research_wide else 'WP2 context FP64 '+k)
            valid=valid&jp.all(jp.isfinite(x))
        return valid
    def args(m,d,ctx):
        rows=jp.arange(96,dtype=jp.int32)
        return (solver.support.full_m(m,d),d.efc_J,d.efc_aref,d.qfrc_smooth,
                d.efc_D,d.efc_frictionloss,rows<d.ne+d.nf,(rows>=d.ne)&(rows<d.ne+d.nf),
                ctx.qacc,ctx.grad,ctx.search)
    def initial_valid(m,d,ctx,warm,smth):
        return (_wp2_input_valid(jax,jp,*args(m,d,ctx),research_wide=research_wide)&jp.all(jp.isfinite(d.qacc_warmstart))
                &jp.all(jp.isfinite(d.qacc_smooth))&jp.isfinite(warm.cost)&jp.isfinite(smth.cost)
                &jp.isfinite(m.opt.tolerance)&(m.opt.tolerance>0)
                &jp.isfinite(m.stat.meaninertia)&(m.stat.meaninertia>0))
    def search(m,d,ctx):
        return wp2_search(jax,jp,*args(m,d,ctx),research_wide=research_wide,adaptive=adaptive,search_rule=search_rule)
    scope=dict(vars(solver),need=need,wp2_linesearch=search,wp2_context_valid=context_valid,
               wp2_initial_valid=initial_valid)
    exec(compile(project_wp2_solver(solver_raw,research_cap=research_cap,research_wide=research_wide),'<WP2 held solver>','exec'),scope)
    fs=dict(vars(forward),solve_with_witness=scope['solve_with_wp2'])
    exec(compile(project_forward(forward_raw),'<WP2 held forward>','exec'),fs)
    return fs['forward_with_witness']


class WP2OperationJournal:
    """Held per-control durable operation witness, no native authority.

    The outer one-use worker must reserve the unique control directory,
    bind the exact reviewed plan, and own the global eight-control order.
    Reuse the canonical exclusive fsync writer. BEGIN without END is unknown
    completion, never a retry opportunity. This object does not dispatch.
    """
    def __init__(self,out,plan_sha256,control_index,*,horizon=10,full_control=False,wp4=False,
                 wp5_lanes=None,wp5_reset=False,compact=False,c2_held=False,scan_held=False,lane_local=False):
        from .lf1_p1_chain import directory
        from .lf1_p0 import digest
        self.out=directory(out)
        wp5=wp5_lanes is not None
        need(type(wp5_reset) is bool and (not wp5_reset or wp5),'WP5 journal reset scope')
        need(type(horizon) is int and horizon in ((0,) if wp5_reset else (1,10)),'WP2/WP3 operation horizon')
        need(type(full_control) is bool and (not full_control or horizon==10),'WP3 full-control journal scope')
        need(type(wp4) is bool and (not wp4 or full_control),'WP4 journal scope')
        if wp5:
            need(not wp4 and type(wp5_lanes) is int and 1<=wp5_lanes<=WP5_SHARD and
                 ((wp5_reset and not full_control) or
                  (not wp5_reset and full_control)),'WP5 held journal scope')
        cap=(48 if wp5_reset else 32) if wp5 else (2 if wp4 else 1 if full_control else 2 if horizon==1 else 8)
        need(not any(self.out.iterdir()) and digest(plan_sha256) and
             type(control_index) is int and 0<=control_index<cap,'WP2 operation reservation')
        self.horizon=horizon;self.full_control=full_control;self.wp4=wp4
        self.plan=plan_sha256;self.index=control_index
        need(type(compact) is bool and (not compact or wp5),'WP5 compact journal scope')
        self.compact=compact
        need(type(c2_held) is bool and (not c2_held or (wp5 and full_control and not wp5_reset and compact)),
             'WP5 held C2 journal scope')
        self.c2_held=c2_held
        need(type(scan_held) is bool and (not scan_held or c2_held),'WP5 scan journal mode')
        self.scan_held=scan_held
        need(type(lane_local) is bool and (not lane_local or c2_held),'WP5 lane-local journal scope')
        self.lane_local=lane_local
        self.nf=0;self.ni=0;self.step_attempts=0;self.pending_kind=None
        self.wp5=wp5;self.wp5_reset=wp5_reset;self.failed=False
        self.lanes=wp5_lanes if wp5 else (3 if not full_control and horizon==10 and control_index%4==3 else 1)
        self.next=0;self.pending=False;self.attempts=0;self.trials=0
        if lane_local:
            self.active_ids=list(range(self.lanes));self.accepted_substeps=[0]*self.lanes
            self.terminal_at=[-1]*self.lanes;self.step_terminal=False;self.endpoint_done=False

    def scan(self,step,*,binding=None,rows=None,lane_codes=None,post=None):
        """Durable reservation before a suffix dispatch and its exact summary after."""
        from .lf1_p0 import digest
        from .lf1_p1_chain import write_packet
        from .lf1_r4_diagnostic_binding import canon
        need(self.scan_held and (not self.lane_local or (all(x<0 for x in self.terminal_at) and not self.endpoint_done))
             and not self.pending and not self.failed and step==self.ni and
             self.step_attempts==0 and 0<=step<=self.horizon and (binding is None)!=(rows is None),
             'WP5 scan journal scope')
        prefix=dict(plan_sha256=self.plan,control_index=self.index,step=step,sequence=self.next,lanes=self.lanes)
        stamp=self.out/('scan_%02d'%step)
        if rows is None:
            need(digest(binding) and lane_codes is None and post is None and not hasattr(self,'scan_pending'),
                 'WP5 scan begin binding')
            write_packet(stamp.with_suffix('.begin'),canon(dict(prefix,input_sha256=binding)),4096)
            self.scan_pending=prefix
        else:
            need(getattr(self,'scan_pending',None)==prefix,'WP5 scan end binding')
            need(type(lane_codes) is list and len(lane_codes)==len(rows)==self.horizon+1 and
                 all(type(c) is list and len(c)==self.lanes for c in lane_codes),'WP5 scan lane disposition inventory')
            result=dict(prefix,rows=rows,lane_codes=lane_codes)
            if post is not None:
                tick,flags,operands=post
                need(step<=tick<self.horizon and rows[tick][4] in (2,5,8)
                     and len(flags)==self.lanes and all(type(x) is int and 0<=x<=3 for x in flags)
                     and all(bool(x)==(code==8) for x,code in zip(flags,lane_codes[tick])),
                     'WP5 scan post-Euler failure attribution')
                result['post']=dict(tick=tick,flags=flags,receipt=write_packet(
                    stamp.with_suffix('.post'),operands,128<<10))
            write_packet(stamp.with_suffix('.end'),canon(result),4096)
            del self.scan_pending
    def __call__(self,phase,kind,index,lanes,detail,*,lane_ids=None):
        from .lf1_p1_chain import write_packet
        from .lf1_r4_diagnostic_binding import canon
        need(not self.failed,'WP5 journal write failed; no retry')
        if self.c2_held:
            ids=list(range(self.lanes)) if lane_ids is None else lane_ids
            need(type(ids) is list and len(ids)==lanes and all(type(x) is int and 0<=x<self.lanes for x in ids)
                 and ids==sorted(set(ids)) and bool(ids),'WP5 C2 operation lane IDs')
            if self.lane_local:
                # Close lanes only after an evaluated attempt. Terminal is a
                # lifecycle event, not an Euler call or a solver count.
                ready=self.ni==self.horizon or not self.active_ids
                allowed=not self.endpoint_done and (
                    (kind=='forward' and not ready and not self.step_terminal and index==self.nf
                     and self.step_attempts<5 and
                     (ids==self.active_ids if self.step_attempts==0 else set(ids)<=set(self.previous_ids))) or
                    (kind=='terminal' and not ready and not self.step_terminal and index==self.ni
                     and self.step_attempts>0 and set(ids)<=set(self.active_ids)&set(self.previous_ids)) or
                    (kind=='euler' and not ready and index==self.ni and self.step_attempts>0
                     and ids==self.active_ids) or
                    (kind=='endpoint' and ready and index==self.nf and ids==list(range(self.lanes))))
                need(phase in ('BEGIN','END') and self.next<7*self.horizon+1 and allowed
                     and (phase=='BEGIN' or (ids==self.pending_ids and self.pending_kind==kind)),
                     'WP5 lane-local operation order')
            else:
                need((ids==list(range(self.lanes)) if kind=='euler' or self.step_attempts==0 else
                      set(ids)<=set(self.previous_ids)) and (phase=='BEGIN' or ids==self.pending_ids),
                     'WP5 C2 operation lane order')
                allowed=(kind=='forward' and index==self.nf and
                    self.step_attempts<(5 if self.ni<self.horizon else 1)) or (
                    kind=='euler' and index==self.ni and self.ni<self.horizon and self.step_attempts>0)
                need(phase in ('BEGIN','END') and self.next<6*self.horizon+1 and
                     allowed and (phase=='BEGIN' or self.pending_kind==kind),'WP5 C2 operation order')
        else:
            need(lane_ids is None,'WP2 historical journal lane scope')
            need(phase in ('BEGIN','END') and self.next<2*self.horizon+1 and index==self.next//2 and
                 kind==('forward' if self.next%2==0 else 'euler') and lanes==self.lanes,
                 'WP2 operation order')
        need((phase=='BEGIN') is (not self.pending),'WP2 operation phase')
        if phase=='BEGIN':
            need(detail=={},'WP2 operation begin payload')
        elif kind in ('forward','endpoint'):
            need(type(detail) is dict and set(detail)=={'attempts','positive_trials'} and
                 all(type(v) is int for v in detail.values()) and
                 0<=detail['attempts']<=12*lanes and
                 0<=detail['positive_trials']<=6*detail['attempts'],'WP2 operation solver counts')
        else:need(detail=={},'WP2 operation Euler payload')
        row=dict(plan_sha256=self.plan,control_index=self.index,sequence=self.next,
                 phase=phase,kind=kind,index=index,lanes=lanes,detail=detail)
        if self.c2_held:row['lane_ids']=ids
        if self.wp4:row['scope']='WP4_DYNAMIC_M1'
        if self.wp5:row['scope']='WP5_C2_LANE_LOCAL_M1' if self.lane_local else ('WP5_C2_HELD_M1' if self.c2_held else ('WP5_CANONICAL_RESET_M1' if self.wp5_reset else 'WP5_FRESH_BATCH_M1'))
        try:
            if self.compact:
                import os
                from .lf1_p1_transaction import _sync_directory
                raw=canon(row)+b'\n'
                need(len(raw)<=4096,'WP5 journal record cap')
                first=self.next==0 and phase=='BEGIN'
                flags=os.O_WRONLY|os.O_APPEND|os.O_NOFOLLOW|os.O_NONBLOCK
                if first:flags|=os.O_CREAT|os.O_EXCL
                with os.fdopen(os.open(self.out/'events.jsonl',flags,0o600),'ab',buffering=0) as file:
                    import stat
                    st=os.fstat(file.fileno())
                    need(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and
                         st.st_size==getattr(self,'offset',0),'WP5 journal append position')
                    need(file.write(raw)==len(raw),'WP5 journal short append')
                    os.fsync(file.fileno())
                    self.offset=st.st_size+len(raw)
                if first:_sync_directory(self.out)
            else:
                write_packet(self.out/('%02d.%s'%(self.next,phase.lower())),canon(row),4096)
        except BaseException:
            if self.wp5:self.failed=True
            raise
        if phase=='BEGIN':
            self.pending=True;self.pending_kind=kind
            if self.c2_held:self.pending_ids=ids
        else:
            if kind in ('forward','endpoint'):
                if self.c2_held:self.previous_ids=ids
                self.attempts+=detail['attempts'];self.trials+=detail['positive_trials']
                self.nf+=1
                if kind=='endpoint':self.endpoint_done=True
                else:self.step_attempts+=1
            elif kind=='terminal':
                for i in ids:self.terminal_at[i]=self.ni
                self.active_ids=[i for i in self.active_ids if i not in ids]
                self.step_terminal=True
            else:
                if self.lane_local:
                    for i in ids:self.accepted_substeps[i]+=1
                    self.step_terminal=False
                self.ni+=1;self.step_attempts=0
            self.next+=1;self.pending=False;self.pending_kind=None


def wp5_correction_lanes(jax,jp,tree,indices,*,width,replacement=None):
    """Canonical C2 gather/scatter on every lane-axis leaf, never on model arrays.

    The caller proves sorted unique in-range IDs from the viability gate;
    this shared kernel binds the Data and solver-result ABI, not authority.
    """
    need(type(width) is int and 1<=width<=WP5_SHARD and indices.ndim==1 and
         1<=indices.shape[0]<=width and indices.dtype==jp.int32,'WP5 C2 gather index schema')
    xs,structure=jax.tree_util.tree_flatten(tree)
    need(all(x.ndim>0 and x.shape[0]==width for x in xs),'WP5 C2 full Data lane axis')
    if replacement is None:return jax.tree_util.tree_map(lambda x:x[indices],tree)
    ys,other=jax.tree_util.tree_flatten(replacement)
    need(structure==other and len(xs)==len(ys),'WP5 C2 selective tree identity')
    out=[]
    for old,new in zip(xs,ys):
        need(new.shape==(indices.shape[0],)+old.shape[1:] and old.dtype==new.dtype,
             'WP5 C2 selective result schema')
        merged=old.at[indices].set(new)
        need(merged.shape==old.shape and merged.dtype==old.dtype and
             getattr(merged,'weak_type',False)==getattr(old,'weak_type',False),
             'WP5 C2 selective carry schema')
        out.append(merged)
    return jax.tree_util.tree_unflatten(structure,out)


def wp2_control_capture(jax,jp,forward,euler,full_m,sample,contact_sample,model,initial,target,*,research_carry,research_batch=False,interface_only=False,strict_physical=False,operation=None,horizon=10,viability_model=None,requested_target=None,full_control=False,terminal_views=False,reset_only=False,c2_held=False,c2_compact_capture=False,c2_geometry=None,c2_profile=None,compiled_forward=None,c2_coupled=False,force_only_first=False,recover_closing_gap=False,held_scan=None,scan_point_recheck=False,first_braking_target=None):
    """Held host qualification; optional whole-batch gate, no worker or admission.

    R3 capture is immutable. Reuse its receipt and physical capture primitives,
    but stop before Euler on an invalid solve. The caller binds pinned callbacks.
    No partial control becomes a successor. A failed raw packet can be nonfinite.
    """
    from .lf1_r4_r3_held import pack_exit
    from .lf1_r4_solver_attribution import capture_pair
    import numpy as np
    from .lf1_r4_solver_witness import STEPS
    # Actual G1 C2 requires a claimed physical or direct-pilot worker.
    need(type(c2_held) is bool,'WP5 C2 held mode')
    c2_worker=_WP5_C2_PHYSICAL_WORKER is not None or _wp5_pilot_active() or _wp5_continuation_active()
    lane_local=isinstance(operation,WP2OperationJournal) and operation.lane_local
    # The actual lane-local path is admitted only by the exact scratch
    # worker claim below; historical and physical-only scopes stay distinct.
    need(not lane_local or (c2_held and research_batch and full_control and terminal_views
         and operation.scan_held==(held_scan is not None) and
         ((getattr(model,'nq',None)!=36 and jax.default_backend()=='cpu' and compiled_forward is None) or
          (getattr(model,'nq',None)==36 and (_wp5_pilot_active() or _wp5_continuation_active()) and jax.default_backend()=='gpu'
           and compiled_forward is not None and held_scan is not None))),
         'WP5 lane-local native claim required')
    actual_scan=held_scan is not None and getattr(model,'nq',None)==36
    need(held_scan is None or (callable(held_scan) and c2_held and c2_coupled and
         isinstance(operation,WP2OperationJournal) and operation.scan_held and
         ((actual_scan and c2_worker and jax.default_backend()=='gpu') or
          (not actual_scan and jax.default_backend()=='cpu'))),'WP5 scan/C2 fixture dispatch scope')
    need(type(scan_point_recheck) is bool and (not scan_point_recheck or held_scan is not None),
         'WP5 scan point recheck scope')
    need(type(c2_compact_capture) is bool and (not c2_compact_capture or (c2_held and research_batch)),
         'WP5 C2 compact capture scope')
    if c2_held:
        import os
        need(not interface_only and not reset_only and full_control and strict_physical and
             research_carry=='M1' and (operation is None or
                 (research_batch and isinstance(operation,WP2OperationJournal) and operation.c2_held))
             and 'LF0_NATIVE_ROLE' not in os.environ and
             ((getattr(model,'nq',None)!=36 and jax.default_backend()=='cpu') or
              (getattr(model,'nq',None)==36 and c2_worker and
               research_batch and c2_compact_capture and jax.default_backend()=='gpu')),
             'WP5 C2 actual runtime HELD')
    need((c2_geometry is None)==(c2_profile is None) and
         (c2_geometry is None or (c2_held and research_batch and operation is not None and
          callable(c2_geometry) and type(c2_profile) is set)),
         'WP5 C2 geometry/profile scope')
    need(type(c2_coupled) is bool and (not c2_coupled or (c2_held and c2_geometry is not None)),
         'WP5 C2 coupled capture scope')
    # New objectives are available to the existing CPU coordinator fixture only.
    # Actual G1 remains bound to its reviewed physical-plan rule until a new
    # explicit scope binds producer, persisted reader and authorization.
    need(type(force_only_first) is bool and type(recover_closing_gap) is bool and
         (not force_only_first or (c2_coupled and getattr(model,'nq',None)!=36)) and
         (not recover_closing_gap or force_only_first),
         'WP5 held capture proposal mode')
    need(compiled_forward is None or (type(compiled_forward) is _WP5CompiledForward and
         compiled_forward.model is model and research_batch and operation is not None and
         c2_worker and (c2_held or reset_only) and
         (reset_only or callable(compiled_forward.integrate))),
         'WP5 C2 persistent physical provider scope')
    if c2_held and getattr(model,'nq',None)==36:
        need(c2_geometry is not None and compiled_forward is not None,
             'WP5 C2 actual geometry and compiled guard required')
    need(type(reset_only) is bool and (not reset_only or
         (horizon==0 and research_carry=='M1' and strict_physical and not full_control and
          type(research_batch) is bool)),'WP5 reset capture scope')
    need(type(horizon) is int and horizon in ((0,) if reset_only else (1,STEPS)),
         'WP2/WP3 capture horizon')
    # No consumed WP2/WP4 authority can execute a WP5 reset. The common
    # numerical path is available for abstract and non-G1 fixture use.
    wp5_actual=not interface_only and getattr(model,'nq',None)==36 and (reset_only or (full_control and research_batch))
    require_cached=True
    joint_proposal=lane_local
    closing_gap_steps=None
    point_joint_braking=False
    multi_joint_braking=False
    joint_reserve=0.
    if wp5_actual:
        need(isinstance(operation,WP2OperationJournal) and operation.wp5 and
             operation.wp5_reset==reset_only and operation.compact and terminal_views,
             'WP5 actual canonical reset dispatch HELD' if reset_only else
             'WP5 actual batch full-control dispatch HELD')
        if c2_worker:
            context=wp5_c2_physical_live(operation=operation)
            plan=context['claim']['plan']
            need(lane_local==(not reset_only and plan['schema'] in (WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE) and
                 plan.get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1'),
                 'WP5 actual lane-local plan binding')
            if plan['schema'] in (WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE):
                need(plan['forward_compile_rule']=='LAZY_EXACT_ABI_V1','WP5 pilot forward compile scope')
                need(plan['joint_proposal_rule']=='SAME_STATE_JOINT_BRAKING_V1',
                     'WP5 pilot joint braking scope')
                need(plan['closing_gap_proposal_steps']==11,'WP5 pilot closing-gap proposal scope')
                require_cached=False
                joint_proposal=c2_held and c2_coupled
                if joint_proposal:
                    force_only_first=recover_closing_gap=True
                    closing_gap_steps=plan['closing_gap_proposal_steps']
                    need(plan['point_joint_braking'] in ('PREVIOUS_SOLVE_STOPPING_DISTANCE_V1',
                          'PREVIOUS_SOLVE_STOPPING_DISTANCE_MULTI_V2'),'WP5 pilot early joint proposal scope')
                    multi_joint_braking=plan['point_joint_braking']=='PREVIOUS_SOLVE_STOPPING_DISTANCE_MULTI_V2'
                    point_joint_braking=True
                    joint_reserve=plan['joint_hull_proposal_reserve_rad']
                    need(plan['previous_control_joint_braking'] is True and joint_reserve==0.,
                         'WP5 pilot previous control joint proposal scope')
            need(actual_scan==(plan['schema'] in
                  (WP5_C2_SCAN_PHYSICAL_SCOPE,WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE) and not reset_only),
                 'WP5 C2 native scan plan scope')
            need(scan_point_recheck==(actual_scan and plan.get('scan_point_rule')=='HOST_POINT_RECHECK_V1'),
                 'WP5 scan point recheck plan scope')
            if c2_held:
                rule=plan['interior_projection']
                need(rule in ('FP32_INWARD_EXCESS_V1','C2_COUPLED_CONTACT_TANGENT') and
                     c2_coupled==(rule=='C2_COUPLED_CONTACT_TANGENT'),'WP5 C2 live projection rule')
        else:wp5_live_worker(operation=operation)
    one=horizon==1
    need(type(full_control) is bool and (not full_control or
         (horizon==STEPS and research_carry=='M1')),
         'WP3 full-control M1 scope')
    need(type(terminal_views) is bool and (not terminal_views or ((full_control or reset_only) and not interface_only)),
         'WP4 explicit terminal view scope')
    # Only the held consumer requests both actual Data views. Default WP3
    # return contract stays unchanged, including every historical STOP.
    def carry_result(raw,evaluated=None):
        return dict(raw=raw,evaluated=evaluated) if terminal_views else raw
    viability=one or full_control
    need((viability_model is not None)==viability and (requested_target is not None)==viability and
         (not viability or (strict_physical and (not research_batch or full_control))),'WP3 viability capture scope')
    # Actual G1 full-control is gated by the distinct one-use worker chain.
    # A synthetic callback, raw journal, or a matched one-step grant cannot
    # authorize the 20 ms profile.
    actual_g1=not interface_only and getattr(model,'nq',None)==36
    if actual_g1:
        # Preserve the original full-control denial classification at the
        # shared gate. Missing authority must never reach either live worker.
        need(strict_physical is True and isinstance(operation,WP2OperationJournal),
             'WP3 full-control native HELD' if full_control else
             'WP2 actual physical gate and operation journal required')
        need(operation.wp4 is False or (operation.wp4 is True and full_control and terminal_views),
             'WP4 actual dispatch requires full-control terminal views')
    if full_control and actual_g1 and not wp5_actual:
        if operation.wp4 is True:
            _,_,slot,_,auth,_,_=wp4_live_worker()
            need(auth.get('scope')==WP4_SCOPE,'WP4 retained authority prohibits physical dispatch')
            need(terminal_views and operation.full_control is True and
                 operation.out==slot/'physical'/'controls'/('%02d'%operation.index)/'operations'
                 and operation.plan==auth['plan_sha256'] and operation.next==0 and not operation.pending,
                 'WP4 physical dispatch exact live reservation')
        else:
            need(isinstance(operation,WP2OperationJournal) and operation.full_control is True
                 and operation.wp4 is False,'WP3 full-control native HELD')
            import os,json
            from .lf1_p1_transaction import _gradient_cmdline,_stop_log_bytes
            from .lf1_r4_diagnostic_binding import canon
            _gradient_cmdline(os.getpid(),_wp2_argv('wp2_native_worker',full_control=True))
            _gradient_cmdline(os.getppid(),_wp2_argv('wp2_native_supervise',full_control=True))
            _,_,slot,seal,auth,_,_=wp2_native_context(full_control=True)
            need(seal['acceptance'].get('canonical_quaternion_transport')=='EXACT_FINITE_FP32_NORMALIZATION_REPLAY_V1'
                 and seal['acceptance']['quaternion_norm_error']==1e-5,'WP3 corrected state-boundary authority HELD')
            need(operation.out==slot/'controls'/'00'/'operations' and operation.plan==auth['plan_sha256']
                 and operation.index==0 and operation.next==0 and not operation.pending
                 and _stop_log_bytes(slot/'claim.json')==canon(dict(auth=auth,pid=os.getppid())),
                 'WP3 full-control live reservation')
            worker=json.loads(_stop_log_bytes(slot/'worker_once.json'))
            need(worker['pid']==os.getpid() and worker['auth']==auth
                 and np.asarray(target).tobytes().hex()==seal['review']['plan']['candidate_target_hex'],
                 'WP3 full-control worker and target identity')
    if viability:
        need(isinstance(requested_target,np.ndarray) and requested_target.dtype==np.float32 and
             requested_target.shape==initial.ctrl.shape and np.isfinite(requested_target).all(),
             'WP3 requested target')
        model_arrays(np,viability_model,device_bounds=True)
    need(research_carry in ('M1','M2'),'WP2 carry mode')
    need(jax.config.x64_enabled,'WP2 carry scoped x64')
    need(int(model.opt.disableflags)==16384 and int(model.opt.integrator)==0
         and model.opt.timestep.dtype==jp.float32
         and bool(model.opt.timestep==jp.asarray(.002,jp.float32)),'WP2 Euler scope')
    coupled=('qacc','qacc_warmstart','efc_force','qfrc_constraint')
    physical_dtype=jp.float32 if research_carry=='M1' else jp.float64
    for k in coupled+('qpos','qvel','ctrl'):
        dtype=jp.float64 if k in coupled else jp.float32 if k=='ctrl' else physical_dtype
        need(getattr(initial,k).dtype==dtype,'WP2 initial carry dtype '+k)
    need(type(research_batch) is bool and type(interface_only) is bool and
         type(strict_physical) is bool,'WP2 batch/interface scope')
    need(operation is None or (not interface_only and isinstance(operation,WP2OperationJournal)),
         'WP2 operation witness scope')
    if operation is not None:
        wp5_scope=reset_only or (full_control and research_batch)
        need(operation.wp5==wp5_scope and operation.wp5_reset==reset_only and operation.c2_held==c2_held,
             'WP5 operation witness mode')
        if wp5_scope:
            need(operation.horizon==horizon and operation.lanes==(initial.ctrl.shape[0] if research_batch else 1)
                 and operation.next==0 and not operation.pending and not operation.failed,
                 'WP5 fresh operation reservation')
    if (full_control or reset_only) and getattr(model,'nq',None)==36:
        # Pin the upstream normalization implementation used by this profile.
        import hashlib
        from pathlib import Path
        smooth=forward.__globals__.get('smooth')
        need(smooth is not None,'WP3 actual kinematics binding')
        for mod,blob in ((smooth,'f52391ed37074424c9a95ae4cd6b8330ca2be96b'),
                         (smooth.math,'c7fffbcf1a7a679f49f4887f3782a407c292b682')):
            raw=Path(mod.__file__).read_bytes()
            need(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==blob,
                 'WP3 normalization source pin')
    if interface_only:
        # Bind the actual private pinned forward and its original Euler/mass
        # functions before any abstract trace. No numerical execution here.
        scope=getattr(forward,'__globals__',{})
        need(getattr(forward,'__name__','')=='forward_with_witness' and
             scope.get('euler') is euler and scope.get('solver') is not None and
             scope['solver'].support.full_m is full_m,'WP2 pinned interface identity')
        need((model.nq,model.nv,model.nu,model.na)==(36,35,29,0),'WP2 interface model shape')
    shape=initial.ctrl.shape
    need(target.dtype==jp.float32 and target.shape==shape and
         (len(shape)==2 and shape[1]==29 and 1<=shape[0]<=WP5_SHARD if research_batch else shape==(29,)),
         'WP2 target schema')
    if research_batch:
        # Map only dynamics callbacks, never the fail-closed host coordinator.
        f,e,mass_fn,sample_fn,contact_fn=forward,euler,full_m,sample,contact_sample
        forward=lambda m,d:jax.vmap(lambda x:f(m,x))(d)
        euler=lambda m,d:jax.vmap(lambda x:e(m,x))(d)
        full_m=lambda m,d:jax.vmap(lambda x:mass_fn(m,x))(d)
        sample=jax.vmap(sample_fn);contact_sample=jax.vmap(contact_fn)
    if reset_only:
        need(bool(jp.all(initial.qvel==0)) and bool(jp.array_equal(target,initial.qpos[...,7:]))
             and bool(jp.array_equal(initial.ctrl,target)), 'WP5 reset initial target/twist')
    leaves,structure=jax.tree_util.tree_flatten(initial)
    schema=lambda xs:tuple((x.shape,x.dtype,getattr(x,'weak_type',False)) for x in xs)
    template=schema(leaves)
    def physical_screen(data):
        from .native_binding import SUBSTEP_EXCESS_FIELDS
        raw=physical=sample(data)
        witness=None
        # Strict range screen, including pre-clamp demand, not an assertion
        # of applied overtorque. Any lane failure holds the whole batch.
        expected_shape=shape
        valid=jp.asarray(True) if compiled_forward is None else None
        flags=[]
        for k in SUBSTEP_EXCESS_FIELDS:
            x=physical[k]
            need(x.shape==expected_shape and x.dtype in (jp.float32,jp.float64),
                 'WP2 physical excess schema '+k)
            if compiled_forward is None:valid=valid&jp.all(jp.isfinite(x))&jp.all(x==0)
        for k in ('non_foot_floor_contacts','foot_foot_contact'):
            x=physical[k]
            need(x.shape==shape[:-1],'WP2 physical contact schema '+k)
            if compiled_forward is None:valid=valid&jp.all(x==0)
        if getattr(model,'nq',None)==36:
            witness=contact_sample(data)
            x=witness['valid']
            need(x.shape==shape[:-1] and x.dtype==jp.bool_,'WP2 contact validity schema')
            if compiled_forward is None:valid=valid&jp.all(x)
            else:flags.append(x)
            physical={**physical,'contact_witness_valid':x}
            if reset_only:
                reset_valid=witness['reset_valid']
                need(reset_valid.shape==shape[:-1] and reset_valid.dtype==jp.bool_,'WP5 reset contact schema')
                if compiled_forward is None:valid=valid&jp.all(reset_valid)
                else:flags.append(reset_valid)
                physical['reset_contact_valid']=reset_valid
        if compiled_forward is not None:
            valid=compiled_forward.physical_checks(tuple(physical[k] for k in SUBSTEP_EXCESS_FIELDS),
                tuple(physical[k] for k in ('non_foot_floor_contacts','foot_foot_contact')),tuple(flags))
        return physical,valid,(raw,witness)
    def joint_screen(data):
        q=data.qpos[...,7:]
        bounds=jp.asarray(model.jnt_range)[1:]
        need(bounds.shape==(29,2) and bounds.dtype==jp.float32,'WP2 post joint bounds')
        return jp.all(jp.isfinite(q))&jp.all(q>=bounds[:,0])&jp.all(q<=bounds[:,1])
    def capture_observation(pre,solved,post,packet,wide_qpos=None,wide_qvel=None,*,observation=None):
        mass,physical=(full_m(model,solved),sample(solved)) if observation is None else (
            observation['mass'],observation['physical'])
        row=capture_pair(pre,solved,post,mass,physical,jp.asarray)
        row['trace']['time']=solved.time
        if strict_physical:
            need(wide_qpos is not None and wide_qpos.dtype==jp.float64,'WP2 wide post evidence')
            row['wide_post_qpos']=wide_qpos
            if viability:
                need(wide_qvel is not None and wide_qvel.dtype==jp.float64,'WP3 wide velocity evidence')
                row['wide_post_qvel']=wide_qvel
        row.update(raw_mass=solved.qM,contact=contact_sample(solved) if observation is None else observation['contact'])
        return dict(physics=row,solver=packet)
    def endpoint_observation(d,packet,*,screen=None):
        keys=('qacc','qacc_smooth','qfrc_smooth','qfrc_constraint','efc_force','efc_J','efc_aref',
              'ctrl','qfrc_actuator','actuator_force','efc_type','time')
        physical,contact=(sample(d),None) if screen is None else screen
        return dict(solver=packet,mass=full_m(model,d),trace={k:getattr(d,k) for k in keys},
                    qpos=d.qpos,qvel=d.qvel,physical=physical,
                    contact=contact_sample(d) if contact is None else contact)
    if interface_only and reset_only:
        d,ex,meta,h=jax.eval_shape(lambda x:forward(model,x),initial)
        result,st=jax.tree_util.tree_flatten(d)
        need(st==structure and len(result)==len(leaves)==122 and schema(result)==template,
             'WP5 reset canonical Data abstract schema')
        jax.eval_shape(physical_screen,d)
        jax.eval_shape(lambda z,x,m,h:endpoint_observation(z,dict(exit=pack_exit(jp,x),metadata=m,history=h)),
                       d,ex,meta,h)
        return initial,dict(interface_only=True,leaf_count=122,fixed_schema=True,
            actual_forward_calls=0,actual_integrations=0,reset_physics_verified=False,
            runtime_authorized=False,scientific_acceptance=False)
    if interface_only:
        # Compare the *entire* Data PyTree, not only the six known leaves.
        # Reject unexpected precision promotion rather than silently casting
        # cached dynamics, contact, force or sensor arrays.
        forward_shape,ex_shape,meta_shape,h_shape=jax.eval_shape(
            lambda d:forward(model,d.replace(ctrl=target)),initial)
        def step_shape(d):
            w=d.replace(qpos=d.qpos.astype(jp.float64),qvel=d.qvel.astype(jp.float64))
            out=euler(model,w)
            need(out.qpos.dtype==out.qvel.dtype==jp.float64,'WP2 interface Euler precision')
            return out.replace(qpos=out.qpos.astype(physical_dtype),qvel=out.qvel.astype(physical_dtype)),out.qpos,out.qvel
        post_shape,wide_qpos_shape,wide_qvel_shape=jax.eval_shape(step_shape,forward_shape)
        if strict_physical:
            jax.eval_shape(physical_screen,forward_shape)
            jax.eval_shape(joint_screen,post_shape)
        # Trace the real observation boundary as well as the Data carry.
        # A shape-stable solver alone does not qualify the physical receipt.
        def capture_shape(pre,solved,post,ex,meta,h,wide_qpos,wide_qvel):
            return capture_observation(pre,solved,post,dict(exit=pack_exit(jp,ex),metadata=meta,history=h),wide_qpos,wide_qvel)
        row_shape=jax.eval_shape(capture_shape,initial,forward_shape,post_shape,
                                 ex_shape,meta_shape,h_shape,wide_qpos_shape,wide_qvel_shape)
        endpoint_shape,ee,em,eh=jax.eval_shape(lambda d:forward(model,d),post_shape)
        def endpoint_receipt_shape(d,ex,meta,h):
            return endpoint_observation(d,dict(exit=pack_exit(jp,ex),metadata=meta,history=h))
        endpoint_receipt=jax.eval_shape(endpoint_receipt_shape,endpoint_shape,ee,em,eh)
        original_paths,_=jax.tree_util.tree_flatten_with_path(initial)
        expected={jax.tree_util.keystr(p):(tuple(x.shape),str(x.dtype),bool(getattr(x,'weak_type',False)))
                  for p,x in original_paths}
        differences={}
        for label,data in (('forward',forward_shape),('post',post_shape),('endpoint',endpoint_shape)):
            paths,st=jax.tree_util.tree_flatten_with_path(data)
            actual={jax.tree_util.keystr(p):(tuple(x.shape),str(x.dtype),bool(getattr(x,'weak_type',False))) for p,x in paths}
            differences[label]=[dict(path=k,initial=expected.get(k),observed=actual.get(k))
                                for k in sorted(set(expected)|set(actual)) if expected.get(k)!=actual.get(k)]
            if st!=structure:differences[label].append(dict(path='<treedef>',initial=str(structure),observed=str(st)))
        receipt_schema={}
        for label,record in (('substep',row_shape),('endpoint',endpoint_receipt)):
            pairs,_=jax.tree_util.tree_flatten_with_path(record)
            receipt_schema[label]={jax.tree_util.keystr(p):(tuple(x.shape),str(x.dtype),
                bool(getattr(x,'weak_type',False))) for p,x in pairs}
        # Exact serialization size for a complete zero-valued shape fixture,
        # plus a conservative failed-data/prefix bound. No numeric forward.
        import numpy as np
        from .fullstate import leaf_packet
        z=lambda x:np.zeros(x.shape,dtype=x.dtype)
        row_zero=jax.tree_util.tree_map(z,row_shape)
        endpoint_zero=jax.tree_util.tree_map(z,endpoint_receipt)
        counter=np.asarray(0,np.int32)
        record=dict(mode=counter,stage=counter,forwards=counter,integrations=counter,
                    prefix=(row_zero,)*horizon,failed={},endpoint=endpoint_zero)
        from .lf1_r4_solver_exit_witness import WP2_PACKET_CAPS
        # WP5 full-control batch has its own existing persisted reader cap.
        # Legacy WP2/WP3 abstract packet ceilings stay unchanged.
        packet_cap=268435456 if research_batch and full_control else WP2_PACKET_CAPS[int(research_batch)]
        complete_bytes=len(leaf_packet(jax,np,record,packet_cap))
        # Max failure may retain all prior substeps and the failed solve,
        # entire Data and physical sample, encoded as unsigned IEEE bits.
        failure_sizes=[]
        for data,ex,meta,h in ((forward_shape,ex_shape,meta_shape,h_shape),
                              (endpoint_shape,ee,em,eh)):
            physical_shape=jax.eval_shape(sample,data)
            payload=dict(data=data,solver=dict(exit=ex,metadata=meta,history=h),physical=physical_shape)
            pairs,_=jax.tree_util.tree_flatten_with_path(payload)
            # Per-leaf metadata allowance covers escaped paths, hash, dtype,
            # dimensions and header. Add packed-exit sentinel overhead.
            failure_sizes.append(sum(int(np.prod(x.shape))*np.dtype(x.dtype).itemsize+
                    8*len(jax.tree_util.keystr(path))+512 for path,x in pairs)+8192)
        packet_bound=complete_bytes+max(failure_sizes)+4096
        need(packet_bound<=packet_cap,'WP2 proposed packet resource cap')
        return initial,dict(interface_only=True,leaf_count=len(expected),differences=differences,
            complete_packet_fixture_bytes=complete_bytes,conservative_packet_bound_bytes=packet_bound,packet_cap_bytes=packet_cap,
            fixed_schema=not any(differences.values()),abstract_capture_schema=receipt_schema,
            actual_forward_calls=0,actual_integrations=0,
            scientific_acceptance=False,runtime_authorized=False)
    def tree_schema_valid(data):
        xs,st=jax.tree_util.tree_flatten(data)
        return st==structure and schema(xs)==template
    def valid_tree(data):
        if not tree_schema_valid(data):return False
        if compiled_forward is not None:return bool(jax.device_get(compiled_forward.finite(data)))
        xs=jax.tree_util.tree_leaves(data)
        return all(bool(jax.device_get(jp.all(jp.isfinite(x)))) for x in xs)
    need(valid_tree(initial) and bool(jp.all(jp.isfinite(target))),'WP2 initial carry values')
    prefix=[];forwards=integrations=0
    c2_attempts=[]
    profile=compiled_forward is not None and c2_held
    if profile:
        import json,time
        start_ns=time.monotonic_ns()
        phases=dict(point_ns=0,forward_ns=0,gate_ns=0,euler_and_post_ns=0,capture_ns=0,endpoint_ns=0)
    lanes=shape[0] if research_batch else 1
    width=lanes;all_ids=list(range(width));step_ids=all_ids
    if lane_local:
        full_pre=initial;full_requested=requested_target;full_template=template
        step_active=[];step_integrated=[]
    def select_rows(tree,ids,from_width):
        if compiled_forward is not None:
            return compiled_forward.gather(tree,jp.asarray(ids,jp.int32))
        return wp5_correction_lanes(jax,jp,tree,jp.asarray(ids,jp.int32),width=from_width)
    def scan_available():
        # Existing scan ABI has one full-width reservation. After closure
        # continue exact unpadded C2/Euler; never rescan a frozen lane.
        return held_scan is not None and (not lane_local or len(operation.active_ids)==width)
    if operation is not None:
        need(operation.horizon==horizon and operation.lanes==lanes and
             (research_carry=='M1' if operation.wp5 else
              (operation.index<(1 if one else 4))==(research_carry=='M1')),
             'WP2 operation mode/lane binding')
    def failure(packet,data,physical=None,viability=None):
        # Preserve IEEE payloads even for NaN/Inf, without weakening the finite
        # snapshot serializer. The path and source dtype are part of each key.
        import numpy as np
        payload=dict(solver=packet,data=data)
        if physical is not None:payload['physical']=physical
        if viability is not None:payload['viability']=viability
        pairs,_=jax.tree_util.tree_flatten_with_path(payload)
        result={}
        for path,x in pairs:
            a=np.asarray(jax.device_get(x))
            key=jax.tree_util.keystr(path)+'|'+a.dtype.str
            need(key not in result and a.dtype.kind in 'biuf','WP2 failure leaf')
            result[key]=a.view(np.dtype('u'+str(a.dtype.itemsize))) if a.dtype.kind=='f' else a.copy()
        return result
    def receipt(stage,failed=None,endpoint=None):
        result=dict(mode=jp.asarray(1 if research_carry=='M1' else 2,jp.int32),
            stage=jp.asarray(stage,jp.int32),forwards=jp.asarray(forwards,jp.int32),
            integrations=jp.asarray(integrations,jp.int32),prefix=tuple(prefix),
            failed={} if failed is None else failed,endpoint={} if endpoint is None else endpoint)
        if c2_held:
            # Finite numeric leaf wire. Preserve every evaluated attempt,
            # but the last successful solve is already in prefix: reference
            # it explicitly instead of storing the same dense solve twice.
            def numeric_projection(p):
                return {k:v for k,v in p.items() if isinstance(v,np.ndarray)}
            def numeric_gate(g):
                if g is None:return {}
                return {**{k:v for k,v in g.items() if isinstance(v,np.ndarray)},
                    'projection':numeric_projection(g['projection']),
                    'applied_in_conditional_interval':np.asarray(g['applied_in_conditional_interval'],np.bool_)}
            groups=[]
            for j,group in enumerate(c2_attempts):
                attempts=[]
                for k,a in enumerate(group['attempts']):
                    accepted_row=(j<len(prefix) and k==len(group['attempts'])-1 and
                        (not lane_local or np.array_equal(step_active[j],step_integrated[j])))
                    attempts.append(dict(source=np.asarray(1 if accepted_row else 0,np.int32),
                        input_warmstart=a['input_warmstart'],lane_ids=a['lane_ids'],
                        observation={} if accepted_row else a.get('observation',{}),
                        gate=numeric_gate(a['gate']),**({'geometry':a['geometry']} if 'geometry' in a else {})))
                groups.append(dict(point=numeric_projection(group['point']),attempts=tuple(attempts)))
            result['c2_attempts']=tuple(groups)
        if lane_local:
            result['lane_local']=dict(accepted_substeps=np.asarray(operation.accepted_substeps,np.int32),
                terminal_at=np.asarray(operation.terminal_at,np.int32),
                step_active=np.asarray(step_active,np.bool_).reshape((-1,width)),
                step_integrated=np.asarray(step_integrated,np.bool_).reshape((-1,width)))
        if profile:
            elapsed=time.monotonic_ns()-start_ns
            print('WP5_C2_CONTROL_PROFILE '+json.dumps(dict(control=operation.index,shard=operation.out.parent.name,
                stage=stage,elapsed_ns=elapsed,unattributed_ns=elapsed-sum(phases.values()),**phases),
                sort_keys=True,separators=(',',':')),flush=True)
        return result
    def solve(data,*,active=None,previous=None,cached=None,endpoint=False):
        nonlocal forwards
        ids=list(range(lanes)) if active is None else active
        if cached is not None:
            counters,frame=cached
            solved,packet=frame[:2]
            need(counters[0]==lanes and ids==list(range(lanes)) and previous is None,
                 'WP5 scanned initial forward inventory')
            kind='endpoint' if lane_local and endpoint else 'forward'
            options=dict(lane_ids=step_ids) if lane_local else {}
            operation('BEGIN',kind,forwards,lanes,{},**options)
            operation('END',kind,forwards,lanes,dict(attempts=counters[2],positive_trials=counters[3]),**options)
            forwards+=1
            return validate_solve(data,solved,packet)
        if compiled_forward is not None:
            import time,json
            gather_start=time.monotonic_ns();solve_start=gather_start
        selected=len(ids)!=lanes
        resident=compiled_forward is not None and c2_held and selected
        need(not selected or (c2_held and research_batch and previous is not None and ids),
             'WP5 C2 selective forward scope')
        if selected and not resident:
            # Gather only from the original pre-state, never a rejected solve.
            idx=jp.asarray(ids,jp.int32)
            evaluated=wp5_correction_lanes(jax,jp,data,idx,width=lanes)
        else:evaluated=data
        if compiled_forward is not None:
            jax.block_until_ready(evaluated);gather_ns=time.monotonic_ns()-gather_start
        options=dict(lane_ids=[step_ids[i] for i in ids] if lane_local else ids) if c2_held else {}
        kind='endpoint' if lane_local and endpoint else 'forward'
        if operation is not None:operation('BEGIN',kind,forwards,len(ids),{},**options)
        if compiled_forward is None:
            solved,ex,meta,h=forward(model,evaluated)
        else:
            pieces=[];timings=[];offset=0;transport_ns=0
            for width in wp5_c2_forward_widths(len(ids)):
                began=time.monotonic_ns()
                if resident:
                    chunk_ids=jp.asarray(ids[offset:offset+width],jp.int32)
                    part=compiled_forward.gather(data,chunk_ids)
                    jax.block_until_ready(part);gather_ns+=time.monotonic_ns()-began
                else:
                    part=evaluated if len(ids)==width else jax.tree_util.tree_map(lambda x:x[offset:offset+width],evaluated)
                    jax.block_until_ready(part);transport_ns+=time.monotonic_ns()-began
                result,profile=compiled_forward(part,require_cached=require_cached)
                timings.append(profile);pieces.append(result);offset+=width
            need(offset==len(ids),'WP5 C2 partition lane coverage')
            began=time.monotonic_ns()
            if not resident:
                solved,ex,meta,h=pieces[0] if len(pieces)==1 else jax.tree_util.tree_map(
                    lambda *xs:jp.concatenate(xs,axis=0),*pieces)
                jax.block_until_ready((solved,ex,meta,h));transport_ns+=time.monotonic_ns()-began
        if operation is not None:
            if resident:
                counts=[compiled_forward.counts(piece[3]) for piece in pieces]
                host=jax.device_get(counts)
                attempts=sum(int(x[0]) for x in host);trials=sum(int(x[1]) for x in host)
            elif compiled_forward is not None:
                # The full-width path uses the same exact integer reductions
                # as the selective path, with one scalar-pair host transfer.
                counts=jax.device_get(compiled_forward.counts(h))
                attempts,trials=map(int,counts)
            else:
                jax.block_until_ready((solved,ex,meta,h))
                attempts=int(jp.sum(h['attempts']))
                trials=int(jp.sum(h['history']['count']))
            operation('END',kind,forwards,len(ids),dict(attempts=attempts,positive_trials=trials),**options)
        forwards+=1
        if compiled_forward is not None:merge_start=time.monotonic_ns()
        if resident:
            # Merge each original unpadded chunk directly into the accepted
            # device tree. No concatenated intermediate compact Data packet.
            merged=previous;offset=0
            for width,piece in zip(wp5_c2_forward_widths(len(ids)),pieces):
                chunk_ids=jp.asarray(ids[offset:offset+width],jp.int32)
                merged=compiled_forward.merge(merged,chunk_ids,compiled_forward.pack(*piece))
                offset+=width
            need(offset==len(ids),'WP5 C2 resident merge coverage')
            solved,packet=merged
            ex,meta,h=packet['exit'],packet['metadata'],packet['history']
        else:
            if compiled_forward is not None:
                solved,packet=compiled_forward.pack(solved,ex,meta,h)
            else:packet=dict(exit=pack_exit(jp,ex),metadata=meta,history=h)
            if selected:
                # Preserve the accepted solve bit-for-bit for every inactive lane.
                solved,packet=wp5_correction_lanes(jax,jp,previous,idx,width=lanes,replacement=(solved,packet))
        if compiled_forward is not None:
            jax.block_until_ready((solved,packet))
            merge_ns=time.monotonic_ns()-merge_start
            validation_start=time.monotonic_ns()
        result=validate_solve(data,solved,packet)
        if compiled_forward is not None:
            tag='WP5_C2_RESET_FORWARD_PROFILE' if reset_only else 'WP5_C2_FORWARD_PROFILE'
            end=time.monotonic_ns()
            print(tag+' '+json.dumps(dict(control=operation.index,shard=operation.out.parent.name,
                forward=forwards-1,lanes=len(ids),chunks=timings,gather_ns=gather_ns,
                transport_ns=transport_ns,merge_ns=merge_ns,validation_ns=end-validation_start,
                solve_wall_ns=end-solve_start,device_resident=resident),
                sort_keys=True,separators=(',',':')),flush=True)
        return result

    def validate_solve(data,solved,packet):
        ex,h=packet['exit'],packet['history']
        # Forward is an observation at the input state, never an integration.
        # Check exact transport before allowing the next Euler.
        import numpy as np
        def same_state(k):
            x,y=(np.asarray(jax.device_get(getattr(z,k))) for z in (data,solved))
            return x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()
        exact_model_scale=True
        if compiled_forward is None and getattr(model,'nq',None)==36:
            exact_model_scale=bool(jp.all(ex['tolerance']==model.opt.tolerance)) and bool(jp.all(ex['meaninertia']==model.stat.meaninertia))
        raw,ev=map(np.asarray,jax.device_get((data.qpos,solved.qpos)))
        position_identity=raw.dtype==ev.dtype and raw.shape==ev.shape and raw.tobytes()==ev.tobytes()
        if full_control or reset_only:
            from .lf1_r4_solver_exit_witness import read_wp3_normalized_carry
            if research_batch:
                position_flags=np.asarray([a.shape==z.shape==(36,) and a.dtype==z.dtype==np.float32 and
                    all(np.isfinite(x).all() and abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=1e-5
                        for x in (a,z)) and (a.tobytes()==z.tobytes() or read_wp3_normalized_carry(a,z))
                    for a,z in zip(raw,ev)],np.bool_)
                position_identity=raw.shape==ev.shape and bool(position_flags.all())
            else:
                norm_ok=all(x.shape==(36,) and x.dtype==np.float32 and np.isfinite(x).all()
                    and abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=1e-5 for x in (raw,ev))
                position_identity=norm_ok and (position_identity or read_wp3_normalized_carry(raw,ev))
        if compiled_forward is not None:
            need(getattr(model,'nq',None)==36,'WP5 compiled physical model scope')
            schema_ok=tree_schema_valid(solved)
            ok=(position_identity and schema_ok and
                bool(jax.device_get(compiled_forward.solve_checks(data,solved,ex,h,
                    model.opt.tolerance,model.stat.meaninertia))))
            if not ok and profile and schema_ok and research_batch and (full_control or reset_only):
                # Failure-only same-solve lane witnesses. Do not dispatch
                # another forward, repair a state or change the STOP gate.
                try:
                    flags,term,status,gradient,tol=jax.device_get((
                        compiled_forward.solve_lane_fields(data,solved,ex,h,
                            model.opt.tolerance,model.stat.meaninertia),
                        h['termination'],h['status'],ex['scaled_gradient'],ex['tolerance']))
                    rows=[]
                    for i,passed in enumerate(np.asarray(flags)):
                        failed=[k for k,v in zip(compiled_forward.solve_check_names,passed) if not v]
                        if i>=len(position_flags) or not position_flags[i]:failed.append('qpos_identity')
                        if failed:
                            rows.append(dict(lane=int(step_ids[i]),failed=failed,
                                termination=int(term[i]),status=int(status[i]),
                                scaled_gradient=float(gradient[i]) if np.isfinite(gradient[i]) else None,
                                tolerance=float(tol[i]) if np.isfinite(tol[i]) else None))
                    print('WP5_SOLVE_STOP_ATTRIBUTION '+json.dumps(dict(shard=operation.out.parent.name,
                        control=operation.index,substep=len(prefix),forward=forwards-1,rows=rows),
                        sort_keys=True,separators=(',',':')),flush=True)
                except (ValueError,TypeError,KeyError,IndexError,RuntimeError) as exc:
                    # Attribution is optional; the raw failure packet remains
                    # mandatory even when this compact diagnostic is unavailable.
                    print('WP5_SOLVE_STOP_ATTRIBUTION_UNAVAILABLE '+type(exc).__name__,flush=True)
        else:
            ok=(exact_model_scale and position_identity and same_state('qvel') and bool(jp.all(h['termination']==1)) and bool(jp.all((h['status']==0)|(h['status']==1)))
                and bool(jp.all(ex['gradient_stop'])) and bool(jp.all(jp.isfinite(ex['scaled_gradient'])))
                and bool(jp.all(ex['scaled_gradient']<ex['tolerance'])) and valid_tree(solved)
                and bool(jp.array_equal(solved.qacc,solved.qacc_warmstart))
                and bool(jp.array_equal(solved.ctrl,data.ctrl)))
        # Retain the exact host qpos already used by the independent
        # normalization check for same-solve geometry; no new transfer.
        return solved,packet,ok,ev
    need(first_braking_target is None or (point_joint_braking and actual_scan and
         isinstance(first_braking_target,np.ndarray) and first_braking_target.dtype==np.float32 and
         first_braking_target.shape==target.shape and np.isfinite(first_braking_target).all()),
         'WP5 first braking target scope')
    if point_joint_braking:
        first_changed=np.zeros(lanes,np.bool_) if first_braking_target is None else np.any(
            first_braking_target.view(np.uint32)!=np.asarray(target).view(np.uint32),axis=1)

    def dispatch_suffix(pre,step):
        from .lf1_p1_chain import sha
        anchor=jax.device_get((pre.qpos,pre.qvel,pre.qacc_warmstart,requested_target))
        operation.scan(step,binding=sha(b''.join(np.asarray(x).tobytes() for x in anchor)))
        args=(pre,jp.asarray(requested_target),jp.asarray(step,jp.int32))
        if point_joint_braking:args+=(jp.asarray(first_changed),)
        outcome=jax.block_until_ready(held_scan(*args))
        ticks,last=jax.device_get(tuple({k:v for k,v in outcome[name].items() if k!='frame'}
                                        for name in ('substeps','endpoint')))
        def summary(frame):
            failures=frame['code'][frame['code']!=0]
            return [int(np.sum(frame[k],dtype=np.int64)) for k in ('forwards','integrations','attempts','positive_trials')]+[int(np.min(failures)) if len(failures) else 0]
        rows=[summary({k:v[i] for k,v in ticks.items()}) for i in range(horizon)]
        rows.append(summary(last))
        post=None
        for tick,row in enumerate(rows[:-1]):
            if row[4] in (2,5,8):
                solved,_,carry,wide=jax.tree_util.tree_map(
                    lambda x:x[tick],outcome['substeps']['frame'])
                # Store the full lane arrays in solve, wide Euler, M1 order.
                # Raw bits also preserve nonfinite values on codes 2 and 5.
                operands=jax.device_get((solved.qpos,solved.qvel,solved.qacc,solved.ctrl,
                                         *wide,carry.qpos,carry.qvel))
                post=(tick,ticks['post_failure'][tick].tolist(),
                      b''.join(np.asarray(x).tobytes() for x in operands))
                break
        operation.scan(step,rows=rows,lane_codes=ticks['code'].tolist()+[last['code'].tolist()],post=post)
        return outcome,rows,None if post is None else post[0]

    pre=initial;segment=None
    if point_joint_braking:
        _,_,braking_bounds,_,_,_,_=model_arrays(np,viability_model,device_bounds=True)
    for step in range(horizon):
        if lane_local:
            step_ids=list(operation.active_ids)
            if not step_ids:break
            lanes=len(step_ids)
            pre=select_rows(full_pre,step_ids,width)
            requested_target=full_requested[step_ids]
            shape=pre.ctrl.shape;template=schema(jax.tree_util.tree_leaves(pre))
            step_active.append(np.isin(np.arange(width),step_ids))
            step_integrated.append(np.zeros(width,np.bool_))
        if scan_available() and segment is None:segment=dispatch_suffix(pre,step)
        point_recheck=segment is not None and segment[1][step][0]==0
        if point_recheck:
            need(segment[1][step]==[0,0,0,0,7],'WP5 scan missing forward outside point STOP')
            # No forward or Euler at the blocked step. Only the separately
            # approved canonical host projection may release this boundary.
            need(scan_point_recheck,'WP5 scan point interval STOP before forward at substep '+str(step))
        if c2_held:
            if profile:phase_ns=time.monotonic_ns()
            # One raw policy request per control. Recompute a point proposal
            # at each actual pre-state, then use only same-state re-solves
            # to correct an inadmissible target. Never integrate a rejected
            # solve, never reuse its warmstart, never draw a new action.
            cq,cv=map(np.asarray,jax.device_get((pre.qpos[...,7:],pre.qvel[...,6:])))
            try:
                point=project_c1(np,viability_model,requested_target,cq,cv,cq,cq,archived_target=True)
            except ValueError as exc:
                if point_recheck:
                    raise ValueError('WP5 scan point interval STOP before forward at substep '+str(step)) from exc
                raise
            if point_recheck:
                # Host exact projection is valid. No replay of the accepted
                # prefix; this step is solved once via the canonical C2 path,
                # with the same strict gates and the same operation budget.
                print('WP5_SCAN_POINT_HOST_RECHECK_PASS step='+str(step),flush=True)
                segment=None
            if not c2_attempts:
                need(np.asarray(target).tobytes()==point['applied'].tobytes(),
                     'WP5 C2 held initial proposal identity')
            proposed=point['applied']
            if point_joint_braking and step==0 and first_changed.any():
                need(point_recheck and np.all(first_braking_target>=point['lower']) and
                     np.all(first_braking_target<=point['upper']),'WP5 first braking scan handoff or force box')
                proposed=first_braking_target
            if point_joint_braking and step:
                _,risk=_wp5_point_joint_risk(np,braking_bounds,cq,cv)
                lanes_at_risk=np.flatnonzero(risk.any(axis=1))
                if lanes_at_risk.size:
                    need(point_recheck or (lane_local and not scan_available() and segment is None),
                         'WP5 scan dispatched before early joint proposal')
                    prior=prefix[-1];physics=prior['physics'];trace=physics['trace'];ex=prior['solver']['exit']
                    operands=jax.device_get(dict(mass=physics['mass'],trace={k:trace[k] for k in
                        ('qacc','ctrl','efc_J')},solver=dict(exit={k:ex[k] for k in ('efc_D','active')})))
                    proposed=wp5_c2_braking_point(np,viability_model,cq,cv,point,operands,
                        multi_joint=multi_joint_braking)
                    print('WP5_EARLY_JOINT_PROPOSAL '+json.dumps(dict(control=operation.index,
                        shard=operation.out.parent.name,substep=step,risk_lanes=lanes_at_risk.tolist(),
                        changed_lanes=np.flatnonzero(np.any(proposed!=point['applied'],axis=1)).tolist())),flush=True)
            target=jp.asarray(proposed)
            attempts=[]
            c2_attempts.append(dict(point=point,attempts=attempts))
            if profile:phases['point_ns']+=time.monotonic_ns()-phase_ns
        active=list(range(lanes));previous=None
        obs_for_capture=None
        # Model-bound producer only, cleared at every new physical pre-state.
        # Cold independent geometry replay never receives this cache.
        pose_cache={} if compiled_forward is not None and c2_coupled else None
        proof_cache={} if compiled_forward is not None and c2_coupled else None
        proof_tokens=list(range(lanes)) if closing_gap_steps is not None else None
        input_warmstart=None
        cached=None
        if segment is not None:
            outcome,rows,_=segment
            frame=jax.tree_util.tree_map(lambda x:x[step],outcome['substeps']['frame'])
            cached=(rows[step],frame)
            need(rows[step][0]==lanes and np.asarray(frame[0].ctrl).tobytes()==np.asarray(target).tobytes(),
                 'WP5 scanned initial target or forward mismatch')
        for proposal_index in range(5 if c2_held else 1):
            if profile:phase_ns=time.monotonic_ns()
            from_scan=cached if proposal_index==0 else None
            solved,packet,ok,evaluated_qpos=solve(pre.replace(ctrl=target),active=active,previous=previous,cached=from_scan)
            if from_scan is not None:need(ok==(from_scan[0][4]!=1),'WP5 scan solver disposition mismatch')
            if profile:
                done_ns=time.monotonic_ns()
                phases['forward_ns']+=done_ns-phase_ns
                phase_ns=done_ns
            if c2_held:
                # A nonfinite failed solve is retained by the existing raw
                # unsigned failure packet, never by the finite leaf codec.
                # Every correction solves from the immutable pre-state.
                # Transfer its warmstart once; each receipt owns its bytes.
                if input_warmstart is None:
                    input_warmstart=np.asarray(jax.device_get(pre.qacc_warmstart))
                attempt=dict(gate=None,input_warmstart=input_warmstart.copy(),
                             lane_ids=np.asarray(active,np.int32))
                attempts.append(attempt)
            if not ok:return carry_result(initial),receipt(1,failure(packet,solved))
            if strict_physical:
                physical,safe,screen=physical_screen(solved)
                if from_scan is not None:need(bool(safe)==(from_scan[0][4]!=4),'WP5 scan physical disposition mismatch')
                if not bool(safe):return carry_result(initial),receipt(4,failure(packet,solved,physical))
            if c2_held:
                attempt['observation']=dict(endpoint_observation(solved,packet,screen=screen),raw_mass=solved.qM)
            if viability:
                # Use acceleration from this exact evaluated target; never
                # substitute the projection proposal after a solve.
                from .lf1_r4_solver_exit_witness import read_one_step_viability
                if c2_geometry is None:
                    q,v,acc,u=map(np.asarray,jax.device_get(
                        (solved.qpos[...,7:],solved.qvel[...,6:],solved.qacc[...,6:],solved.ctrl)))
                else:
                    qpos=evaluated_qpos
                    qvel,qacc,u=map(np.asarray,jax.device_get(
                        (solved.qvel,solved.qacc,solved.ctrl)))
                    q,v,acc=qpos[...,7:],qvel[...,6:],qacc[...,6:]
                gate=None
                try:
                    gate=one_step_viability(np,viability_model,requested_target,u,q,v,acc,
                                            research_carry=research_carry,research_batch=research_batch,
                                            joint_proposal=joint_proposal)
                    if proof_tokens is not None:
                        for lane in active:proof_tokens[lane]=proposal_index*lanes+lane
                    check=read_one_step_viability(viability_model,requested_target,u,q,v,acc,gate,
                        research_carry=research_carry,research_batch=research_batch,
                        proof_cache=proof_cache,proof_tokens=proof_tokens)
                    viable=check['applied_in_conditional_interval'] is True
                except (ValueError,FloatingPointError,OverflowError):
                    viable=False
                    gate=None
                if c2_held:attempt['gate']=gate
                geometry=None
                if c2_geometry is not None and gate is not None:
                    import time,json
                    began=time.monotonic_ns()
                    if c2_coupled:
                        mass,jacobian,stiffness,active_rows=jax.device_get(
                            (attempt['observation']['mass'],solved.efc_J,
                             packet['exit']['efc_D'],packet['exit']['active']))
                        mass=np.asarray(mass)
                        contact_tangent=(jacobian,stiffness,active_rows)
                    else:
                        mass=np.asarray(jax.device_get(attempt['observation']['mass']))
                        contact_tangent=None
                    geometry=wp5_c2_geometry_viability(np,viability_model,c2_geometry,
                        qpos,qvel,qacc,mass,u,gate,constraint=contact_tangent,pose_cache=pose_cache,
                        force_only_first=force_only_first,recover_closing_gap=recover_closing_gap,
                        closing_gap_steps=closing_gap_steps,joint_reserve=joint_reserve)
                    attempt['geometry']=geometry
                    viable=viable and bool(np.all(geometry['lane_feasible']))
                    print('WP5_C2_GEOMETRY_PROFILE '+json.dumps(dict(control=operation.index,
                        shard=operation.out.parent.name,forward=forwards-1,
                        risk_lanes=np.flatnonzero(~geometry['lane_feasible']).tolist(),
                        min_forecast_gap=float(np.min(geometry['forecast_gap'])),
                        elapsed_ns=time.monotonic_ns()-began),sort_keys=True,separators=(',',':')),flush=True)
                if not viable:
                    if from_scan is not None:
                        need(from_scan[0][4]==7 and from_scan[0][1]==0,
                             'WP5 scan pre-Euler viability mismatch')
                        segment=None
                    # A bounded correction is a NEW forward on the same
                    # unmodified pre-state. Passing lanes keep their target.
                    if c2_held and gate is not None and proposal_index<4:
                        lane_ok=gate['lane_feasible'] if research_batch else None
                        replacement=gate['projection']['applied']
                        if geometry is not None:
                            lane_ok=lane_ok&geometry['lane_feasible']
                            replacement=geometry['replacement']
                            if compiled_forward is not None and not c2_coupled:
                                replacement=wp5_c2_interior_target(np,u,gate,geometry)
                        if research_batch:replacement=np.where(lane_ok[:,None],u,replacement)
                        if replacement.tobytes()!=u.tobytes():
                            if research_batch:
                                active=np.flatnonzero(~lane_ok).tolist()
                                previous=(solved,packet)
                            target=jp.asarray(replacement)
                            if profile:phases['gate_ns']+=time.monotonic_ns()-phase_ns
                            continue
                    if profile:phases['gate_ns']+=time.monotonic_ns()-phase_ns
                    if not lane_local or gate is None:
                        return carry_result(initial),receipt(7,failure(packet,solved))
                    # A finite independently reconstructed failed successor
                    # is a held policy-terminal candidate, not a numerical
                    # failure. Preserve rejected solve and pre-state; never
                    # integrate it or replace the raw carry with its qacc.
                    lane_ok=np.asarray(gate['lane_feasible'],np.bool_)
                    if geometry is not None:lane_ok=lane_ok&geometry['lane_feasible']
                    need(lane_ok.shape==(lanes,) and not lane_ok.all(),
                         'WP5 lane-local rejected successor inventory')
                    failed_ids=[step_ids[i] for i in np.flatnonzero(~lane_ok)]
                    operation('BEGIN','terminal',integrations,len(failed_ids),{},lane_ids=failed_ids)
                    operation('END','terminal',integrations,len(failed_ids),{},lane_ids=failed_ids)
                    # A scanned rejected proposal never supplied Euler.
                    # Integrate the independently accepted subset using the
                    # existing Euler kernel, not a rejected scan frame.
                    segment=None;from_scan=None
                    keep=np.flatnonzero(lane_ok).tolist()
                    if not keep:
                        break
                    # Reuse the exact already evaluated successful lanes.
                    # The full final attempt remains in the evidence group.
                    old_width=lanes
                    pre,solved,packet=select_rows((pre,solved,packet),keep,old_width)
                    obs_for_capture=select_rows(attempt['observation'],keep,old_width)
                    requested_target=requested_target[keep]
                    q,v,acc,u=(x[keep] for x in (q,v,acc,u))
                    step_ids=[step_ids[i] for i in keep]
                    lanes=len(step_ids);shape=pre.ctrl.shape
                    template=schema(jax.tree_util.tree_leaves(pre))
                    gate=one_step_viability(np,viability_model,requested_target,u,q,v,acc,
                        research_carry=research_carry,research_batch=True,joint_proposal=True)
                    need(gate['applied_in_conditional_interval'] is True,
                         'WP5 lane-local retained solve viability')
                    # Cache tokens described the pre-selection local width.
                    proof_cache=proof_tokens=None
                    break
            if from_scan is not None:
                need(from_scan[0][1]==lanes and from_scan[0][4] in (0,2,5,8),
                     'WP5 scan missing same-solve Euler')
            if profile:phases['gate_ns']+=time.monotonic_ns()-phase_ns
            break
        if lane_local and not operation.active_ids:
            break
        if lane_local:
            need(step_ids==operation.active_ids,'WP5 lane-local Euler inventory')
        if profile:phase_ns=time.monotonic_ns()
        # The only allowed carry rounding is qpos/qvel, once after wide Euler.
        wide=solved.replace(qpos=solved.qpos.astype(jp.float64),qvel=solved.qvel.astype(jp.float64))
        euler_options=dict(lane_ids=step_ids) if lane_local else {}
        if operation is not None:operation('BEGIN','euler',integrations,lanes,{},**euler_options)
        if from_scan is None:
            post=euler(model,wide) if compiled_forward is None else compiled_forward.integrate(wide)
        else:
            _,_,rounded,(wide_qpos,wide_qvel)=from_scan[1]
            post=rounded.replace(qpos=wide_qpos,qvel=wide_qvel)
        if operation is not None:
            jax.block_until_ready(post)
            operation('END','euler',integrations,lanes,{},**euler_options)
        integrations+=1
        if post.qpos.dtype!=jp.float64 or post.qvel.dtype!=jp.float64:
            return carry_result(initial),receipt(2,failure(packet,post))
        # Screen wide post-Euler state before M1 rounding can hide a crossing.
        if strict_physical and not bool(joint_screen(post)):
            return carry_result(initial),receipt(5,failure(packet,post))
        wide_qpos=post.qpos;wide_qvel=post.qvel
        wide_post=post
        post=post.replace(qpos=post.qpos.astype(physical_dtype),qvel=post.qvel.astype(physical_dtype))
        if full_control:
            quat=tuple(np.asarray(x,np.float64) for x in jax.device_get(
                (wide_qpos[...,3:7],post.qpos[...,3:7])))
            if research_batch:
                quat_ok=all(np.isfinite(x).all() and all(abs(float(np.linalg.norm(row))-1.)<=1e-5 for row in x) for x in quat)
            else:
                quat_ok=all(np.isfinite(x).all() and abs(float(np.linalg.norm(x))-1.)<=1e-5 for x in quat)
            if not quat_ok:return carry_result(initial),receipt(2,failure(packet,wide_post))
        if strict_physical and not bool(joint_screen(post)):
            return carry_result(initial),receipt(5,failure(packet,post))
        if c2_geometry is not None:
            clearance=viability_model['reset_geometry']['collision_pose']['clearance']
            geometry_post={k:c2_geometry(np.asarray(x)) for k,x in zip(
                ('wide_gap','carry_gap'),jax.device_get((wide_qpos,post.qpos)))}
            if not all(np.all(g>=clearance) for g in geometry_post.values()):
                return carry_result(initial),receipt(8,failure(packet,wide_post,viability=geometry_post))
        if compiled_forward is not None:
            post_ok=tree_schema_valid(post) and bool(jax.device_get(compiled_forward.post_checks(post,solved)))
        else:
            post_ok=valid_tree(post) and all(bool(jp.array_equal(getattr(post,k),getattr(solved,k)))
                for k in coupled+('ctrl',))
        if not post_ok:return carry_result(initial),receipt(2,failure(packet,post))
        if viability:
            measured=dict(zip(('wide_q','wide_v','carry_q','carry_v'),
                map(np.asarray,jax.device_get((wide_qpos[...,7:],wide_qvel[...,6:],
                                              post.qpos[...,7:],post.qvel[...,6:])))))
            try:
                checked=read_one_step_viability(viability_model,requested_target,u,q,v,acc,gate,
                    research_carry=research_carry,post=measured,research_batch=research_batch,
                    proof_cache=proof_cache,proof_tokens=proof_tokens)['conditional_step_accepted']
            except (ValueError,FloatingPointError,OverflowError):
                checked=False
            if not checked:return carry_result(initial),receipt(8,failure(packet,wide_post,viability=measured))
        if from_scan is not None:
            code=from_scan[0][4]
            # The scan may stop speculating at its enclosure/geometry screen.
            # The exact same frame must pass every canonical host gate above.
            need(code==0 or (code==8 and segment[2]==step and checked is True),
                 'WP5 scan post-Euler disposition mismatch')
            if code==8:
                # The scan did not advance its own carry beyond this frame.
                # Resume only from the independently checked rounded carry.
                segment=None
        if profile:
            done_ns=time.monotonic_ns()
            phases['euler_and_post_ns']+=done_ns-phase_ns
            phase_ns=done_ns
        prefix.append(capture_observation(pre,solved,post,packet,wide_qpos,wide_qvel,
                                         observation=(obs_for_capture if obs_for_capture is not None else attempt['observation']) if c2_held else None))
        pre=post
        if lane_local:
            idx=jp.asarray(step_ids,jp.int32)
            full_pre=(compiled_forward.merge(full_pre,idx,post) if compiled_forward is not None else
                wp5_correction_lanes(jax,jp,full_pre,idx,width=width,replacement=post))
            step_integrated[-1][step_ids]=True
        if c2_compact_capture and (not lane_local or np.array_equal(step_active[-1],step_integrated[-1])):
            # A ragged Euler row cannot anchor the full rejected solve.
            # Keep that closure step dense, including its final attempt.
            # The accepted same-step anchor now exists. Keep exact compact
            # host bytes, not all rejected device observations until tick end.
            # A failed/incomplete step returns before this block and stays dense.
            from .lf1_p1_transaction import wp5_c2_compact_observation
            from .lf1_r4_solver_exit_witness import wp5_c2_accepted_observation
            if len(attempts)>1:
                # Submit the same host transfers together and reuse the
                # accepted host anchor for every rejected observation.
                anchor=jax.device_get(wp5_c2_accepted_observation(prefix[-1]))
                for rejected in attempts[:-1]:
                    rejected['observation']=wp5_c2_compact_observation(
                        np,jax.device_get(rejected['observation']),anchor)
                del anchor
            attempts[-1]['observation']={}
            previous=None
        if profile:phases['capture_ns']+=time.monotonic_ns()-phase_ns
    # Endpoint always retains the last integrated target. No new projection.
    if lane_local:
        pre=full_pre;requested_target=full_requested;step_ids=all_ids
        lanes=width;shape=initial.ctrl.shape;template=full_template
    if profile:phase_ns=time.monotonic_ns()
    if scan_available() and segment is None:segment=dispatch_suffix(pre,horizon)
    cached=None if segment is None else (segment[1][-1],segment[0]['endpoint']['frame'])
    endpoint,packet,ok,_=solve(pre,cached=cached,endpoint=True)
    if cached is not None:need(ok==(cached[0][4]!=3),'WP5 scan endpoint solver mismatch')
    if not ok:return carry_result(initial),receipt(3,failure(packet,endpoint))
    if strict_physical:
        physical,safe,screen=physical_screen(endpoint)
        if cached is not None:need(bool(safe)==(cached[0][4]!=6),'WP5 scan endpoint physical mismatch')
        if not bool(safe):return carry_result(initial),receipt(6,failure(packet,endpoint,physical))
    if reset_only:
        need(forwards==1 and integrations==0 and not prefix,'WP5 reset exact forward cardinality')
    observation=endpoint_observation(endpoint,packet,screen=screen if c2_held else None)
    if profile:phases['endpoint_ns']+=time.monotonic_ns()-phase_ns
    return carry_result(pre,endpoint),receipt(0,endpoint=observation)

def wp2_r3_archive(raw, *, root=None, contract=None, outer_review_path=None,r2_unavailable=False):
    """Read exact consumed R3 archive; classify only canonical slot JSON paths.

    Optional root composes the existing prior metadata bridge, never grants
    authority. The outer review has no proven original repository path here.
    """
    import hashlib,io,json,zipfile
    need(type(raw) is bytes and len(raw)==144536 and hashlib.sha256(raw).hexdigest()==
         'd75223faa08a70a937d23a9acd5676b0bbd008a03f6df88000e9a6675a1bc240','WP2 R3 archive identity')
    members=('outer/independent.review.json','outer/native.log','outer/review.log',
        'slot/binding.json','slot/claim.json','slot/controls/00.begin','slot/controls/00.leaf',
        'slot/model.begin','slot/monitor/child_result.json','slot/monitor/dispatch.json',
        'slot/monitor/resource.jsonl','slot/monitor/worker.log','slot/seed.json',
        'slot/setup.begin','slot/setup.json','slot/stop.json','slot/warnings.json','slot/worker_once.json')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        need(sorted(z.namelist())==sorted(members),'WP2 R3 archive inventory')
        values={name:z.read(name) for name in members}
    claim=json.loads(values['slot/claim.json']);grant=claim['grant']
    stop=json.loads(values['slot/stop.json']);review=json.loads(values['outer/independent.review.json'])
    need(grant['head']=='a1dec3857e040eefe0d37d9728eeb846e008fbdf' and
         claim['proposal']==grant['plan'] and stop['retry_allowed'] is False and
         review['retry_allowed'] is False and review['scientific_acceptance'] is False and
         review['runtime_authorized'] is False and review['actual_completion'] is None,
         'WP2 R3 consumed disposition')
    slot=grant['plan']['slot']
    need(slot=='lf1_r4_historical_r3_c189598d9cefc374ffa3a90f85ebf7bdd8bedffc719890d441aa029ebcee3729',
         'WP2 R3 canonical slot')
    packet=values['slot/controls/00.leaf'];pending=stop['prefix']['pending_packet']
    need(len(packet)==pending['bytes'] and hashlib.sha256(packet).hexdigest()==pending['sha256']
         and pending['validated'] is False and review['measurement']['accepted'] is False,
         'WP2 R3 pending evidence')
    need(hashlib.sha256(values['slot/seed.json']).hexdigest()==grant['seed_receipt_sha256'],
         'WP2 R3 consumed seed receipt')
    metadata={'m463_runs/'+slot+'/'+name[5:]:values[name] for name in members
              if name.startswith('slot/') and name.endswith('.json')}
    need(len(metadata)==9,'WP2 R3 slot metadata inventory')
    seed_receipt=None
    need(type(r2_unavailable) is bool and (root is not None or not r2_unavailable),'WP2 R2 availability scope')
    need(root is not None or (contract is None and outer_review_path is None),'WP2 metadata root required')
    if root is not None:
        from pathlib import Path
        from .lf1_r4_r3_runtime_held import prior_seed_metadata,SEAL,GRANT
        from .lf1_r3_archive import safe_path
        from .lf1_p1_chain import read_packet
        root=Path(root).resolve()
        prior=prior_seed_metadata(root,r2_unavailable=True) if r2_unavailable else prior_seed_metadata(root)
        for path,size,key in ((SEAL,2018,'seal_sha256'),(GRANT,666,'grant_sha256')):
            need(path not in metadata,'WP2 R3 marker collision')
            metadata[path]=read_packet(safe_path(root,path),
                dict(bytes=size,sha256=grant[key]),8192)
        need(not set(prior)&set(metadata),'WP2 R3 prior metadata collision')
        metadata={**prior,**metadata}
        if outer_review_path is not None:
            from . import native_qualification as nq
            need(type(outer_review_path) is str and outer_review_path.startswith('m463_runs/')
                 and outer_review_path.endswith('.json') and outer_review_path not in metadata
                 and outer_review_path in nq.seed_scope_paths(root),'WP2 exact outer review path')
            review_raw=values['outer/independent.review.json']
            metadata[outer_review_path]=read_packet(safe_path(root,outer_review_path),
                dict(bytes=len(review_raw),sha256=hashlib.sha256(review_raw).hexdigest()),262144)
        if contract is not None:
            from .lf1_seed_scope import verify_lf1_seeds
            seed_receipt=verify_lf1_seeds(root,contract,extra=metadata)
    return dict(metadata=metadata,seed_receipt=seed_receipt,binding=json.loads(values['slot/binding.json']),
        setup=json.loads(values['slot/setup.json']),seal_sha256=grant['seal_sha256'],
        grant_sha256=grant['grant_sha256'],outer_review=values['outer/independent.review.json'],
        runtime_authorized=False,scientific_acceptance=False)


def project_wp2_contact(native_raw, slip_raw):
    """Private exact-source projection: dtype boundaries only, no global patch.

    R15 measurement and reset sources remain immutable. The conditional zero
    follows the actual abstract Jacobian contraction dtype, not qvel alone.
    The slip arithmetic and all original contact predicates stay unchanged.
    """
    import ast,hashlib
    def source(raw,pin,name):
        need(type(raw) is bytes and hashlib.sha1(
            b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==pin,'WP2 contact source pin '+name)
        s=raw.decode('utf-8')
        nodes=[n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==name]
        need(len(nodes)==1,'WP2 contact source inventory '+name)
        return ast.get_source_segment(s,nodes[0])
    def substitute(s,old,new):
        need(s.count(old)==1,'WP2 contact projection anchor')
        return s.replace(old,new)
    contact=source(native_raw,'828562c2e20e66f6ad9b57302658d86cb76801a7','mjx_contact_witness')
    slip=source(slip_raw,'6d1a724e25e0b3260dbb6815c66dbf9c6013ca79','contact_slip_array')
    contact=substitute(contact,'lambda _:jp.zeros(3,dtype=jp.float32)',
        'lambda _:jp.zeros(3,dtype=jax.eval_shape(yes,(p,b)).dtype)')
    slip=substitute(slip,'load.dtype!=jp.float32','load.dtype not in (jp.float32,jp.float64)')
    slip=substitute(slip,'x.dtype!=jp.float32','x.dtype not in (jp.float32,jp.float64)')
    compile(contact,'<WP2 contact>','exec');compile(slip,'<WP2 slip>','exec')
    return contact,slip



def wp4_target(np,model,action,requested,qpos,qvel,limits,*,research_batch=False):
    """Prepare a fixed-target proposal for a NEW policy sample, without a solve.

    Existing typed C1 arithmetic is used at the exact current position only.
    This is not a 20 ms reachability bound. The same-solve viability and strict
    physical gates must accept every subsequent integration or STOP.
    """
    from .lf1_p1 import exact_limits
    from .qualification_reader import replay_target
    exact_limits(limits)
    need(type(research_batch) is bool and isinstance(action,np.ndarray),'WP5 target scope')
    if research_batch:
        need(action.ndim==2 and 1<=len(action)<=WP5_SHARD,'WP5 target batch shape')
    prefix=(len(action),) if research_batch else ()
    for x,shape in ((action,(29,)),(requested,(29,)),(qpos,(36,)),(qvel,(35,))):
        need(isinstance(x,np.ndarray) and x.shape==prefix+shape and x.dtype==np.float32
             and np.isfinite(x).all(),'WP4 dynamic target schema')
    if research_batch:
        for a,u in zip(action,requested):replay_target(np,a,u,model,limits)
    else:replay_target(np,action,requested,model,limits)
    # archived_target selects the existing exact direct-target arithmetic;
    # provenance here is a new sampled action, not an R15 archived action.
    q=qpos[...,7:];v=qvel[...,6:]
    return project_c1(np,model,requested,q,v,q,q,archived_target=True)


def wp4_learner_boundary(jp,obs,raw,scaled,reward,done,*,research_batch=False,accepted_substeps=None):
    """Explicit FP32 transport AFTER observation and reward evaluation.

    Retain original precision values. Never narrow Data/contact evidence.
    Actual finite, rounding and reward checks belong to independent reader.
    """
    from .native_binding import BINARY_RAW_REWARDS
    need(type(research_batch) is bool,'WP5 learner boundary scope')
    prefix=reward.shape if research_batch else ()
    if research_batch:
        from .lf1_p0 import LANES
        need(len(prefix)==1 and 1<=prefix[0]<=LANES,'WP5 learner batch shape')
    need(type(obs) is dict and set(obs)=={'state','privileged_state'}
         and type(raw) is dict and type(scaled) is dict and set(raw)==set(scaled)
         and bool(raw),'WP4 learner boundary inventory')
    def f32(x,shape,allow_bool=False):
        need(x.shape==shape and (x.dtype in (jp.float32,jp.float64)
             or (allow_bool and x.dtype==jp.bool_)),'WP4 learner boundary input schema')
        return x.astype(jp.float32)
    if accepted_substeps is not None:
        # Explicit opt-in only; raw/scaled metrics stay rates. Preserve
        # original full-tick termination weight, including n=0.
        need(accepted_substeps.shape==prefix and accepted_substeps.dtype==jp.int32 and
             'termination' in scaled,'LF1 elapsed reward ABI')
        dt=jp.asarray(.002,dtype=reward.dtype)*accepted_substeps.astype(reward.dtype)
        event=scaled['termination']*jp.asarray(.02,dtype=reward.dtype)
        rates=sum(v for k,v in scaled.items() if k!='termination')
        reward=jp.where(accepted_substeps==10,reward,dt*rates+event)
    return dict(observation={k:f32(obs[k],prefix+(n,)) for k,n in
                            (('state',103),('privileged_state',216))},
        raw={k:f32(v,prefix,k in BINARY_RAW_REWARDS) for k,v in raw.items()},
        scaled={k:f32(v,prefix) for k,v in scaled.items()},
        reward=f32(reward,prefix),done=f32(done,prefix,True),
        evidence=dict(observation=obs,raw=raw,scaled=scaled,reward=reward,done=done))


def wp5_terminal_delivery(jax,jp,env,state,action,requested,views,substeps,*,lane_local=False):
    """Pure mapped postprocessing of already accepted physical views.

    No solver, IO, host boolean conversion or new RNG. The host consumes
    every lane's exact input/target/terminal witness before making a row.
    The callback count is a structural trace guard, not a native count.
    """
    # A mixed-duration physical fixture must never enter the legacy reward
    # and collector ABI, even if this particular batch has no closed lane.
    duration_keys={'accepted_mask','terminal_at','elapsed_seconds'}
    need(type(lane_local) is bool and
         (duration_keys<=set(substeps) if lane_local else not duration_keys.intersection(substeps)),
         'WP5 mixed-duration terminal reward/learner binding HELD')
    need(not lane_local or getattr(env,'lf1_elapsed_terminal_rule',None)=='ACCEPTED_PREFIX_EVENT_V1',
         'WP5 elapsed-aware environment binding HELD')
    if lane_local:
        lanes=requested.shape[0]
        need(substeps['count'].shape==substeps['terminal_at'].shape==substeps['elapsed_seconds'].shape==(lanes,)
             and substeps['count'].dtype==substeps['terminal_at'].dtype==jp.int32
             and substeps['elapsed_seconds'].dtype==jp.float32
             and substeps['accepted_mask'].shape==(10,lanes) and substeps['accepted_mask'].dtype==jp.bool_,
             'WP5 mixed-duration delivery ABI')
    def equal(a,b):
        need(a.shape==b.shape and a.dtype==b.dtype,'WP5 device leaf schema')
        if jp.issubdtype(a.dtype,jp.floating):
            bits={2:jp.uint16,4:jp.uint32,8:jp.uint64}[a.dtype.itemsize]
            a,b=(jax.lax.bitcast_convert_type(x,bits) for x in (a,b))
        else:
            need(a.dtype.kind in 'biu','WP5 device leaf dtype')
        return jp.all(a==b)
    def tree_equal(a,b):
        aa,ta=jax.tree_util.tree_flatten(a);bb,tb=jax.tree_util.tree_flatten(b)
        need(ta==tb and len(aa)==len(bb),'WP5 device tree schema')
        return jp.all(jp.stack([equal(x,y) for x,y in zip(aa,bb)]))
    def one(s,a,u,v,sub):
        seen=[]
        def control(initial,target):
            need(not seen,'WP5 control consumption cardinality')
            seen.append(tree_equal(initial,s.data)&equal(target,u))
            return v,sub
        terminal=env.step(s,a,control=control)
        need(len(seen)==1,'WP5 control consumption cardinality')
        duration_ok=sub['count']==10
        if lane_local:
            n,t=sub['count'],sub['terminal_at']
            partial=t>=0
            duration_ok=((t>=-1)&(t<10)&(n==jp.where(partial,t,10))&
                         jp.all(sub['accepted_mask']==(jp.arange(10)<n))&
                         (sub['elapsed_seconds']==n.astype(jp.float32)*jp.float32(.002))&
                         (~partial|(terminal.done==1)))
        valid=(seen[0]&tree_equal(terminal.data,v['raw'])&
               equal(v['raw'].ctrl,v['evaluated'].ctrl)&
               equal(v['raw'].qvel,v['evaluated'].qvel)&
               duration_ok&sub['finite'])
        return terminal,valid
    # Existing physical trace is time-first. Only rearrange its axes.
    lane_sub={k:(jax.tree_util.tree_map(lambda x:jp.swapaxes(x,0,1),v)
                  if k in ('trace','accepted_mask') else v) for k,v in substeps.items()}
    return jax.vmap(one)(state,action,requested,views,lane_sub)


def wp4_host_projection(native_raw, joystick_raw=None, *, research_batch=False,pilot_held=False,viability_terminal=False,viability_rule='ACCEPTED_BOUNDARY_OUTWARD_20MS_V1',lane_local=False,continuation_held=False):
    """Compile the held scalar host projection from immutable R15 sources.

    No execution, native loader, reset or authorization. Reuse the pinned
    collector body and bound environment, not a second PPO collector.
    """
    import ast, hashlib
    need(type(research_batch) is bool,'WP5 host projection scope')
    need(type(pilot_held) is bool and (not pilot_held or research_batch),'WP5 pilot collector projection scope')
    need(type(continuation_held) is bool and
         (not continuation_held or (research_batch and not pilot_held and lane_local and viability_terminal)),
         'WP5 full-width continuation projection scope')
    need(type(viability_terminal) is bool and (not viability_terminal or pilot_held or continuation_held),
         'WP5 viability terminal projection scope')
    need(type(lane_local) is bool and (not lane_local or ((pilot_held or continuation_held) and research_batch)),
         'WP5 lane-local held projection scope')
    need(viability_rule=='ACCEPTED_BOUNDARY_OUTWARD_20MS_V1' or
         (viability_terminal and viability_rule in ('ACCEPTED_BOUNDARY_OUTWARD_20MS_V2',
          'ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3')),
         'WP5 viability terminal rule scope')
    v3=viability_rule=='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3'
    from .source_projection import project_fixture_joystick, replace_unique
    need(type(native_raw) is bytes and hashlib.sha1(
        b'blob '+str(len(native_raw)).encode()+b'\0'+native_raw).hexdigest()
        =='828562c2e20e66f6ad9b57302658d86cb76801a7','WP4 pinned collector source')
    source=native_raw.decode('utf-8')
    source_tree=ast.parse(source)
    def extract(name):
        nodes=[n for n in source_tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
        need(len(nodes)==1,'WP4 source function '+name)
        return ast.get_source_segment(source,nodes[0])
    bound=extract('bound_class')
    bound=replace_unique(bound,'raw_trace=False, reset_limits=None):',
        'raw_trace=False, reset_limits=None, canonical_contact=None):')
    bound=replace_unique(bound,'    evidence_mode(qualification_only,raw_trace)\n',
        '    evidence_mode(qualification_only,raw_trace)\n'
        '    if not qualification_only or not raw_trace or not callable(canonical_contact):\n'
        '        raise ValueError("WP4 held environment scope")\n')
    bound=replace_unique(bound,'        def step(self,state,action):',
        '        def step(self,state,action,*,control):')
    bound=replace_unique(bound,'terminal=super().step(state,action)',
        'terminal=super().step(state,action,control=control)')
    bound=replace_unique(bound,
        '            w=mjx_contact_witness(jax,jp,support,self.mjx_model,data,self.lf0_model_witness[\'geom_ids\'],raw_trace=self.lf0_raw_trace)',
        '            w=canonical_contact(data)')
    bound=replace_unique(bound,
        '            w=mjx_contact_witness(jax,jp,support,self.mjx_model,data,self.lf0_model_witness[\'geom_ids\'],raw_trace=False)',
        '            w=canonical_contact(data)')
    collector=extract('collector_factory')
    collector=replace_unique(collector,'*, qualification_only=False,',
        '*, canonical_control, limits, qualification_only=False,')
    collector=replace_unique(collector,'    rollout_shape(lanes,unroll,qualification_only=qualification_only)\n',
        '    rollout_shape(lanes,unroll,qualification_only=qualification_only)\n'
        '    if (not qualification_only or not env.lf0_raw_trace or (lanes,unroll)!=(1,2)\n'
        '        or not callable(canonical_control) or not callable(operation)):\n'
        '        raise ValueError("WP4 held scalar collector scope")\n'
        '    from .lf1_p1 import exact_limits\n'
        '    exact_limits(limits)\n')
    collector=replace_unique(collector,'    reset=jax.jit(jax.vmap(env.reset))\n    step=jax.jit(jax.vmap(env.step))\n','')
    a=collector.index('    def init(key):\n')
    b=collector.index('    def collect(carry,policy,key):\n')
    need(a<b,'WP4 reset section')
    collector=collector[:a]+('    def init(key):\n'
        '        raise ValueError("WP4 fresh reset HELD")\n\n')+collector[b:]
    collector=replace_unique(collector,'    def collect(carry,policy,key):',
        '    def collect(carry,policy,key,*,evidence):\n'
        '        if not callable(evidence):raise ValueError("WP4 carry evidence required")')
    collector=replace_unique(collector,'            action,extras=policy(state.obs,draw)\n',
        '            evidence("pre",tick,dict(state=state,reset_keys=keys,episodes=episodes))\n'
        '            action,extras=policy(state.obs,draw)\n')
    collector=replace_unique(collector,'        data=jax.tree_util.tree_map(lambda *xs:jp.stack(xs,axis=1),*samples)\n',
        '            evidence("post",tick,dict(state=state,reset_keys=keys,episodes=episodes))\n'
        '            evidence("transition",tick,samples[-1])\n'
        '        data=jax.tree_util.tree_map(lambda *xs:jp.stack(xs,axis=1),*samples)\n')
    collector=replace_unique(collector,'            terminal=step(state,action)\n',
        '            def control(initial,target):\n'
        '                if not bool(jp.array_equal(target,requested[0])):\n'
        '                    raise ValueError("WP4 requested target identity")\n'
        '                import numpy as np\n'
        '                from .lf1_r4_solver_exit_witness import read_wp4_target\n'
        '                act,req,q,v=map(np.asarray,(action[0],target,initial.qpos,initial.qvel))\n'
        '                proposal=wp4_target(np,env.lf0_model_witness,act,req,q,v,limits)\n'
        '                read_wp4_target(np,env.lf0_model_witness,act,req,q,v,proposal,limits)\n'
        '                dynamic=dict(start=dict(qpos=q.copy(),qvel=v.copy()),action=act.copy(),\n'
        '                    requested=req.copy(),proposal=proposal)\n'
        '                views,packet=canonical_control(initial,target,proposal["applied"],dynamic=dynamic)\n'
        '                substeps=wp4_substeps(jp,initial,target,views,packet)\n'
        '                u=np.asarray(packet["endpoint"]["trace"]["ctrl"])\n'
        '                if u.dtype!=np.float32 or u.shape!=(29,) or u.tobytes()!=proposal["applied"].tobytes():\n'
        '                    raise ValueError("WP4 applied proposal/receipt identity")\n'
        '                applied.append(jp.asarray(u))\n'
        '                return views,substeps\n'
        '            applied=[]\n'
        '            scalar=jax.tree_util.tree_map(lambda x:x[0],state)\n'
        '            terminal=env.step(scalar,action[0],control=control)\n'
        '            from .lf1_r4_solver_exit_witness import read_wp4_learner_boundary\n'
        '            import numpy as np\n'
        '            read_wp4_learner_boundary(np,terminal.info["lf0_wp4_learner_boundary"],\n'
        '                terminal.obs,terminal.info["lf0_reward_raw"],\n'
        '                {k[7:]:v for k,v in terminal.metrics.items() if k.startswith("reward/")},\n'
        '                terminal.reward,terminal.done,limits)\n'
        '            if len(applied)!=1:raise ValueError("WP4 control cardinality")\n'
        '            terminal=jax.tree_util.tree_map(lambda x:x[None,...],terminal)\n'
        '            applied=applied[0][None,:]\n')
    collector=replace_unique(collector,'terminal.data.ctrl==requested','terminal.data.ctrl==applied')
    collector=replace_unique(collector,'terminal.info[\'motor_targets\']==requested','terminal.info[\'motor_targets\']==applied')
    collector=replace_unique(collector,"'lf0_target':requested,'lf0_valid':witness,",
        "'lf0_target':requested,'lf0_applied_target':applied,'lf0_valid':witness,\n"
        "                                  'lf0_wp4_learner_boundary':terminal.info['lf0_wp4_learner_boundary'],\n"
        "                                  'lf0_wp4_raw_reward':terminal.info['lf0_reward_raw'],")
    a=collector.index('            if bool(jp.any(closed)):\n')
    b=collector.index('            if not bool(jp.all(episodes==expected_episodes)):',a)
    need(a<b,'WP4 closed section')
    collector=collector[:a]+('            if bool(jp.any(closed)):\n'
        '                raise ValueError("WP4 natural closure: fresh reset HELD")\n'
        '            state=terminal\n')+collector[b:]
    if research_batch:
        # Keep WP4's exact default emitted source and historical digests.
        # Only this explicit held adapter replaces the scalar delivery block.
        # Explicit dependency: historical WP4 binder cannot construct this
        # batch class without a separately qualified reset provider.
        bound=replace_unique(bound,'canonical_contact=None):',
            'canonical_contact=None, canonical_reset=None):')
        bound=replace_unique(bound,'    class BoundLF0(projected_cls):\n',
            '    if not callable(canonical_reset):\n'
            '        raise ValueError("WP5 canonical reset provider HELD")\n'
            '    class BoundLF0(projected_cls):\n'
            '        def _lf0_canonical_reset(self,qpos,qvel,ctrl,reset_key):\n'
            '            return canonical_reset(qpos,qvel,ctrl,reset_key)\n\n')
        bound=replace_unique(bound,'            state=super().reset(rng,fixture_scale)\n',
            '            if fixture_scale is not None:\n'
            '                raise ValueError("WP5 natural reset only")\n'
            '            state=super().reset(rng,fixture_scale)\n'
            '            from .lf1_r4_candidate import wp4_learner_boundary\n'
            '            raw=state.info["lf0_reward_raw"]\n'
            '            scaled={k[7:]:v for k,v in state.metrics.items() if k.startswith("reward/")}\n'
            '            delivery=wp4_learner_boundary(jp,state.obs,raw,scaled,state.reward,state.done)\n'
            '            metrics=dict(state.metrics)\n'
            '            metrics.update({"reward/"+k:v for k,v in delivery["scaled"].items()})\n'
            '            info=dict(state.info,lf0_wp4_learner_boundary=delivery["evidence"],lf0_reward_raw=delivery["raw"])\n'
            '            state=state.replace(obs=delivery["observation"],reward=delivery["reward"],done=delivery["done"],metrics=metrics,info=info)\n')
        # Reuse the immutable LF0 scheduler body. Nested disable_x64 inside
        # an x64 JIT traced successfully but failed MLIR lowering on 0.4.35.
        # Explicit strong int32 bounds/indices preserve the original RNG law
        # without a trace-local precision switch. Hash the private projection
        # together with the existing binding; leave LF0 source unchanged.
        from pathlib import Path
        command_raw=Path(__file__).with_name('learning_contract.py').read_bytes()
        need(hashlib.sha1(b'blob '+str(len(command_raw)).encode()+b'\0'+command_raw).hexdigest()
             =='6d1a724e25e0b3260dbb6815c66dbf9c6013ca79','WP5 pinned command scheduler')
        command_text=command_raw.decode('utf-8')
        nodes=[n for n in ast.parse(command_text).body if isinstance(n,ast.FunctionDef)
               and n.name=='command_hooks']
        need(len(nodes)==1,'WP5 scheduler source identity')
        command_source=ast.get_source_segment(command_text,nodes[0])
        command_source=replace_unique(command_source,
            'jax.random.randint(k_kind, (), 0, 5)',
            'jax.random.randint(k_kind, (), jp.int32(0), jp.int32(5), dtype=jp.int32)')
        command_source=replace_unique(command_source,
            'jp.where(kind == 0, steady.shape[0], transitions.shape[0])',
            'jp.where(kind == 0, jp.int32(steady.shape[0]), jp.int32(transitions.shape[0]))')
        command_source=replace_unique(command_source,
            'jax.random.randint(k_slot, (), 0, n, dtype=jp.int32)',
            'jax.random.randint(k_slot, (), jp.int32(0), n, dtype=jp.int32)')
        command_source=replace_unique(command_source,
            'jp.clip(tick-99, 0, 25)','jp.clip(tick-jp.int32(99), jp.int32(0), jp.int32(25))')
        command_source=replace_unique(command_source,
            'jp.clip(tick-299, 0, 25)','jp.clip(tick-jp.int32(299), jp.int32(0), jp.int32(25))')
        # The private env installs this projected scheduler after checking the
        # shared historical instance identity; the original env is untouched.
        # Trace sampling and delivery independently of the single effectful
        # batched forward. Pass the exact prefix through to avoid repeated FK.
        bound=replace_unique(bound,'def reset(self,rng,fixture_scale=None):',
            'def reset(self,rng,fixture_scale=None,*,wp5_data=None,wp5_sample=None):')
        bound=replace_unique(bound,'state=super().reset(rng,fixture_scale)',
            'state=super().reset(rng,fixture_scale,wp5_data=wp5_data,wp5_sample=wp5_sample)')
        bound=replace_unique(bound,'        def _lf0_canonical_reset(self,qpos,qvel,ctrl,reset_key):',
            '        def wp5_sample(self,key):\n'
            '            return super().reset(key,wp5_prepare=True)\n\n'
            '        def _lf0_canonical_reset(self,qpos,qvel,ctrl,reset_key):')
        original=extract('collector_factory')
        initial=original[original.index('    def init(key):\n'):original.index('    def reset_closed(')]
        initial=replace_unique(initial,'    def init(key):',
            '    def init(key,*,evidence):\n'
            '        if not callable(evidence):raise ValueError("WP5 initial reset evidence required")\n'
            '        initial_key=key')
        initial=replace_unique(initial,'        state=reset(jax.random.split(kr,lanes))',
            '        seeds=jax.random.split(kr,width)[offset:offset+lanes]\n'
            '        evidence("initial_reset_pre",-1,dict(input_key=initial_key,root=kr,keys=seeds,reset_root=kk,offset=jp.int32(offset),width=jp.int32(width)))\n'
            '        state=reset_batch(seeds,evidence)')
        initial=replace_unique(initial,
            '        return dict(state=state,reset_keys=jax.random.split(kk,lanes),episodes=jp.zeros(lanes,jp.int32))',
            '        carry=dict(state=state,reset_keys=jax.random.split(kk,width)[offset:offset+lanes],episodes=jp.zeros(lanes,jp.int32))\n'
            '        evidence("initial_reset_post",-1,carry)\n'
            '        return carry')
        collector=replace_unique(collector,
            '    def init(key):\n        raise ValueError("WP4 fresh reset HELD")\n\n',initial+
            '    def merge_closed(state,keys,episodes,closed,ids,pairs,successor):\n'
            '        selected=jax.tree_util.tree_map(lambda x:x[ids],state)\n'
            '        assert_lifecycle_schema(jax,jp,selected,successor)\n'
            '        merged=jax.tree_util.tree_map(lambda x,y:x.at[ids].set(y),state,successor)\n'
            '        return merged,keys.at[ids].set(pairs[:,0]),episodes+closed.astype(jp.int32)\n'
            '    env._wp5_merge=merge_closed\n'
            '    def reset_closed(state,keys,episodes,closed,evidence):\n'
            '        import numpy as np\n'
            '        ids=jp.asarray(np.flatnonzero(np.asarray(closed)),jp.int32)\n'
            '        pairs=jax.vmap(jax.random.split)(keys[ids])\n'
            '        successor=reset_batch(pairs[:,1],evidence)\n'
            '        return merge_closed(state,keys,episodes,closed,ids,pairs,successor)\n\n')
        closure=original[original.index('            if bool(jp.any(closed)):\n'):
                         original.index('            if not bool(jp.all(episodes==expected_episodes)):')]
        closure=replace_unique(closure,'                nclosed=int(jp.sum(closed))',
            '                nclosed=int(jp.sum(closed))\n'
            '                evidence("fresh_reset_pre",tick,dict(state=terminal,reset_keys=keys,episodes=episodes,closed=closed))')
        closure=replace_unique(closure,'reset_closed(terminal,keys,episodes,closed)',
            'reset_closed(terminal,keys,episodes,closed,evidence)')
        closure=replace_unique(closure,'            else:\n                state=terminal\n',
            '                evidence("fresh_reset_post",tick,dict(state=state,reset_keys=keys,episodes=episodes,closed=closed))\n'
            '            else:\n                state=terminal\n')
        collector=replace_unique(collector,
            '            if bool(jp.any(closed)):\n'
            '                raise ValueError("WP4 natural closure: fresh reset HELD")\n'
            '            state=terminal\n',closure)
        collector=replace_unique(collector,'            expected_episodes=episodes+closed.astype(jp.int32)',
            '            evidence("terminal",tick,dict(state=terminal,reset_keys=keys,episodes=episodes,closed=closed))\n'
            '            expected_episodes=episodes+closed.astype(jp.int32)')
        collector=replace_unique(collector,'(lanes,unroll)!=(1,2)',
            'not ((1<=lanes<=16 and unroll==2) or (lanes==WP5_SHARD and unroll==32))')
        collector=replace_unique(collector,'    if env.lf0_raw_trace and lanes*unroll>512:',
            '    if env.lf0_raw_trace and lanes*unroll>512 and lanes!=WP5_SHARD:')
        collector=replace_unique(collector,'    rollout_shape(lanes,unroll,qualification_only=qualification_only)',
            '    from .lf1_r4_candidate import WP5_SHARD\n'
            '    width=8192 if lanes==WP5_SHARD else lanes\n'
            '    if type(lanes) is not int or lanes<=0 or type(offset) is not int or offset%lanes or not 0<=offset<=width-lanes:raise ValueError("WP5 offset")\n'
            '    rollout_shape(lanes,unroll,qualification_only=qualification_only)')
        collector=replace_unique(collector,'def collect(carry,policy,key,*,evidence):',
            'def collect(carry,policy,key,*,evidence,stream_tick=None):')
        collector=replace_unique(collector,'        for tick in range(unroll):',
            '        if lanes==WP5_SHARD:\n'
            '            if type(stream_tick) is not int or not 0<=stream_tick<32:raise ValueError("WP5 stream tick")\n'
            '        elif stream_tick is not None:raise ValueError("WP5 fixture scope")\n'
            '        for tick in (range(unroll) if stream_tick is None else (stream_tick,)):')
        collector=replace_unique(collector,'*, canonical_control, limits, qualification_only=False,',
            '*, canonical_control, physical_accept, physical_finalize, limits, offset=0, batch_reset=None, qualification_only=False, c2_held=False,')
        collector=replace_unique(collector,'    targets=jax.jit(jax.vmap(env.lf0_target))',
            '    from .lf1_r4_candidate import wp5_terminal_delivery\n'
            '    if not hasattr(env,"_wp5_kernels"):\n'
            '        targets=jax.jit(jax.vmap(env.lf0_target))\n'
            '        deliver=jax.jit(lambda s,a,u,v,sub:wp5_terminal_delivery(jax,jp,env,s,a,u,v,sub))\n'
            '        sample=jax.jit(jax.vmap(env.wp5_sample))\n'
            '        finish=jax.jit(jax.vmap(lambda k,d,s:env.reset(k,wp5_data=d,wp5_sample=s)))\n'
            '        env._wp5_kernels=(targets,deliver,sample,finish)\n'
            '    targets,deliver,sample,finish=env._wp5_kernels\n'
            '    reset_ordinal=0\n'
            '    if batch_reset is None:batch_reset=env._lf0_canonical_reset\n'
            '    def reset_batch(key,evidence):\n'
            '        nonlocal reset_ordinal\n'
            '        import numpy as np\n'
            '        from .lf1_r4_solver_exit_witness import read_wp4_learner_boundary\n'
            '        prepared=sample(key)\n'
            '        q,v=prepared[:2]\n'
            '        data=batch_reset(q,v,q[...,7:],key)\n'
            '        state=finish(key,data,prepared)\n'
            '        info=dict(state.info)\n'
            '        wide=info.pop("lf0_wp4_learner_boundary")\n'
            '        scaled={k[7:]:v for k,v in state.metrics.items() if k.startswith("reward/")}\n'
            '        read_wp4_learner_boundary(np,wide,state.obs,info["lf0_reward_raw"],scaled,state.reward,state.done,limits,research_batch=True)\n'
            '        evidence("reset_delivery",reset_ordinal,dict(key=key,wide=wide,observation=state.obs,\n'
            '            raw=info["lf0_reward_raw"],scaled=scaled,reward=state.reward,done=state.done))\n'
            '        reset_ordinal+=1\n'
            '        return state.replace(info=info)')
        collector=replace_unique(collector,'or not callable(canonical_control) or not callable(operation)):',
            'or not callable(canonical_control) or not callable(physical_accept) or not callable(physical_finalize) or not callable(operation)):')
        begin=collector.index('            def control(initial,target):\n')
        end=collector.index('            applied=applied[0][None,:]\n',begin)+len('            applied=applied[0][None,:]\n')
        need(begin<end,'WP5 batch delivery source anchors')
        collector=collector[:begin]+'''            import numpy as np
            from .lf1_r4_candidate import wp4_target,wp4_substeps
            from .lf1_r4_solver_exit_witness import read_wp4_target,read_wp4_learner_boundary
            from .fullstate import leaf_packet
            act,req,q,v=map(np.asarray,(action,requested,state.data.qpos,state.data.qvel))
            proposal=wp4_target(np,env.lf0_model_witness,act,req,q,v,limits,research_batch=True)
            read_wp4_target(np,env.lf0_model_witness,act,req,q,v,proposal,limits,research_batch=True)
            dynamic=dict(start=dict(qpos=q.copy(),qvel=v.copy()),action=act.copy(),
                         requested=req.copy(),proposal=proposal)
            if c2_held:dynamic['start']['qacc_warmstart']=np.asarray(state.data.qacc_warmstart).copy()
            # Persist the actual batch inputs before calling the provider.
            pre=dict(state=state.data,action=action,requested=requested,
                     proposal={k:x for k,x in proposal.items() if isinstance(x,np.ndarray)})
            start=leaf_packet(jax,np,pre,268435456)
            evidence("physical_pre",tick,pre)
            if leaf_packet(jax,np,dict(state=state.data,action=action,requested=requested,
                    proposal={k:x for k,x in proposal.items() if isinstance(x,np.ndarray)}),268435456)!=start:
                raise ValueError("WP5 evidence input carry/target mutation")
            read_wp4_target(np,env.lf0_model_witness,act,req,q,v,proposal,limits,research_batch=True)
            views,packet=canonical_control(state.data,requested,proposal["applied"],dynamic=dynamic)
            # Retain incomplete/STOP packets before any successor or PPO row.
            evidence("physical_packet",tick,packet)
            # Replay the immutable snapshot against the persisted journal.
            # Join verified durable readback before observation/reward.
            review=physical_accept(evidence,tick)
            if (type(review) is not dict or review.get("preaccept_only") is not True
                    or review.get("journal_origin_verified") is not True
                    or review.get("physical_review",{}).get("accepted_control") is not True):
                raise ValueError("WP5 independent physical preaccept STOP")
            if leaf_packet(jax,np,dict(state=state.data,action=action,requested=requested,
                    proposal={k:x for k,x in proposal.items() if isinstance(x,np.ndarray)}),268435456)!=start:
                raise ValueError("WP5 input carry/target mutation")
            if type(c2_held) is not bool or ("c2_attempts" in packet)!=c2_held:
                raise ValueError("WP5 C2 explicit collector treatment")
            if c2_held and (review["physical_review"].get("c2_held") is not True or
                    review["physical_review"].get("all_attempts_replayed") is not True):
                raise ValueError("WP5 C2 independent preaccept required")
            substeps=wp4_substeps(jp,state.data,requested,views,packet,research_batch=True,c2_held=c2_held)
            applied=jp.asarray(packet["prefix"][-1]["physics"]["trace"]["ctrl"] if c2_held else proposal["applied"])
            u=np.asarray(packet["endpoint"]["trace"]["ctrl"])
            if u.dtype!=np.float32 or u.shape!=(lanes,29) or u.tobytes()!=np.asarray(applied).tobytes():
                raise ValueError("WP5 applied proposal/receipt identity")
            terminal,delivery_valid=deliver(state,action,requested,views,substeps)
            jax.block_until_ready((terminal,delivery_valid))
            if delivery_valid.shape!=(lanes,) or delivery_valid.dtype!=jp.bool_ or not bool(jp.all(delivery_valid)):
                raise ValueError("WP5 exact lane pre-control carry identity or terminal transport")
            if leaf_packet(jax,np,terminal.data,268435456)!=leaf_packet(jax,np,views["raw"],268435456):
                raise ValueError("WP5 terminal full Data transport")
            terminal_info=dict(terminal.info)
            learner_evidence=terminal_info.pop("lf0_wp4_learner_boundary")
            read_wp4_learner_boundary(np,learner_evidence,
                terminal.obs,terminal.info["lf0_reward_raw"],
                {k[7:]:v for k,v in terminal.metrics.items() if k.startswith("reward/")},
                terminal.reward,terminal.done,limits,research_batch=True)
            terminal=terminal.replace(info=terminal_info)
            assert_lifecycle_schema(jax,jp,state,terminal)
            target_evidence=dict(start_qpos=q,start_qvel=v,
                proposal={k:x for k,x in proposal.items() if isinstance(x,np.ndarray)})
            if c2_held:
                target_evidence["applied_targets"]=jp.swapaxes(substeps["trace"]["ctrl"],0,1)
            evidence("physical_post",tick,dict(raw=views["raw"],evaluated=views["evaluated"]))
'''+collector[end:]
        collector=replace_unique(collector,"'lf0_applied_target':applied,'lf0_valid':witness,",
            "'lf0_applied_target':applied,'lf0_wp5_target':target_evidence,'lf0_valid':witness,")
        collector=replace_unique(collector,"'lf0_wp4_learner_boundary':terminal.info['lf0_wp4_learner_boundary'],",
            "'lf0_wp4_learner_boundary':learner_evidence,")
        collector=replace_unique(collector,'            evidence("transition",tick,samples[-1])\n',
            '            evidence("transition",tick,samples[-1])\n'
            '            final=physical_finalize(evidence,tick)\n'
            '            if (final.get("full_Data_transport_verified") is not True\n'
            '                    or final.get("learning_transport_verified") is not True\n'
            '                    or final.get("journal_origin_verified") is not True):\n'
            '                raise ValueError("WP5 independent lifecycle STOP")\n')
    if pilot_held:
        collector=replace_unique(collector,'batch_reset=None, qualification_only=False, c2_held=False,',
            'batch_reset=None, qualification_only=False, c2_held=False, pilot_held=False,')
        collector=replace_unique(collector,'    width=8192 if lanes==WP5_SHARD else lanes\n',
            '    from .lf1_r4_candidate import wp5_contract, wp5_live_worker, WP5_PILOT_SCOPE\n'
            '    if pilot_held is not True or not c2_held or lanes!=WP5_SHARD:\n'
            '        raise ValueError("WP5 pilot collector held scope")\n'
            '    if jax.default_backend()!="cpu" and wp5_live_worker()[4]["scope"]!=WP5_PILOT_SCOPE:\n'
            '        raise ValueError("WP5 pilot collector runtime scope")\n'
            '    width=wp5_contract(pilot_held=True)["lanes"]\n')
    if continuation_held:
        # Separate prospective width ABI. Never broaden the pilot projection
        # or its old grant. GPU use remains locked by the distinct live scope.
        collector=replace_unique(collector,'batch_reset=None, qualification_only=False, c2_held=False,',
            'batch_reset=None, qualification_only=False, c2_held=False, continuation_held=False,')
        collector=replace_unique(collector,'    width=8192 if lanes==WP5_SHARD else lanes\n',
            '    from .lf1_r4_candidate import wp5_live_worker, WP5_CONTINUATION_SCOPE\n'
            '    if continuation_held is not True or not c2_held or lanes!=WP5_SHARD:\n'
            '        raise ValueError("WP5 continuation collector held scope")\n'
            '    if jax.default_backend()!="cpu" and wp5_live_worker()[4]["scope"]!=WP5_CONTINUATION_SCOPE:\n'
            '        raise ValueError("WP5 continuation collector runtime scope")\n'
            '    width=8192\n')
    if v3:
        collector=replace_unique(collector,
            '            review=physical_accept(evidence,tick)\n',
            '            review=physical_accept(evidence,tick)\n'
            '            partial=review.get("physical_review",{}).get("partial_stop_disposition")\n'
            '            if partial is not None:\n'
            '                import json\n'
            '                print("WP5_PARTIAL_STOP_DISPOSITION "+json.dumps(dict(tick=tick,**partial),\n'
            '                    sort_keys=True,separators=(",",":")),flush=True)\n')
        collector=replace_unique(collector,
            '            terminal,delivery_valid=deliver(state,action,requested,views,substeps)\n',
            '            warning=np.asarray(review["boundary_geometry_warning"])\n'
            '            if warning.shape!=(lanes,) or warning.dtype!=np.bool_:\n'
            '                raise ValueError("WP5 boundary geometry warning schema")\n'
            '            terminal,delivery_valid=deliver(state,action,requested,views,\n'
            '                dict(substeps,lf1_geometry_warning=jp.asarray(warning)))\n')
    if lane_local:
        # Opt-in private pilot ABI only. Reset and step carry the same tree;
        # a zero-count reset is distinct from a zero-duration terminal.
        bound=replace_unique(bound,'    class BoundLF0(projected_cls):\n',
            '    class BoundLF0(projected_cls):\n'
            '        lf1_elapsed_terminal_rule="ACCEPTED_PREFIX_EVENT_V1"\n')
        bound=replace_unique(bound,'            return empty_substep_evidence(jp,sample,qualification_only=self.lf0_raw_trace)',
            '            return dict(empty_substep_evidence(jp,sample,qualification_only=self.lf0_raw_trace),\n'
            '                accepted_mask=jp.zeros((10,),jp.bool_),terminal_at=jp.int32(-1),elapsed_seconds=jp.float32(0.))')
        collector=replace_unique(collector,'wp5_terminal_delivery(jax,jp,env,s,a,u,v,sub)',
            'wp5_terminal_delivery(jax,jp,env,s,a,u,v,sub,lane_local=True)')
        collector=replace_unique(collector,'wp4_substeps(jp,state.data,requested,views,packet,research_batch=True,c2_held=c2_held)',
            'wp4_substeps(jp,state.data,requested,views,packet,research_batch=True,c2_held=c2_held,lane_local=True)')
        collector=replace_unique(collector,'applied=jp.asarray(packet["prefix"][-1]["physics"]["trace"]["ctrl"] if c2_held else proposal["applied"])',
            'applied=jp.asarray(packet["endpoint"]["trace"]["ctrl"])')
        collector=replace_unique(collector,'terminal.reward,terminal.done,limits,research_batch=True)\n            terminal=terminal.replace(info=terminal_info)',
            'terminal.reward,terminal.done,limits,research_batch=True,accepted_substeps=substeps["count"])\n            terminal=terminal.replace(info=terminal_info)')
        collector=replace_unique(collector,'substep_count=terminal.info[\'lf0_substeps\'][\'count\']==10,',
            'substep_count=((substeps["count"]==10)|((substeps["terminal_at"]>=0)&(terminal.done==1))),')
        collector=replace_unique(collector,'target_evidence["applied_targets"]=jp.swapaxes(substeps["trace"]["ctrl"],0,1)',
            'target_evidence["applied_targets"]=jp.swapaxes(substeps["trace"]["ctrl"],0,1)\n                target_evidence["initial_ctrl"]=state.data.ctrl')
    binding=(command_source+'\n\n' if research_batch else '')+bound+'\n\n'+collector+'\n'
    compile(binding,'<held WP4 native binding>','exec')
    if joystick_raw is None:return dict(binding=binding,joystick=None)
    source=project_fixture_joystick(joystick_raw)
    from .source_projection import replace_unique
    if viability_terminal:
        # A fully accepted 20 ms control is the only admissible terminal.
        # Evaluate before the existing reward and command-closure code;
        # use its ordinary termination penalty, never a fabricated successor.
        source=replace_unique(source,'        "lf0_native_done": jp.array(False),',
            '        "lf0_native_done": jp.array(False),\n'
            '        "lf1_viability_terminal": jp.array(False),')
        if v3:
            source=replace_unique(source,'        "lf1_viability_terminal": jp.array(False),',
                '        "lf1_viability_terminal": jp.array(False),\n'
                '        "lf1_geometry_warning": jp.array(False),')
        v2=viability_rule=='ACCEPTED_BOUNDARY_OUTWARD_20MS_V2' or v3
        risk_arguments=('horizon=.02, acceleration=integrated_data.qacc_warmstart[6:], reserve=.001'
                        if v2 else 'horizon=.02')
        bounds_expression=('self.mjx_model.jnt_range[1:].astype(jp.float32).astype(jp.float64)'
                           if v2 else 'self.mjx_model.jnt_range[1:].astype(jp.float64)')
        source=replace_unique(source,'    done = native_done | state.info["lf0_fixture_terminal"]',
            '    from research.locomotion_foundation.lf1_r4_candidate import _wp5_point_joint_risk\n'
            '    _, risk = _wp5_point_joint_risk(jp, '+bounds_expression+',\n'
            '        integrated_data.qpos[7:], integrated_data.qvel[6:], '+risk_arguments+')\n'+
            ('    preventive = (~native_done) & (jp.any(risk) | geometry_warning)\n'
             if v3 else '    preventive = (~native_done) & jp.any(risk)\n')+
            '    state.info["lf1_viability_terminal"] = preventive\n'
            '    done = native_done | state.info["lf0_fixture_terminal"] | preventive')
    if lane_local:
        source=replace_unique(source,'        "lf0_native_done": jp.array(False),',
            '        "lf0_native_done": jp.array(False),\n'
            '        "lf1_partial_terminal": jp.array(False),')
        source=replace_unique(source,'    done = native_done | state.info["lf0_fixture_terminal"]',
            '    state.info["lf1_partial_terminal"] = substeps["terminal_at"]>=0\n'
            '    done = native_done | state.info["lf0_fixture_terminal"] | state.info["lf1_partial_terminal"]')
        # Exact pinned Joystick clock anchors: preserve original arithmetic
        # on full controls. Command/step is a decision clock, closed lanes
        # retain command and reset, while physical phase/air time is elapsed.
        source=replace_unique(source,'    state.info["feet_air_time"] += self.dt',
            '    air=state.info["feet_air_time"]\n'
            '    state.info["feet_air_time"] = jp.where(substeps["count"]==10,air+self.dt,\n'
            '        air+substeps["elapsed_seconds"].astype(air.dtype))')
        source=replace_unique(source,'    phase_tp1 = state.info["phase"] + state.info["phase_dt"]',
            '    phase_delta=state.info["phase_dt"]\n'
            '    phase_tp1 = state.info["phase"] + jp.where(substeps["count"]==10,phase_delta,\n'
            '        phase_delta*(substeps["count"].astype(phase_delta.dtype)/10))')
        source=replace_unique(source,'    state.info["phase"] = jp.fmod(phase_tp1 + jp.pi, 2 * jp.pi) - jp.pi',
            '    state.info["phase"] = jp.where(substeps["count"]==0,state.info["phase"],\n'
            '        jp.fmod(phase_tp1 + jp.pi, 2 * jp.pi) - jp.pi)')
    old='  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:\n'
    source=replace_unique(source,old,
        '  def step(self, state: mjx_env.State, action: jax.Array, *, control) -> mjx_env.State:\n'
        '    if not callable(control):\n'
        '      raise ValueError("WP4 held control provider required")\n'
        '    state = state.replace(info=dict(state.info), metrics=dict(state.metrics))\n')
    old=('    data, substeps = self._lf0_step_evidence(state.data, motor_targets)\n'
         '    state.info["lf0_substeps"] = substeps\n'
         '    integrated_data = data\n'
         '    data = self._lf0_forward_view(integrated_data)\n'
         '    state.info["motor_targets"] = motor_targets\n')
    source=replace_unique(source,old,
        '    views, substeps = control(state.data, motor_targets)\n'
        '    if (type(views) is not dict or set(views) != {"raw", "evaluated"}\n'
        '        or views["raw"] is None or views["evaluated"] is None\n'
        '        or type(substeps) is not dict or not bool(substeps["count"] == self.n_substeps)\n'
        '        or self.n_substeps != 10 or not bool(substeps["finite"])):\n'
        '      raise ValueError("WP4 incomplete canonical control")\n'
        '    integrated_data, data = views["raw"], views["evaluated"]\n'
        '    if (integrated_data.ctrl.shape != motor_targets.shape\n'
        '        or integrated_data.ctrl.dtype != motor_targets.dtype\n'
        '        or integrated_data.ctrl.dtype != data.ctrl.dtype\n'
        '        or integrated_data.qvel.dtype != data.qvel.dtype\n'
        '        or not bool(jp.array_equal(integrated_data.ctrl, data.ctrl))\n'
        '        or not bool(jp.array_equal(integrated_data.qvel, data.qvel))):\n'
        '      raise ValueError("WP4 inconsistent canonical terminal views")\n'
        '    state.info["lf0_substeps"] = substeps\n'
        '    state.info["motor_targets"] = integrated_data.ctrl\n')

    if v3:
        source=replace_unique(source,
            '    views, substeps = control(state.data, motor_targets)\n',
            '    views, substeps = control(state.data, motor_targets)\n'
            '    substeps = dict(substeps)\n'
            '    geometry_warning = substeps.pop("lf1_geometry_warning")\n'
            '    state.info["lf1_geometry_warning"] = geometry_warning\n')

    # Preserve the original FP32 random stream despite scoped x64 dynamics.
    # Exact anchors, not a global dtype/config change. The explicit output
    # boundary below is separate from all physical arithmetic.
    for name in ('gyro','gravity','joint_angles','joint_vel','linvel'):
        old='jax.random.uniform(noise_rng, shape='+name+'.shape)'
        source=replace_unique(source,old,old[:-1]+', dtype=jp.float32)')
    source=replace_unique(source,'jax.random.uniform(push1_rng, maxval=2 * jp.pi)',
        'jax.random.uniform(push1_rng, maxval=2 * jp.pi, dtype=jp.float32)')
    source=replace_unique(source,'        push2_rng,\n        minval=',
        '        push2_rng,\n        dtype=jp.float32,\n        minval=')
    from .source_projection import project_geometry_reset,project_dynamic_reset
    source=project_dynamic_reset(project_geometry_reset(source))
    if research_batch:
        # Device values are checked in wp5_terminal_delivery before the host
        # accepts the row. Keep all static shape checks in the pinned step.
        source=replace_unique(source,
            '        or type(substeps) is not dict or not bool(substeps["count"] == self.n_substeps)\n'
            '        or self.n_substeps != 10 or not bool(substeps["finite"])):',
            '        or type(substeps) is not dict or self.n_substeps != 10):')
        source=replace_unique(source,
            '        or integrated_data.qvel.dtype != data.qvel.dtype\n'
            '        or not bool(jp.array_equal(integrated_data.ctrl, data.ctrl))\n'
            '        or not bool(jp.array_equal(integrated_data.qvel, data.qvel))):',
            '        or integrated_data.qvel.dtype != data.qvel.dtype):')
        source=replace_unique(source,
            '    data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])',
            '    if wp5_prepare:\n'
            '      return qpos,qvel\n'
            '    data = self._lf0_canonical_reset(qpos,qvel,qpos[7:],lf0_reset_key) if wp5_data is None else wp5_data')
        # Preserve FP32 reset draws and defaults with scoped x64.
        a=source.index('  def reset(self,')
        z=source.index('  def step(self,',a)
        reset=source[a:z]
        reset=replace_unique(reset,'  def reset(self, rng: jax.Array, fixture_scale=None) -> mjx_env.State:\n',
            '  def reset(self, rng: jax.Array, fixture_scale=None, *, wp5_prepare=False, wp5_data=None, wp5_sample=None) -> mjx_env.State:\n'
            '    lf0_reset_key=rng\n')
        for old in ('jax.random.uniform(key, (2,), minval=-0.5, maxval=0.5)',
                    'jax.random.uniform(key, (1,), minval=-3.14, maxval=3.14)',
                    'jax.random.uniform(key, (29,), minval=0.5, maxval=1.5)',
                    'jax.random.uniform(key, (6,), minval=-0.5, maxval=0.5)',
                    'jax.random.uniform(key, (1,), minval=1.25, maxval=1.5)'):
            reset=replace_unique(reset,old,old[:-1]+', dtype=jp.float32)')
        reset=replace_unique(reset,'        push_rng,\n        minval=',
            '        push_rng,\n        dtype=jp.float32,\n        minval=')
        for old in ('jp.zeros(self.mjx_model.nv)','jp.zeros(self.mjx_model.nu)',
                    'jp.zeros(2)','jp.zeros(())'):
            need(old in reset,'WP5 reset FP32 anchor '+old)
            reset=reset.replace(old,old[:-1]+', dtype=jp.float32)')
        reset=replace_unique(reset,'jp.array([0, jp.pi])','jp.array([0, jp.pi], dtype=jp.float32)')
        reset=replace_unique(reset,'jp.array([0.0, 0.0])','jp.array([0.0, 0.0], dtype=jp.float32)')
        reset=replace_unique(reset,'jp.array([0, 0, 1])','jp.array([0, 0, 1], dtype=jp.int32)')
        reset=replace_unique(reset,'        "step": 0,','        "step": jp.int32(0),')
        reset=replace_unique(reset,'        "push_step": 0,','        "push_step": jp.int32(0),')
        start=reset.index('    qpos = self._init_q')
        stop=reset.index('    if wp5_prepare:')
        import textwrap
        reset=(reset[:start]+'    if wp5_sample is None:\n'+textwrap.indent(reset[start:stop],'  ')+
               '    else:\n      qpos,qvel,rng,reset_geometry,lf0_sampled_qvel=wp5_sample\n'+
               reset[stop:].replace('return qpos,qvel','return qpos,qvel,rng,reset_geometry,lf0_sampled_qvel'))
        source=source[:a]+reset+source[z:]
    source=replace_unique(source,
        '    state = state.replace(data=integrated_data, obs=obs, reward=reward, done=done)',
        '    from research.locomotion_foundation.lf1_r4_candidate import wp4_learner_boundary\n'
        '    delivery = wp4_learner_boundary(jp, obs, state.info["lf0_reward_raw"], rewards, reward, done)\n'
        '    state.info["lf0_wp4_learner_boundary"] = delivery["evidence"]\n'
        '    state.info["lf0_reward_raw"] = delivery["raw"]\n'
        '    for k, v in delivery["scaled"].items():\n'
        '      state.metrics[f"reward/{k}"] = v\n'
        '    obs, reward, done = delivery["observation"], delivery["reward"], delivery["done"]\n'
        '    state = state.replace(data=integrated_data, obs=obs, reward=reward, done=done)')
    if lane_local:
        source=replace_unique(source,'wp4_learner_boundary(jp, obs, state.info["lf0_reward_raw"], rewards, reward, done)',
            'wp4_learner_boundary(jp, obs, state.info["lf0_reward_raw"], rewards, reward, done, accepted_substeps=substeps["count"])')
    compile(source,'<held WP4 joystick>','exec')
    return dict(binding=binding,joystick=source)


def wp4_substeps(jp,initial,requested,views,packet,*,research_batch=False,c2_held=False,lane_local=False):
    """Translate same-solve M1 rows to LF0 evidence or held masked lane transport.

    No forward/Euler. Transport checks are not independent solver or model
    qualification; the independent physical reader remains mandatory.
    """
    import numpy as np
    from .native_binding import SUBSTEP_EXCESS_FIELDS
    from .qualification_reader import replay_substeps
    def exact(x,y):
        a,b=np.asarray(x),np.asarray(y)
        return (a.shape==b.shape and a.dtype==b.dtype and np.isfinite(a).all()
                and np.isfinite(b).all() and a.tobytes()==b.tobytes())
    need(type(c2_held) is bool and ('c2_attempts' in packet)==c2_held,'WP5 C2 substep transport scope')
    need(type(lane_local) is bool and ('lane_local' in packet)==lane_local and
         (not lane_local or (research_batch and c2_held)),'WP5 lane-local substep transport scope')
    need(type(packet) is dict and int(packet['mode'])==1 and int(packet['stage'])==0
         and ((2<=int(packet['forwards'])<=51) if lane_local else
              (11<=int(packet['forwards'])<=51 if c2_held else int(packet['forwards'])==11))
         and int(packet['integrations'])==len(packet['prefix'])
         and (0<=len(packet['prefix'])<=10 if lane_local else len(packet['prefix'])==10)
         and not packet['failed'],'WP4 complete M1 packet')
    req=np.asarray(requested)
    need(type(research_batch) is bool,'WP5 substeps scope')
    if research_batch:need(req.ndim==2 and 1<=req.shape[0]<=WP5_SHARD,'WP5 bounded substeps batch')
    prefix=(req.shape[0],) if research_batch else ()
    need(req.shape==prefix+(29,) and req.dtype==np.float32 and np.isfinite(req).all(),'WP4 request schema')
    need(type(views) is dict and set(views)=={'raw','evaluated'}
         and all(views[k] is not None for k in views),'WP4 terminal views')
    rows=[x['physics'] for x in packet['prefix']]
    endpoint=packet['endpoint'];applied=endpoint['trace']['ctrl']
    need(np.asarray(applied).shape==prefix+(29,) and np.asarray(applied).dtype==np.float32,
         'WP4 applied target schema')
    q,v=initial.qpos,initial.qvel
    if lane_local:
        life=packet['lane_local'];width=prefix[0]
        need(type(life) is dict and set(life)=={'accepted_substeps','terminal_at','step_active','step_integrated'},
             'WP5 lane-local duration inventory')
        count,terminal_at,active,integrated=(np.asarray(life[k]) for k in
            ('accepted_substeps','terminal_at','step_active','step_integrated'))
        steps=len(packet['c2_attempts'])
        need(count.shape==terminal_at.shape==(width,) and count.dtype==terminal_at.dtype==np.int32
             and 1<=steps<=10 and active.shape==integrated.shape==(steps,width)
             and active.dtype==integrated.dtype==np.bool_ and np.all((terminal_at>=-1)&(terminal_at<10))
             and np.all(count==np.where(terminal_at<0,10,terminal_at)),
             'WP5 lane-local duration schema')
        clock=np.arange(steps)[:,None]
        need(np.array_equal(active,(terminal_at[None,:]<0)|(clock<=terminal_at[None,:]))
             and np.array_equal(integrated,clock<count[None,:]) and
             np.all(active.any(axis=1)) and np.array_equal(integrated.sum(axis=0),count)
             and int(integrated.any(axis=1).sum())==len(rows),'WP5 lane-local duration chronology')
        # Terminal lanes have no further physics row. Zero-filled tensor
        # storage below is explicitly masked and never counted as a solve.
        accepted_mask=np.arange(10)[:,None]<count[None,:]
        last_target=np.asarray(initial.ctrl).copy()
        q,v=np.asarray(q).copy(),np.asarray(v).copy()
    if research_batch:
        from .lf1_r4_solver_exit_witness import read_wp3_normalized_carry
        def qpos_lineage(raw,evaluated,*,endpoint=False):
            a,b=np.asarray(raw),np.asarray(evaluated)
            need(a.shape==b.shape and a.ndim==2 and a.shape[-1]==36 and
                 (lane_local or a.shape==prefix+(36,)) and a.dtype==b.dtype==np.float32
                 and np.isfinite(a).all() and np.isfinite(b).all(),'WP5 qpos lineage schema')
            for i in range(len(a)):
                if endpoint:
                    need(all(abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=1e-5
                             for x in (a[i],b[i])),'WP5 terminal quaternion norm')
                need(exact(a[i],b[i]) or read_wp3_normalized_carry(a[i],b[i]),
                     'WP5 same-solve qpos lineage lane '+str(i))
    for step,r in enumerate(rows):
        t=r['trace'];s=r['physical']
        ids=np.flatnonzero(integrated[step]) if lane_local else None
        q0,v0=(q[ids],v[ids]) if lane_local else (q,v)
        need(exact(r['input_qpos'],q0) and exact(r['input_qvel'],v0),'WP4 input carry lineage')
        row_target=t['ctrl'] if c2_held else applied
        need(exact(t['ctrl'],row_target) and exact(s['ctrl'],row_target)
             and exact(s['qpos'],t['pre_qpos'][...,7:]) and exact(s['qvel'],t['pre_qvel'][...,6:]),
             'WP4 substep physical identity')
        if research_batch:
            qpos_lineage(q0,t['pre_qpos'])
            need(exact(v0,t['pre_qvel']),'WP5 same-solve qvel lineage')
        if lane_local:
            q[ids]=np.asarray(t['post_qpos']);v[ids]=np.asarray(t['post_qvel'])
            last_target[ids]=np.asarray(t['ctrl'])
        else:q,v=t['post_qpos'],t['post_qvel']
    if c2_held:
        need(exact(last_target if lane_local else rows[-1]['trace']['ctrl'],applied),
             'WP5 C2 last integrated endpoint target')
    if research_batch:qpos_lineage(q,endpoint['qpos'],endpoint=True)
    need(exact(q,views['raw'].qpos) and exact(v,views['raw'].qvel)
         and exact(endpoint['qpos'],views['evaluated'].qpos)
         and exact(endpoint['qvel'],views['evaluated'].qvel)
         and exact(v,endpoint['qvel'])
         and exact(applied,views['raw'].ctrl) and exact(applied,views['evaluated'].ctrl),
         'WP4 terminal transport identity')
    physical=[r['physical'] for r in rows]
    exemplar=endpoint['physical'] if lane_local else physical[0]
    need(all(set(x)==set(exemplar) for x in physical),'WP4 trace inventory')
    if lane_local:
        trace={}
        for k,value in exemplar.items():
            value=np.asarray(value)
            need(value.shape[:1]==(width,),'WP5 lane-local physical trace axis')
            dense=np.zeros((10,)+value.shape,value.dtype)
            for step,x in enumerate(physical):
                ids=np.flatnonzero(integrated[step]);row=np.asarray(x[k])
                need(row.shape==(len(ids),)+value.shape[1:] and row.dtype==value.dtype,
                     'WP5 lane-local physical trace shape')
                dense[step,ids]=row
            trace[k]=jp.asarray(dense)
    else:trace={k:jp.stack([jp.asarray(x[k]) for x in physical]) for k in exemplar}
    need(all(np.isfinite(np.asarray(x)).all() for x in trace.values()),'WP4 finite trace')
    for k in trace:
        need(all(np.asarray(x[k]).dtype==np.asarray(trace[k]).dtype for x in physical),
             'WP4 trace dtype changed '+k)
    if research_batch:
        for k in trace:need(trace[k].shape[:2]==(10,prefix[0]),'WP5 substep trace lane coverage '+k)
    summary=dict(count=jp.asarray(count) if lane_local else jp.full(prefix,10,dtype=jp.int32),finite=jp.ones(prefix,dtype=jp.bool_),trace=trace,
        maxima={k:jp.max(trace[k],axis=0) for k in SUBSTEP_EXCESS_FIELDS},
        positive_counts={k:jp.sum(trace[k]>0,axis=0,dtype=jp.int32) for k in SUBSTEP_EXCESS_FIELDS},
        foot_foot_ticks=jp.sum(trace['foot_foot_contact'],axis=0,dtype=jp.int32),
        other_contact_ticks=jp.sum(trace['non_foot_floor_contacts']>0,axis=0,dtype=jp.int32))
    for key in ('nonfoot_floor','self_contact'):
        if key+'_count' in trace:
            summary[key+'_ticks']=jp.sum(trace[key+'_count']>0,axis=0,dtype=jp.int32)
    def lists(x):
        return {k:lists(v) for k,v in x.items()} if type(x) is dict else np.asarray(x).tolist()
    if research_batch:
        # Reuse the exact independent per-lane arithmetic; time axis is 0.
        # Keep every raw row for this bounded research path. No compact-only
        # evidence is admitted and no failed lane is discarded.
        def lane(x,i,trace_field=False):
            if type(x) is dict:return {k:lane(v,i,trace_field or k=='trace') for k,v in x.items()}
            a=np.asarray(x)
            return (a[:int(count[i]),i] if lane_local and trace_field else a[:,i] if trace_field else a[i]).tolist()
        for i in range(prefix[0]):
            if lane_local:replay_substeps(lane(summary,i),allow_partial=True)
            else:replay_substeps(lane(summary,i))
    else:replay_substeps(lists(summary))
    need(all(np.all(np.asarray(trace[k])==0) for k in SUBSTEP_EXCESS_FIELDS)
         and bool(jp.all(summary['foot_foot_ticks']==0)) and bool(jp.all(summary['other_contact_ticks']==0)),
         'WP4 strict physical substeps')
    if lane_local:
        summary.update(accepted_mask=jp.asarray(accepted_mask),terminal_at=jp.asarray(terminal_at),
                       elapsed_seconds=jp.asarray(count,jp.float32)*jp.float32(.002))
    return summary


def wp4_restore_initial(jax,jp,np,template,raw,inputs):
    """Held restore from an exact original typed template, never a reset.

    Require the original 16-lane full-tree ABI before selecting lane 4.
    Preserve the archived learner and RNG; widen only the explicit M1 Data
    fields. The resulting scalar policy draws are NEW, not R15 batch replay.
    """
    from .lf1_r4_solver_exit_witness import read_wp4_initial
    from .fullstate import TypedLeafSerializer
    need(jax.config.x64_enabled,'WP4 initial restore x64 scope')
    env,receipt=read_wp4_initial(raw,inputs)
    serializer=TypedLeafSerializer(jax,np,len(raw))
    # eval_shape is not an allocated template. Materialize host placeholders
    # only, preserving exact tree auxiliary structure; values come from raw.
    template=jax.tree_util.tree_map(lambda x:np.zeros(x.shape,np.dtype(x.dtype))
        if isinstance(x,jax.ShapeDtypeStruct) else x,template)
    original=serializer.from_bytes(template,raw)
    need(serializer.to_bytes(original)==raw,'WP4 original fullstate byte roundtrip')
    selected=jax.tree_util.tree_map(lambda x:jax.device_put(x[4:5]),original['environment'])
    pairs,_=jax.tree_util.tree_flatten_with_path(selected)
    need(len(pairs)==len(env),'WP4 selected environment leaf inventory')
    for path,value in pairs:
        key=jax.tree_util.keystr(path);a=np.asarray(value);b=env[key]
        need(a.shape==(1,)+b.shape and a.dtype==b.dtype
             and a[0].tobytes()==b.tobytes(),'WP4 selected lane identity '+key)
    scalar=jax.tree_util.tree_map(lambda x:x[0],selected['state'].data)
    wide=wp2_prepare_carry(jax,jp,np,scalar,research_carry='M1')
    selected=dict(selected,state=selected['state'].replace(
        data=jax.tree_util.tree_map(lambda x:x[None,...],wide)))
    result=jax.tree_util.tree_map(lambda x:jax.device_put(x) if isinstance(x,np.ndarray) else x,
        dict(original,environment=selected))
    from .lf1_p1_transaction import pack
    frozen=lambda s:{k:v for k,v in s.items() if k!='environment'}
    need(pack(jax,np,frozen(original))==pack(jax,np,frozen(result)),
         'WP4 unsliced learner and RNG identity')
    return result,dict(receipt,original_template_roundtrip=True,
        lane_environment_roundtrip=True,M1_promotion_verified=True,
        actual_restore_verified=True,actual_policy_rng_verified=False)


def wp4_collect_policy(jax,jp,np,network,networks,state,collect,limits,*,evidence_out,initial_raw,inputs,activity=None):
    """Capture real logits/keys from the existing policy; no optimizer call.

    The supplied held collector still requires a separately admitted physical
    provider. This orchestration does not grant or bypass native authority.
    """
    from .behavior_numerics import capture_inference
    from .lf1_p1 import exact_limits
    from .lf1_p1_transaction import pack
    from .lf1_p1_chain import write_packet,read_packet
    from .lf1_r4_diagnostic_binding import canon
    from .lf1_r4_solver_exit_witness import read_wp4_carry
    from pathlib import Path
    from .lf1_p1_transaction import _exclusive_directory
    exact_limits(limits)
    need(jax.config.x64_enabled and getattr(network.parametric_action_distribution,
         '_wp4_fp32_sampling',False) is True,'WP4 bound FP32 sampling scope')
    out=_exclusive_directory(Path(evidence_out))
    receipts={};events=[]
    cap=4194304
    def save(name,value,limit=cap):
        need(name not in receipts,'WP4 exclusive evidence name')
        raw=pack(jax,np,value,limit)
        receipts[name]=write_packet(out/name,raw,limit)
        need(read_packet(out/name,receipts[name],limit)==raw,'WP4 retained packet identity')
    def evidence(phase,tick,value):
        order=[(p,t) for t in range(2) for p in ('pre','post','transition')]
        need(len(events)<len(order) and (phase,tick)==order[len(events)],'WP4 carry evidence order')
        save('%s_%02d.leaf'%(phase,tick),value)
        events.append((phase,tick))
    frozen=lambda s:{k:v for k,v in s.items() if k!='environment'}
    before=pack(jax,np,frozen(state))
    captured=[];rows=[]
    maker=capture_inference(network,networks.make_inference_fn,captured)
    policy=maker((state['normalizer'],state['params'].policy,state['params'].value))
    next_key,draw=jax.random.split(state['collector_key'])
    def recorded(obs,key):
        need(len(rows)<2 and not captured,'WP4 policy draw cardinality')
        if activity is not None:activity('policy',len(rows),'begin')
        action,extras=policy(obs,key)
        jax.block_until_ready((action,extras))
        if activity is not None:activity('policy',len(rows),'end')
        need(len(captured)==1,'WP4 actual logits cardinality')
        row=dict(obs=jax.tree_util.tree_map(lambda x:np.asarray(x).copy(),obs),
            key=np.asarray(key).copy(),logits=np.asarray(captured.pop()).copy(),
            action=np.asarray(action).copy(),
            extras=jax.tree_util.tree_map(lambda x:np.asarray(x).copy(),extras))
        save('sample_%02d.leaf'%len(rows),row)
        rows.append(row)
        return action,extras
    save('learner_before.leaf',frozen(state),16777216)
    successor,data,valid=collect(state['environment'],recorded,draw,evidence=evidence)
    need(valid.shape==(1,2) and valid.dtype==jp.bool_ and bool(jp.all(valid))
         and len(rows)==2 and not captured,'WP4 complete collection evidence')
    need(pack(jax,np,frozen(state))==before,'WP4 frozen learner after collection')
    need(len(events)==6,'WP4 complete carry evidence')
    save('learner_after.leaf',frozen(state),16777216)
    save('transition.leaf',data,16777216)
    save('successor.leaf',successor)
    manifest=dict(schema='LF1_WP4_COLLECTION_1',artifacts=receipts)
    identity=write_packet(out/'manifest.json',canon(manifest),65536)
    carry_review=read_wp4_carry(out,identity,initial_raw=initial_raw,inputs=inputs)
    need(carry_review['environment_byte_chain_verified'] and carry_review['archived_initial_source_verified'],
         'WP4 persisted carry and archive chain')
    return dict(environment=successor,data=data,sampling=rows,next_collector_key=next_key,
                evidence_manifest=identity,carry_review=carry_review,
                sampling_review_pending=True,optimizer_updates=0,committed=False,runtime_authorized=False)


def wp4_restore_retained(jax,np,types,state,raw):
    """Bind the exact retained R3 packet to the actual pinned learner type.

    The caller MUST read the fixed historical digest and independently reconcile
    the collection before this call. Rebuild Transition with the pinned Brax
    class, not an arbitrary deserialized object; the frozen learner and key
    come from independently restored N4 state.
    """
    from .fullstate import decode_leaf_packet
    from .lf1_r4_solver_exit_witness import wp4_dictionary
    from .lf1_p1_transaction import pack,_gradient_typed_packet
    import hashlib
    need(len(raw)==5721087 and hashlib.sha256(raw).hexdigest()==
         '6c7ec72239770ce572c8a4a99d0c1409f03fe1793e504cb7ec12a7251008c7b1',
         'WP4 exact retained input digest')
    _,a=decode_leaf_packet(np,raw)
    p="['data']"
    data=types.Transition(**{k:wp4_dictionary(a,p+'.'+k) for k in
        ('observation','next_observation','extras')},
        **{k:a[p+'.'+k] for k in ('action','reward','discount')})
    need(data.reward.shape==(1,2) and len(jax.tree_util.tree_leaves(data))==294 and
         all(x.shape[:2]==(1,2) for x in jax.tree_util.tree_leaves(data)),
         'WP4 retained transition inventory')
    sampling=[wp4_dictionary(a,"['sampling'][%d]"%i) for i in range(2)]
    key=np.asarray(jax.random.split(state['sgd_key'])[1])
    need(key.dtype==np.uint32 and key.shape==(2,) and key.tobytes()==a["['key']"].tobytes(),
         'WP4 retained backward RNG key identity')
    template=dict(data=data,sampling=sampling,key=key,
                  learner={k:v for k,v in state.items() if k!='environment'})
    restored=_gradient_typed_packet(jax,np,raw,template)
    need(pack(jax,np,template)==raw and pack(jax,np,restored)==raw and
         all(type(restored['learner'][k]) is int and restored['learner'][k]==0
             for k in ('env_steps','optimizer_updates','rollouts')),
         'WP4 retained full backward input roundtrip')
    return restored


def wp4_pre_sgd(jax,jp,np,network,losses,state,data,key,limits,*,sampling,evidence_out,collection_out,collection_receipt,initial_raw,inputs,physical_out,plan_sha256,physical_metadata,activity=None,adaptive=False,retained_input=None):
    """Held learning probe, not a production gradient certificate.

    Reuse pinned loss and GAE. No optimizer call; the independent reader
    recomputes forward arithmetic from the frozen input/weight evidence.
    """
    from .lf1_p1 import native_gae,exact_limits
    from .lf1_p1_ppo_witness import compiled_gradient
    from .lf1_p1_transaction import pack,flat,gradient_norm_evidence
    from .lf1_r4_solver_exit_witness import (read_wp4_learning,read_wp4_sampling,read_wp4_carry,
        read_wp4_backward,read_wp4_physical_prefix)
    from .lf1_p1_chain import write_packet,read_packet
    from .lf1_p1_transaction import _exclusive_directory,_gradient_typed_packet
    from .lf1_r4_diagnostic_binding import canon
    from pathlib import Path
    out=_exclusive_directory(Path(evidence_out))
    receipts={};cap=16777216
    def retain(name,value):
        raw=pack(jax,np,value,cap)
        receipts[name]=write_packet(out/name,raw,cap)
        return _gradient_typed_packet(jax,np,read_packet(out/name,receipts[name],cap),value)
    exact_limits(limits)
    need(jax.config.x64_enabled and getattr(network.parametric_action_distribution,
         '_wp4_fp32_sampling',False) is True and data.reward.shape==(1,2)
         and all(x.shape[:2]==(1,2) for x in jax.tree_util.tree_leaves(data)),
         'WP4 bounded learning shape')
    expected_key=jax.random.split(state['sgd_key'])[1]
    need(np.asarray(key).dtype==np.uint32 and np.asarray(key).shape==(2,) and
         np.asarray(key).tobytes()==np.asarray(expected_key).tobytes(),'WP4 bounded backward RNG')
    # Bind persisted collection to the actual backward inputs before any
    # replay draw or gradient attempt; a valid but unrelated rollout is STOP.
    carry_review=read_wp4_carry(collection_out,collection_receipt,initial_raw=initial_raw,inputs=inputs)
    need(carry_review['archived_initial_source_verified'],'WP4 archive before backward')
    if retained_input is not None:
        from .lf1_r4_solver_exit_witness import read_wp4_retained_physical
        old=Path.home()/WP4_R3_SLOT
        need(Path(collection_out)==old/'collection' and Path(physical_out)==old/'physical' and
             plan_sha256=='68daebc9649cdb3894b9a4684a0f4e73c736d53cdc29047011f07ac5203c2df4' and adaptive is True and activity is not None,
             'WP4 retained physical/authority scope')
        _,_,slot,seal,auth,_,_=wp4_live_worker()
        need(auth['scope']==WP4_RETAINED_SCOPE and out==slot/'backward' and
             seal['plan']['retained_learning']['input']==retained_input and
             seal['plan']['retained_learning']['collection']==collection_receipt,
             'WP4 retained worker authority')
        physical_review=read_wp4_retained_physical(old,inputs,limits,physical_metadata,collection_receipt)
    else:
        physical_review=read_wp4_physical_prefix(physical_out,plan_sha256,inputs,limits,physical_metadata,
            collection_out=collection_out,collection_receipt=collection_receipt,adaptive=adaptive)
    need(physical_review['two_control_physical_prefix_complete'] and
         physical_review['collection_Data_transport_verified'],'WP4 independent physical gate before backward')
    import json
    collection_path=Path(collection_out)
    collection=json.loads(read_packet(collection_path/'manifest.json',collection_receipt,65536))['artifacts']
    for name,obj,bound in [('transition.leaf',data,cap),
            ('learner_before.leaf',{k:v for k,v in state.items() if k!='environment'},cap),
            *[('sample_%02d.leaf'%t,sampling[t],4194304) for t in range(2)]]:
        need(read_packet(collection_path/name,collection[name],bound)==pack(jax,np,obj,bound),
             'WP4 backward input/collection identity '+name)
    sampling_review=read_wp4_sampling(jax,np,network,state['collector_key'],data,sampling,limits,
                                      activity=activity,replay=retained_input is None)
    params=state['params'];normalizer=state['normalizer']
    before=pack(jax,np,dict(params=params,normalizer=normalizer))
    optimizer_before=pack(jax,np,dict(optimizer=state['optimizer']))
    retained=retain('input.leaf',dict(data=data,key=key,sampling=sampling,
        learner={k:v for k,v in state.items() if k!='environment'}))
    if retained_input is not None:
        need(receipts['input.leaf']==retained_input,'WP4 exact retained backward input before dispatch')
    gae=jax.tree_util.tree_map(np.asarray,native_gae(jax,jp,network,losses,state,data))
    gae=retain('gae.leaf',gae)
    if activity is not None:activity('backward',0,'begin')
    write_packet(out/'backward.begin',canon(dict(attempt=0,input=receipts['input.leaf'])),4096)
    (value,(metrics,witness)),grad=compiled_gradient(jax,losses,network)(params,normalizer,data,key)
    jax.block_until_ready((value,metrics,witness,grad))
    write_packet(out/'backward.end',canon(dict(attempt=0,completed=True)),4096)
    if activity is not None:activity('backward',0,'end')
    need(jax.tree_util.tree_structure(params)==jax.tree_util.tree_structure(grad)
         and all(a.dtype==b.dtype==jp.float32 and a.shape==b.shape
                 for a,b in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(grad))),
         'WP4 gradient schema')
    need(all(x.dtype==jp.float32 and bool(jp.all(jp.isfinite(x)))
             for x in jax.tree_util.tree_leaves((value,metrics,grad))), 'WP4 finite backward')
    after=pack(jax,np,dict(params=params,normalizer=normalizer))
    need(after==before and pack(jax,np,dict(optimizer=state['optimizer']))==optimizer_before,
         'WP4 frozen weights/optimizer')
    w=jax.tree_util.tree_map(np.asarray,witness)
    retained_output=retain('output.leaf',dict(value=value,metrics=metrics,witness=w,gradient=grad,
        learner={k:v for k,v in state.items() if k!='environment'}))
    report=read_wp4_learning(np,retained['data'],flat(np,before),gae,retained_output['witness'],
                             flat(np,pack(jax,np,dict(metrics=retained_output['metrics']))),limits)
    manifest=dict(schema='LF1_WP4_BACKWARD_1',artifacts=receipts,backward_attempts=1,
        collection=collection_receipt,optimizer_updates=0,independent_gradient_origin_verified=False)
    evidence_manifest=write_packet(out/'manifest.json',canon(manifest),65536)
    transport=read_wp4_backward(out,evidence_manifest,collection_out,collection_receipt)
    return dict(gae=gae,witness=w,gradient=grad,metrics=metrics,value=value,
        evidence_manifest=evidence_manifest,backward_transport=transport,physical_review=physical_review,
        weights_before=before,weights_after=after,independent_forward=report,
        sampling_review=sampling_review,
        gradient_norm=gradient_norm_evidence(np,[np.asarray(x) for x in jax.tree_util.tree_leaves(grad)]),
        optimizer_updates=0,runtime_authorized=False,scientific_acceptance=False,
        pinned_rng_replay=sampling_review['pinned_rng_replay'],
        actual_policy_rng_verified=False,independent_gradient_origin_verified=False)


def _cpu_abstract_loader(guard):
    """Existing exact CPU-only R4 loader projection, shared by WP2 and WP4."""
    from . import native_qualification as nq,lf1_r4_diagnostic_runtime as old
    from .source_inventory import host_bootstrap_identity
    loader=old._loader_source()
    for before,after in (
        ('require_grant()','require_abstract()'),
        ('native_bootstrap_identity(root,','host_bootstrap_identity(root,'),
        ("os.environ.get('CUDA_VISIBLE_DEVICES')==c['resources']['gpu_uuid']",
         "os.environ.get('CUDA_VISIBLE_DEVICES')==''"),
        ("jax.default_backend()=='gpu'","jax.default_backend()=='cpu'"),
        ("jax.local_devices()[0].platform=='gpu'","jax.local_devices()[0].platform=='cpu'")):
        need(loader.count(before)==1,'WP2 abstract loader anchor '+before)
        loader=loader.replace(before,after)
    guard()
    scope=dict(vars(nq),require_abstract=guard,host_bootstrap_identity=host_bootstrap_identity)
    exec(compile(loader,'<WP2 CPU abstract loader>','exec',dont_inherit=True),scope)
    return scope['load_diagnostic']


WP5_CONSUMED_SEAL='docs/research_rules/LF1_WP5_STATIC_SEAL.json'
WP5_CONSUMED_GRANT='docs/research_rules/LF1_WP5_OWNER_ONCE.json'
# Distinct metadata only; do not overwrite or revive the consumed authority.
WP5_BOOTSTRAP_CONSUMED_SEAL='docs/research_rules/LF1_WP5_R4_BOOTSTRAP_STATIC_SEAL.json'
WP5_BOOTSTRAP_CONSUMED_GRANT='docs/research_rules/LF1_WP5_R4_BOOTSTRAP_OWNER_ONCE.json'
WP5_SEAL='docs/research_rules/LF1_WP5_R4_PRECISION_STATIC_SEAL.json'
WP5_GRANT='docs/research_rules/LF1_WP5_R4_PRECISION_OWNER_ONCE.json'
# Motion-aware candidate remains HELD; do not overwrite consumed authority.
WP5_R5_FRESH_SEAL='docs/research_rules/LF1_WP5_R5_MOTION_STATIC_SEAL.json'
WP5_R5_FRESH_GRANT='docs/research_rules/LF1_WP5_R5_MOTION_OWNER_ONCE.json'


def wp5_contract(*,c2_held=False,pilot_held=False,pilot_native=False,scale_aware_ratio=False,continuation=False):
    """One proposal for the host, independent review and held seal builder.

    The C2 planning overlay is distinct from the unchanged R5 native budget.
    It is a worst-case engineering bound, never numerical approval.
    """
    from .lf1_p0 import LANES,UNROLL,ROWS,UPDATES,budget
    from .lf1_p1_chain import PACKET_CAP
    ceilings=budget(1)['resources']
    learner_acceptance=dict(rule='WP5_FP64_DETACHED_MIXED_ERROR_V1',
        gradient_abs=2e-5,gradient_l2_atol=1e-7,gradient_l2_rtol=1e-3,
        advantage_abs=1e-5,ratio_abs=1e-4,loss_abs=1e-5,
        adam_atol=dict(mu=2e-7,nu=1e-9,update=1e-8,param=2e-7),
        adam_rtol=dict(mu=2e-5,nu=5e-5,update=2e-4,param=2e-6),
        clipping='STOP_RELEVANT_KINK_OR_BRANCH_MISMATCH')
    need((LANES,UNROLL,UPDATES)==(8192,32,40) and LANES%WP5_SHARD==0,'WP5 contract shape')
    calls=ROWS//WP5_SHARD
    # Proposed hard stops, never an estimate of compression or a grant.
    # The physical namespace is disjoint from PPO, supervisor and STOP.
    gib=1<<30
    physical=(LANES//WP5_SHARD)*8*gib
    auxiliary=128*gib
    resets=(LANES+ROWS)//WP5_SHARD
    need(type(c2_held) is bool and type(pilot_held) is bool and not (c2_held and pilot_held),
         'WP5 C2 planning scope')
    need(type(pilot_native) is bool and (not pilot_native or not (c2_held or pilot_held)),
         'WP5 native pilot contract scope')
    need(type(continuation) is bool and
         (not continuation or not (pilot_native or pilot_held or c2_held)),
         'WP5 distinct continuation contract')
    need(type(scale_aware_ratio) is bool and (not scale_aware_ratio or pilot_native or pilot_held),
         'WP5 scale-aware pilot ratio scope')
    if continuation:
        from .lf1_p0 import ROLLOUTS
        base=wp5_contract()
        # Bounded prospective caps, not predictions. Retain all raw until
        # an approved compact reader exists; STOP at cap rather than prune.
        # Block budget is deliberately not 38 times the dense worst case.
        forwards=51*ROWS+LANES+ROWS
        return dict(base,scope=WP5_CONTINUATION_SCOPE,rollouts=ROLLOUTS,
            learner_acceptance=wp5_contract(pilot_held=True,scale_aware_ratio=True)['learner_acceptance'],
            block_controls=ROWS*ROLLOUTS,block_updates=UPDATES*ROLLOUTS,
            max_reset_batches=LANES//WP5_SHARD+calls,max_reset_lanes=LANES+ROWS,
            max_lane_forwards=forwards,max_solver_attempts=12*forwards,
            max_positive_trials=72*forwards,max_extra_lane_forwards=40*ROWS,
            epochs=5,minibatches=8,minibatch_lanes=LANES//8,minibatch_rows=ROWS//8,
            proposal_cap=5,shard_bytes=8*gib,physical_bytes=1024*gib,
            auxiliary_bytes=128*gib,checkpoint_bytes=4*gib,
            attempt_bytes=1024*gib,minimum_available_ram_bytes=2*gib,
            rollout_deadline_seconds=base['deadline_seconds'],
            deadline_seconds=ROLLOUTS*base['deadline_seconds'],monitor_resource_bytes=128<<20,
            retention_delete_authorized=False)
    if scale_aware_ratio:
        learner_acceptance.update(rule='WP5_FP64_DETACHED_SCALE_AWARE_RATIO_V2',ratio_rel=1e-5)
    if pilot_native:
        base=wp5_contract()
        pilot=wp5_contract(pilot_held=True)
        physical=4*32*gib
        auxiliary=4*gib
        return dict(base,scope=WP5_PILOT_SCOPE,
            **{k:pilot[k] for k in ('lanes','controls','control_batches','max_reset_batches',
                'max_reset_lanes','lane_integrations','max_lane_forwards','max_solver_attempts',
                'max_positive_trials','epochs','minibatches','minibatch_lanes','minibatch_rows','proposal_cap')},
            max_extra_lane_forwards=pilot['max_extra_lane_forwards'],
            shard_bytes=32*gib,physical_bytes=physical,auxiliary_bytes=auxiliary,
            attempt_bytes=physical+auxiliary,minimum_available_ram_bytes=2*gib,
            learner_acceptance=learner_acceptance)
    if pilot_held:
        # Separate numerical proposal, not a substitution for the sealed
        # 8192x32 transaction. No seed, storage or runtime grant is issued.
        lanes=256;unroll=UNROLL;rows=lanes*unroll;calls=rows//WP5_SHARD
        max_reset_lanes=lanes+rows
        forwards=51*rows+max_reset_lanes
        return dict(scope='LF1_HELD_SCRATCH_PILOT_256_V1',lanes=lanes,unroll=unroll,
            shard_lanes=WP5_SHARD,controls=rows,control_batches=calls,policy_draws=unroll,
            epochs=5,minibatches=8,minibatch_lanes=lanes//8,minibatch_rows=rows//8,
            learner_acceptance=learner_acceptance,
            updates=UPDATES,proposal_cap=5,max_reset_lanes=max_reset_lanes,
            max_reset_batches=lanes//WP5_SHARD+calls,max_lane_forwards=forwards,
            max_solver_attempts=12*forwards,max_positive_trials=72*forwards,
            lane_integrations=10*rows,max_extra_lane_forwards=40*rows,
            proposed_deadline_seconds=10800,seed_domain=None,storage_contract=None,
            measured_full_transaction=False,resource_qualified=False,numerical_approved=False,
            runtime_authorized=False,production_authorized=False,retry_allowed=False)
    if c2_held:
        baseline=11*ROWS+LANES+ROWS
        extra=4*10*ROWS
        return dict(scope='WP5_C2_HELD_CORRECTION_PLANNING',proposal_cap=5,
            baseline_lane_forwards=baseline,max_extra_lane_forwards=extra,
            worst_case_lane_forwards=baseline+extra,worst_case_solver_attempts=12*(baseline+extra),
            worst_case_positive_trials=72*(baseline+extra),max_correction_lane_forwards_per_control=40*WP5_SHARD,
            journal_bytes=4096*(122*calls+2*resets),dense_rejected_frames_per_control=40,
            # Held segmented transport envelope; NOT extra disk allocation or native authority.
            segmented_control_cap=2*PACKET_CAP,segment_group_cap=PACKET_CAP//4,
            segment_max_groups=10,segment_sidecar_cap=4096,
            packet_cap=PACKET_CAP,reference_budget_seconds=8400,deadline_seconds=10800,
            resource_qualified=False,numerical_approved=False,runtime_authorized=False,retry_allowed=False)
    return dict(scope='WP5_FRESH_M1_ONE_ROLLOUT',lanes=LANES,unroll=UNROLL,shard_lanes=WP5_SHARD,
        controls=ROWS,policy_draws=UNROLL,updates=UPDATES,control_batches=calls,reader_workers=16,
        max_reset_batches=resets,max_reset_lanes=LANES+ROWS,max_lane_forwards=11*ROWS+LANES+ROWS,
        max_solver_attempts=12*(11*ROWS+LANES+ROWS),max_positive_trials=72*(11*ROWS+LANES+ROWS),
        lane_integrations=10*ROWS,packet_cap=PACKET_CAP,journal_bytes=4096*(42*calls+2*resets),
        storage='/data/nguyenbui/iarl',shard_bytes=8*gib,physical_bytes=physical,
        auxiliary_bytes=auxiliary,stop_bytes=ceilings['log_bytes'],attempt_bytes=physical+auxiliary,
        reserve_bytes=128*gib,gpu_bytes=ceilings['gpu_total_mib']*1048576,
        # WP5-only Owner timing flexibility (2026-12-13): resource, not physics.
        # Resource-only revision: retain slow probes; 8400 s reference screen
        # leaves 2400 s for unmeasured native/other work (not a measured bound).
        # The full monitored transaction still has one absolute hard stop.
        reference_budget_seconds=8400,deadline_seconds=10800,gpu_used_mib_exclusive=ceilings['gpu_used_mib_exclusive'],
        sample_interval_seconds=ceilings['sample_interval_seconds'],cpu_child_seconds=3600,cpu_log_bytes=16777216,
        strict_physical_excess=0,forbidden_contacts=0,solver_cap=12,control_dt=.02,sim_dt=.002,
        # Independent preaccept, three byte rechecks, independent cold replay.
        pre_update_physical_passes=1,stored_identity_passes=3,post_update_physical_passes=1,
        shared_reader_bytes=PACKET_CAP,evidence_writers=1,max_pending_packets=1,
        independent_before_update=True,partial_commit=False,stop_policy='GLOBAL_STOP_NO_RETRY',
        learner_acceptance=learner_acceptance,
        resource_qualified=False,numerical_approved=False,runtime_authorized=False,retry_allowed=False)


def wp5_r5_reset_contract():
    """Prospective initial-reset-only contract, never a training grant."""
    from .lf1_p1_transaction import FRESH_TRAIN_ROOT,STAGE_PLAN_SHA
    base=wp5_contract()
    lanes=base['lanes'];shards=lanes//base['shard_lanes']
    need((lanes,shards,base['shard_lanes'])==(8192,128,64),'WP5 R5 reset shape')
    return dict(schema='LF1_WP5_R5_RESET_CONTRACT_1',scope='WP5_R5_M1_INITIAL_RESET_ONLY',
        search_rule=WP5_R5_SEARCH_RULE,mode='M1',lanes=lanes,shard_lanes=base['shard_lanes'],
        shards=shards,max_reset_batches=shards,max_reset_lanes=lanes,max_lane_forwards=lanes,
        solver_cap=12,max_positive_trials_per_attempt=6,max_solver_attempts=lanes*12,
        max_positive_trials=lanes*12*6,lane_integrations=0,controls=0,policy_draws=0,
        backward_attempts=0,optimizer_updates=0,committed_training_transitions=0,
        train_root=FRESH_TRAIN_ROOT,seed_plan_sha256=STAGE_PLAN_SHA,
        packet_cap=base['packet_cap'],storage=base['storage'],shard_bytes=base['shard_bytes'],
        attempt_bytes=base['attempt_bytes'],reserve_bytes=base['reserve_bytes'],
        gpu_bytes=base['gpu_bytes'],gpu_used_mib_exclusive=base['gpu_used_mib_exclusive'],
        sample_interval_seconds=base['sample_interval_seconds'],deadline_seconds=base['deadline_seconds'],
        cpu_child_seconds=base['cpu_child_seconds'],cpu_log_bytes=base['cpu_log_bytes'],
        strict_physical_excess=0,forbidden_contacts=0,stop_policy=base['stop_policy'],
        held_alpha_bracket_abs=1e-10,rounding_rule='EXACT_SPLIT_OR_FUSED_BINARY64_V1',
        alpha_precision_rule=WP5_R5_PRECISION_RULE,alpha_local_refinements=2,alpha_bisection_cap=36,
        alpha_reader_rule='BOUNDED_SIGN_FILTER_EXTENDED_THEN_EXACT_DYADIC_V1',
        native_release=False,resource_qualified=False,numerical_approved=False,
        runtime_authorized=False,production_authorized=False,retry_allowed=False)


def wp4_cpu_argv(root,r3_archive,wp3_pass_archive,r15_archive,out,stage,host_identity=None,*,wp5=False,r5_reset=False,r5_fresh=False,crb_binding=False,r2_unavailable=False,fresh_seed_availability=False):
    """One command builder for CPU dispatch and independent seal reconstruction."""
    import sys
    from pathlib import Path
    from .lf1_r4_diagnostic_binding import canon
    need(stage in ('static','abstract') and (host_identity is None)==(stage=='static'),
         'WP4 CPU stage argv scope')
    code=("from research.locomotion_foundation.lf1_r4_candidate import wp4_static_plan;"
          "import sys,json; a=sys.argv[1:]; kw=dict(r15_archive=a[3] or None);"
          "kw.update(json.loads(a[4])); wp4_static_plan(a[0],a[1],a[2],**kw)")
    args=[str(Path(root).resolve()),str(Path(r3_archive).absolute()),str(Path(wp3_pass_archive).absolute()),
          '' if r15_archive is None else str(Path(r15_archive).absolute())]
    kwargs=dict(run_static=True) if stage=='static' else dict(
        static_log=str(Path(out)/'static'/'worker.log'),static_log_identity=host_identity,
        abstract_out=str(Path(out)/'model'))
    if wp5:kwargs['wp5']=True
    need(type(r5_reset) is bool and (not r5_reset or wp5),'WP5 R5 CPU argv scope')
    if r5_reset:kwargs['r5_reset']=True
    need(type(r5_fresh) is bool and (not r5_fresh or (wp5 and not r5_reset)),'WP5 R5 fresh CPU argv scope')
    if r5_fresh:kwargs['r5_fresh']=True
    need(type(crb_binding) is bool and (not crb_binding or (wp5 and r5_fresh and not r5_reset)),
         'WP5 CRB CPU argv scope')
    if crb_binding:kwargs['crb_binding']=True
    need(type(r2_unavailable) is bool and (not r2_unavailable or crb_binding),'WP5 R2 availability CPU argv scope')
    if r2_unavailable:kwargs['r2_unavailable']=True
    need(type(fresh_seed_availability) is bool and (not fresh_seed_availability or r2_unavailable),
         'WP5 fresh seed availability CPU argv scope')
    if fresh_seed_availability:kwargs['fresh_seed_availability']=True
    return [sys.executable,'-B','-c',code,*args,canon(kwargs).decode()]


def wp4_static_plan(root,r3_archive,wp3_pass_archive,*,r15_archive=None,run_static=False,abstract_out=None,static_log=None,static_log_identity=None,integrated_out=None,wp5=False,r5_reset=False,r5_fresh=False,crb_binding=False,r2_unavailable=False,fresh_seed_availability=False):
    """Offline prospective plan, NOT final static admission or a grant.

    Reopen the exact consumed PASS using the existing independent reader and
    compile the prospective host projections from the installed pinned source.
    All remaining gates are explicit; no numerical or native dispatch here.
    """
    import os,sys
    from pathlib import Path
    from . import native_qualification as nq
    from . import lf1_r4_diagnostic_binding as b,lf1_r4_diagnostic_runtime as old
    from .lf1_p1_chain import read_packet
    from .lf1_r4_solver_exit_witness import read_wp3_pass_archive,WP3_CANON_PASS_SHA,read_wp4_initial
    from .lf1_r4_r15_raw_research import source_reader
    from .lf1_seed_scope import _r15_function,verify_lf1_seeds
    from .source_projection import prepare_native_source
    from .source_inventory import host_bootstrap_identity,inventory
    from .lf1_p1 import exact_limits
    need(type(r5_reset) is bool and (not r5_reset or wp5),'WP5 R5 CPU scope')
    need(type(r5_fresh) is bool and (not r5_fresh or (wp5 and not r5_reset)),'WP5 R5 fresh CPU scope')
    need(type(crb_binding) is bool and (not crb_binding or (wp5 and r5_fresh and not r5_reset)),
         'WP5 CRB CPU scope')
    need(type(r2_unavailable) is bool and (not r2_unavailable or crb_binding),'WP5 R2 availability CPU scope')
    need(type(fresh_seed_availability) is bool and (not fresh_seed_availability or r2_unavailable),
         'WP5 fresh seed availability CPU scope')
    need(type(wp5) is bool and type(run_static) is bool and (abstract_out is None)==(static_log is None)==(static_log_identity is None)
         and not (run_static and abstract_out is not None)
         and not (integrated_out is not None and (run_static or abstract_out is not None)),
         'WP4 static scope')
    root=Path(root).resolve()
    need(Path.cwd()==root==Path(__file__).resolve().parents[2] and
         os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'WP4 fresh CPU checkout')
    need(not any(k.split('.')[0] in {'jax','jaxlib','mujoco','mujoco_playground','brax','optax','flax'}
                 for k in sys.modules),'WP4 pre-test import boundary')
    source=nq.git(root,'rev-parse','HEAD').decode().strip()
    tree=nq.git(root,'rev-parse','HEAD^{tree}').decode().strip()
    need(nq.is_sha(source,40) and nq.is_sha(tree,40)
         and not nq.git(root,'status','--porcelain','--untracked-files=no'),
         'WP4 clean source identity')
    need(nq.git(root,'symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH
         and nq.git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md').decode().strip()==nq.ROOT_BLOB,
         'WP4 active branch and root ABI')
    boot=host_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    need(not boot['reasons'],'WP4 pinned CPU bootstrap '+str(boot['reasons']))
    if integrated_out is not None:
        # Reuse the exact existing monitored child and exclusive packet writer.
        # Host and abstract children must never share a JAX process or run after STOP.
        import shutil
        from .lf1_p1_transaction import _exclusive_directory,_run_monitored_child
        from .lf1_p1_chain import write_packet
        out=Path(integrated_out).absolute()
        need(out==out.resolve() and not out.is_relative_to(root),'WP4 external integrated evidence')
        out=_exclusive_directory(out)
        reports={};argv={}
        for stage in ('static','abstract'):
            if stage=='abstract':_exclusive_directory(out/'model')
            argv[stage]=wp4_cpu_argv(root,r3_archive,wp3_pass_archive,r15_archive,out,stage,
                None if stage=='static' else reports['static']['artifacts']['worker.log'],wp5=wp5,r5_reset=r5_reset,r5_fresh=r5_fresh,
                crb_binding=crb_binding,r2_unavailable=r2_unavailable,fresh_seed_availability=fresh_seed_availability)
            child=_run_monitored_child(_exclusive_directory(out/stage),
                argv[stage],cwd=root,
                environ=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1') if wp5 else dict(os.environ),
                sample=lambda:dict(free_bytes=shutil.disk_usage(out).free,
                    cpu_only=True),deadline_seconds=3600,interval_seconds=2,log_cap=16777216,
                exit_grace_seconds=2. if r5_fresh and stage=='abstract' else 0.)
            reports[stage]=child
            if not (child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0
                    and child['group_quiescent'] is True and child['cleanup_error'] is None):
                break
        complete=(set(reports)=={'static','abstract'} and
                  all(x['status']=='CHILD_EXIT_ZERO' and x['worker_rc']==0
                      and x['group_quiescent'] is True and x['cleanup_error'] is None for x in reports.values()))
        review=None;error=None
        if complete:
            from .lf1_r4_solver_exit_witness import read_wp4_cpu_admission
            try:
                review=read_wp4_cpu_admission(root,out,source,tree,argv,reports,wp5=wp5,r5_reset=r5_reset,r5_fresh=r5_fresh,
                    crb_binding=crb_binding,r2_unavailable=r2_unavailable,fresh_seed_availability=fresh_seed_availability)
                need(nq.git(root,'rev-parse','HEAD').decode().strip()==source and
                     nq.git(root,'rev-parse','HEAD^{tree}').decode().strip()==tree and
                     not nq.git(root,'status','--porcelain','--untracked-files=no'),
                     'WP4 integrated CPU source drift')
            except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                error=type(exc).__name__+': '+str(exc)[:1024];complete=False
        if complete and wp5 and not r5_reset and review['replay_deadline_risk']:
            error='WP5 replay deadline or storage device risk'
            complete=False
        if complete and r5_fresh and review.get('c2_first_retry_pass') is not True:
            error='WP5 C2 retained actual first-retry parity/physical STOP'
            complete=False
        receipt=dict(schema='LF1_WP5_R5_FRESH_CPU_1' if r5_fresh else 'LF1_WP5_R5_RESET_CPU_1' if r5_reset else 'LF1_WP5_INTEGRATED_CPU_2' if wp5 else 'LF1_WP4_INTEGRATED_CPU_2',source=source,tree=tree,
                     stages=reports,independent_review=review,review_error=error,
                     status='CPU_BOUNDARIES_COMPLETE' if complete else 'STOP',
                     final_static_admission=False,runtime_authorized=False,
                     production_authorized=False,scientific_acceptance=False,retry_allowed=False)
        if crb_binding:receipt['crb_binding']=True
        if r2_unavailable:receipt['r2_unavailable']=True
        if fresh_seed_availability:receipt['fresh_seed_availability']=True
        write_packet(out/'integrated.json',b.canon(receipt),16777216)
        print(('WP5_INTEGRATED_CPU_RECEIPT ' if wp5 else 'WP4_INTEGRATED_CPU_RECEIPT ')+b.canon(receipt).decode(),flush=True)
        need(complete,('WP5' if wp5 else 'WP4')+' integrated CPU STOP; retain all evidence')
        return receipt
    need(not inventory()['reasons'],'WP4 exact installed dependencies')
    for py in sorted((root/'research'/'locomotion_foundation').glob('*.py')):
        compile(py.read_bytes(),str(py),'exec',dont_inherit=True)
    print('WP4_SOURCE_COMPILE_PASS',flush=True)
    directory=root/'research'/'locomotion_foundation'
    b.bind_sources(directory,crb_binding=crb_binding)
    raw=nq.git(root,'show',source+':'+nq.CONTRACT)
    need(b.sha(raw)==old.CONTRACT_SHA,'WP4 exact frozen contract')
    c=nq.validate_contract(nq.exact_json(raw));exact_limits(c['limits'])
    r3_raw,evidence,extra=wp2_retained_r3(root,r3_archive,r2_unavailable=r2_unavailable)
    inputs=b.prepare_inputs(root,r15_archive,crb_binding=crb_binding)
    old.historical_check(inputs)
    old.inspect_binding(evidence['binding'],inputs)
    old.inspect_setup(evidence['setup'],inputs)
    with source_reader(root,r15_archive) as get:
        initial_raw=get('N4_initial.leaf',7051706)
        _,initial=read_wp4_initial(initial_raw,inputs)
    path=Path(wp3_pass_archive).absolute()
    need(path==path.resolve() and not path.is_relative_to(root),'WP4 external consumed PASS archive')
    _,_,prior=read_wp3_pass_archive(read_packet(path,dict(bytes=320373,sha256=WP3_CANON_PASS_SHA),320373),
                    retained_root=Path.home(),inputs=inputs,limits=c['limits'],metadata=evidence['setup'])
    extra.update(wp3_retired_markers(root,full_control=True,canonical=True,wp4=True,wp5=wp5,r5_reset=r5_reset or r5_fresh))
    # R3 stopped before backward BEGIN: bind actual historical collection/input,
    # not the missing completed-backward manifest or a fresh physical run.
    from .lf1_r4_solver_exit_witness import (read_wp4_backward,read_wp4_carry,wp4_gradient_reference,
        read_wp4_retained_physical)
    from .fullstate import decode_leaf_packet
    import numpy as np
    retained=Path.home()/WP4_R3_SLOT
    ci=dict(bytes=1373,sha256='eb2f4ba8f34066cf80e1d0ae8c951810d01b5263c54842cf0413c561c7445716')
    bi=dict(bytes=5721087,sha256='6c7ec72239770ce572c8a4a99d0c1409f03fe1793e504cb7ec12a7251008c7b1')
    carry=read_wp4_carry(retained/'collection',ci,initial_raw=initial_raw,inputs=inputs)
    learning=read_wp4_backward(retained/'backward',None,retained/'collection',ci,retained_input=bi)
    need(learning['input_leaves']==376 and learning['section_counts']==[294,67,7,7] and
         carry['archived_initial_source_verified'],'WP4 exact R3 retained inventory')
    physical=read_wp4_retained_physical(retained,inputs,c['limits'],evidence['setup'],ci)
    grad_report,_=wp4_gradient_reference(np,decode_leaf_packet(np,
        read_packet(retained/'backward'/'input.leaf',bi,16777216))[1])
    retained_learning=dict(scope=WP4_RETAINED_SCOPE,collection=ci,input=bi,transport=learning,
        archived_carry=carry,historical_physical_plan_sha256='68daebc9649cdb3894b9a4684a0f4e73c736d53cdc29047011f07ac5203c2df4',
        historical_physical_verified=physical['two_control_physical_prefix_complete'] and physical['collection_Data_transport_verified'],
        gradient_reference=dict(rule='DETACHED_PPO_FP64_ANALYTICAL_V1',
            gradient_leaves=grad_report['gradient_leaves'],gradient_elements=grad_report['gradient_elements'],
            independent_gradient_origin_verified=False,numerical_gate=None),runtime_authorized=False)
    # Float diagnostics are not part of the plan identity: BLAS reduction
    # order is not an exact frozen byte contract across CPU processes.
    print('WP4_RETAINED_GRADIENT_REFERENCE '+b.canon(grad_report).decode(),flush=True)
    prepared=prepare_native_source()
    projected=wp4_host_projection((directory/'native_binding.py').read_bytes(),
                                  Path(prepared['source_path']).read_bytes())
    plan=dict(schema='LF1_WP4_HELD_PROPOSAL_2',source=source,tree=tree,contract_sha256=b.sha(raw),
        r3_archive_sha256=b.sha(r3_raw),r15_input_receipts=inputs['receipts'],
        prior_pass=prior,initial_evidence=initial,retired_markers_bound=True,
        target_rule='TYPED_C1_CURRENT_POSITION_FIXED_TARGET_STRICT_SAME_SOLVE_STOP',
        search_rule=WP4_SEARCH_RULE,learner_packet_rule=WP4_LEARNER_PACKET_RULE,
        retained_learning=retained_learning,
        projection_sha256={k:b.sha(v.encode()) for k,v in projected.items()},
        lanes=1,unroll=2,mode='M1',control_dt=.02,sim_dt=.002,solver_cap=12,
        proposed_caps=dict(controls=0,forwards=0,integrations=0,solver_attempts=0,
                           positive_trials=0,policy_draws=0,rng_replay_draws=0,backward_attempts=1,resets=0,
                           optimizer_updates=0,committed_training_transitions=0),
        proposed_resource_ceiling=c['resources'],frozen_limits=c['limits'],
        proposed_evidence_packet_caps=dict(physical=4194304,dynamic_target=65536,carry=4194304,learner=16777216),
        proposed_leaf_payload_ceiling_bytes=156*1048576+131072,
        proposed_evidence_schema=dict(collection='LF1_WP4_COLLECTION_1',backward='LF1_WP4_BACKWARD_1'),
        remaining=['actual_source_and_pinned_suite','trusted_retained_transition_and_rng_key_template',
                   'actual_native_gradient_measurement_and_independent_comparison',
                   'separate_gradient_numerical_acceptance_and_production_authority',
                   'distinct_learning_only_seal_and_one_use_authority'],
        final_static_admission=False,numerical_approved=False,runtime_authorized=False,
        production_authorized=False,scientific_acceptance=False)
    if wp5:
        batch_projection=wp4_host_projection((directory/'native_binding.py').read_bytes(),
            Path(prepared['source_path']).read_bytes(),research_batch=True)
        plan.update(schema='LF1_WP5_CPU_PROPOSAL_2',lanes=8192,unroll=32,
            proposed_caps={k:0 for k in plan['proposed_caps']},
            wp5_projection_sha256={k:b.sha(v.encode()) for k,v in batch_projection.items()},
            wp5_contract=wp5_contract(),remaining=['actual_cpu_review','native_resource_and_numerical_approval',
            'distinct_static_seal_and_owner_grant','actual_reset_distribution_and_physical_learning_review'])
        for k in ('proposed_evidence_packet_caps','proposed_leaf_payload_ceiling_bytes',
                  'proposed_evidence_schema','proposed_resource_ceiling'):
            del plan[k]
        if r5_fresh:
            plan.update(schema='LF1_WP5_R5_FRESH_CPU_PROPOSAL_1',search_rule=WP5_R5_SEARCH_RULE,
                reset_contract=wp5_r5_reset_contract(),c2_correction_contract=wp5_contract(c2_held=True),
                c2_device_scan_contract=WP5_M1_SCAN_CONTRACT,
                c2_scan_resume_witness=True,
                remaining=['held_C2_selective_canonical_lowering_and_resource_screen',
                    'motion_aware_runtime_target_binding_and_exact_evidence_contract',
                    'actual_integrated_CPU_review','distinct_fresh_seal_and_owner_grant',
                    'initial_reset_gate_then_one_fresh_rollout'])
        if r5_reset:
            del plan['wp5_contract']
            plan.update(schema='LF1_WP5_R5_RESET_CPU_PROPOSAL_1',unroll=0,
                search_rule=WP5_R5_SEARCH_RULE,reset_contract=wp5_r5_reset_contract(),
                remaining=['actual_pinned_cpu_review','distinct_reset_only_seal_and_owner_grant',
                           'actual_all_lane_reset_distribution_physical_review'])
    if crb_binding:
        from .model_binding import spatial_force_source_witness
        plan['crb_binding']=spatial_force_source_witness(root,c,deterministic_crb=True)['deterministic_crb']
    if r2_unavailable:
        from .lf1_r4_r3_runtime_held import R2_UNAVAILABLE_DISPOSITION
        plan['r2_archive_availability']=R2_UNAVAILABLE_DISPOSITION
    if fresh_seed_availability:
        from .lf1_seed_scope import FRESH_MISSING_POLICY
        plan['fresh_seed_availability']=FRESH_MISSING_POLICY
    if run_static:
        # One integrated CPU invocation after archive and projection binding.
        # Retired metadata is passed through the existing exact R15 bridge.
        from .lf1_r4_diagnostic_binding import canon
        receipts=[]
        def verify(path,contract):
            result=verify_lf1_seeds(path,contract,extra=extra,fresh_seed_availability=fresh_seed_availability)
            receipts.append(b.sha(canon(result)))
            return result
        print('WP4_HELD_PLAN '+canon(plan).decode(),flush=True)
        _r15_function(nq.static_admission,verify_seeds=verify)(root)
        import jax,jaxlib
        need(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu'
             and all(d.platform=='cpu' for d in jax.devices()),'WP4 static CPU identity')
        need(len(receipts)==1 and nq.git(root,'rev-parse','HEAD').decode().strip()==source
             and nq.git(root,'rev-parse','HEAD^{tree}').decode().strip()==tree
             and not nq.git(root,'status','--porcelain','--untracked-files=no'),'WP4 static source drift')
        plan.update(integrated_static_regression=True,seed_receipt_sha256=receipts[0])
        print('WP4_HELD_STATIC_RECEIPT '+canon(plan).decode(),flush=True)
    if abstract_out is not None:
        # Separate fresh CPU process: exact host log and source identity first.
        import hashlib,re
        from contextlib import ExitStack
        from .lf1_p1_transaction import gradient_test_inventory
        from .lf1_p1_chain import directory
        from .lf1_p1_learner import make_production_network,training_fullstate_template
        from . import model_binding as mb
        from .lf1_r4_r3_held import WarningWitness
        path=Path(static_log).absolute()
        need(path==path.resolve() and not path.is_relative_to(root),'WP4 external static log')
        need(type(static_log_identity) is dict and set(static_log_identity)=={'bytes','sha256'},
             'WP4 exact static log receipt')
        log=read_packet(path,static_log_identity,16777216);lines=log.decode().splitlines()
        def entry(tag):
            rows=[x[len(tag)+1:] for x in lines if x.startswith(tag+' ')]
            need(len(rows)==1,'WP4 retained static marker '+tag)
            return nq.exact_json(rows[0].encode())
        count=gradient_test_inventory(root,log)
        need(count>0 and sum(bool(re.fullmatch(r'Ran '+str(count)+r' tests? in [0-9.]+s',x))
             for x in lines)==1 and lines.count('OK')==1,'WP4 actual static suite')
        seed=verify_lf1_seeds(root,c,extra=extra,fresh_seed_availability=fresh_seed_availability)
        need(entry('WP4_HELD_PLAN')==plan and
             entry('LF0_STATIC_ADMISSION_PASS')==dict(source_head=source,source_tree=tree,
                 contract_sha256=b.sha(raw),focused_count=count) and
             entry('WP4_HELD_STATIC_RECEIPT')==dict(plan,integrated_static_regression=True,
                 seed_receipt_sha256=b.sha(b.canon(seed))) and
             entry('LF0_HISTORICAL_SEED_RECEIPT')==seed,'WP4 exact prior host receipt')
        archived=entry('LF0_R15_ARCHIVED_CPU_REPLAY')
        need(set(archived)=={'N4','N5'},'WP4 archived replay inventory')
        for name,n in (('N4',512),('N5',262144)):
            row=archived[name]
            need(row['rows']==n and row['pass'] is True and row['invalid_flat_ids']==[]
                 and row['action_domain'] is True and 0<=row['action_max_error']<=1e-6,
                 'WP4 archived action replay')
            for key in ('independent','matched','stacked'):
                v=row[key]
                need(v['violations']==v['nonfinite']==0 and v['first_failures']==[]
                     and 0<=v['max_error']<=1e-4,'WP4 archived density replay')
        out=Path(abstract_out).absolute()
        need(out==out.resolve() and not out.is_relative_to(root),'WP4 external abstract directory')
        out=directory(out);need(not any(out.iterdir()),'WP4 empty abstract directory')
        def guard():
            need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
                 and 'LF0_NATIVE_ROLE' not in os.environ and nq.git(root,'rev-parse','HEAD').decode().strip()==source,
                 'WP4 CPU abstract guard')
        api=_cpu_abstract_loader(guard)(root,c,out)
        jax,jp,np=api['jax'],api['jp'],api['np']
        need(jax.__version__=='0.4.35' and not jax.config.x64_enabled,'WP4 abstract CPU precision')
        from jax.experimental import enable_x64
        with ExitStack() as stack:
            guard()
            os.environ['LF0_NATIVE_ROLE']='worker'
            try:
                for k,installer in [('collision_adapter',mb.install_plane_box_adapter),
                    ('solver_adapter',mb.install_cpu_style_solver_adapter),
                    ('spatial_force_adapter',mb.install_spatial_force_adapter)]:
                    if crb_binding and k=='spatial_force_adapter':
                        receipt,undo=installer(root,c,api,deterministic_crb=True);stack.callback(undo)
                        need(receipt.pop('deterministic_crb')==plan['crb_binding'],
                             'WP5 CPU actual deterministic CRB binding')
                        api[k]=receipt
                    else:
                        api[k],undo=installer(root,c,api);stack.callback(undo)
            finally:
                os.environ.pop('LF0_NATIVE_ROLE',None)
            guard()
            env=api['env']
            binding=old.binding_record(inputs,api)
            network=make_production_network(jax,jp,api['networks'],api['stats'])
            template=training_fullstate_template(jax,jp,api['optax'],network,api['losses'],
                        api['stats'],api['specs'],env,qualification_only=True,lanes=16)
            # Construct the historical Data template in baseline precision,
            # exactly as WP2/WP3. In x64, default integer leaves (solver_niter)
            # change dtype before the strict archive binding even runs.
            need(not jax.config.x64_enabled,'WP4 historical template precision')
            data_template=api['mjx'].make_data(env.mjx_model)
            pairs,structure=jax.tree_util.tree_flatten_with_path(data_template)
            leaves={jax.tree_util.keystr(k):np.asarray(v) for k,v in pairs}
            need(len(pairs)==len(leaves)==122 and b.sha(str(structure).encode())==old.TREE,
                 'WP4 historical Data template tree')
            exceptions=b.check_reference_schema(inputs['candidates'][4],leaves)
            need(b.canon(old._layout(data_template,inputs))==b.canon(evidence['setup']['layout']),
                 'WP4 historical Data template layout')
            print('WP4_ABSTRACT_DATA_TEMPLATE '+b.canon(dict(leaves=len(leaves),
                  solver_niter_dtype=str(leaves['.solver_niter'].dtype),
                  historical_dtype_exceptions=exceptions,x64_enabled=False)).decode(),flush=True)
            with enable_x64():
                restored,restore=wp4_restore_initial(jax,jp,np,template,initial_raw,inputs)
                print('WP4_ABSTRACT_RESTORE '+b.canon(restore).decode(),flush=True)
                # Actual R3 retained learner: verify the same mixed Python
                # counter/array reader used for backward input and output.
                from .lf1_p1_transaction import pack,_gradient_typed_packet
                learner={k:v for k,v in restored.items() if k!='environment'}
                retained=read_packet(Path.home()/WP4_R3_SLOT/'collection/learner_before.leaf',
                    dict(bytes=5511778,sha256='9ffd3bd2e94444be01c33635d45586483a7779f49dee0dc0e856cf2e3e29e2b9'),16777216)
                need(pack(jax,np,learner)==retained,'WP4 R3 retained learner byte identity')
                recovered=_gradient_typed_packet(jax,np,retained,learner)
                need(pack(jax,np,recovered)==retained and
                     all(type(recovered[k]) is int and recovered[k]==0
                         for k in ('env_steps','optimizer_updates','rollouts')),
                     'WP4 actual learner packet roundtrip')
                raw_input=read_packet(Path.home()/WP4_R3_SLOT/'backward/input.leaf',
                    plan['retained_learning']['input'],16777216)
                retained_input=wp4_restore_retained(jax,np,api['types'],restored,raw_input)
                need(retained_input['data'].reward.shape==(1,2),'WP4 retained learner boundary')
                network=bind_candidate_network(jax,jp,network,wp4_sampling=True)
                from .lf1_p1_ppo_witness import compiled_gradient
                from .lf1_p1 import native_gae
                astate=retained_input['learner'];data=retained_input['data'];key=retained_input['key']
                gae_schema=jax.eval_shape(lambda p,n,d:native_gae(jax,jp,network,api['losses'],
                    dict(params=p,normalizer=n),d),astate['params'],astate['normalizer'],data)
                (loss_schema,(metric_schema,witness_schema)),grad_schema=jax.eval_shape(
                    compiled_gradient(jax,api['losses'],network),astate['params'],astate['normalizer'],data,key)
                need(jax.tree_util.tree_structure(grad_schema)==jax.tree_util.tree_structure(astate['params']) and
                     all(x.shape==y.shape and x.dtype==y.dtype==jp.float32 for x,y in zip(
                         jax.tree_util.tree_leaves(grad_schema),jax.tree_util.tree_leaves(astate['params']))) and
                     all(x.dtype==jp.float32 for x in jax.tree_util.tree_leaves(
                         (loss_schema,metric_schema,witness_schema,gae_schema))), 'WP4 retained abstract gradient schema')
                bound=bind_wp2_model(api,root,inputs,r3_raw,research_cap=12,adaptive=True)
                # Reuse the exact baseline template inside wide arithmetic;
                # no second make_data, numeric solve or dtype waiver.
                from .lf1_r4_solver_exit_witness import WP3_TARGET_HEX
                u=np.frombuffer(bytes.fromhex(WP3_TARGET_HEX),np.float32).copy()
                physics=bound['archived_interface'](data_template,research_carry='M1',
                                                    candidate_target=u,full_control=True)
                print('WP4_ABSTRACT_M1_INTERFACE '+b.canon(physics).decode(),flush=True)
                need(physics['fixed_schema'],'WP4 actual M1 abstract schema')
                policy=api['networks'].make_inference_fn(network)((restored['normalizer'],
                    restored['params'].policy,restored['params'].value))
                action,extra=jax.eval_shape(policy,restored['environment']['state'].obs,
                                            restored['collector_key'])
                need(action.shape==(1,29) and action.dtype==jp.float32 and
                     extra['raw_action'].shape==(1,29) and extra['raw_action'].dtype==jp.float32
                     and extra['log_prob'].shape==(1,) and extra['log_prob'].dtype==jp.float32,
                     'WP4 abstract actual policy dtype')
                print('WP4_ABSTRACT_POLICY_SCHEMA '+b.canon(dict(action_dtype=str(action.dtype),
                      raw_action_dtype=str(extra['raw_action'].dtype),
                      log_prob_dtype=str(extra['log_prob'].dtype))).decode(),flush=True)
                # Use the actual pinned Joystick observation routine on the
                # M1 Data schema, with exact source FP32 RNG draws. No fabricated
                # endpoint or values are executed; this detects the learner ABI.
                projected_env,factory=bound['bind_dynamic_environment'](projected,prepared,c['limits'])
                def held_callback(*args,**kwargs):
                    raise ValueError('WP4 CPU abstract: numerical callback HELD')
                init,collect=factory(jax,jp,api['types'],projected_env,lanes=1,unroll=2,
                    canonical_control=held_callback,limits=c['limits'],qualification_only=True,
                    operation=held_callback)
                import inspect
                need('evidence' in inspect.signature(collect).parameters and callable(init),
                     'WP4 actual collector interface')
                scalar=jax.tree_util.tree_map(lambda x:x[0],restored['environment']['state'])
                def obs_shape(d,info,contact):
                    return projected_env._get_obs(d,dict(info),contact)
                witness=WarningWitness()
                def reward_shape(d,info,metrics,contact):
                    # Shape trace only, not an actual reward or terminal value.
                    done=projected_env._get_termination(d)
                    first=(info['feet_air_time']>0.) & contact
                    terms=projected_env._get_reward(d,scalar.info['last_act'],
                        dict(info),dict(metrics),done,first,contact)
                    scaled={k:v*projected_env._config.reward_config.scales[k] for k,v in terms.items()}
                    return dict(raw=terms,scaled=scaled,reward=sum(scaled.values())*projected_env.dt,
                                done=done)
                with witness:
                    observations=jax.eval_shape(obs_shape,scalar.data,scalar.info,scalar.info['last_contact'])
                    rewards=jax.eval_shape(reward_shape,scalar.data,scalar.info,scalar.metrics,
                                           scalar.info['last_contact'])
                # Trace the SAME output boundary used by projected step.
                delivery=jax.eval_shape(lambda o,r:wp4_learner_boundary(jp,o,r['raw'],
                    r['scaled'],r['reward'],r['done']),observations,rewards)
                wide_obs_schema={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in observations.items()}
                obs_schema={k:dict(shape=list(v.shape),dtype=str(v.dtype))
                            for k,v in delivery['observation'].items()}
                expected={'state':dict(shape=[103],dtype='float32'),
                          'privileged_state':dict(shape=[216],dtype='float32')}
                reward_schema=jax.tree_util.tree_map(lambda x:dict(shape=list(x.shape),dtype=str(x.dtype)),rewards)
                delivered_schema=jax.tree_util.tree_map(lambda x:dict(shape=list(x.shape),dtype=str(x.dtype)),
                    {k:v for k,v in delivery.items() if k!='evidence'})
                reward_fp32=(delivery['reward'].shape==() and delivery['reward'].dtype==jp.float32
                    and delivery['done'].shape==() and delivery['done'].dtype==jp.float32
                    and all(v.shape==() and v.dtype==jp.float32 for group in ('raw','scaled')
                            for v in delivery[group].values()))
                report=dict(schema='LF1_WP4_ABSTRACT_BOUNDARY_3',source=source,tree=tree,
                    host_log_sha256=hashlib.sha256(log).hexdigest(),plan_sha256=b.sha(b.canon(plan)),
                    actual_model_binding_sha256=b.sha(b.canon(binding)),restore=restore,
                    actual_policy_abstract_schema=True,actual_m1_abstract_schema=True,
                    actual_learner_packet_roundtrip=True,
                    actual_retained_input_roundtrip=True,actual_retained_gradient_abstract=True,
                    actual_retained_input_sha256=plan['retained_learning']['input']['sha256'],
                    actual_projected_environment_binding=True,actual_collector_interface=True,
                    actual_collector_execution=False,wide_observation_schema=wide_obs_schema,
                    observation_schema=obs_schema,observation_fp32=obs_schema==expected,
                    wide_reward_schema=reward_schema,delivered_schema=delivered_schema,
                    reward_fp32=bool(reward_fp32),rounding_values_qualified=False,
                    warning_witness=witness.receipt(),model_constructions=1,
                    reset=0,actual_forward_calls=0,actual_integrations=0,actual_policy_draws=0,
                    backward_attempts=0,optimizer_updates=0,actual_reward_qualified=False,
                    dynamic_provider_authorized=False,final_static_admission=False,
                    runtime_authorized=False,production_authorized=False,scientific_acceptance=False)
                if crb_binding:report['crb_binding']=plan['crb_binding']
                if r2_unavailable:report['r2_archive_availability']=plan['r2_archive_availability']
                if fresh_seed_availability:report['fresh_seed_availability']=plan['fresh_seed_availability']
                if r5_reset:
                    from .lf1_r4_solver_exit_witness import wp5_r5_retained_reset_probe
                    from .lf1_p1_transaction import wp5_evidence_parent
                    report['schema']='LF1_WP5_R5_RESET_ABSTRACT_1'
                    r5=bind_wp2_model(api,root,inputs,r3_raw,research_cap=12,search_rule=WP5_R5_SEARCH_RULE)
                    report['r5_reset']=r5['wp5_abstract_interface'](batch_projection,prepared,c['limits'],network)
                    contract=plan['reset_contract']
                    report['r5_storage']=wp5_evidence_parent(attempt_bytes=contract['attempt_bytes'],reserve_bytes=contract['reserve_bytes'])
                    report['r5_retained_probe']=wp5_r5_retained_reset_probe(jax,jp,c['limits'])
                elif wp5:
                    report['schema']='LF1_WP5_ABSTRACT_BOUNDARY_2'
                    if r5_fresh:
                        from .lf1_r4_solver_exit_witness import wp5_r5_retained_reset_probe
                        report['schema']='LF1_WP5_R5_FRESH_ABSTRACT_1'
                        r5=bind_wp2_model(api,root,inputs,r3_raw,research_cap=12,search_rule=WP5_R5_SEARCH_RULE)
                        report['r5_retained_probe']=wp5_r5_retained_reset_probe(jax,jp,c['limits'],
                            motion_inputs=inputs,motion_metadata=evidence['setup'])
                        report['wp5']=r5['wp5_abstract_interface'](batch_projection,prepared,c['limits'],network,
                            full_training=True,c2_held=True,c2_retained=report['r5_retained_probe']['motion_stop_replay'],
                            c2_probe_out=out)
                        report['r5_reset']=report['wp5'].pop('r5_reset')
                    else:report['wp5']=bound['wp5_abstract_interface'](batch_projection,prepared,c['limits'],network)
                    from .lf1_r4_solver_exit_witness import (wp5_reader_group,read_wp2_operations,
                                                             read_wp4_dynamic_packet)
                    from .lf1_p1_transaction import wp5_evidence_parent
                    contract=plan['wp5_contract']
                    report['wp5_storage']=wp5_evidence_parent(attempt_bytes=contract['attempt_bytes'],
                                                               reserve_bytes=contract['reserve_bytes'])
                    if r5_fresh:report['r5_storage']=report['wp5_storage']
                    retained_root=Path.home()/WP4_R3_SLOT
                    report['wp5_replay']=[];report['wp5_pool_timing']={}
                    with wp5_reader_group(timing=report['wp5_pool_timing']):
                        # Match the earlier capacity protocol: one complete
                        # first pair plus two measured pairs in one pool.
                        # All six retained probes must pass both parity checks.
                        for repeat in range(3):
                            for i in range(2):
                                folder=retained_root/'physical'/'controls'/('%02d'%i)
                                ops=read_wp2_operations(folder/'operations',
                                    retained_learning['historical_physical_plan_sha256'],i,full_control=True,wp4=True)
                                packet=read_packet(folder/'packet.leaf',
                                    nq.exact_json((folder/'receipt.json').read_bytes()),4194304)
                                report['wp5_replay'].append(read_wp4_dynamic_packet(retained_root/'physical',i,
                                    packet,ops,inputs,c['limits'],evidence['setup'],adaptive=True,wp5_probe=True,
                                    probe_dir=abstract_out,profile=r5_fresh))
                        if r5_fresh:
                            # Same reader group, no second pool or actual forward.
                            # Compare every rejected solve report on the persisted
                            # canonical observation, including its solver witness.
                            from .lf1_r4_solver_exit_witness import wp4_dictionary,wp5_c2_rejected_solvers
                            from .fullstate import decode_leaf_packet
                            import time
                            actual=report['wp5']['c2_selective_lowering']['retained_actual_probe']
                            saved=read_packet(out/'c2_retained_forward.leaf',actual['packet'],contract['packet_cap'])
                            _,flat=decode_leaf_packet(np,saved)
                            ob=wp4_dictionary(flat,"['baseline']")
                            ids=actual['selected_lane_ids']
                            began=time.monotonic_ns()
                            serial_rows=wp5_c2_rejected_solvers(ob,ids,WP5_R5_SEARCH_RULE,pooled=False)
                            serial_ns=time.monotonic_ns()-began
                            began=time.monotonic_ns()
                            pooled_rows=wp5_c2_rejected_solvers(ob,ids,WP5_R5_SEARCH_RULE)
                            pooled_ns=time.monotonic_ns()-began
                            serial_sha=b.sha(b.canon(serial_rows));pooled_sha=b.sha(b.canon(pooled_rows))
                            need(serial_sha==pooled_sha and len(serial_rows)==len(ids),'WP5 C2 pooled retained solver parity')
                            report['wp5_c2_rejected_reader']=dict(lane_ids=ids,serial_ns=serial_ns,pooled_ns=pooled_ns,
                                serial_sha256=serial_sha,pooled_sha256=pooled_sha,parallel_used=len(ids)>=4,
                                resource_qualified=False,runtime_authorized=False)
                print('WP4_ABSTRACT_BOUNDARY '+b.canon(report).decode(),flush=True)
                # Abstract transport schema only; actual rounding, physical
                # reward/observation provenance and gradient remain held.
                need(report['observation_fp32'] and report['reward_fp32'],
                     'WP4 learner observation/reward precision HOLD')
        guard()
        need(not jax.config.x64_enabled,'WP4 scoped x64 restored')
        need(nq.git(root,'rev-parse','HEAD^{tree}').decode().strip()==tree and
             not nq.git(root,'status','--porcelain','--untracked-files=no'),'WP4 abstract source drift')
        return report
    return plan


def wp2_prepare_carry(jax,jp,np,data,*,research_carry):
    """Held explicit G1 Data schema; preserve archived values before widening.

    Common and M2-only derived paths come from actual abstract STOP evidence.
    Sensor storage is prospective wide storage for the pinned scatter boundary.
    No numerical solver/forward/Euler execution or native authority here.
    """
    need(research_carry in ('M1','M2') and jax.config.x64_enabled,'WP2 carry preparation scope')
    common=('act_dot','actuator_force','actuator_moment','actuator_velocity',
        'cacc','cdof','cdof_dot','cfrc_ext','cfrc_int','cinert','contact.dist',
        'contact.frame','contact.pos','crb','cvel','efc_D','efc_J','efc_aref',
        'efc_frictionloss','efc_pos','qLD','qM','qacc_smooth','qfrc_actuator',
        'qfrc_bias','qfrc_gravcomp','qfrc_passive','qfrc_smooth','xanchor','xaxis',
        'qacc','qacc_warmstart','efc_force','qfrc_constraint','sensordata')
    extra=('actuator_length','cam_xpos','geom_xmat','geom_xpos','site_xmat',
        'site_xpos','subtree_com','ten_velocity','ximat','xipos','xmat','xpos','xquat',
        'qpos','qvel') if research_carry=='M2' else ()
    expected={'.'+k:(np.dtype('float32'),jp.float64) for k in common+extra}
    expected.update({'.contact.'+k:(np.dtype('int32'),jp.int64) for k in ('geom','geom1','geom2')})
    before,structure=jax.tree_util.tree_flatten_with_path(data)
    need(len(before)==122,'WP2 original 122-leaf schema')
    seen=set()
    values=[]
    for path,x in before:
        name=jax.tree_util.keystr(path)
        a=np.asarray(x)
        if name in expected:
            source_dtype,destination_dtype=expected[name]
            need(a.dtype==source_dtype,'WP2 carry source dtype '+name)
            y=x.astype(destination_dtype)
            z=np.asarray(y)
            need(z.dtype==np.dtype(destination_dtype) and z.shape==a.shape and
                 z.astype(a.dtype).tobytes()==a.tobytes(),'WP2 exact carry promotion '+name)
            seen.add(name)
        else:
            y=x
        values.append(y)
    need(seen==set(expected),'WP2 carry promotion inventory')
    result=jax.tree_util.tree_unflatten(structure,values)
    after,other=jax.tree_util.tree_flatten_with_path(result)
    need(other==structure and len(after)==122,'WP2 promoted tree')
    for (p,x),(q,y) in zip(before,after):
        name=jax.tree_util.keystr(p)
        need(name==jax.tree_util.keystr(q),'WP2 promoted path')
        if name not in expected:
            a,z=np.asarray(x),np.asarray(y)
            need(a.dtype==z.dtype and a.shape==z.shape and a.tobytes()==z.tobytes(),
                 'WP2 untouched carry '+name)
    return result


def wp5_cpu_geometry(mj,np,cpu,pose_contract):
    """Bind the independent MuJoCo FK oracle to the frozen geometry pairs."""
    from .reset_geometry import pose_gaps,SELF_PAIRS
    ids=np.asarray(pose_contract['ids'],np.int32);sizes=np.asarray(pose_contract['sizes'],np.float64)
    need(pose_contract['pairs']==[list(p) for p in SELF_PAIRS] and ids.tolist()==[8,55,22,71,17,31]
         and np.array_equal(np.asarray(cpu.geom_size)[ids].astype(np.float32),sizes.astype(np.float32)),
         'WP5 C2 exact LF0 geometry binding')
    work=mj.MjData(cpu)
    def evaluate(q):
        q=np.asarray(q,np.float64)
        need(q.ndim==2 and q.shape[1]==36 and np.isfinite(q).all(),'WP5 C2 FK pose schema')
        result=[]
        for row in q:
            work.qpos[:]=row;mj.mj_kinematics(cpu,work)
            result.append(pose_gaps(np,work.geom_xpos[ids],work.geom_xmat[ids].reshape(6,3,3),sizes))
        return np.stack(result)
    return evaluate


def bind_wp2_model(api, root, inputs, r3_raw, *, research_cap=3,adaptive=False,search_rule=None):
    """Held binding for an already-constructed exact R15 API; no dispatch.

    Reuse existing model-copy, binding-record and dependency verifiers. The
    Original model is verified first. Cap12 numeric dispatch is available
    only through the separately admitted, claimed WP2 worker closure.
    This factory performs no make_data, reset, forward or integration.
    """
    from pathlib import Path
    import numpy as np
    from . import lf1_r4_diagnostic_binding as b,lf1_r4_diagnostic_runtime as old
    from . import native_binding as nb,learning_contract as lc,model_binding as mb
    from .source_inventory import file_witness
    from .lf1_r4_solver_witness import STEPS
    need(search_rule is None or (search_rule==WP5_R5_SEARCH_RULE and research_cap==12
         and adaptive is False),'WP5 R5 held model scope')
    root=Path(root).resolve()
    evidence=wp2_r3_archive(r3_raw)
    old.inspect_binding(evidence['binding'],inputs)
    old.inspect_setup(evidence['setup'],inputs)
    b.compare_effective_binding(inputs['identity'],api)
    actual=old.binding_record(inputs,api)
    env=api['env'];model=env.mjx_model
    need(type(research_cap) is int and research_cap in (3,12) and int(model.opt.iterations)==3,
         'WP2 held budget')
    need(type(adaptive) is bool and (not adaptive or research_cap==12),'WP4 adaptive model scope')
    need(env.n_substeps==STEPS and env.lf0_raw_trace is True and
         (model.nq,model.nv,model.nu,model.na)==(36,35,29,0),'WP2 exact model scope')
    copy=mb.compare_model_copies(np,env.mj_model,model)
    need(b.canon(copy)==b.canon(inputs['identity']['model_copy']),'WP2 actual model copy')
    jax,jp,forward,support=(api[k] for k in ('jax','jp','forward','support'))
    solver=forward.solver
    package=Path(api['mj'].__file__).resolve().parent
    old.pinned_mjx_sources(package)
    for name,pin in mb.SPATIAL_FORCE_PINS.items():
        need(file_witness(package/'mjx'/'_src'/(name+'.py'),pin)['status']=='MATCH',
             'WP2 dependency '+name)
    need(Path(forward.__file__).resolve()==package/'mjx'/'_src'/'forward.py' and
         Path(solver.__file__).resolve()==package/'mjx'/'_src'/'solver.py' and
         support is solver.support and Path(support.__file__).resolve()==package/'mjx'/'_src'/'support.py',
         'WP2 actual module origins')
    adapter=root/'research'/'locomotion_foundation'/'model_binding.py'
    live=solver._linesearch
    need(Path(live.__code__.co_filename).resolve()==adapter.resolve(),'WP2 active adapter origin')
    # The baseline is not edited. Only the private abstract candidate has an
    # alternate static iteration count; no original line-search fallback.
    if research_cap==12:
        model=model.replace(opt=model.opt.replace(iterations=12))
        need(int(model.opt.iterations)==12 and int(env.mjx_model.opt.iterations)==3,
             'WP2 private budget identity')
    # Separate CPU kinematics Data instances for proposal and persisted replay.
    # FK only; no CPU dynamics, reset, integration, RNG or model modification.
    def geometry_oracle(*,device=False,screen=False):
        from .reset_geometry import pose_gaps,SELF_PAIRS,Pose
        need(type(device) is bool and type(screen) is bool and (not screen or device),
             'WP5 geometry oracle mode')
        scope=inputs['model']['reset_geometry']['collision_pose']
        ids=np.asarray(scope['ids'],np.int32);sizes=np.asarray(scope['sizes'],np.float64)
        cpu=env.mj_model; mj=api['mj']
        need(scope['pairs']==[list(p) for p in SELF_PAIRS] and
             ids.tolist()==[8,55,22,71,17,31] and
             np.array_equal(np.asarray(cpu.geom_size)[ids].astype(np.float32),sizes.astype(np.float32)),
             'WP5 C2 exact LF0 geometry binding')
        if device:
            # Held trace of the existing R15 FK/geometry, not a replacement
            # for CPU acceptance. CPU/device model rounding and the frozen
            # clearance disposition must be qualified on real retained poses.
            from mujoco.mjx._src import smooth
            indices=jp.asarray(ids,jp.int32)
            radii=jp.asarray(sizes,jp.float64)
            def one(q):
                pose=smooth.kinematics(model,Pose(qpos=q))
                return pose_gaps(jp,pose.geom_xpos[indices],pose.geom_xmat[indices],radii)
            batch=jax.vmap(one)
            if screen:
                # Device-resident geometry disposition only. Reuse the exact
                # LF0 FK/gaps and the frozen C2 forecast. No target correction
                # or actual physical acceptance is granted by this kernel.
                def assess(current,wide,rounded):
                    g0,gw,gr=batch(current),batch(wide),batch(rounded)
                    _,forecast,_,feasible=_geometry_disposition(jp,g0,gw,gr,scope['clearance'])
                    return dict(current_gap=g0,wide_gap=gw,carry_gap=gr,forecast_gap=forecast,
                                lane_feasible=feasible)
                return jax.jit(assess)
            return jax.jit(batch)
        return wp5_cpu_geometry(mj,np,cpu,scope)
    c2_worker=_WP5_C2_PHYSICAL_WORKER is not None or _wp5_pilot_active() or _wp5_continuation_active()
    geometry_producer=geometry_oracle() if c2_worker else None
    geometry_reader=geometry_oracle() if geometry_producer is not None else None
    geometry_profile=set() if geometry_producer is not None else None
    projected=bind_wp2_forward(solver,forward,adapter.read_bytes(),Path(solver.__file__).read_bytes(),
        Path(forward.__file__).read_bytes(),jax,jp,live,research_wide=True,research_cap=research_cap,adaptive=adaptive,search_rule=search_rule)
    compiled_forward=_WP5CompiledForward(jax,model,projected,euler=forward.euler) if geometry_producer is not None else None
    contact_raw,slip_raw=project_wp2_contact(Path(nb.__file__).read_bytes(),Path(lc.__file__).read_bytes())
    slip_scope=dict(vars(lc))
    exec(compile(slip_raw,'<WP2 slip>','exec'),slip_scope)
    contact_scope=dict(vars(nb),contact_slip_array=slip_scope['contact_slip_array'])
    exec(compile(contact_raw,'<WP2 contact>','exec'),contact_scope)
    ids=env.lf0_model_witness['geom_ids']
    def contact_sample(d):
        return contact_scope['mjx_contact_witness'](jax,jp,support,model,d,ids,raw_trace=True)
    def archived_cases(template, *, research_carry):
        """Common canonical-template reconstruction, no forward or Euler.
        Not an assertion of historical static auxiliary identity."""
        from .lf1_r4_r15_raw_research import f32_json
        need(research_carry in ('M1','M2') and jax.config.x64_enabled,'WP2 archive carry mode')
        layout=old._layout(template,inputs)
        need(b.canon(layout)==b.canon(evidence['setup']['layout']),'WP2 archived layout identity')
        states={};targets={};restored={}
        for lane in (4,5,7):
            leaves=inputs['candidates'][lane]
            need(b.lane_digest(leaves)==b.LANE_DIGESTS[lane],'WP2 lane source identity')
            d,receipt=b.restore_candidate(jax.tree_util,jax.device_put,jax.block_until_ready,
                template,leaves,inputs['reference_leaves'],old.TREE)
            need(receipt==evidence['setup']['restored'][str(lane)],'WP2 restored receipt identity')
            wide=wp2_prepare_carry(jax,jp,np,d,research_carry=research_carry)
            row=inputs['selected_rows'][b.ROWS.index((lane,0))]
            need((row['lane'],row['index'])==(lane,0),'WP2 archived target row')
            target=f32_json(np,row['extras']['lf0_target'],(29,))
            targets[lane]=jax.device_put(target)
            states[lane]=wide;restored[str(lane)]=receipt
        batch=jax.tree_util.tree_map(lambda *xs:jp.stack(xs),*(states[l] for l in (4,5,7)))
        target=jp.stack([targets[l] for l in (4,5,7)])
        # Verify actual candidate batch assembly, not historical batch parity.
        batch_pairs,btree=jax.tree_util.tree_flatten_with_path(batch)
        for i,lane in enumerate((4,5,7)):
            spairs,stree=jax.tree_util.tree_flatten_with_path(states[lane])
            need(btree==stree and len(batch_pairs)==len(spairs)==122,'WP2 batch tree identity')
            for (bp,x),(sp,y) in zip(batch_pairs,spairs):
                ax,ay=np.asarray(x),np.asarray(y)
                need(bp==sp and ax.shape==(3,)+ay.shape and ax.dtype==ay.dtype
                     and ax[i].tobytes()==ay.tobytes(),'WP2 axis0 roundtrip '+jax.tree_util.keystr(sp))
            need(np.asarray(target[i]).tobytes()==np.asarray(targets[lane]).tobytes(),'WP2 axis0 target')
        return states,targets,batch,target,restored,layout
    def reset_interface(template,qpos,qvel,ctrl,*,capture=None,plan_sha256=None,index=None,limits=None,reset_key=None):
        """Shared M1 reset preparation; default remains abstract-only.

        The held delivery branch uses the same numerical capture and
        independent durable reset reader. Actual G1 requires a distinct
        future live scope; neither the evidence sink nor plan is authority.
        """
        from .fullstate import leaf_packet
        need(research_cap==12 and (adaptive or search_rule==WP5_R5_SEARCH_RULE),'WP5 reset interface solver scope')
        # Actual R5 must use the distinct fresh authority, never the R4 grant.
        batch=qpos.ndim==2
        prefix=qpos.shape[:-1]
        need(not batch or 1<=qpos.shape[0]<=WP5_SHARD,'WP5 reset batch size')
        if capture is not None:
            from .lf1_p1_transaction import WP5EvidenceCapture
            from .lf1_p0 import digest
            from .lf1_p1 import exact_limits
            exact_limits(limits)
            need(type(capture) is WP5EvidenceCapture and digest(plan_sha256) and
                 type(index) is int and 0<=index<48 and template is None and reset_key is not None
                 and reset_key.shape==prefix+(2,) and reset_key.dtype==jp.uint32,'WP5 reset provider scope')
            if getattr(model,'nq',None)==36:
                if c2_worker:
                    wp5_c2_physical_live(out=capture.out,plan_sha256=plan_sha256)
                    need(search_rule==WP5_R5_SEARCH_RULE and capture.external and capture.c2_segmented,
                         'WP5 C2 physical reset scope')
                else:
                    context=wp5_live_worker(capture=capture,plan_sha256=plan_sha256)
                    need(context[4].get('search_rule')==search_rule,'WP5 reset sealed search rule')
        else:need(plan_sha256 is None and index is None and limits is None and reset_key is None,
                  'WP5 abstract reset has no journal')
        # make_data allocates the original model's zero-step template, not a
        # carried terminal state. Keep its FP32 ABI before M1 promotion.
        with jax.experimental.disable_x64():
            fresh=api['mjx'].make_data(env.mjx_model)
        if template is not None:
            need(leaf_packet(jax,np,template,16777216)==leaf_packet(jax,np,fresh,16777216),
                 'WP5 reset template must be fresh make_data')
        template=fresh
        for x,n in ((qpos,36),(qvel,35),(ctrl,29)):
            need(x.shape==prefix+(n,) and x.dtype==jp.float32,'WP5 reset input schema')
        need(np.all(np.asarray(qvel)==0) and
             np.asarray(ctrl).tobytes()==np.asarray(qpos)[...,7:].tobytes(),
             'WP5 reset zero twist/target identity')
        initial=wp2_prepare_carry(jax,jp,np,template,research_carry='M1')
        if batch:
            initial=jax.tree_util.tree_map(lambda x:jp.broadcast_to(x,prefix+x.shape),initial)
        initial=initial.replace(qpos=qpos,qvel=qvel,ctrl=ctrl)
        if capture is None:
            _,report=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                env._lf0_physical_sample,contact_sample,model,initial,ctrl,
                research_carry='M1',interface_only=True,strict_physical=True,horizon=0,reset_only=True,research_batch=batch)
            return report
        from .lf1_r4_solver_exit_witness import read_wp5_reset_packet
        capture('reset_key',index,dict(key=reset_key))
        capture('reset_pre',index,initial)
        journal=capture.operation_journal(index,plan_sha256,len(qpos) if batch else 1,reset_only=True)
        views,packet=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
            env._lf0_physical_sample,contact_sample,model,initial,ctrl,research_carry='M1',
            strict_physical=True,operation=journal,horizon=0,reset_only=True,terminal_views=True,research_batch=batch,
            compiled_forward=compiled_forward)
        capture('reset_packet',index,packet)
        review=read_wp5_reset_packet(capture.out,index,capture.receipts,plan_sha256,inputs,
                                      limits,evidence['setup'],search_rule=search_rule)
        need(review['accepted_reset'] is True,'WP5 independent reset STOP '+capture.out.name+
             ' reset='+str(index)+' stage='+str(review['stage']))
        evaluated=views['evaluated']
        need(evaluated is not None,'WP5 evaluated reset Data')
        capture('reset_post',index,evaluated)
        review=read_wp5_reset_packet(capture.out,index,capture.receipts,plan_sha256,inputs,
                                      limits,evidence['setup'],post=True,search_rule=search_rule)
        need(review['post_transport_verified'] is True,'WP5 independent reset delivery')
        return evaluated
    def archived_interface(template, *, research_carry,candidate_target=None,full_control=False,full_control_batch=False):
        """Abstract-only closure; reuse exact canonical case assembly."""
        states,targets,batch,target,restored,_=archived_cases(template,research_carry=research_carry)
        reports={}
        need(type(full_control) is bool and (not full_control or
             (candidate_target is not None and research_carry=='M1')),'WP3 full-control abstract scope')
        need(type(full_control_batch) is bool and (not full_control_batch or full_control),
             'WP5 full-control batch abstract scope')
        if full_control_batch:
            need(candidate_target.dtype==np.float32 and candidate_target.shape in ((3,29),(WP5_SHARD,29)),
                 'WP5 abstract batch target')
            if len(candidate_target)==WP5_SHARD:
                # Shape-only expansion of the retained ABI. No archived row enters training.
                batch,target=jax.tree_util.tree_map(lambda x:jp.broadcast_to(x[0],(WP5_SHARD,)+x.shape[1:]),
                                                    (batch,target))
            _,reports['batch']=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                env._lf0_physical_sample,contact_sample,model,batch,jax.device_put(candidate_target),
                research_carry=research_carry,research_batch=True,interface_only=True,strict_physical=True,
                horizon=10,viability_model=inputs['model'],requested_target=np.asarray(target),full_control=True)
        elif candidate_target is not None:
            need(candidate_target.dtype==np.float32 and candidate_target.shape==(29,),'WP3 abstract target')
            _,reports['4']=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                env._lf0_physical_sample,contact_sample,model,states[4],jax.device_put(candidate_target),
                research_carry=research_carry,interface_only=True,strict_physical=True,horizon=10 if full_control else 1,
                viability_model=inputs['model'],requested_target=np.asarray(targets[4]),full_control=full_control)
        else:
            for lane in (4,5,7):
                _,report=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                    env._lf0_physical_sample,contact_sample,model,states[lane],targets[lane],
                    research_carry=research_carry,interface_only=True,strict_physical=True)
                reports[str(lane)]=report
            _,reports['batch']=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                env._lf0_physical_sample,contact_sample,model,batch,target,
                research_carry=research_carry,research_batch=True,interface_only=True,strict_physical=True)
        result=dict(restored=restored,interfaces=reports,carry=research_carry,research_cap=research_cap,
            candidate_axis0_roundtrip_verified=True,candidate_static_structure_verified=True,
            historical_static_aux_identity_verified=False,historical_fullstate_restored=False,
            fixed_schema=all(x['fixed_schema'] and x['leaf_count']==122 for x in reports.values()),
            actual_forward_calls=0,actual_integrations=0,runtime_authorized=False,
            scientific_acceptance=False)
        if candidate_target is not None:
            result.update(horizon=10 if full_control else 1,candidate_target_sha256=b.sha(candidate_target.tobytes()))
        if full_control_batch:result.update(abstract_batch_lanes=len(candidate_target),production_batch_qualified=False)
        return result
    def run_matched(template,out,auth,limits,live):
        """Cap12 dispatch only in the distinct one-use child, never abstract."""
        import os
        from .lf1_p1_transaction import _gradient_cmdline,_stop_log_bytes
        from .lf1_r4_solver_exit_witness import WP2_PACKET_CAPS,reconcile_wp2_packet
        from .fullstate import leaf_packet
        full_control=auth['scope'] in (WP3_FULL_SCOPE,WP3_CANON_SCOPE)
        horizon=1 if auth['scope']=='MATCHED_ONE_STEP_CANONICAL_TEMPLATE_RECONSTRUCTION' else 10
        need(search_rule is None,'WP5 R5 matched authority HELD')
        need(research_cap==12 and jax.default_backend()=='gpu','WP2 native cap12 scope')
        _gradient_cmdline(os.getpid(),_wp2_argv('wp2_native_worker',horizon=horizon,full_control=full_control))
        _gradient_cmdline(os.getppid(),_wp2_argv('wp2_native_supervise',horizon=horizon,full_control=full_control))
        # Independently verify the chain and live exclusive claim, not a
        # caller-supplied boolean or inherited LF0 role.
        r,c,slot,seal,actual_auth,_,_=wp2_native_context(horizon=horizon,full_control=full_control)
        need(r==root and auth==actual_auth and limits==c['limits'] and Path(out)==slot/'controls'
             and _stop_log_bytes(slot/'claim.json')==b.canon(dict(auth=auth,pid=os.getppid())),
             'WP2 live matched scope')
        worker=__import__('json').loads(_stop_log_bytes(slot/'worker_once.json'))
        need(worker['pid']==os.getpid() and worker['auth']==auth,'WP2 consumed worker identity')
        mode_cache={}
        one=horizon==1
        candidate=np.frombuffer(bytes.fromhex(seal['review']['plan']['candidate_target_hex']),dtype=np.float32).copy() if one or full_control else None
        def step(i,journal):
            live()
            mode='M1' if full_control or i<(1 if one else 4) else 'M2'
            if mode not in mode_cache:
                mode_cache.clear()
                mode_cache[mode]=archived_cases(template,research_carry=mode)
            states,targets,batch,target,_,layout=mode_cache[mode]
            batched=not (one or full_control) and i%4==3
            lane=4 if one or full_control else (4,5,7)[i%4] if not batched else None
            initial,ctrl=(batch,target) if batched else (states[lane],targets[lane])
            kwargs={} if not (one or full_control) else dict(horizon=horizon,viability_model=inputs['model'],
                        requested_target=np.asarray(targets[4]),full_control=full_control)
            if one or full_control:ctrl=jax.device_put(candidate)
            _,packet=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                env._lf0_physical_sample,contact_sample,model,initial,ctrl,research_carry=mode,
                research_batch=batched,strict_physical=True,operation=journal,**kwargs)
            return leaf_packet(jax,np,jax.block_until_ready(packet),WP2_PACKET_CAPS[int(batched)])
        validate=lambda i,raw,ops:reconcile_wp2_packet(raw,ops,inputs,limits,evidence['setup'],i,
                                         horizon=horizon,candidate_target=candidate,full_control=full_control)
        return wp2_execute_prefix(out,auth['plan_sha256'],step,validate,limits=limits,horizon=horizon,full_control=full_control)
    def bind_dynamic_environment(projected_source,prepared,limits,*,canonical_reset=None):
        """Bind the existing model to the private WP4 step and collector ABI.

        No constructor, model compilation, reset or numerical step. Keep the
        original R15 environment instance for historical template/identity.
        The private instance shares only the verified initialized attributes.
        """
        from mujoco_playground._src import mjx_env
        from .source_projection import config_digest
        from .lf1_p1 import exact_limits
        import inspect
        exact_limits(limits)
        need(research_cap==12 and type(projected_source) is dict and
             set(projected_source)=={'binding','joystick'} and
             isinstance(projected_source['joystick'],str),'WP4 projected environment scope')
        ns={'__name__':'lf0_private_wp4_bound','__file__':prepared['source_path']}
        exec(compile(projected_source['joystick'],'<WP4 bound Joystick>','exec'),ns)
        scope=dict(vars(nb),wp4_target=wp4_target,wp4_substeps=wp4_substeps)
        exec(compile(projected_source['binding'],'<WP4 canonical binding>','exec'),scope)
        reset_parameter='canonical_reset' in inspect.signature(scope['bound_class']).parameters
        need(reset_parameter==callable(canonical_reset),'WP5 explicit canonical reset dependency')
        reset_kwargs=dict(canonical_reset=canonical_reset) if reset_parameter else {}
        cls=scope['bound_class'](ns['LF0Joystick'],jax,jp,api['mj'],api['mjx'],support,
            env.lf0_stage,env.lf0_tier,asset_root=prepared['asset_root'],
            base_env_cls=mjx_env.MjxEnv,mjx_forward_module=forward,
            expected_config_sha256=env.lf0_config_sha256,qualification_only=True,
            raw_trace=True,reset_limits=limits,canonical_contact=contact_sample,**reset_kwargs)
        # The verified upstream hierarchy must use ordinary instance storage.
        # Never silently drop slots or reconstruct a second model.
        need(all(not getattr(base,'__slots__',()) for base in type(env).__mro__+cls.__mro__
                 if base is not object),'WP4 environment instance storage')
        projected_env=object.__new__(cls)
        vars(projected_env).update(vars(env))
        need(set(vars(projected_env))==set(vars(env)) and
             all(vars(projected_env)[k] is v for k,v in vars(env).items()) and
             projected_env.mj_model is env.mj_model and projected_env.mjx_model is env.mjx_model and
             projected_env.lf0_model_witness is env.lf0_model_witness and
             config_digest(projected_env._config)==env.lf0_config_sha256 and
             projected_env.n_substeps==10,'WP4 exact initialized environment identity')
        if reset_parameter:
            need(scope['command_hooks'] is not nb.command_hooks,'WP5 typed scheduler projection')
            projected_env.lf0_assign,projected_env.lf0_advance=scope['command_hooks'](
                jax,jp,nb.cells(env.lf0_stage,env.lf0_tier),nb.transition_cases(env.lf0_stage,env.lf0_tier))
        factory=scope['collector_factory']
        need('control' in inspect.signature(projected_env.step).parameters and
             {'canonical_control','limits','operation'}<=set(inspect.signature(factory).parameters),
             'WP4 actual step/collector signatures')
        need(all((k in inspect.signature(factory).parameters)==reset_parameter
                 for k in ('physical_accept','physical_finalize')),
             'WP5 actual collector preaccept dependency')
        return projected_env,factory
    def retained_c2_input(full_data,scan_plan=None,*,profile_row=None):
        """Exact retained STOP input, shared by CPU and physical-only probes."""
        from .lf1_p1_chain import read_wp5_packet
        from .fullstate import decode_leaf_packet,leaf_packet
        retained_plan='2b01850bd84a87cacc8981b0088440fb14c1f9dccd6d4675bc8379325a566bec'
        pin=dict(bytes=1622181,sha256='967ea5c7605322163f5ceef2ae4b6ce885a117b3188fb9fe2131baf47600281d')
        path=Path('/data/nguyenbui/iarl/lf1_wp5_once_'+retained_plan)/'shard_000'/'physical_pre_00.leaf'
        if scan_plan is not None:
            need(scan_plan['schema']==WP5_C2_SCAN_PHYSICAL_SCOPE,'WP5 scan retained state scope')
            path=Path(scan_plan['retained_source']);pin=scan_plan['retained_source_pin']
        if profile_row is not None:
            _,_,_,seal,_,_,_=wp5_live_worker()
            profile=seal['hardware_profile']
            need(scan_plan is None and profile['schema']=='LF1_RETAINED_GROUPED_PROFILE_1' and
                 profile_row in profile['retained_inputs']['inputs'],'WP5 grouped retained input claim')
            path=Path(profile_row['pre_path']);pin=profile_row['pre_receipt']
        raw=read_wp5_packet(path,pin,268435456)
        need(scan_plan is None or b.sha(raw)==scan_plan['retained_logical_sha256'],'WP5 scan retained logical identity')
        need(profile_row is None or b.sha(raw)==profile_row['pre_logical_sha256'],'WP5 grouped retained logical identity')
        _,stored=decode_leaf_packet(np,raw)
        leaves,tree=jax.tree_util.tree_flatten_with_path(full_data)
        need(len(leaves)==122,'WP5 C2 retained Data inventory')
        restored=[]
        for name,abstract in leaves:
            x=stored["['state']"+jax.tree_util.keystr(name)]
            need(x.shape==abstract.shape and x.dtype==abstract.dtype and np.isfinite(x).all(),
                 'WP5 C2 retained Data leaf schema')
            restored.append(jax.device_put(x))
        pre=jax.tree_util.tree_unflatten(tree,restored)
        req=stored["['requested']"];act=stored["['action']"]
        prefix="['proposal']"
        proposal={k[len(prefix)+2:-2]:v for k,v in stored.items() if k.startswith(prefix)}
        need(len(stored)==122+2+len(proposal),'WP5 C2 retained input inventory')
        need(leaf_packet(jax,np,dict(state=pre,action=act,requested=req,proposal=proposal),268435456)==raw,
             'WP5 C2 retained input byte roundtrip')
        return pre,req,act,proposal

    def retained_grouped_profile():
        """One supervised recovery, matched forward and retained physical-control probe. No collector or SGD."""
        import time
        from .lf1_p1_transaction import _exclusive_directory
        from .lf1_p1_chain import write_packet
        from .fullstate import leaf_packet
        from .lf1_r4_diagnostic_binding import canon,sha
        from .lf1_r4_r3_held import pack_exit
        _,_,slot,seal,auth,_,_=wp5_live_worker()
        profile=seal['hardware_profile'];digest=auth['plan_sha256']
        need(profile['schema']=='LF1_RETAINED_GROUPED_PROFILE_1' and
             compiled_forward is not None and not compiled_forward.cache and
             search_rule==WP5_R5_SEARCH_RULE and jax.default_backend()=='gpu',
             'WP5 grouped profile actual source scope')
        rr=profile['recovery_reference']['rows'][0]
        need(float(np.asarray(model.opt.tolerance))==rr['tolerance'] and
             float(np.asarray(model.stat.meaninertia))==rr['meaninertia'],
             'WP5 grouped profile actual model scale identity')
        cap=32<<20
        out=_exclusive_directory(slot/'grouped_probe')
        inputs_out=_exclusive_directory(out/'inputs')
        with jax.experimental.disable_x64():
            template=api['mjx'].make_data(env.mjx_model)
        template=wp2_prepare_carry(jax,jp,np,template,research_carry='M1')
        full_data=jax.tree_util.tree_map(lambda x:jp.broadcast_to(x,(WP5_SHARD,)+x.shape),template)
        states={};input_receipts={}
        for row in profile['retained_inputs']['inputs']:
            i=row['shard'];pre,_,_,proposal=retained_c2_input(full_data,profile_row=row)
            state=pre.replace(ctrl=jp.asarray(proposal['applied']))
            if i==11:state=compiled_forward.gather(state,jp.asarray([60],jp.int32))
            states[i]=state
            input_receipts[str(i)]=write_packet(inputs_out/('shard_%03d.leaf'%i),
                leaf_packet(jax,np,dict(state=state),cap),cap)
        def journal(path,lanes):
            return WP2OperationJournal(_exclusive_directory(path/'control_00.operations'),digest,0,
                full_control=True,wp5_lanes=lanes,compact=True,c2_held=True,lane_local=True)
        def record(path,result):
            solved,ex,meta,h=result
            raw=leaf_packet(jax,np,dict(data=solved,exit=pack_exit(jp,ex),metadata=meta,history=h),cap)
            return write_packet(path/'output.leaf',raw,cap)
        groups=[];geometry=None
        recovery=None
        selected=profile['recovery_candidate']
        if selected is not None:
            wp5_live_worker()
            stage=_WP5_ACTIVE_WORKER[4]
            key=('recovery',11,60)
            need(stage['rollout']==-1 and not stage['dispatches']
                 and profile['max_recovery_lane_forwards']==1,'WP5 single recovery reservation')
            stage['dispatches'].add(key)
            path=_exclusive_directory(out/'recovery')
            a=np.asarray(selected['acceleration'],np.float64)
            need(a.shape==(35,) and np.isfinite(a).all() and sha(a.tobytes())==selected['acceleration_sha256'],
                 'WP5 recovery candidate acceleration identity')
            state=states[11].replace(qacc_warmstart=jp.asarray(a[None,:],dtype=states[11].qacc_warmstart.dtype))
            inp=write_packet(path/'input.leaf',leaf_packet(jax,np,dict(state=state),cap),cap)
            op=journal(path,1)
            op('BEGIN','forward',0,1,{})
            result,timing=compiled_forward(state)
            attempts,trials=map(int,jax.device_get(compiled_forward.counts(result[3])))
            op('END','forward',0,1,dict(attempts=attempts,positive_trials=trials))
            recovery=dict(input=inp,output=record(path,result),timing=timing,logical_lane=764)
            write_packet(path/'result.json',canon(recovery),65536)
        for width,rep,ids in wp5_grouped_profile_schedule():
            wp5_live_worker()
            directory=out/('w%03d_r%d'%(width,rep))
            if not directory.exists():_exclusive_directory(directory)
            paths=tuple(_exclusive_directory(directory/('shard_%03d'%i)) for i in ids)
            journals=tuple(journal(path,64) for path in paths)
            began=time.monotonic_ns()
            parts,timing=compiled_forward.grouped_forward(tuple(states[i] for i in ids),
                require_cached=bool(rep),_profile_journals=journals)
            finished=time.monotonic_ns()
            receipts={str(i):record(path,result) for i,path,result in zip(ids,paths,parts)}
            mem=jax.devices()[0].memory_stats() or {}
            group=dict(width=width,repeat=rep,shards=list(ids),timing=timing,
                wall_ns=finished-began,evidence_ns=time.monotonic_ns()-finished,outputs=receipts,
                allocator_peak_bytes_in_use=mem.get('peak_bytes_in_use'))
            groups.append(group)
            write_packet(directory/('group_%03d.json'%ids[0]),canon(group),65536)
            print('WP5_GROUPED_FORWARD_GROUP '+canon(dict(width=width,repeat=rep,shards=list(ids),
                wall_ns=group['wall_ns'],execute_ns=timing['execute_ns'],cache_hit=timing['cache_hit'],
                allocator_peak_bytes_in_use=group['allocator_peak_bytes_in_use'])).decode(),flush=True)
            # Same actual 64-lane solved operands, exact three FK pose sets.
            # Measure FK batching only, not the full geometry proposal or SPS.
            if width==64 and rep==1 and ids==(1,):
                solved=parts[0][0]
                q,v,acc=jax.device_get((solved.qpos,solved.qvel,solved.qacc))
                current=np.asarray(q,np.float64);wide=current.copy()
                dt=float(np.float32(inputs['model']['timestep']))
                wide[:,7:]+=dt*(np.asarray(v[:,6:],np.float64)+dt*np.asarray(acc[:,6:],np.float64))
                rounded=wide.astype(np.float32).astype(np.float64)
                began=time.monotonic_ns()
                serial=np.concatenate(tuple(geometry_producer(x) for x in (current,wide,rounded)),axis=0)
                serial_ns=time.monotonic_ns()-began
                began=time.monotonic_ns()
                batched=geometry_producer(np.concatenate((current,wide,rounded),axis=0))
                batch_ns=time.monotonic_ns()-began
                need(serial.tobytes()==batched.tobytes(),'WP5 grouped CPU FK exact parity')
                geometry=dict(shard=1,poses=192,serial_ns=serial_ns,batch_ns=batch_ns,
                    result_sha256=sha(serial.tobytes()),exact=True)
            del parts
        need(len(groups)==len(wp5_grouped_profile_schedule()) and geometry is not None,
             'WP5 grouped profile schedule complete')
        # Retain the completed forward phase even if the later full-control
        # physical gate or reader stops. No retry and no training delivery.
        phase=dict(schema='LF1_RETAINED_GROUPED_PHASE_1',inputs=input_receipts,groups=groups,
            geometry=geometry,recovery=recovery,optimizer_updates=0,training_rows=0)
        write_packet(out/'phase_result.json',canon(phase),1<<20)
        # One matched full control on the existing production 64-lane path.
        from .lf1_p1_transaction import WP5EvidenceCapture
        from .lf1_r4_solver_exit_witness import read_wp2_operations,reconcile_wp2_packet,read_wp4_target,wp5_reader_group
        from .lf1_p1_chain import read_wp5_packet
        stage=_WP5_ACTIVE_WORKER[4]
        need(stage['rollout']==-1 and len(stage['dispatches'])==len(wp5_grouped_profile_schedule())+
             int(selected is not None),'WP5 grouped full-control phase inventory')
        stage['rollout']=0;stage['dispatches'].clear()
        physical=_exclusive_directory(slot/'physical_00')
        row=next(x for x in profile['retained_inputs']['inputs'] if x['shard']==1)
        pre,req,act,proposal=retained_c2_input(full_data,profile_row=row)
        limits=wp5_live_worker()[1]['limits']
        p=dict(proposal,schema=SCHEMA,reachability_certified=False,runtime_authorized=False)
        q,v=np.asarray(pre.qpos),np.asarray(pre.qvel)
        read_wp4_target(np,inputs['model'],act,req,q,v,p,limits,research_batch=True)
        budget=dict(limit=40*WP5_SHARD,charged=0,pending=None)
        capture=WP5EvidenceCapture(_exclusive_directory(physical/'shard_001'),jax,np,
            attempt_bytes=profile['control_storage_cap'],reserve_bytes=seal['contract']['reserve_bytes'],
            packet_cap=seal['contract']['packet_cap'],external=True,compact=True,c2_segmented=True,c2_budget=budget)
        capture('physical_pre',0,dict(state=pre,action=act,requested=req,proposal=proposal))
        journal_control=capture.operation_journal(0,digest,WP5_SHARD,c2_held=True,scan_held=True,lane_local=True)
        scan_timing=[]
        execute_scan=build_c2_scan(scan_timing,point_joint_braking=True)
        began=time.monotonic_ns()
        # No learner edge exists here: use the same independent pool with
        # synchronous packet persistence rather than the live learner ledger.
        with wp5_reader_group():
            views,packet=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                env._lf0_physical_sample,contact_sample,model,pre,jp.asarray(proposal['applied']),
                research_carry='M1',research_batch=True,strict_physical=True,operation=journal_control,
                horizon=10,viability_model=inputs['model'],requested_target=req,full_control=True,
                terminal_views=True,c2_held=True,c2_compact_capture=True,c2_geometry=geometry_producer,
                c2_profile=geometry_profile,compiled_forward=compiled_forward,c2_coupled=True,
                held_scan=execute_scan,scan_point_recheck=True)
            jax.block_until_ready((views,packet))
            executed=time.monotonic_ns()
            capture('physical_packet',0,packet)
            persisted=time.monotonic_ns()
            ops=read_wp2_operations(capture.out/'control_00.operations',digest,0,full_control=True,
                wp5_lanes=64,c2_held=True,scan_held=True,lane_local=True)
            summary=dict(shard=1,stage=int(packet['stage']),physical_pre=capture.receipts['physical_pre_00.leaf'],
                physical_packet=capture.receipts['physical_packet_00.leaf'],
                lane_forwards=ops['lane_forwards'],lane_integrations=ops['lane_integrations'],
                operation_sequence_complete=ops['operation_sequence_complete'],
                execute_ns=executed-began,evidence_ns=persisted-executed,scan_timing=scan_timing)
            need(ops['pending'] is None and ops['lane_forwards']<=51*64 and
                 ops['lane_integrations']<=10*64,'WP5 retained control resource accounting')
            write_packet(physical/'control_execution.json',canon(summary),65536)
            dynamic=dict(start=dict(qpos=q,qvel=v,qacc_warmstart=np.asarray(pre.qacc_warmstart)),
                action=act,requested=req,proposal=p)
            payload=read_wp5_packet(capture.out/'physical_packet_00.leaf',summary['physical_packet'],capture.cap)
            review=reconcile_wp2_packet(payload,ops,inputs,limits,evidence['setup'],0,
                full_control=True,wp4_dynamic=dynamic,wp5_batch=True,search_rule=search_rule,
                c2_held=True,segment_context=(capture.out,0,capture.receipts),geometry_reference=geometry_reader,
                coupled_projection=True,closing_gap_steps=11,point_joint_braking=True,
                multi_joint_braking=seal['point_joint_braking']=='PREVIOUS_SOLVE_STOPPING_DISTANCE_MULTI_V2',
                lane_local_initial_target=proposal['applied'])
        elapsed=time.monotonic_ns()-began
        control=dict(summary,accepted_control=review['accepted_control'],review_ns=time.monotonic_ns()-persisted,
            elapsed_ns=elapsed,physical_control_sps=64e9/elapsed if review['accepted_control'] else None,
            accepted_substeps=review.get('accepted_substeps'),terminal_at=review.get('terminal_at'),
            all_attempts_replayed=review.get('all_attempts_replayed',False),
            geometry_replayed=review.get('geometry_replayed',False),
            independent_review_sha256=sha(canon({k:v for k,v in review.items() if k!='c2_streaming'})))
        write_packet(physical/'control_result.json',canon(control),65536)
        print('WP5_RETAINED_CONTROL '+canon(control).decode(),flush=True)
        need(not review['accepted_control'] or budget['pending'] is None,'WP5 retained accepted control unsettled budget')
        # A completed independent rejection is a measured result, not a
        # physical admission. Return it to the supervisor without SGD.
        return dict(schema='LF1_RETAINED_GROUPED_WORKER_1',inputs=input_receipts,groups=groups,
            geometry=geometry,recovery=recovery,retained_control=control,optimizer_updates=0,training_rows=0,
            new_resets=0,new_integrations=ops['lane_integrations'],production_sps_measured=False,training_authorized=False)

    def build_c2_scan(timing,*,point_joint_braking=False):
        """Compile lazily after durable scan BEGIN, then reuse the same executable."""
        import time
        candidate_scan=compiled_forward.control_scan(inputs['model'],env._lf0_physical_sample,
            contact_sample,geometry_oracle(device=True),projected.__globals__['smooth'].math.normalize,
            capture=True,point_joint_braking=point_joint_braking)
        executable=None
        def execute(state,requested,start_index,*extra):
            nonlocal executable
            began=time.monotonic_ns()
            built=0
            start_index=jp.asarray(start_index,dtype=jp.int32)
            if executable is None:
                executable=candidate_scan.lower(state,requested,start_index,*extra).compile()
                built=time.monotonic_ns()-began
            started=time.monotonic_ns()
            result=jax.block_until_ready(executable(state,requested,start_index,*extra))
            timing.append(dict(start=int(start_index),compile_ns=built,
                               execute_ns=time.monotonic_ns()-started))
            return result
        return execute

    def retained_c2_control(capture,plan_sha256,limits):
        """One actual retained control; never returns a successor or a PPO row."""
        import time
        from .lf1_p1_chain import read_wp5_packet
        from .lf1_r4_solver_exit_witness import read_wp4_target,read_wp2_operations,reconcile_wp2_packet
        from .lf1_r4_diagnostic_binding import canon,sha
        ctx=wp5_c2_physical_live(out=capture.out,plan_sha256=plan_sha256)
        plan=ctx['claim']['plan'];slot=ctx['slot']
        scan=plan['schema']==WP5_C2_SCAN_PHYSICAL_SCOPE
        input_start=time.monotonic_ns()
        need(capture.out.name=='shard_000' and capture.external and capture.c2_segmented and
             search_rule==WP5_R5_SEARCH_RULE and jax.default_backend()=='gpu',
             'WP5 C2 retained physical-only scope')
        with jax.experimental.disable_x64():
            template=api['mjx'].make_data(env.mjx_model)
        template=wp2_prepare_carry(jax,jp,np,template,research_carry='M1')
        full_data=jax.tree_util.tree_map(lambda x:jp.broadcast_to(x,(WP5_SHARD,)+x.shape),template)
        pre,req,act,proposal=retained_c2_input(full_data,plan if scan else None)
        p=dict(proposal,schema=SCHEMA,reachability_certified=False,runtime_authorized=False)
        q,v=np.asarray(pre.qpos),np.asarray(pre.qvel)
        read_wp4_target(np,inputs['model'],act,req,q,v,p,limits,research_batch=True)
        dynamic=dict(start=dict(qpos=q,qvel=v,qacc_warmstart=np.asarray(pre.qacc_warmstart)),
                     action=act,requested=req,proposal=p)
        input_ready=time.monotonic_ns()
        # Reproducibility must be established on the actual new executable
        # BEFORE the retained control. Separate bounded no-Euler diagnostic.
        from .lf1_p1_transaction import _exclusive_directory
        from .lf1_p1_chain import write_packet
        from .fullstate import leaf_packet
        from .lf1_r4_solver_exit_witness import read_wp5_c2_compiled_repro
        c2_coupled=plan['interior_projection']=='C2_COUPLED_CONTACT_TANGENT'
        need(compiled_forward is not None and not compiled_forward.cache,
             'WP5 C2 compiled diagnostic requires unused provider')
        repro=_exclusive_directory(slot/'compiled_repro')
        cap=plan['compiled_repro_packet_cap']
        initial=pre.replace(ctrl=jp.asarray(proposal['applied']))
        completed_lanes=0
        for width in plan['compiled_repro_widths']:
            ids=list(range(WP5_SHARD)) if width==WP5_SHARD else sorted(plan['compiled_repro_lane_order'][:width])
            part=initial if width==WP5_SHARD else wp5_correction_lanes(jax,jp,initial,jp.asarray(ids,jp.int32),width=WP5_SHARD)
            inp=write_packet(repro/('input_%02d.leaf'%width),leaf_packet(jax,np,dict(state=part),cap),cap)
            first=None
            for rep in range(2):
                wp5_c2_physical_live(out=capture.out,plan_sha256=plan_sha256)
                need(completed_lanes+width<=plan['max_repro_lane_forwards'],'WP5 C2 diagnostic forward cap')
                stem='w%02d_r%d'%(width,rep)
                begin=dict(plan_sha256=plan_sha256,width=width,repeat=rep,lane_ids=ids,input=inp)
                write_packet(repro/(stem+'.begin.json'),canon(begin),4096)
                (solved,ex,meta,h),profile=compiled_forward(part)
                raw=leaf_packet(jax,np,dict(data=solved,exit=ex,metadata=meta,history=h),cap)
                result=write_packet(repro/(stem+'.leaf'),raw,cap)
                attempts=int(jp.sum(h['attempts']));trials=int(jp.sum(h['history']['count']))
                need(0<=attempts<=12*width and 0<=trials<=6*attempts,'WP5 C2 diagnostic solver budget')
                write_packet(repro/(stem+'.end.json'),canon(dict(begin=begin,output=result,
                    profile=profile,attempts=attempts,positive_trials=trials)),4096)
                completed_lanes+=width
                if rep==0:first=raw
                else:
                    # Byte equality, not approximate cost agreement. The
                    # cold reader reports differences from the durable packets.
                    need(first==raw,'WP5 C2 same-executable repeat STOP width='+str(width))
                del solved,ex,meta,h,raw
            del first,part
        parity=read_wp5_c2_compiled_repro(slot,plan,plan_sha256)
        write_packet(slot/'compiled_repro.review.json',canon(parity),16777216)
        need(parity.get('admission_pass',parity['exact']) is True and completed_lanes==plan['max_repro_lane_forwards'] and
             len(compiled_forward.cache)==6,'WP5 C2 live cross-width admission STOP')
        capture('physical_pre',0,dict(state=pre,action=act,requested=req,proposal=proposal))
        journal=capture.operation_journal(0,plan_sha256,WP5_SHARD,c2_held=True,scan_held=scan)
        scan_timing=[]
        execute_scan=build_c2_scan(scan_timing) if scan else None
        start=time.monotonic_ns()
        views,packet=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
            env._lf0_physical_sample,contact_sample,model,pre,jp.asarray(proposal['applied']),
            research_carry='M1',research_batch=True,strict_physical=True,operation=journal,
            horizon=10,viability_model=inputs['model'],requested_target=req,full_control=True,
            terminal_views=True,c2_held=True,c2_compact_capture=True,
            c2_geometry=geometry_producer,c2_profile=geometry_profile,compiled_forward=compiled_forward,
            c2_coupled=c2_coupled,held_scan=execute_scan,
            scan_point_recheck=scan and plan.get('scan_point_rule')=='HOST_POINT_RECHECK_V1')
        jax.block_until_ready((views,packet))
        captured=time.monotonic_ns()
        capture('physical_packet',0,packet)
        persisted=time.monotonic_ns()
        ops=read_wp2_operations(capture.out/'control_00.operations',plan_sha256,0,
                                full_control=True,wp5_lanes=WP5_SHARD,c2_held=True,scan_held=scan)
        payload=read_wp5_packet(capture.out/'physical_packet_00.leaf',
                                capture.receipts['physical_packet_00.leaf'],capture.cap)
        review=reconcile_wp2_packet(payload,ops,inputs,limits,evidence['setup'],0,
            full_control=True,wp4_dynamic=dynamic,wp5_batch=True,search_rule=search_rule,
            c2_held=True,segment_context=(capture.out,0,capture.receipts),geometry_reference=geometry_reader,
            interior_projection=not c2_coupled,coupled_projection=c2_coupled)
        # Historical cross-run FAIL is immutable. This new qualification
        # uses the separately budgeted live same-executable and cross-width
        # comparison on identical input; never equates the old failure to PASS.
        return dict(accepted_control=review['accepted_control'],stage=int(packet['stage']),
            compiled_repro=dict(exact=parity['exact'],same_executable_exact=parity['same_executable_exact'],
                cross_width_exact=parity['cross_width_exact'],completed_lane_forwards=parity['completed_lane_forwards'],
                **(dict(cross_width_rule=parity['cross_width_rule'],cross_width_equivalent=parity['cross_width_equivalent'],
                        admission_pass=parity['admission_pass']) if 'cross_width_rule' in parity else {})),
            all_attempts_replayed=review.get('all_attempts_replayed',False),
            correction_lane_forwards=review['correction_lane_forwards'],
            geometry_replayed=review.get('geometry_replayed',False),
            geometry_attempts_verified=review.get('geometry_attempts_verified'),
            last_geometry_risk_lanes=review.get('last_geometry_risk_lanes'),
            streaming=review.get('c2_streaming'),
            review_sha256=sha(canon({k:v for k,v in review.items() if k!='c2_streaming'} if scan else review)),
            operations=ops,dispatch_ns=captured-start,persist_ns=persisted-captured,
            independent_replay_ns=time.monotonic_ns()-persisted,
            root_receipt=capture.receipts['physical_packet_00.leaf'],retained_training_rows=0,
            **(dict(scan_timing=scan_timing,retained_input_ns=input_ready-input_start,
                    repro_and_pre_journal_ns=start-input_ready) if scan else {}))

    def wp5_abstract_interface(projected_source,prepared,limits,network,*,full_training=False,c2_held=False,
                               c2_retained=None,c2_probe_out=None):
        """One CPU-only trace of reset, M1 batch, delivery and learner ABI.

        The temporary pure reset callback is local to eval_shape; neither
        the environment nor a runnable kernel is returned. No runtime grant.
        """
        import os
        from .lf1_r4_solver_exit_witness import WP3_TARGET_HEX
        from .lf1_p1_transaction import wp5_learner_abstract,wp5_learner_probe
        need(research_cap==12 and (adaptive or search_rule==WP5_R5_SEARCH_RULE) and jax.config.x64_enabled and
             os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
             'LF0_NATIVE_ROLE' not in os.environ and jax.default_backend()=='cpu',
             'WP5 CPU-only abstract interface')
        with jax.experimental.disable_x64():
            template=api['mjx'].make_data(env.mjx_model)
        need(type(full_training) is bool and (not full_training or search_rule==WP5_R5_SEARCH_RULE),
             'WP5 R5 full training trace scope')
        need(type(c2_held) is bool and (not c2_held or full_training) and
             (c2_retained is not None)==(c2_probe_out is not None)==c2_held,
             'WP5 C2 actual lowering/probe scope')
        if search_rule is None or full_training:
            target=np.tile(np.frombuffer(bytes.fromhex(WP3_TARGET_HEX),dtype=np.float32),(WP5_SHARD,1))
            physics=archived_interface(template,research_carry='M1',candidate_target=target,
                                      full_control=True,full_control_batch=True)
            need(physics['fixed_schema'],'WP5 abstract full-control batch Data')
        fresh=wp2_prepare_carry(jax,jp,np,template,research_carry='M1')
        def held(*args,**kwargs):raise ValueError('WP5 abstract numerical dispatch prohibited')
        candidate,factory=bind_dynamic_environment(projected_source,prepared,limits,canonical_reset=held)
        init,collect=factory(jax,jp,api['types'],candidate,lanes=WP5_SHARD,unroll=32,
            offset=8192-WP5_SHARD,canonical_control=held,physical_accept=held,physical_finalize=held,
            operation=held,limits=limits,qualification_only=True,**(dict(c2_held=True) if c2_held else {}))
        need(callable(init) and callable(collect),'WP5 production collector construction')
        def strip(state):
            info=dict(state.info);wide=info.pop('lf0_wp4_learner_boundary')
            return state.replace(info=info),wide
        keys=jax.ShapeDtypeStruct((WP5_SHARD,2),jp.uint32)
        _,deliver,prepare,finish=candidate._wp5_kernels
        # Pure scheduler parity, not an environment reset or native dispatch.
        # Compare exact leaves against the original FP32 scheduler under the
        # actual pinned JAX version, including the refresh/closed branches.
        with jax.experimental.disable_x64():
            old_assign,old_advance=nb.command_hooks(jax,jp,nb.cells(env.lf0_stage,env.lf0_tier),
                                                  nb.transition_cases(env.lf0_stage,env.lf0_tier))
            probe_keys=jax.random.split(jax.random.PRNGKey(3128693107),WP5_SHARD)
            old_state,old_command=jax.device_get(jax.jit(jax.vmap(old_assign))(probe_keys))
            def advance_probe(advance,state,cmd):
                ticks=jp.asarray([0,99,100,299,300,499,499,1],dtype=jp.int32)
                state=dict(state,tick=jp.resize(ticks,(WP5_SHARD,)))
                closed=jp.arange(WP5_SHARD,dtype=jp.int32)%8==6
                return jax.jit(jax.vmap(advance))(dict(lf0_assignment=state,command=cmd),closed)
            old_next=jax.device_get(advance_probe(old_advance,old_state,old_command))
        typed_state,typed_command=jax.device_get(jax.jit(jax.vmap(candidate.lf0_assign))(probe_keys))
        typed_next=jax.device_get(advance_probe(candidate.lf0_advance,typed_state,typed_command))
        expected,expected_tree=jax.tree_util.tree_flatten((old_state,old_command,old_next))
        actual,actual_tree=jax.tree_util.tree_flatten((typed_state,typed_command,typed_next))
        need(expected_tree==actual_tree and all(x.dtype==y.dtype and x.shape==y.shape and
             x.tobytes()==y.tobytes() for x,y in zip(expected,actual)),'WP5 exact FP32 scheduler parity')
        # eval_shape alone missed the actual first-reset lowering failure.
        # Lower the actual shared kernels (no compiled execution or dispatch).
        prepare.lower(keys)
        sample=jax.eval_shape(prepare,keys)
        q,v=sample[:2]
        need(q.shape==(WP5_SHARD,36) and v.shape==(WP5_SHARD,35) and
             q.dtype==v.dtype==jp.float32,'WP5 projected reset inputs')
        def evaluate_reset(q,v):
            return projected(model,fresh.replace(qpos=q,qvel=v,ctrl=q[7:]))[0]
        evaluated=jax.eval_shape(jax.vmap(evaluate_reset),q,v)
        finish.lower(keys,evaluated,sample)
        reset,reset_wide=strip(jax.eval_shape(finish,keys,evaluated,sample))
        if search_rule is not None:
            # Lower actual private forward with same-solve witness. No dispatch.
            import time
            start=time.monotonic()
            full=lambda q,v:projected(model,fresh.replace(qpos=q,qvel=v,ctrl=q[7:]))
            lowered=jax.jit(jax.vmap(full)).lower(q,v)
            lower_seconds=time.monotonic()-start
            pairs,structure=jax.tree_util.tree_flatten_with_path(reset.data)
            need(len(pairs)==122 and structure==jax.tree_util.tree_structure(evaluated)
                 and all(x.shape==y.shape and x.dtype==y.dtype for x,y in zip(
                     jax.tree_util.tree_leaves(reset.data),jax.tree_util.tree_leaves(evaluated))),
                 'WP5 R5 actual reset schema')
            need(all(reset.obs[k].shape==(WP5_SHARD,n) and reset.obs[k].dtype==jp.float32
                     for k,n in (('state',103),('privileged_state',216))),
                 'WP5 R5 reset learner observation schema')
            r5_report=dict(search_rule=search_rule,shard_lanes=WP5_SHARD,data_leaves=len(pairs),
                data_schema_sha256=b.sha(b.canon([(jax.tree_util.keystr(k),list(v.shape),str(v.dtype))
                                                 for k,v in pairs])),
                scheduler_fp32_parity=True,prepare_lowered=True,forward_lowered=lowered is not None,
                finish_lowered=True,forward_lower_seconds=lower_seconds,
                actual_reset_calls=0,actual_forward_calls=0,actual_integrations=0,
                actual_optimizer_updates=0,resource_qualified=False,runtime_authorized=False,
                scientific_acceptance=False)
            if not full_training:return r5_report
        c2_report=None
        if c2_held:
            # Actual G1 selective kernel lowering only, on canonical 122-leaf
            # Data. The producer and this trace share gather/scatter code.
            from .lf1_r4_r3_held import pack_exit
            import time
            full_data=reset.data
            def evaluate_lanes(data):
                d,ex,meta,h=jax.vmap(lambda x:projected(model,x))(data)
                return d,dict(exit=pack_exit(jp,ex),metadata=meta,history=h)
            previous=jax.eval_shape(evaluate_lanes,full_data)
            # Lower the exact separate device Euler stage with the production
            # solved Data ABI, using the same provider as the actual worker.
            # No forward, integration, or geometry dispatch in these traces.
            native=_WP5CompiledForward(jax,model,projected,euler=forward.euler)
            solved=previous[0]
            wide=solved.replace(qpos=jax.ShapeDtypeStruct(solved.qpos.shape,jp.float64),
                                qvel=jax.ShapeDtypeStruct(solved.qvel.shape,jp.float64))
            native.integrate.lower(wide)
            post=jax.eval_shape(native.integrate,wide)
            need(post.qpos.dtype==post.qvel.dtype==jp.float64 and
                 jax.tree_util.tree_structure(post)==jax.tree_util.tree_structure(wide),
                 'WP5 native Euler abstract carry')
            # Bind the R15 pure FK kernel, not the host MuJoCo coordinator.
            # A held FP64 pose trace is not actual geometry parity or admission.
            device_geometry=geometry_oracle(device=True)
            pose_shape=jax.ShapeDtypeStruct((WP5_SHARD,36),jp.float64)
            device_geometry.lower(pose_shape)
            gap_shape=jax.eval_shape(device_geometry,pose_shape)
            need(gap_shape.shape==(WP5_SHARD,3) and gap_shape.dtype==jp.float64,
                 'WP5 device geometry abstract gap schema')
            normalize=projected.__globals__['smooth'].math.normalize
            scan=native.control_scan(inputs['model'],env._lf0_physical_sample,
                                     contact_sample,device_geometry,normalize,capture=True)
            started=time.monotonic_ns()
            lowered_scan=scan.lower(full_data,jax.ShapeDtypeStruct((WP5_SHARD,29),jp.float32),
                                    jax.ShapeDtypeStruct((),jp.int32))
            need('stablehlo.while' in str(lowered_scan.compiler_ir(dialect='stablehlo')),
                 'WP5 M1 guarded scan lowering')
            scan_report=dict(**WP5_M1_SCAN_CONTRACT,lower_ns=time.monotonic_ns()-started,
                actual_integrations=0,actual_forward_calls=0,physical_pass=False,
                runtime_authorized=False,resource_qualified=False)
            scan_shapes=lowered_scan.out_info
            scan_bytes=sum(int(np.prod(x.shape))*np.dtype(x.dtype).itemsize
                           for x in jax.tree_util.tree_leaves(scan_shapes))
            resume_report=dict(suffix_start_dtype='int32',witness_output_bytes=scan_bytes,
                               scan_dispatches=0,physical_pass=False,runtime_authorized=False)
            print('LF1_NATIVE_STAGES_LOWERED Euler=1 Geometry=1 FullScan=1 PhysicalPass=0',flush=True)
            def correction(pre,old,ids,targets):
                sub=wp5_correction_lanes(jax,jp,pre,ids,width=WP5_SHARD)
                result=evaluate_lanes(sub.replace(ctrl=targets))
                return wp5_correction_lanes(jax,jp,old,ids,width=WP5_SHARD,replacement=result)
            lowers=[]
            # Cover all legal compact widths, not just a representative size.
            kernel=jax.jit(correction)
            for count in range(1,WP5_SHARD+1):
                ids=jax.ShapeDtypeStruct((count,),jp.int32)
                targets=jax.ShapeDtypeStruct((count,29),jp.float32)
                start=time.monotonic_ns()
                lowered=kernel.lower(full_data,previous,ids,targets)
                ns=time.monotonic_ns()-start
                got=jax.eval_shape(correction,full_data,previous,ids,targets)
                need(jax.tree_util.tree_structure(got)==jax.tree_util.tree_structure(previous) and
                     all(x.shape==y.shape and x.dtype==y.dtype and x.weak_type==y.weak_type for x,y in zip(
                         jax.tree_util.tree_leaves(got),jax.tree_util.tree_leaves(previous))),
                     'WP5 C2 canonical selective result ABI')
                need(lowered is not None and ns>0,'WP5 C2 actual selective lowering')
                lowers.append(dict(width=count,lower_ns=ns))
            c2_report=dict(rule='EXACT_LANE_GATHER_SCATTER_V1',data_leaves=len(jax.tree_util.tree_leaves(full_data)),
                widths=lowers,actual_forward_calls=0,actual_integrations=0,actual_optimizer_updates=0,
                device_scan=scan_report,device_scan_resume=resume_report,
                resource_qualified=False,runtime_authorized=False)
            # A distinct bounded CPU measurement: exactly one initial forward,
            # one compact same-prestate retry and one full-width comparator.
            # No reset, Euler, policy draw, gradient or training dispatch.
            # The historical R5 native STOP state is read only by exact pin.
            from .lf1_p1_chain import read_wp5_packet,write_packet
            from .fullstate import decode_leaf_packet,leaf_packet
            from .lf1_r4_solver_exit_witness import read_one_step_viability,read_wp4_target,read_wp2_solve,read_wp2_physical
            from pathlib import Path
            retained_plan=c2_retained['plan_sha256']
            need(retained_plan=='2b01850bd84a87cacc8981b0088440fb14c1f9dccd6d4675bc8379325a566bec' and
                 c2_retained['original_stop_reproduced'] is True,'WP5 C2 retained source identity')
            pin=c2_retained['receipts']['physical_pre_00.leaf']
            need(pin==dict(bytes=1622181,sha256='967ea5c7605322163f5ceef2ae4b6ce885a117b3188fb9fe2131baf47600281d'),
                 'WP5 C2 retained prestate pin')
            pre,req,act,proposal=retained_c2_input(full_data)
            q,v=np.asarray(pre.qpos),np.asarray(pre.qvel)
            p=dict(proposal,schema=SCHEMA,reachability_certified=False,runtime_authorized=False)
            read_wp4_target(np,inputs['model'],act,req,q,v,p,limits,research_batch=True)
            initial_target=proposal['applied']
            forward_probe=jax.jit(evaluate_lanes)
            def timed(compiled,*args):
                start=time.monotonic_ns()
                executable=compiled.lower(*args).compile()
                compile_ns=time.monotonic_ns()-start
                start=time.monotonic_ns()
                result=jax.block_until_ready(executable(*args))
                return result,dict(compile_ns=compile_ns,execute_ns=time.monotonic_ns()-start),executable
            baseline,t0,full_executable=timed(forward_probe,pre.replace(ctrl=jp.asarray(initial_target)))
            d0,_=baseline
            gate=one_step_viability(np,inputs['model'],req,np.asarray(d0.ctrl),
                np.asarray(d0.qpos)[...,7:],np.asarray(d0.qvel)[...,6:],np.asarray(d0.qacc)[...,6:],
                research_carry='M1',research_batch=True)
            checked=read_one_step_viability(inputs['model'],req,np.asarray(d0.ctrl),q[...,7:],v[...,6:],
                np.asarray(d0.qacc)[...,6:],gate,research_carry='M1',research_batch=True)
            failed=[i for i,r in enumerate(checked['rows']) if not r['applied_in_conditional_interval']]
            ids=failed if failed else [0]
            targets=initial_target.copy()
            if failed:targets[ids]=gate['projection']['applied'][ids]
            ix=jp.asarray(ids,jp.int32)
            merged,t1,_=timed(kernel,pre,baseline,ix,jp.asarray(targets[ids]))
            # Same signature and original pre-state: reuse the compiled full-width
            # comparator, rather than charging a redundant compiler invocation.
            start=time.monotonic_ns()
            comparison=jax.block_until_ready(full_executable(pre.replace(ctrl=jp.asarray(targets))))
            t2=dict(compile_ns=0,execute_ns=time.monotonic_ns()-start)
            inactive=[i for i in range(WP5_SHARD) if i not in ids]
            def exact_rows(a,z,rows):
                ap,at=jax.tree_util.tree_flatten(a);zp,zt=jax.tree_util.tree_flatten(z)
                return at==zt and all(np.asarray(x).dtype==np.asarray(y).dtype and
                    np.asarray(x)[rows].tobytes()==np.asarray(y)[rows].tobytes() for x,y in zip(ap,zp))
            parity=exact_rows(merged,comparison,ids)
            preserved=exact_rows(merged,baseline,inactive)
            def observation(result):
                d,solver_packet=result
                data={jax.tree_util.keystr(k):x for k,x in jax.tree_util.tree_flatten_with_path(d)[0]}
                keys=('qacc','qacc_smooth','qfrc_smooth','qfrc_constraint','efc_force','efc_J','efc_aref',
                      'ctrl','qfrc_actuator','actuator_force','efc_type','time')
                return dict(data=data,solver=solver_packet,mass=jax.vmap(lambda x:support.full_m(model,x))(d),
                    trace={k:getattr(d,k) for k in keys},physical=jax.vmap(env._lf0_physical_sample)(d),
                    contact=jax.vmap(contact_sample)(d))
            packet=dict(lane_ids=np.asarray(ids,np.int32),failed_ids=np.asarray(failed,np.int32),
                baseline=observation(baseline),merged=observation(merged),comparison=observation(comparison),
                input_warmstart=np.asarray(pre.qacc_warmstart),initial_target=initial_target,corrected_target=targets)
            # Evaluate native FK and geometry acceptance arithmetic on the
            # two already-solved actual retained G1 inputs. No extra forward,
            # Euler integration, reset or policy draw. CPU MuJoCo FK remains
            # the independent model reference; do not assume bitwise parity
            # between CPU and the FP32 model copied into MJX.
            cpu_geometry=geometry_oracle()
            device_screen=geometry_oracle(device=True,screen=True)
            clearance=float(inputs['model']['reset_geometry']['collision_pose']['clearance'])
            need(clearance==1e-6,'WP5 native FK frozen clearance')
            dt=float(np.float32(inputs['model']['timestep']))
            fk_packet={};fk_timings=[];fk_report=[];fk_executable=None
            for name,result in (('baseline',baseline),('comparison',comparison)):
                d=result[0]
                current=np.asarray(d.qpos).astype(np.float64)
                wide=current.copy()
                wide[:,7:]+=dt*(np.asarray(d.qvel)[:,6:].astype(np.float64)+dt*np.asarray(d.qacc)[:,6:])
                rounded=wide.astype(np.float32).astype(np.float64)
                poses=(current,wide,rounded)
                began=time.monotonic_ns()
                g0,gw,gr=(cpu_geometry(x) for x in poses)
                g1=np.minimum(gw,gr)
                forecast=g1+4*np.minimum(g1-g0,0.)
                cpu_result=dict(current_gap=g0,wide_gap=gw,carry_gap=gr,forecast_gap=forecast,
                    lane_feasible=np.all(np.minimum(np.minimum(g0,g1),forecast)>=clearance,axis=1))
                cpu_ns=time.monotonic_ns()-began
                args=tuple(jp.asarray(x) for x in poses)
                if fk_executable is None:
                    device_result,timing,fk_executable=timed(device_screen,*args)
                else:
                    began=time.monotonic_ns()
                    device_result=jax.block_until_ready(fk_executable(*args))
                    timing=dict(compile_ns=0,execute_ns=time.monotonic_ns()-began)
                device_result={k:np.asarray(v) for k,v in device_result.items()}
                fields=('current_gap','wide_gap','carry_gap','forecast_gap')
                need(all(cpu_result[k].shape==device_result[k].shape==(WP5_SHARD,3) and
                    cpu_result[k].dtype==device_result[k].dtype==np.float64 and
                    np.isfinite(cpu_result[k]).all() and np.isfinite(device_result[k]).all() for k in fields)
                    and device_result['lane_feasible'].shape==(WP5_SHARD,) and
                    device_result['lane_feasible'].dtype==np.bool_,'WP5 actual native FK schema')
                fk_packet[name]=dict(poses=dict(current=current,wide=wide,rounded=rounded),
                                     cpu=cpu_result,device=device_result)
                fk_report.append(dict(source=name,
                    max_gap_error_m={k:float(np.max(np.abs(cpu_result[k]-device_result[k]))) for k in fields},
                    pair_disposition_match=all(np.array_equal(cpu_result[k]>=clearance,
                        device_result[k]>=clearance) for k in fields),
                    lane_disposition_match=bool(np.array_equal(cpu_result['lane_feasible'],
                        device_result['lane_feasible']))))
                fk_timings.append(dict(source=name,cpu_ns=cpu_ns,**timing))
            packet['native_fk_screen']=fk_packet
            # Exercise the exact storage delta on the actual canonical
            # rejected/accepted observation pair, not synthetic zeros.
            from .lf1_p1_transaction import wp5_c2_compact_observation
            def wire_observation(ob):
                return dict({k:ob[k] for k in ('solver','mass','trace','physical','contact')},
                    qpos=ob['data']['.qpos'],qvel=ob['data']['.qvel'],raw_mass=ob['data']['.qM'])
            dense=wire_observation(packet['baseline'])
            anchor=wire_observation(packet['merged'])
            start=time.monotonic_ns()
            packet['compact_baseline']=wp5_c2_compact_observation(np,dense,anchor)
            compact_encode_ns=time.monotonic_ns()-start
            def payload_size(tree):
                return sum(payload_size(v) for v in tree.values()) if type(tree) is dict else np.asarray(tree).nbytes
            compact_payload_bytes=payload_size(packet['compact_baseline'])
            dense_payload_bytes=payload_size(dense)
            start=time.monotonic_ns()
            raw_probe=leaf_packet(jax,np,packet,268435456)
            receipt=write_packet(Path(c2_probe_out)/'c2_retained_forward.leaf',raw_probe,268435456)
            from .lf1_p1_chain import read_packet
            saved=read_packet(Path(c2_probe_out)/'c2_retained_forward.leaf',receipt,268435456)
            need(saved==raw_probe,'WP5 C2 actual probe durable byte identity')
            io_ns=time.monotonic_ns()-start
            # Independent numerical and force/contact replay uses the saved
            # arrays, not a new forward or the producer's success flags.
            from .lf1_r4_solver_exit_witness import wp4_dictionary
            _,flat=decode_leaf_packet(np,saved)
            start=time.monotonic_ns()
            rows=[];reader_timings=[]
            for name,chosen in (('baseline',list(range(WP5_SHARD))),('merged',ids),('comparison',list(range(WP5_SHARD)))):
                group_start=time.monotonic_ns()
                ob=wp4_dictionary(flat,"['"+name+"']")
                def pick(x,which):
                    if type(x) is dict:return {k:pick(y,which) for k,y in x.items()}
                    return np.asarray(x[which])
                selected=pick(ob,chosen)
                physical=read_wp2_physical(selected['physical'],selected['contact'],selected['data']['.qpos'],
                    selected['data']['.qvel'],selected['trace'],inputs['model'],limits,evidence['setup']['layout'])
                need(len(physical)==len(chosen),'WP5 C2 actual physical lane inventory')
                for j,lane in enumerate(chosen):
                    a=pick(ob,lane)
                    s=read_wp2_solve(a['solver'],a['mass'],a['trace'],research_cap=12,research_wide=True,
                                     vectorized=True,search_rule=WP5_R5_SEARCH_RULE)
                    f=physical[j]
                    numerical=all(s.get(k) is True for k in ('measurement_valid','decision_agreement',
                        'frozen_gradient_comparison','frozen_returned_balance_comparison')) and all(
                        z<=limits['force_abs'] for z in s['boundary_residual_max'].values())
                    safe=f['contact_measurement_valid'] is True and f['strict_contact_screen'] is True and all(
                        z==0 for z in f['range_excess_max'].values()) and f['range_error_max']<=limits['range_abs'] and f['force_error_max']<=limits['force_abs']
                    need(np.asarray(a['solver']['exit']['warm_input']).tobytes()==np.asarray(pre.qacc_warmstart[lane]).tobytes(),
                         'WP5 C2 actual solver warmstart identity')
                    rows.append(dict(source=name,lane=lane,attempts=s['attempts'],positive_trials=s['positive_trials'],
                                     numerical=bool(numerical),instantaneous_physical=bool(safe)))
                reader_timings.append(dict(source=name,lanes=len(chosen),elapsed_ns=time.monotonic_ns()-group_start))
            reader_ns=time.monotonic_ns()-start
            c2_report['retained_actual_probe']=dict(schema='WP5_C2_RETAINED_CPU_FORWARD_1',
                input_receipt=pin,packet=receipt,selected_lane_ids=ids,failed_lane_ids=failed,
                exact_selected_parity=bool(parity),exact_inactive_preserved=bool(preserved),
                rows=rows,timings=[t0,t1,t2],reader_timings=reader_timings,durable_io_ns=io_ns,independent_reader_ns=reader_ns,
                compact_encode_ns=compact_encode_ns,compact_payload_bytes=compact_payload_bytes,dense_payload_bytes=dense_payload_bytes,
                native_fk_screen=dict(schema='LF1_ACTUAL_RETAINED_CPU_FK_SCREEN_1',
                    rows=fk_report,timings=fk_timings,poses=6*WP5_SHARD,additional_forwards=0,
                    actual_integrations=0,device_runtime_qualified=False),
                correction_exercised=bool(failed and len(ids)<WP5_SHARD and targets.tobytes()!=initial_target.tobytes()),
                actual_solver_attempts=sum(r['attempts'] for r in rows),actual_positive_trials=sum(r['positive_trials'] for r in rows),
                actual_host_forwards=3,actual_lane_forwards=2*WP5_SHARD+len(ids),
                actual_integrations=0,actual_policy_draws=0,actual_optimizer_updates=0,
                resource_qualified=False,runtime_authorized=False)
        def delivery(state,action):
            requested=jax.vmap(candidate.lf0_target)(action)[0]
            # Only shape fixtures for already evaluated Data/substep inputs.
            # No fabricated physical PASS, no numeric observation or reward.
            sub=dict(state.info['lf0_substeps'])
            sub['trace']=jax.tree_util.tree_map(lambda x:jp.swapaxes(x,0,1),sub['trace'])
            terminal,valid=wp5_terminal_delivery(jax,jp,candidate,state,action,requested,
                dict(raw=state.data,evaluated=state.data),sub)
            terminal,wide=strip(terminal)
            return terminal,wide,valid
        action_shape=jax.ShapeDtypeStruct((WP5_SHARD,29),jp.float32)
        def delivery_inputs(state):
            sub=dict(state.info['lf0_substeps'])
            sub['trace']=jax.tree_util.tree_map(lambda x:jp.swapaxes(x,0,1),sub['trace'])
            return sub
        sub_shape=jax.eval_shape(delivery_inputs,reset)
        deliver.lower(reset,action_shape,action_shape,dict(raw=reset.data,evaluated=reset.data),sub_shape)
        terminal,terminal_wide,valid=jax.eval_shape(delivery,reset,action_shape)
        def schema(tree):
            pairs,structure=jax.tree_util.tree_flatten_with_path(tree)
            return structure,{jax.tree_util.keystr(p):(x.shape,x.dtype) for p,x in pairs}
        need(schema(reset)==schema(terminal) and len(schema(reset.data)[1])==122 and
             valid.shape==(WP5_SHARD,) and valid.dtype==jp.bool_,'WP5 reset/terminal exact abstract lifecycle ABI')
        need(all(reset.obs[k].shape==(WP5_SHARD,n) and reset.obs[k].dtype==jp.float32
                 for k,n in (('state',103),('privileged_state',216))),
             'WP5 abstract reset learner observations')
        # Compare actual M1 substep sample paths with the projected carry.
        # A terminal built solely from the reset placeholders cannot prove this.
        packet=physics['interfaces']['batch']
        if c2_held:
            # Conservative dense-wire ceiling, including the raw mass missing
            # from endpoint observations, all 50 gates/IDs and STOP evidence.
            # The actual packet writer still enforces the unchanged byte cap.
            endpoint_schema=packet['abstract_capture_schema']['endpoint']
            def size_field(path,shape,dtype):
                return int(np.prod(shape))*np.dtype(dtype).itemsize+8*(len(path)+128)+512
            rejected=sum(size_field(path,s[0],s[1]) for path,s in endpoint_schema.items())
            raw_mass=next(s for path,s in endpoint_schema.items() if path=="['mass']")
            rejected+=size_field('raw_mass',raw_mass[0],raw_mass[1])
            # projection: four FP32, two FP64, four bool fields; gate adds
            # one FP32 applied, ten FP64 envelopes, bool per lane + scalar.
            shape=(WP5_SHARD,29)
            projection_bytes=sum(size_field('projection',shape,d) for d in
                (np.float32,)*4+(np.float64,)*2+(np.bool_,)*4)
            gate_bytes=projection_bytes+sum(size_field('gate',shape,d) for d in
                (np.float32,)+(np.float64,)*10)+size_field('lane_feasible',(WP5_SHARD,),np.bool_)+size_field('flag',(),np.bool_)
            attempt_bytes=gate_bytes+size_field('input_warmstart',(WP5_SHARD,35),np.float64)+size_field('lane_ids',(WP5_SHARD,),np.int32)+size_field('source',(),np.int32)
            # A late STOP may retain its last complete evaluated observation
            # in addition to 40 rejected solves; include that extra frame.
            bound=packet['conservative_packet_bound_bytes']+41*rejected+50*attempt_bytes+10*projection_bytes+4096
            c2_report.update(dense_packet_bound_bytes=bound,baseline_packet_bound_bytes=packet['conservative_packet_bound_bytes'],
                rejected_frame_bound_bytes=rejected,attempt_metadata_bound_bytes=attempt_bytes,
                point_projection_bound_bytes=projection_bytes,packet_cap_bytes=wp5_contract()['packet_cap'],
                packet_bound_within_cap=bound<=wp5_contract()['packet_cap'])
        rows=packet['abstract_capture_schema']['substep']
        start="['physics']['physical']"
        source={k[len(start):]:(tuple(v[0]),v[1]) for k,v in rows.items() if k.startswith(start)}
        trace=terminal.info['lf0_substeps']['trace']
        need(source=={"["+repr(k)+"]":((WP5_SHARD,)+v.shape[2:],str(v.dtype)) for k,v in trace.items()}
             and all(v.shape[:2]==(WP5_SHARD,10) for v in trace.values()),'WP5 physical substep ABI')
        pairs,structure=jax.tree_util.tree_flatten_with_path(reset.data)
        need(schema(reset.data)==schema(evaluated)==schema(jax.tree_util.tree_map(
             lambda x:jax.ShapeDtypeStruct((WP5_SHARD,)+x.shape,x.dtype),fresh)),
             'WP5 reset carry M1 identity')
        data_digest=b.sha(b.canon([(jax.tree_util.keystr(k),list(v.shape),str(v.dtype))
                                   for k,v in pairs]))
        # Trace the same scatter as natural reset, including the sparse case.
        def splice(state,keys,ids):
            batch_keys=jax.vmap(jax.random.split)(keys[ids])
            args=prepare(batch_keys[:,1])
            data=jax.vmap(evaluate_reset)(*args[:2])
            new,_=strip(finish(batch_keys[:,1],data,args))
            closed=jp.zeros((WP5_SHARD,),jp.bool_).at[ids].set(True)
            return candidate._wp5_merge(state,keys,jp.zeros((WP5_SHARD,),jp.int32),
                                         closed,ids,batch_keys,new)
        fresh_sizes=[1,WP5_SHARD//2,WP5_SHARD]
        for count in fresh_sizes:
            if count!=WP5_SHARD:
                sparse_keys=jax.ShapeDtypeStruct((count,2),jp.uint32)
                prepare.lower(sparse_keys)
                sparse_sample=jax.eval_shape(prepare,sparse_keys)
                sparse_data=jax.eval_shape(jax.vmap(evaluate_reset),*sparse_sample[:2])
                finish.lower(sparse_keys,sparse_data,sparse_sample)
            merged,ks,ep=jax.eval_shape(splice,terminal,keys,jax.ShapeDtypeStruct((count,),jp.int32))
            need(schema(merged)==schema(reset) and ks==keys and ep.shape==(WP5_SHARD,)
                 and ep.dtype==jp.int32,'WP5 fresh reset scatter schema')
        learning=wp5_learner_abstract(jax,jp,api['optax'],api['stats'],api['losses'],network,
                                     api['types'],api['specs'])
        pilot_learning=wp5_learner_abstract(jax,jp,api['optax'],api['stats'],api['losses'],network,
            api['types'],api['specs'],pilot_held=True) if c2_held else None
        learner_probe=wp5_learner_probe(np,limits)
        per_shard=sum(int(x.size)*np.dtype(x.dtype).itemsize for x in jax.tree_util.tree_leaves(reset))
        # Count bytes before compression. Never credit an assumed ratio.
        contract=wp5_contract()
        complete=packet['complete_packet_fixture_bytes']*contract['control_batches']
        need(packet['conservative_packet_bound_bytes']<=contract['packet_cap'] and
             complete+contract['journal_bytes']<contract['physical_bytes'],'WP5 physical budget floor')
        return dict(fresh_reset_sizes=fresh_sizes,data_schema_sha256=data_digest,
                    scheduler_fp32_parity=True,reset_lowering_sizes=fresh_sizes,terminal_lowering=True,
                    complete_control_packet_bytes=complete,
                    trace_fields=len(source),shard_lanes=WP5_SHARD,shards=8192//WP5_SHARD,collector_constructed=True,
                    carry_array_bytes=per_shard*(8192//WP5_SHARD),physical_packet_bound=packet['conservative_packet_bound_bytes'],
                    physical_complete_fixture_bytes=packet['complete_packet_fixture_bytes'],
                    physics_schema=physics['fixed_schema'],data_leaves=len(schema(reset.data)[1]),reset_terminal_schema=True,vectorized_delivery_schema=True,
                    reset_wide_leaves=len(schema(reset_wide)[1]),terminal_wide_leaves=len(schema(terminal_wide)[1]),
                    **({'r5_reset':r5_report} if full_training else {}),
                    **({'c2_selective_lowering':c2_report,
                        'pilot_learning':pilot_learning,'pilot_contract':wp5_contract(pilot_held=True)}
                        if c2_held else {}),
                    learning=learning,learner_probe=learner_probe,actual_reset_calls=0,actual_forward_calls=0,actual_integrations=0,
                    actual_optimizer_updates=0,actual_reset_distribution_verified=False,
                    resource_qualified=False,runtime_authorized=False,scientific_acceptance=False)
    pilot_scan=[];pilot_scan_timing=[]
    def dynamic_provider(out,plan_sha256,limits,*,wp5_capture=None,c2_held=False,pilot_held=False,lane_local=False,continuation_held=False):
        """WP4 provider assembly using the same private M1 solver and reader.

        Actual G1 dispatch requires the distinct WP4 live one-use chain.
        Synthetic fixtures do not establish runtime admission.
        """
        from .lf1_p1_transaction import _exclusive_directory
        from .lf1_p1_chain import write_packet,read_packet
        from .lf1_r4_solver_exit_witness import WP2_PACKET_CAPS,read_wp2_operations,read_wp4_dynamic_packet,read_wp4_physical_prefix
        from .fullstate import leaf_packet
        from .lf1_p0 import digest
        from .lf1_p1 import exact_limits
        need(research_cap==12 and digest(plan_sha256),'WP4 provider scope')
        pilot_native=pilot_held and wp5_capture is not None and wp5_capture.external
        continuation_native=continuation_held and wp5_capture is not None and wp5_capture.external
        training_native=pilot_native or continuation_native
        need(type(continuation_held) is bool and (not continuation_held or
             (not pilot_held and c2_held and lane_local and wp5_capture is not None and
              ((not wp5_capture.external and getattr(model,'nq',None)!=36 and jax.default_backend()=='cpu') or
               (continuation_native and getattr(model,'nq',None)==36 and jax.default_backend()=='gpu'
                and _wp5_continuation_active())))),
             'WP5 continuation provider scope')
        need(type(lane_local) is bool and (not lane_local or ((pilot_held or continuation_held) and c2_held)),
             'WP5 lane-local provider scope')
        if training_native:
            live=wp5_live_worker(capture=wp5_capture,plan_sha256=plan_sha256)
            need(live[4]['scope']==(WP5_CONTINUATION_SCOPE if continuation_native else WP5_PILOT_SCOPE) and
                 lane_local==(live[3].get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1'),
                 'WP5 native pilot provider claim')
        need(type(pilot_held) is bool and (not pilot_held or (c2_held and wp5_capture is not None and
             (pilot_native or (not wp5_capture.external and getattr(model,'nq',None)!=36 and jax.default_backend()=='cpu')))),
             'WP5 pilot provider held scope')
        need(type(c2_held) is bool and (not c2_held or
             (wp5_capture is not None and search_rule==WP5_R5_SEARCH_RULE and
              ((not wp5_capture.external and getattr(model,'nq',None)!=36 and jax.default_backend()=='cpu') or
               (wp5_capture.external and wp5_capture.c2_segmented and getattr(model,'nq',None)==36 and
                c2_worker and jax.default_backend()=='gpu')))),
             'WP5 C2 actual provider HELD')
        c2_coupled=False
        if c2_held and getattr(model,'nq',None)==36:
            context=wp5_c2_physical_live(out=wp5_capture.out,plan_sha256=plan_sha256)
            physical_plan=context['claim']['plan']
            c2_coupled=physical_plan['interior_projection']=='C2_COUPLED_CONTACT_TANGENT'
            if training_native:
                need(c2_coupled and physical_plan['closing_gap_proposal_steps']==11,
                     'WP5 pilot provider closing-gap proposal scope')
                need(physical_plan['point_joint_braking'] in ('PREVIOUS_SOLVE_STOPPING_DISTANCE_V1',
                     'PREVIOUS_SOLVE_STOPPING_DISTANCE_MULTI_V2'),'WP5 pilot provider early joint proposal scope')
            need(training_native or wp5_capture.out.name=='shard_001','WP5 C2 fresh-only collector namespace')
        need(search_rule is None or wp5_capture is not None,'WP5 R5 requires fresh batch provider')
        exact_limits(limits)
        if wp5_capture is not None:
            from .lf1_p1_transaction import WP5EvidenceCapture
            from .lf1_p1_chain import read_wp5_packet
            from .lf1_r4_solver_exit_witness import (read_wp5_physical_edge,read_wp4_target,
                read_wp5_reset_lineage,read_wp5_previous_braking_anchor)
            need(type(wp5_capture) is WP5EvidenceCapture and (adaptive or search_rule==WP5_R5_SEARCH_RULE) and
                 Path(out)==wp5_capture.out,'WP5 batch provider evidence scope')
            if search_rule is not None and not c2_held:
                context=wp5_live_worker(capture=wp5_capture,plan_sha256=plan_sha256)
                need(context[4].get('search_rule')==search_rule,'WP5 R5 sealed batch rule')
            # No old WP4 grant, injected callback or synthetic receipt may
            # open actual G1. A distinct WP5 live chain must replace this hold.
            next_tick=0
            next_reset=0
            verified_resets=0
            initial_accepted=False
            pending=False
            preaccepted=False
            reset_pending=False
            geometry_review=dict(c2_held=True,geometry_reference=geometry_reader,
                interior_projection=not c2_coupled,coupled_projection=c2_coupled,scan_held=training_native,
                lane_local=lane_local) if c2_held else {}
            def reset(qpos,qvel,ctrl,reset_key):
                nonlocal next_reset,reset_pending
                need((not pending or preaccepted) and not reset_pending and next_reset<48,'WP5 reset provider order')
                reset_pending=True
                data=reset_interface(None,qpos,qvel,ctrl,capture=wp5_capture,
                    plan_sha256=plan_sha256,index=next_reset,limits=limits,reset_key=reset_key)
                next_reset+=1;reset_pending=False
                return data
            def initial_accept(lanes,*,restored_sha256=None):
                nonlocal verified_resets,initial_accepted
                restored=restored_sha256 is not None
                need(not restored or continuation_held,'WP5 restored initial provider scope')
                need(not initial_accepted and next_tick==0 and verified_resets==0 and
                     next_reset==(0 if restored else 1) and not pending and not reset_pending,
                     'WP5 initial acceptance order')
                lineage=read_wp5_reset_lineage(jax,np,wp5_capture.out,wp5_capture.receipts,0,
                    plan_sha256,inputs,limits,evidence['setup'],initial_only=True,search_rule=search_rule,
                    pilot_held=pilot_held,restored_sha256=restored_sha256)
                need(lineage['reset_key_Data_lineage_verified'] is True and
                     lineage['reset_count']==(0 if restored else lanes) and lineage['reset_batches']==next_reset
                     and (not restored or lineage['restored_origin_verified'] is True),
                     'WP5 initial carry lineage STOP '+wp5_capture.out.name)
                if continuation_held:
                    geometry_review.update(continuation_held=True,restored_sha256=restored_sha256)
                verified_resets=next_reset;initial_accepted=True
            def batch_control(initial,requested,applied,*,dynamic):
                nonlocal pending,verified_resets
                if getattr(model,'nq',None)==36:
                    if c2_held and c2_worker:
                        wp5_c2_physical_live(out=wp5_capture.out,plan_sha256=plan_sha256)
                    else:
                        context=wp5_live_worker(capture=wp5_capture,plan_sha256=plan_sha256)
                        need(context[4].get('search_rule')==search_rule,'WP5 control sealed search rule')
                need(not pending and not reset_pending and next_tick<32,'WP5 batch provider order')
                need(type(dynamic) is dict and set(dynamic)=={'start','action','requested','proposal'} and
                     type(dynamic['start']) is dict and set(dynamic['start'])==
                     ({'qpos','qvel','qacc_warmstart'} if c2_held else {'qpos','qvel'}),
                     'WP5 batch provider dynamic input')
                if c2_held:
                    a,z=np.asarray(initial.qacc_warmstart),np.asarray(dynamic['start']['qacc_warmstart'])
                    need(a.dtype==z.dtype==np.float64 and a.shape==z.shape and a.tobytes()==z.tobytes(),
                         'WP5 C2 provider same-prestate warmstart identity')
                read_wp4_target(np,inputs['model'],dynamic['action'],dynamic['requested'],
                    dynamic['start']['qpos'],dynamic['start']['qvel'],dynamic['proposal'],limits,research_batch=True)
                for x,y in ((initial.qpos,dynamic['start']['qpos']),(initial.qvel,dynamic['start']['qvel']),
                            (requested,dynamic['requested']),(applied,dynamic['proposal']['applied'])):
                    a,z=np.asarray(x),np.asarray(y)
                    need(a.dtype==z.dtype and a.shape==z.shape and a.tobytes()==z.tobytes(),
                         'WP5 batch provider input identity')
                name='physical_pre_%02d.leaf'%next_tick
                pre=dict(state=initial,action=dynamic['action'],requested=requested,
                         proposal={k:v for k,v in dynamic['proposal'].items() if isinstance(v,np.ndarray)})
                need(read_wp5_packet(wp5_capture.out/name,wp5_capture.receipts[name],wp5_capture.cap)==
                     leaf_packet(jax,np,pre,wp5_capture.cap),'WP5 persisted input before dispatch')
                if next_tick==0 and not initial_accepted:
                    # Restored lanes must have an explicit parent hash before
                    # dispatch. An implicit initial accept remains fresh-only.
                    initial_accept(initial.ctrl.shape[0])
                need(initial_accepted and verified_resets==next_reset,'WP5 unaccepted intervening reset')
                journal=wp5_capture.operation_journal(next_tick,plan_sha256,initial.ctrl.shape[0],
                    c2_held=c2_held,scan_held=training_native,lane_local=lane_local)
                pending=True
                if training_native and not pilot_scan:
                    pilot_scan.append(build_c2_scan(pilot_scan_timing,point_joint_braking=True))
                first_braking=None
                if training_native and next_tick:
                    q,v=(dynamic['start'][k][...,i:] for k,i in (('qpos',7),('qvel',6)))
                    _,_,bounds,_,_,_,_=model_arrays(np,inputs['model'],device_bounds=True)
                    _,risk=_wp5_point_joint_risk(np,bounds,q,v)
                    if risk.any():
                        prior,eligible=read_wp5_previous_braking_anchor(out,next_tick,wp5_capture.receipts,
                            dynamic['start'],risk.any(axis=1),lane_local=lane_local,
                            journal_plan_sha256=plan_sha256 if lane_local else None)
                        if eligible.any():
                            first_braking=wp5_c2_braking_point(np,inputs['model'],q,v,dynamic['proposal'],
                                prior,allowed=eligible,multi_joint=physical_plan['point_joint_braking']
                                    =='PREVIOUS_SOLVE_STOPPING_DISTANCE_MULTI_V2')
                return wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                    env._lf0_physical_sample,contact_sample,model,initial,jp.asarray(applied),
                    research_carry='M1',research_batch=True,strict_physical=True,operation=journal,
                    horizon=10,viability_model=inputs['model'],requested_target=np.asarray(requested),
                    full_control=True,terminal_views=True,c2_held=c2_held,
                    c2_compact_capture=c2_held and wp5_capture.c2_segmented,
                    c2_geometry=geometry_producer if c2_held else None,
                    c2_profile=geometry_profile if c2_held else None,
                    compiled_forward=compiled_forward if c2_held else None,c2_coupled=c2_coupled,
                    held_scan=pilot_scan[0] if training_native else None,scan_point_recheck=training_native,
                    first_braking_target=first_braking)
            def accept(capture,tick):
                nonlocal preaccepted
                need(capture is wp5_capture and pending and not preaccepted and tick==next_tick,'WP5 preaccept provider order')
                review=read_wp5_physical_edge(jax,capture.out,tick,capture.receipts,None,
                    inputs,limits,evidence['setup'],journal_plan_sha256=plan_sha256,preaccept=True,
                    search_rule=search_rule,pilot_held=pilot_held,**geometry_review)
                if review['physical_review']['accepted_control']:preaccepted=True
                return review
            def finalize(capture,tick):
                nonlocal next_tick,pending,preaccepted,verified_resets
                need(capture is wp5_capture and pending and preaccepted and not reset_pending
                     and tick==next_tick,'WP5 lifecycle provider order')
                review=read_wp5_physical_edge(jax,capture.out,tick,capture.receipts,None,
                    inputs,limits,evidence['setup'],journal_plan_sha256=plan_sha256,
                    reset_start=verified_resets,search_rule=search_rule,pilot_held=pilot_held,**geometry_review)
                if (all(review[k] is True for k in ('full_Data_transport_verified','learning_transport_verified',
                                                   'journal_origin_verified')) and
                    review['reset_lineage']['current_group_verified'] is True and
                    review['reset_lineage']['reset_count']==review['reset_edge']['closed_lanes'] and
                    review['reset_lineage']['reset_batches']==next_reset):
                    verified_resets=next_reset
                    pending=False;preaccepted=False;next_tick+=1
                else:raise ValueError('WP5 independent lifecycle provider STOP')
                return review
            return dict(control=batch_control,physical_accept=accept,physical_finalize=finalize,
                        reset=reset,initial_accept=initial_accept,contact=contact_sample,runtime_authorized=False)
        if getattr(model,'nq',None)==36:
            r,c,slot,seal,auth,_,_=wp4_live_worker()
            need(auth.get('scope')==WP4_SCOPE,'WP4 retained authority prohibits dynamic provider')
            need(adaptive and seal['plan'].get('search_rule')==WP4_SEARCH_RULE,
                 'WP4 adaptive provider sealed rule')
            need(r==root and Path(out)==slot/'physical' and plan_sha256==auth['plan_sha256']
                 and limits==c['limits'] and jax.default_backend()=='gpu','WP4 provider live scope')
        out=_exclusive_directory(Path(out))
        controls=_exclusive_directory(out/'controls')
        targets=_exclusive_directory(out/'targets')
        data_out=_exclusive_directory(out/'data')
        next_index=0
        def validate(i,raw,ops):
            return read_wp4_dynamic_packet(out,i,raw,ops,inputs,limits,evidence['setup'],adaptive=adaptive)
        def control(initial,requested,applied,*,dynamic):
            nonlocal next_index
            need(next_index<2 and type(dynamic) is dict and
                 set(dynamic)=={'start','action','requested','proposal'},'WP4 dynamic control scope')
            # No caller-provided flag or WP3 authority can unlock actual G1.
            if getattr(model,'nq',None)==36:
                _,_,slot,_,auth,_,_=wp4_live_worker()
                need(auth.get('scope')==WP4_SCOPE and out==slot/'physical' and
                     plan_sha256==auth['plan_sha256'],'WP4 dynamic provider live scope')
            i=next_index
            for x,y in ((initial.qpos,dynamic['start']['qpos']),(initial.qvel,dynamic['start']['qvel']),
                        (requested,dynamic['requested']),(applied,dynamic['proposal']['applied'])):
                a,z=np.asarray(x),np.asarray(y)
                need(a.dtype==z.dtype and a.shape==z.shape and a.tobytes()==z.tobytes(),
                    'WP4 dynamic provider input identity')
            from .lf1_r4_solver_exit_witness import read_wp4_target
            read_wp4_target(np,inputs['model'],dynamic['action'],dynamic['requested'],
                dynamic['start']['qpos'],dynamic['start']['qvel'],dynamic['proposal'],limits)
            numeric=dict(dynamic,proposal={k:v for k,v in dynamic['proposal'].items() if isinstance(v,np.ndarray)})
            receipt=write_packet(targets/('%02d.leaf'%i),leaf_packet(jax,np,numeric,65536),65536)
            write_packet(targets/('%02d.json'%i),b.canon(receipt),4096)
            data_slot=_exclusive_directory(data_out/('%02d'%i))
            initial_receipt=write_packet(data_slot/'initial.leaf',leaf_packet(jax,np,initial,4194304),4194304)
            write_packet(data_slot/'initial.json',b.canon(initial_receipt),4096)
            slot=_exclusive_directory(controls/('%02d'%i))
            journal=WP2OperationJournal(_exclusive_directory(slot/'operations'),plan_sha256,i,full_control=True,wp4=True)
            views,packet=wp2_control_capture(jax,jp,projected,forward.euler,support.full_m,
                env._lf0_physical_sample,contact_sample,model,initial,jp.asarray(applied),
                research_carry='M1',strict_physical=True,operation=journal,horizon=10,
                viability_model=inputs['model'],requested_target=np.asarray(requested),
                full_control=True,terminal_views=True)
            raw=leaf_packet(jax,np,jax.block_until_ready(packet),WP2_PACKET_CAPS[0])
            receipt=write_packet(slot/'packet.leaf',raw,WP2_PACKET_CAPS[0])
            write_packet(slot/'receipt.json',b.canon(receipt),4096)
            ops=read_wp2_operations(slot/'operations',plan_sha256,i,full_control=True,wp4=True)
            report=validate(i,read_packet(slot/'packet.leaf',receipt,WP2_PACKET_CAPS[0]),ops)
            accepted=report['accepted_control'] is True
            write_packet(slot/'decision.json',b.canon(dict(plan_sha256=plan_sha256,index=i,
                packet=receipt,report_sha256=b.sha(b.canon(report)),accepted=accepted)),4096)
            if accepted:
                need(type(views) is dict and set(views)=={'raw','evaluated'} and
                     all(views[k] is not None for k in views),'WP4 complete terminal Data views')
                terminal_receipt=write_packet(data_slot/'terminal.leaf',leaf_packet(jax,np,views,4194304),4194304)
                write_packet(data_slot/'terminal.json',b.canon(terminal_receipt),4096)
            review=read_wp4_physical_prefix(out,plan_sha256,inputs,limits,evidence['setup'],adaptive=adaptive)
            need(accepted and (i==0 or review['two_control_physical_prefix_complete']),
                 'WP4 independent physical STOP')
            next_index+=1
            return views,packet
        return dict(control=control,contact=contact_sample,
            review=lambda:read_wp4_physical_prefix(out,plan_sha256,inputs,limits,evidence['setup'],adaptive=adaptive),
            runtime_authorized=False)
    result=dict(binding=actual,setup_reference=evidence['setup'],archived_interface=archived_interface,
        archived_cases=archived_cases,run_matched=run_matched,dynamic_provider=dynamic_provider,
        bind_dynamic_environment=bind_dynamic_environment,
        reset_interface=reset_interface,wp5_abstract_interface=wp5_abstract_interface,
        retained_c2_control=retained_c2_control,retained_grouped_profile=retained_grouped_profile,
        c2_geometry_reference=geometry_reader,scan_timing=pilot_scan_timing,
        research_cap=research_cap,runtime_authorized=False,scientific_acceptance=False)
    if search_rule is not None:result['search_rule']=search_rule
    if research_cap==3:
        result.update(model=model,forward=projected,euler=forward.euler,full_m=support.full_m,
            sample=env._lf0_physical_sample,contact_sample=contact_sample)
    return result

def wp2_execute_prefix(out,plan_sha256,step,validate,*,limits=None,horizon=10,full_control=False):
    """Held callback orchestration only; no model, native role or grant.
    Actual use requires a separate authorized, monitored worker. On any
    rejected control stop globally; never continue the matched schedule."""
    from pathlib import Path
    from .lf1_p1_chain import write_packet,read_packet
    from .lf1_p1_transaction import _exclusive_directory
    from .lf1_r4_diagnostic_binding import canon,sha
    from .lf1_r4_solver_exit_witness import WP2_PACKET_CAPS,read_wp2_operations,read_wp2_prefix
    from .lf1_p0 import digest
    need(digest(plan_sha256) and type(horizon) is int and horizon in (1,10),'WP2/WP3 plan scope')
    need(type(full_control) is bool and (not full_control or horizon==10),'WP3 full-control prefix scope')
    out=_exclusive_directory(Path(out))
    for i in range(1 if full_control else 2 if horizon==1 else 8):
        slot=_exclusive_directory(out/('%02d'%i))
        journal=WP2OperationJournal(_exclusive_directory(slot/'operations'),plan_sha256,i,horizon=horizon,full_control=full_control)
        raw=step(i,journal)
        cap=WP2_PACKET_CAPS[int(not full_control and horizon==10 and i%4==3)]
        receipt=write_packet(slot/'packet.leaf',raw,cap)
        write_packet(slot/'receipt.json',canon(receipt),4096)
        ops=read_wp2_operations(slot/'operations',plan_sha256,i,horizon=horizon,full_control=full_control)
        report=validate(i,read_packet(slot/'packet.leaf',receipt,cap),ops)
        accepted=report['accepted_control'] is True
        need(not full_control or not accepted or ops['operation_sequence_complete'] is True,
             'WP3 full-control incomplete operation acceptance')
        write_packet(slot/'decision.json',canon(dict(plan_sha256=plan_sha256,index=i,
            packet=receipt,report_sha256=sha(canon(report)),accepted=accepted)),4096)
        if not accepted:break
        if not full_control and horizon==10 and i%4==3 and limits is not None:
            review=read_wp2_prefix(out,plan_sha256,validate,limits=limits)
            if not all(row['pass_comparison'] for row in review['matched_comparisons']):break
    return read_wp2_prefix(out,plan_sha256,validate,limits=limits,horizon=horizon,full_control=full_control)


WP2_SEAL='docs/research_rules/LF1_WP2_NATIVE_STATIC_SEAL.json'
WP2_GRANT='docs/research_rules/LF1_WP2_NATIVE_OWNER_ONCE.json'
WP3_SEAL='docs/research_rules/LF1_WP3_NATIVE_STATIC_SEAL.json'
WP3_GRANT='docs/research_rules/LF1_WP3_NATIVE_OWNER_ONCE.json'
WP3_FULL_SEAL='docs/research_rules/LF1_WP3_M1_FULL_STATIC_SEAL.json'
WP3_FULL_GRANT='docs/research_rules/LF1_WP3_M1_FULL_OWNER_ONCE.json'
WP3_FULL_SCOPE='M1_FULL_CONTROL_CANONICAL_TEMPLATE_RECONSTRUCTION'
WP3_CANON_SEAL='docs/research_rules/LF1_WP3_M1_CANONICAL_STATIC_SEAL.json'
WP3_CANON_GRANT='docs/research_rules/LF1_WP3_M1_CANONICAL_OWNER_ONCE.json'
WP3_CANON_SCOPE='M1_FULL_CONTROL_CANONICAL_QUATERNION_RECONSTRUCTION'
WP3_CANON_TRANSPORT='EXACT_FINITE_FP32_NORMALIZATION_REPLAY_V1'


def wp3_plan(base,*,full_control=False,canonical=False):
    """Exact one-step profile derived from reviewed immutable WP2 inputs."""
    from .lf1_r4_solver_exit_witness import WP3_STOP_SHA,WP3_TARGET_HEX,WP3_TARGET_SHA
    need(base['schema']=='LF1_WP2_MATCHED_STATIC_2' and base['research_cap']==12 and
         base['modes']==['M1','M2'] and base['lane_order']==[4,5,7],'WP3 base plan')
    need(type(full_control) is bool and type(canonical) is bool and (not canonical or full_control),'WP3 plan profile type')
    if full_control:
        from .lf1_r4_solver_exit_witness import WP3_M1_NATIVE_SHA,WP3_M1_NATIVE_GRANT
        plan=dict(base,schema='LF1_WP3_M1_FULL_CONTROL_1',horizon=10,modes=['M1'],lane_order=[4],
            candidate_target_hex=WP3_TARGET_HEX,candidate_target_sha256=WP3_TARGET_SHA,
            prior_native_stop_sha256=WP3_STOP_SHA,prior_matched_native_sha256=WP3_M1_NATIVE_SHA,
            prior_matched_grant_sha256=WP3_M1_NATIVE_GRANT,host_controls=1,lane_controls=1,
            host_forwards=11,lane_forwards=11,host_integrations=10,lane_integrations=10,
            solver_attempts=132,positive_trials=792,
            proposed_resource_ceiling=dict(base['proposed_resource_ceiling'],packet_total_bytes=4194304))
        if canonical:
            from .lf1_r4_solver_exit_witness import WP3_FULL_STOP_SHA,WP3_FULL_STOP_GRANT
            plan.update(schema='LF1_WP3_M1_FULL_CONTROL_2',prior_full_stop_sha256=WP3_FULL_STOP_SHA,
                prior_full_grant_sha256=WP3_FULL_STOP_GRANT,canonical_quaternion_transport=WP3_CANON_TRANSPORT,
                alpha_representation='EXACT_SIX_DYADIC_CONSTANTS',historical_stop_preserved=True)
        return plan
    return dict(base,schema='LF1_WP3_MATCHED_ONE_STEP_1',horizon=1,lane_order=[4],
        candidate_target_hex=WP3_TARGET_HEX,candidate_target_sha256=WP3_TARGET_SHA,
        prior_native_stop_sha256=WP3_STOP_SHA,host_controls=2,lane_controls=2,
        host_forwards=4,lane_forwards=4,host_integrations=2,lane_integrations=2,
        solver_attempts=48,positive_trials=288,
        proposed_resource_ceiling=dict(base['proposed_resource_ceiling'],packet_total_bytes=8388608))




def wp2_native_seal(root,prior_zip,cpu_out,cpu_identity,r3_archive,r15_archive=None,*,wp3_archive=None,wp3_m1_archive=None,wp3_full_archive=None):
    """Build a prospective seal from independently reviewed actual evidence.
    Does not create a marker, mutate Git, or grant dispatch."""
    from pathlib import Path
    from . import native_qualification as nq
    from .lf1_p1_chain import read_packet
    from .lf1_r4_solver_exit_witness import read_wp2_cpu_evidence,review_wp2_current_cpu,WP2_CPU_EVIDENCE_SHA
    root=Path(root).resolve()
    def external(path):
        p=Path(path)
        need(p.is_absolute() and p==p.resolve() and not p.is_relative_to(root),'WP2 external evidence path')
        return str(p)
    prior_zip=external(prior_zip);cpu_out=external(cpu_out)
    # R3/R15 may be in the lab retained workspace; canonical absolute paths.
    def archive(path):
        p=Path(path);need(p.is_absolute() and p==p.resolve(),'WP2 canonical archive path')
        return str(p)
    r3_archive=archive(r3_archive);r15_archive=None if r15_archive is None else archive(r15_archive)
    prior=read_wp2_cpu_evidence(read_packet(prior_zip,dict(bytes=31364,sha256=WP2_CPU_EVIDENCE_SHA),31364))
    wp3_archive=None if wp3_archive is None else external(wp3_archive)
    wp3_m1_archive=None if wp3_m1_archive is None else external(wp3_m1_archive)
    wp3_full_archive=None if wp3_full_archive is None else external(wp3_full_archive)
    need(wp3_m1_archive is None or wp3_archive is not None,'WP3 M1 seal archive scope')
    need((wp3_full_archive is None)==(wp3_m1_archive is None),'WP3 corrected full-control seal requires consumed archive')
    review=review_wp2_current_cpu(root,cpu_out,cpu_identity,prior,r3_archive,r15_archive,wp3_archive=wp3_archive,wp3_m1_archive=wp3_m1_archive,wp3_full_archive=wp3_full_archive)
    p=review['plan']
    need(nq.git(root,'rev-parse',p['source']+'^{tree}').decode().strip()==p['tree'],'WP2 seal source')
    raw=nq.git(root,'show',p['source']+':'+nq.CONTRACT)
    need(nq.sha(raw)==p['contract_sha256'],'WP2 seal frozen limits')
    lim=nq.validate_contract(nq.exact_json(raw))['limits']
    acceptance=dict(scope='DIAGNOSTIC_ONLY',state_identity='BYTE_EXACT',
        solver_tolerance='EXACT_R15_DEVICE_MODEL_OPTION',
        independent_gradient='STRICT_LT_FROZEN_SOLVER_TOLERANCE',
        independent_returned_balance='STRICT_LT_FROZEN_SOLVER_TOLERANCE',
        euler_abs=lim['euler_abs'],force_abs=lim['force_abs'],range_abs=lim['range_abs'],
        quaternion_norm_error=lim['reset_quat_error'],quaternion_scope='PROPOSED_ALL_POST_EULER',
        strict_physical_excess=0,forbidden_contacts=0,matched_contact_identity=True,
        failure_policy='GLOBAL_STOP_NO_RETRY',mode_preference='M1_ONLY_IF_BOTH_MATCHED_PASS')
    result=dict(schema='LF1_WP2_NATIVE_STATIC_SEAL_1',prior_zip=prior_zip,
        prior_zip_sha256=WP2_CPU_EVIDENCE_SHA,cpu_out=cpu_out,cpu_identity=cpu_identity,
        r3_archive=r3_archive,r15_archive=r15_archive,review=review,acceptance=acceptance,
        scope='MATCHED_CANONICAL_TEMPLATE_RECONSTRUCTION',
        historical_fullstate_restored=False,native_authorized=False)
    if wp3_archive is not None:
        acceptance.update(matched_scope='ONE_STEP_M1_M2_SCALAR',same_solve_viability=True,
                          immutable_candidate_target=True,endpoint_reprojection=False)
        result.update(schema='LF1_WP3_NATIVE_STATIC_SEAL_1',wp3_archive=wp3_archive,
                      scope='MATCHED_ONE_STEP_CANONICAL_TEMPLATE_RECONSTRUCTION')
    if wp3_m1_archive is not None:
        acceptance.update(matched_scope='NOT_APPLICABLE_M1_ONLY',matched_contact_identity=None,
            mode_preference='M1_ONLY_DIAGNOSTIC',complete_substeps=10,partial_control_commit=False)
        result.update(schema='LF1_WP3_M1_FULL_STATIC_SEAL_1',wp3_m1_archive=wp3_m1_archive,scope=WP3_FULL_SCOPE)
    if wp3_full_archive is not None:
        acceptance.update(state_identity='RAW_CARRY_BYTE_EXACT_EVALUATED_QUATERNION_REPLAY',
            canonical_quaternion_transport=WP3_CANON_TRANSPORT,quaternion_scope='RAW_EVALUATED_AND_ALL_POST_EULER',
            alpha_representation='EXACT_SIX_DYADIC_CONSTANTS',terminal_transport='RAW_AND_EVALUATED_DISTINCT_WP4_HOLD')
        result.update(schema='LF1_WP3_M1_FULL_STATIC_SEAL_2',wp3_full_archive=wp3_full_archive,scope=WP3_CANON_SCOPE)
    return result


def wp2_native_grant(seal_commit,seal):
    """Prospective exact Owner payload. Issuance is a distinct human decision."""
    from .lf1_p0 import digest
    from .lf1_r4_diagnostic_binding import canon,sha
    one=seal['schema']=='LF1_WP3_NATIVE_STATIC_SEAL_1'
    canonical=seal['schema']=='LF1_WP3_M1_FULL_STATIC_SEAL_2'
    full_control=canonical or seal['schema']=='LF1_WP3_M1_FULL_STATIC_SEAL_1'
    need(digest(seal_commit,40) and seal['schema']==('LF1_WP3_M1_FULL_STATIC_SEAL_2' if canonical else 'LF1_WP3_M1_FULL_STATIC_SEAL_1' if full_control else 'LF1_WP3_NATIVE_STATIC_SEAL_1' if one else 'LF1_WP2_NATIVE_STATIC_SEAL_1')
         and seal['native_authorized'] is False and seal['scope']==(WP3_CANON_SCOPE if canonical else WP3_FULL_SCOPE if full_control else 'MATCHED_ONE_STEP_CANONICAL_TEMPLATE_RECONSTRUCTION' if one else 'MATCHED_CANONICAL_TEMPLATE_RECONSTRUCTION'),
         'WP2/WP3 prospective Owner scope')
    p=seal['review']['plan']
    budget=dict(host_controls=2,lane_controls=2,host_forwards=4,lane_forwards=4,host_integrations=2,lane_integrations=2,
                solver_attempts=48,positive_trials=288) if one else dict(host_controls=8,lane_controls=12,host_forwards=88,
                lane_forwards=132,host_integrations=80,lane_integrations=120,solver_attempts=1584,positive_trials=9504)
    if full_control:budget=dict(host_controls=1,lane_controls=1,host_forwards=11,lane_forwards=11,
        host_integrations=10,lane_integrations=10,solver_attempts=132,positive_trials=792)
    need(sha(canon(p))==seal['review']['plan_sha256'] and p['research_cap']==12 and
         all(p[k]==v for k,v in budget.items()),'WP2/WP3 prospective numerical budget')
    if one:
        from .lf1_r4_solver_exit_witness import WP3_TARGET_SHA,WP3_TARGET_HEX,WP3_STOP_SHA
        need(p['schema']=='LF1_WP3_MATCHED_ONE_STEP_1' and p['horizon']==1 and p['candidate_target_sha256']==WP3_TARGET_SHA
             and p['candidate_target_hex']==WP3_TARGET_HEX and p['prior_native_stop_sha256']==WP3_STOP_SHA
             and p['modes']==['M1','M2'] and p['lane_order']==[4] and p['tick']==0
             and p['proposed_resource_ceiling']['packet_total_bytes']==8388608
             and seal['acceptance']['same_solve_viability'] is True and seal['acceptance']['immutable_candidate_target'] is True
             and seal['acceptance']['endpoint_reprojection'] is False,'WP3 grant target and scope identity')
    if full_control:
        from .lf1_r4_solver_exit_witness import WP3_TARGET_SHA,WP3_TARGET_HEX,WP3_STOP_SHA,WP3_M1_NATIVE_SHA,WP3_M1_NATIVE_GRANT
        need(p['schema']==('LF1_WP3_M1_FULL_CONTROL_2' if canonical else 'LF1_WP3_M1_FULL_CONTROL_1') and p['horizon']==10 and p['modes']==['M1']
             and p['lane_order']==[4] and p['tick']==0 and p['candidate_target_sha256']==WP3_TARGET_SHA
             and p['candidate_target_hex']==WP3_TARGET_HEX and p['prior_native_stop_sha256']==WP3_STOP_SHA
             and p['prior_matched_native_sha256']==WP3_M1_NATIVE_SHA and p['prior_matched_grant_sha256']==WP3_M1_NATIVE_GRANT
             and p['proposed_resource_ceiling']['packet_total_bytes']==4194304
             and seal['acceptance']['same_solve_viability'] is True and seal['acceptance']['immutable_candidate_target'] is True
             and seal['acceptance']['endpoint_reprojection'] is False and seal['acceptance']['complete_substeps']==10
             and seal['acceptance']['partial_control_commit'] is False,'WP3 M1 full-control grant identity')
    if canonical:
        from .lf1_r4_solver_exit_witness import WP3_FULL_STOP_SHA,WP3_FULL_STOP_GRANT
        ac=seal['acceptance']
        need(p['prior_full_stop_sha256']==WP3_FULL_STOP_SHA and p['prior_full_grant_sha256']==WP3_FULL_STOP_GRANT
             and p['historical_stop_preserved'] is True and p['canonical_quaternion_transport']==ac['canonical_quaternion_transport']==WP3_CANON_TRANSPORT
             and p['alpha_representation']==ac['alpha_representation']=='EXACT_SIX_DYADIC_CONSTANTS'
             and ac['state_identity']=='RAW_CARRY_BYTE_EXACT_EVALUATED_QUATERNION_REPLAY'
             and ac['quaternion_norm_error']==1e-5 and ac['quaternion_scope']=='RAW_EVALUATED_AND_ALL_POST_EULER'
             and ac['terminal_transport']=='RAW_AND_EVALUATED_DISTINCT_WP4_HOLD','WP3 canonical grant boundary')
    return dict(schema='LF1_WP3_M1_FULL_OWNER_ONCE_2' if canonical else 'LF1_WP3_M1_FULL_OWNER_ONCE_1' if full_control else 'LF1_WP3_NATIVE_OWNER_ONCE_1' if one else 'LF1_WP2_NATIVE_OWNER_ONCE_1',seal_commit=seal_commit,
        seal_sha256=sha(canon(seal)),plan_sha256=seal['review']['plan_sha256'],
        acceptance_sha256=sha(canon(seal['acceptance'])),
        scope=seal['scope'],research_cap=12,**budget,model_constructions=1,templates=1,
        reset=0,actor=0,optimizer_updates=0,retry_allowed=False,
        historical_fullstate_restored=False,production_authorized=False)


def wp2_native_context(*,horizon=10,full_control=False):
    """Exact local source->seal->grant chain plus retained CPU/R3/seed evidence.
    No role is inherited from LF0 or any consumed diagnostic."""
    import os
    from pathlib import Path
    from . import native_qualification as nq,lf1_r4_diagnostic_runtime as old
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_diagnostic_binding import canon,sha
    from .lf1_seed_scope import verify_lf1_seeds
    need(type(horizon) is int and horizon in (1,10),'WP2/WP3 authority horizon')
    need(type(full_control) is bool and (not full_control or horizon==10),'WP3 M1 native authority scope')
    one=horizon==1
    seal_path,grant_path=(WP3_CANON_SEAL,WP3_CANON_GRANT) if full_control else (WP3_SEAL,WP3_GRANT) if one else (WP2_SEAL,WP2_GRANT)
    root=Path.cwd()
    need(root==Path(__file__).resolve().parents[2] and 'LF0_NATIVE_ROLE' not in os.environ,
         'WP2 isolated native checkout')
    def git(*args):return nq.git(root,*args)
    def rev(name):return git('rev-parse','--verify',name).decode().strip()
    need(git('symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH
         and not git('status','--porcelain','--untracked-files=no'),'WP2 native clean branch')
    try:
        sb=_stop_log_bytes(nq.seed_source_path(root,seal_path))
        gb=_stop_log_bytes(nq.seed_source_path(root,grant_path))
    except (OSError,ValueError) as exc:
        raise RuntimeError('WP2 HELD: distinct static seal and Owner grant required') from exc
    seal=nq.exact_json(sb);grant=nq.exact_json(gb)
    head=rev('HEAD');seal_commit=rev('HEAD^')
    need(seal['schema']==('LF1_WP3_M1_FULL_STATIC_SEAL_2' if full_control else 'LF1_WP3_NATIVE_STATIC_SEAL_1' if one else 'LF1_WP2_NATIVE_STATIC_SEAL_1') and
         grant==wp2_native_grant(seal_commit,seal),'WP2/WP3 exact Owner grant')
    p=seal['review']['plan']
    if full_control:
        need(seal['scope']==WP3_CANON_SCOPE and seal['acceptance']['canonical_quaternion_transport']==WP3_CANON_TRANSPORT,
             'WP3 corrected authority profile')
    for parent,child,path,value in ((p['source'],seal_commit,seal_path,seal),
                                     (seal_commit,head,grant_path,grant)):
        old.verify_git_edge(git,parent,child,path,value)
    need(seal==wp2_native_seal(root,seal['prior_zip'],seal['cpu_out'],seal['cpu_identity'],
         seal['r3_archive'],seal['r15_archive'],wp3_archive=seal['wp3_archive'] if one or full_control else None,
         wp3_m1_archive=seal['wp3_m1_archive'] if full_control else None,
         wp3_full_archive=seal['wp3_full_archive'] if full_control else None),'WP2/WP3 independent current CPU seal')
    need(rev(head+':G1_RESEARCH_RULES.md')==nq.ROOT_BLOB,'WP2 root ABI')
    c_raw=git('show','HEAD:'+nq.CONTRACT)
    need(sha(c_raw)==old.CONTRACT_SHA==p['contract_sha256'],'WP2 frozen contract')
    c=nq.validate_contract(nq.exact_json(c_raw))
    raw,evidence,extra=wp2_retained_r3(root,seal['r3_archive'])
    need(sha(raw)==p['r3_archive_sha256'] and not set(extra)&{seal_path,grant_path,WP2_SEAL,WP2_GRANT},
         'WP2 exact retained R3')
    if one or full_control:extra.update(wp3_retired_markers(root,full_control=full_control,canonical=full_control))
    seed=verify_lf1_seeds(root,c,extra={**extra,seal_path:sb,grant_path:gb})
    need(sha(canon(seed))==seal['review']['seed_receipt_sha256'],'WP2 native seed receipt')
    slot=Path.home()/(('lf1_wp3_m1_canonical_once_' if full_control else 'lf1_wp3_once_' if one else 'lf1_wp2_once_')+sha(gb))
    need(slot==slot.resolve() and not slot.is_relative_to(root),'WP2 external one-use namespace')
    auth=dict(head=head,seal_commit=seal_commit,seal_sha256=sha(sb),grant_sha256=sha(gb),
              plan_sha256=grant['plan_sha256'],scope=grant['scope'],production_authorized=False)
    return root,c,slot,seal,auth,raw,evidence


def _wp2_argv(role,*,horizon=10,full_control=False):
    import sys
    need(role in ('wp2_native_supervise','wp2_native_worker'),'WP2 process role')
    need(type(horizon) is int and horizon in (1,10),'WP2/WP3 argv horizon')
    need(type(full_control) is bool and (not full_control or horizon==10),'WP3 M1 argv scope')
    return [sys.executable,'-B','-c','from '+__name__+' import '+role+'; '+role+('(full_control=True)' if full_control else '()' if horizon==10 else '(horizon=1)')]


def wp2_native_worker(*,horizon=10,full_control=False):
    """Only an exact claimed child can construct a native model. No training."""
    import os,sys,signal,ctypes
    from contextlib import ExitStack
    from . import native_qualification as nq,lf1_p1_transaction as t
    from . import lf1_r4_diagnostic_runtime as old,lf1_r4_diagnostic_binding as b
    from . import model_binding as mb
    from .lf1_p1_chain import write_packet
    from .lf1_r4_r3_held import WarningWitness
    root,c,slot,seal,auth,raw,evidence=wp2_native_context(horizon=horizon,full_control=full_control)
    pid=os.getppid()
    need(pid>1 and os.getsid(0)==os.getpid() and
         ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==pid,
         'WP2 worker parent guard')
    t._gradient_cmdline(pid,_wp2_argv('wp2_native_supervise',horizon=horizon,full_control=full_control))
    t._gradient_cmdline(os.getpid(),_wp2_argv('wp2_native_worker',horizon=horizon,full_control=full_control))
    need(t._stop_log_bytes(slot/'claim.json')==b.canon(dict(auth=auth,pid=pid)),
         'WP2 live exclusive claim')
    dispatch=t._stop_log_bytes(slot/'monitor'/'dispatch.json')
    need(dispatch==b.canon(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=pid,
         argv_sha256=b.sha(b.canon(_wp2_argv('wp2_native_worker',horizon=horizon,full_control=full_control))),runtime_authorized=False)),
         'WP2 worker dispatch')
    def save(name,value):return write_packet(slot/name,b.canon(value),16777216)
    save('worker_once.json',dict(pid=os.getpid(),dispatch_sha256=b.sha(dispatch),auth=auth))
    def live():
        need(os.getppid()==pid and nq.git(root,'rev-parse','HEAD').decode().strip()==auth['head']
             and not nq.git(root,'status','--porcelain','--untracked-files=no')
             and t._stop_log_bytes(slot/'claim.json')==b.canon(dict(auth=auth,pid=pid)),
             'WP2 live worker drift')
    inputs=b._historical_inputs(root,seal['r15_archive'])
    old.historical_check(inputs)
    p=seal['review']['plan']
    need(b.sha(b.canon(inputs['plan']))==p['r15_historical_plan_sha256']
         and inputs['receipts']==p['r15_input_receipts'],'WP2 native historical input plan')
    live()
    witness=WarningWitness()
    try:
        with witness,ExitStack() as stack:
            scope=dict(vars(nq),require_grant=live)
            exec(compile(old._loader_source(),'<WP2 exact held loader>','exec',dont_inherit=True),scope)
            save('model.begin',dict(model_constructions=1,reset=0,actor=0,optimizer_updates=0))
            api=scope['load_diagnostic'](root,c,slot)
            os.environ['LF0_NATIVE_ROLE']='worker'
            try:
                for key,installer in [('collision_adapter',mb.install_plane_box_adapter),
                    ('solver_adapter',mb.install_cpu_style_solver_adapter),
                    ('spatial_force_adapter',mb.install_spatial_force_adapter)]:
                    api[key],restore=installer(root,c,api);stack.callback(restore)
            finally:
                os.environ.pop('LF0_NATIVE_ROLE',None)
            jax=api['jax'];need(jax.__version__=='0.4.35' and not jax.config.x64_enabled,'WP2 baseline native precision')
            from jax.experimental import enable_x64
            model=api['env'].mjx_model
            save('template.begin',dict(templates=1,reset=0))
            template=api['mjx'].make_data(model)
            live()
            with enable_x64():
                bound=bind_wp2_model(api,root,inputs,raw,research_cap=12)
                need(b.sha(b.canon(bound['binding']))==seal['review']['binding_sha256'],'WP2 actual native model binding')
                save('binding.json',bound['binding'])
                result=bound['run_matched'](template,slot/'controls',auth,c['limits'],live)
            need(not jax.config.x64_enabled,'WP2 native x64 scope restored')
        save('candidate.json',result)
        need(result['full_control_complete'] if full_control else result['matched_inventory_complete'] and result['matched_parity_verified'],
             'WP2/WP3 native STOP')
    finally:
        save('warnings.json',witness.receipt())
    need(not any('scatter inputs have incompatible types' in w['message'] for w in witness.receipt()['warnings']),
         'WP2 native precision warning')
    live()


def wp2_native_supervise(*,horizon=10,full_control=False):
    """Bounded supervisor; exact distinct Owner marker must already exist.
    Namespace consumption precedes child dispatch; no automatic retry."""
    import os
    from . import lf1_p1_transaction as t,lf1_r4_diagnostic_binding as b
    from .lf1_p1_chain import write_packet
    from .lf1_r4_solver_exit_witness import read_wp2_prefix,reconcile_wp2_packet
    root,c,slot,seal,auth,raw,evidence=wp2_native_context(horizon=horizon,full_control=full_control)
    t._gradient_cmdline(os.getpid(),_wp2_argv('wp2_native_supervise',horizon=horizon,full_control=full_control))
    t._gradient_remote_head(auth['head'])
    t.gradient_dependency_inventory(root)
    p=seal['review']['plan'];r=p['proposed_resource_ceiling']
    need(r['packet_total_bytes']==(4194304 if full_control else 8388608 if horizon==1 else 41943040) and r['artifact_bytes']==c['resources']['artifact_bytes']
         and r['gpu_total_mib']==c['resources']['gpu_total_mib']
         and r['gpu_used_mib_exclusive']==c['resources']['gpu_used_mib_exclusive'],
         'WP2 native resource contract')
    t._exclusive_directory(slot)
    def save(name,value):return write_packet(slot/name,b.canon(value),16777216)
    save('claim.json',dict(auth=auth,pid=os.getpid()))
    child=t._run_monitored_child(t._exclusive_directory(slot/'monitor'),_wp2_argv('wp2_native_worker',horizon=horizon,full_control=full_control),
        cwd=root,environ=dict(os.environ),sample=lambda:t.production_gpu_sample(c),
        deadline_seconds=r['deadline_seconds'],interval_seconds=r['sample_interval_seconds'],log_cap=r['log_bytes'])
    review=None;error=None
    if child['group_quiescent'] is True:
        try:
            inputs=b._historical_inputs(root,seal['r15_archive'])
            import numpy as np
            candidate=np.frombuffer(bytes.fromhex(p['candidate_target_hex']),dtype=np.float32).copy() if horizon==1 or full_control else None
            validate=lambda i,raw,ops:reconcile_wp2_packet(raw,ops,inputs,c['limits'],evidence['setup'],i,
                                    horizon=horizon,candidate_target=candidate,full_control=full_control)
            if (slot/'controls').exists():
                review=read_wp2_prefix(slot/'controls',auth['plan_sha256'],validate,limits=c['limits'],horizon=horizon,full_control=full_control)
            total=0
            for path in slot.rglob('*'):
                need(not path.is_symlink(),'WP2 native evidence symlink')
                if path.is_file():total+=path.stat().st_size
                else:need(path.is_dir(),'WP2 native evidence type')
            need(total<=r['artifact_bytes'],'WP2 native aggregate artifact cap')
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            error=type(exc).__name__+': '+str(exc)[:1024]
    complete=bool(child['status']=='CHILD_EXIT_ZERO' and child['group_quiescent'] is True
                  and error is None and review and (review['full_control_complete'] if full_control else
                      review['matched_inventory_complete'] and review['matched_parity_verified']))
    if complete:
        try:
            need(t._stop_log_bytes(slot/'candidate.json')==b.canon(review),'WP2 independent candidate reconciliation')
            monitor=t.read_gradient_monitor(slot/'monitor',_wp2_argv('wp2_native_worker',horizon=horizon,full_control=full_control),c,
                b.sha(t._stop_log_bytes(slot/'monitor'/'dispatch.json')),
                b.sha(t._stop_log_bytes(slot/'monitor'/'child_result.json')))
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            error=type(exc).__name__+': '+str(exc)[:1024];complete=False;monitor=None
    else:monitor=None
    result=dict(auth=auth,child=child,review=review,monitor=monitor,error=error,
        matched_diagnostic_complete=complete and not full_control,mode_preference='M1_COMPATIBILITY_CANDIDATE' if complete and not full_control else None,
        historical_fullstate_restored=False,scientific_acceptance=False,production_authorized=False,retry_allowed=False)
    if full_control:result['full_control_diagnostic_complete']=complete
    save('exit.json' if complete else 'stop.json',result)
    print('WP2_NATIVE_RESULT '+b.canon(result).decode(),flush=True)
    need(complete,'WP2 native STOP')
    return result


def wp3_retired_markers(root,*,full_control=False,canonical=False,wp4=False,wp5=False,r5_reset=False):
    """Exact consumed marker bytes, classified separately from seeds.

    WP5 opts into the consumed R4 identity; R4 canonical seal reconstruction
    must keep wp5=False so current markers do not collide with its own scope.
    """
    from pathlib import Path
    from .lf1_p1_chain import read_packet
    need(type(r5_reset) is bool and (not r5_reset or wp5),'WP5 R5 retired marker scope')
    need(type(full_control) is bool and type(canonical) is bool and (not canonical or full_control) and
         type(wp4) is bool and (not wp4 or canonical) and type(wp5) is bool and
         (not wp5 or wp4),'WP3 retired marker scope')
    rows=(
        (WP2_SEAL,3924,'91ee8507db9e5639ffb0e198511f677598f0f6e44b920bb21aaebffe455ad102'),
        (WP2_GRANT,755,'a7283ff5258e51238a7248a7440c7ee989bb7c0ea27d03b35d7139d42b79df47'))
    if full_control:
        rows+=((WP3_SEAL,4490,'f247a73e0ac8e5690be8de75134bc1621939e9821c0d009bbf1511f27c844f9f'),
               (WP3_GRANT,754,'9e4b03b2b821ddeeb749efc590f3c143c0fb7cf26e6fc89ac567ba7f845858c4'))
    if canonical:
        rows+=((WP3_FULL_SEAL,4780,'423c4be6fe5b7639a6ade639d872aa3c03e58cf2aac32f73d72ae922f8973794'),
               (WP3_FULL_GRANT,759,'c8cbc964d5261db0f72bc469ba2083b0184ad6409129554847965889533efdec'))
    if wp4:
        rows+=((WP3_CANON_SEAL,5433,'f64727e7504b111a7fc3e7f7fb540a5886f995d78dd50be7fe7823db8f78abfc'),
               (WP3_CANON_GRANT,761,'0e401076dd1854fc8a0e1ea7e79fe1d334c0a3881170c47c974d0afd33192333'))
    result={k:read_packet(Path(root)/k,dict(bytes=n,sha256=s),8192) for k,n,s in rows}
    if wp4:
        # Explicitly classify the consumed WP4 R1 markers. Never delete,
        # overwrite or interpret them as current authority. The R1 STOP
        # reservation is retained outside the repository seed scan.
        for k,n,digest in ((WP4_R1_SEAL,51238,'a8e865d343a682d50816a402866a6aa0dbc7b1684d684dd2ce39fe88ced8a8b6'),
                          (WP4_R1_GRANT,806,'1049dc77e213d775499ce5e9275d2217b7cbea871fdca93d105e49e577151bd4'),
                          (WP4_R2_SEAL,51234,'42820ab0d5732ca16c1fd394132e7d4fe107729a7a23c5072a7b5d6c413c7df4'),
                          (WP4_R2_GRANT,806,'d509caaa5c0ce8d5e76fbf71842905f62bd9ebf07ead01ada2d22a703029eba0'),
                          (WP4_R3_SEAL,51294,'a647c6503405a2121cafd4ffe005c7d0691f6d4dccc7c19bf5dd37303c5a5a83'),
                          (WP4_R3_GRANT,806,'bb49586f1011546060e199c596d539407ecb8b962c1d4285a40173b8f1e45763')):
            result[k]=read_packet(Path(root)/k,dict(bytes=n,sha256=digest),65536)
        old_slot=Path.home()/'lf1_wp4_pre_sgd_once_1049dc77e213d775499ce5e9275d2217b7cbea871fdca93d105e49e577151bd4'
        need(old_slot==old_slot.resolve() and old_slot.is_dir(),'WP4 consumed R1 reservation')
        read_packet(old_slot/'stop.json',dict(bytes=2129,
            sha256='70e0dcf957fb11ae9bdf4bb4a04f417d440aac2b2c0966d9d32b238609f46c81'),65536)
        old_slot=Path.home()/'lf1_wp4_pre_sgd_once_d509caaa5c0ce8d5e76fbf71842905f62bd9ebf07ead01ada2d22a703029eba0'
        need(old_slot==old_slot.resolve() and old_slot.is_dir(),'WP4 consumed R2 reservation')
        read_packet(old_slot/'stop.json',dict(bytes=2310,
            sha256='b624de5c2e6dc569b843426a625446ece5eb3a2f115fdb34f37abc2d2d2a7577'),65536)
        read_packet(old_slot/'physical/controls/00/packet.leaf',dict(bytes=809377,
            sha256='eb486eb1fe534415dc544cdd0eda5822363c90783628b122fc3de6d7fd50a399'),4194304)
        old_slot=Path.home()/WP4_R3_SLOT
        need(old_slot==old_slot.resolve() and old_slot.is_dir(),'WP4 consumed R3 reservation')
        for name,n,digest,cap in (
            ('stop.json',3260,'69e715883f26805cf171b959ab369087f2133e86bc260ca65ba2634c511291c8',65536),
            ('physical/controls/00/packet.leaf',1725510,'07192449b1aff02cd0e232cc65895ca4a8cfb72d133de96342083a58b6f9354f',4194304),
            ('physical/controls/01/packet.leaf',1725510,'8c02583ae5da5a496f8892b04b2eec93b43b938fe6984da230a7529c8bf5b0ce',4194304),
            ('backward/input.leaf',5721087,'6c7ec72239770ce572c8a4a99d0c1409f03fe1793e504cb7ec12a7251008c7b1',16777216)):
            read_packet(old_slot/name,dict(bytes=n,sha256=digest),cap)
    if wp5:
        # Exact R4 consumed evidence, never a production certificate.
        from .native_qualification import exact_json
        for k,n,d in ((WP4_SEAL,52796,'07892fee6fb3a5c45ed7929cbc5c6b688f328db7e91cad220de84bee1583e0ca'),
                      (WP4_GRANT,811,'8be946a19bc94b1a43028ce0fed06943d01c8ce403b9ceafdce980089e86355d')):
            result[k]=read_packet(Path(root)/k,dict(bytes=n,sha256=d),65536)
        slot=Path.home()/'lf1_wp4_pre_sgd_once_8be946a19bc94b1a43028ce0fed06943d01c8ce403b9ceafdce980089e86355d'
        need(slot==slot.resolve() and slot.is_dir(),'WP4 R4 consumed reservation')
        for name,n,d,cap in (
            ('exit.json',20841,'f21efc3e515b6616c0e4bdcc2c3d2ee4a755d31aabc6bd8f799de1d58f966733',65536),
            ('backward/manifest.json',555,'68269cb9f6103fcfb38e38a444e2346b54cffef84d5c2bc59cf337c6e1c4cc39',65536),
            ('backward/input.leaf',5721087,'6c7ec72239770ce572c8a4a99d0c1409f03fe1793e504cb7ec12a7251008c7b1',16777216),
            ('backward/output.leaf',7350771,'e8d0dbef129659a24f97d8d7dca75b71461ed8b81dad7adb75d3b02a456dc063',16777216),
            ('backward/gae.leaf',4000,'17f50de9eac1f6cd755166478309c91e60705ffdbbb02c8c1104e5695a54aeb5',16777216)):
            raw=read_packet(slot/name,dict(bytes=n,sha256=d),cap)
            if name=='exit.json':
                r=exact_json(raw);account=r['stop_accounting']
                need(r['pre_sgd_probe_complete'] is True and r['retry_allowed'] is False and
                     r['independent_gradient_origin_verified'] is False and r['scientific_acceptance'] is False and
                     r['production_authorized'] is False and r['optimizer_updates']==r['committed_training_transitions']==0 and
                     account['backward_completed']==1 and account['activity_complete'] is True and
                     not any(account['completed_counts'].values()) and
                     account['policy_draws_completed']==account['replay_draws_completed']==0 and
                     r['review']['gradient_comparison']['comparison']['actual_gradient_elements']==457979 and
                     r['review']['gradient_comparison']['comparison']['acceptance_gate'] is None,
                     'WP4 R4 consumed measurement scope')
        # The first WP5 grant is consumed even though it stopped before reset.
        # Bind exact metadata and external STOP; never classify by wildcard.
        for k,n,d in (
            (WP5_CONSUMED_SEAL,11115,'5ce8846d2d8b6198f5d4696e0a24949b8ef598739c4aa8042bd4a27260eb5849'),
            (WP5_CONSUMED_GRANT,812,'d16f4ccf46367a9ac03cba7fef80b2b8cc3f47cc417bd53741a97c160e47ec6c')):
            result[k]=read_packet(Path(root)/k,dict(bytes=n,sha256=d),65536)
        slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_9f8039b7f7bcf5eee5198637b215772f1bc7b0ac93956f91e0e471a53f63f95f')
        need(slot==slot.resolve() and slot.is_dir(),'WP5 consumed initial reservation')
        stopped=exact_json(read_packet(slot/'stop.json',dict(bytes=2209,
            sha256='b085239b10d94a8109baaee292090a531e036ace1005d856d5a27feb3a79ba21'),65536))
        read_packet(slot/'monitor'/'worker.log',dict(bytes=20363,
            sha256='5355c0ee84c48c651458d61cc64c787c1c4dab9ae6431730e1e419729c11a5cb'),65536)
        account=stopped['stop_accounting']
        need(stopped['auth']['plan_sha256']==slot.name[len('lf1_wp5_once_'):] and
             stopped['child']['group_quiescent'] is True and stopped['retry_allowed'] is False and
             stopped['candidate_review_complete'] is False and account['journals']==0 and
             account['training_prefix'] is None and account['committed_optimizer_updates']==0 and
             not any(account['recorded_complete_counts'].values()),
             'WP5 consumed pre-reset STOP scope')
        for k,n,d in (
            (WP5_BOOTSTRAP_CONSUMED_SEAL,11123,'88cf24d17407f422b93c4135ab99665e2c2b44adf3848ad3fe6560eb48cd2e8e'),
            (WP5_BOOTSTRAP_CONSUMED_GRANT,812,'891e287e06ff5fd972ca0ea56ef80fada84baa4f857da9b4daa946c6008f8979')):
            result[k]=read_packet(Path(root)/k,dict(bytes=n,sha256=d),65536)
        slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_9452b5d2a36ff4ef571d2c0aaa7bb6c6c7c0f7e05676316e28983ee145c0e6e5')
        need(slot==slot.resolve() and slot.is_dir(),'WP5 consumed reset reservation')
        stopped=exact_json(read_packet(slot/'stop.json',dict(bytes=2282,
            sha256='7009c2d6d0fab1ec192bef7b357f1630ba50807f1da42a78d13bfa3ebdfc2b50'),65536))
        read_packet(slot/'monitor'/'worker.log',dict(bytes=26609,
            sha256='a21b6a3729f80dc9d045f6135f5f8d8df96a1dedb7a3baf3fba86c122826cd81'),65536)
        marker=exact_json(read_packet(slot/'wp5_stop.json',dict(bytes=236,
            sha256='c370583c4ad2811d902550bac2ea58a41e4a660fe3391ffe0b38bc6c637da0ce'),4096))
        account=stopped['stop_accounting']
        need(stopped['auth']['plan_sha256']==marker['plan_sha256']==slot.name[len('lf1_wp5_once_'):] and
             stopped['child']['group_quiescent'] is True and stopped['retry_allowed'] is False and
             stopped['candidate_review_complete'] is False and account['journals']==1 and
             account['training_prefix'] is None and account['committed_optimizer_updates']==0 and
             account['recorded_complete_counts']==dict(lane_forwards=64,lane_integrations=0,
                 solver_attempts=544,positive_trials=968) and marker['phase']=='initializing' and
             marker['current']==[0,-1] and marker['retry_allowed'] is False,
             'WP5 consumed first-reset lowering STOP scope')
    if r5_reset:
        for k,n,d in ((WP5_SEAL,11121,'2f69bbcc0abe1b56b79f6c5d9cb3b1247cf58896f03fde5aa3589aa658da5fac'),
                      (WP5_GRANT,812,'131d1dcc70ff867fad3cf165e5383b731b8af9851fc776d3bbdcd8068ae989c6')):
            result[k]=read_packet(Path(root)/k,dict(bytes=n,sha256=d),65536)
        slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_1b08609fd3ea2abe70465580953dde2afb16ec3b54fbf6684ec20faeba866ddc')
        need(slot==slot.resolve() and slot.is_dir(),'WP5 R5 consumed precision reservation')
        stopped=exact_json(read_packet(slot/'stop.json',dict(bytes=2285,
            sha256='56739864d6458fb93b02efa203d67d7b1f21ec1493425a0b8f027ba59cd68589'),65536))
        marker=exact_json(read_packet(slot/'wp5_stop.json',dict(bytes=236,
            sha256='c744009234cd8c014642bde3bd7fcccee6a00a89b30dc9d56fef244f76fe5c0d'),4096))
        read_packet(slot/'monitor'/'worker.log',dict(bytes=22461,
            sha256='023d6bc06a5736680d0004c7012d02dd32ae175881c06b58cc6e3d153c78ce86'),65536)
        account=stopped['stop_accounting']
        need(stopped['auth']['plan_sha256']==marker['plan_sha256']==slot.name[len('lf1_wp5_once_'):] and
             stopped['child']['group_quiescent'] is True and stopped['retry_allowed'] is False and
             stopped['candidate_review_complete'] is False and account['journals']==2 and
             account['training_prefix'] is None and account['committed_optimizer_updates']==0 and
             account['recorded_complete_counts']==dict(lane_forwards=128,lane_integrations=0,
                 solver_attempts=1106,positive_trials=1955) and marker['phase']=='initializing' and
             marker['current']==[1,-1] and marker['retry_allowed'] is False,'WP5 R5 consumed precision STOP')
        # Consumed fresh R5 authority: exact historical bytes, never reused.
        for k,n,d in (
            ('docs/research_rules/LF1_WP5_R5_FRESH_STATIC_SEAL.json',14369,
             '202041b3097b03ccf451c020204458dde317056e878ef632684b531eb3dcda31'),
            ('docs/research_rules/LF1_WP5_R5_FRESH_OWNER_ONCE.json',821,
             '36900f91bb4712550235935245109ed79b9958a020f89ff1ea8a8b613baf2b1f')):
            result[k]=read_packet(Path(root)/k,dict(bytes=n,sha256=d),65536)
        slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_e058505b40b82b912c9e255f2039fda7c44184751d223fa8198c9ee72db6b780')
        need(slot==slot.resolve() and slot.is_dir(),'WP5 R5 consumed fresh reservation')
        stopped=exact_json(read_packet(slot/'stop.json',dict(bytes=2339,
            sha256='d5543081d91384864384a39574e310053b0530e35016c79bb8defd81d3c81119'),65536))
        marker=exact_json(read_packet(slot/'wp5_stop.json',dict(bytes=237,
            sha256='14c3f835a001f56332aea6bb80d880e3c347303d08bc992fdff00cc6051d54a3'),4096))
        read_packet(slot/'monitor'/'worker.log',dict(bytes=23946,
            sha256='3d70b35ead029fbd551049d73b7c7ae39cfcacf9cf93d002fac5d4925c34426f'),65536)
        account=stopped['stop_accounting']
        need(stopped['auth']['plan_sha256']==marker['plan_sha256']==slot.name[len('lf1_wp5_once_'):] and
             stopped['child']['group_quiescent'] is True and stopped['retry_allowed'] is False and
             stopped['candidate_review_complete'] is False and account['journals']==14 and
             account['training_prefix'] is None and account['committed_optimizer_updates']==0 and
             account['recorded_complete_counts']==dict(lane_forwards=896,lane_integrations=0,
                 solver_attempts=5926,positive_trials=5926) and marker['phase']=='initializing' and
             marker['current']==[13,-1] and marker['retry_allowed'] is False,'WP5 R5 consumed oracle STOP')
        # The next oracle grant is also consumed. Exact historical scope,
        # including the real producer-alpha failure, cannot be relabelled.
        for k,n,d in (
            ('docs/research_rules/LF1_WP5_R5_ORACLE_STATIC_SEAL.json',15954,
             '3f6627a351190612990bdff0b43be38be6116a92e1b11e3da94b9b8bbf45e711'),
            ('docs/research_rules/LF1_WP5_R5_ORACLE_OWNER_ONCE.json',821,
             '456ef6481270842cc4726256c9e3ed9d646342923d736224952fc137c7857ec4')):
            result[k]=read_packet(Path(root)/k,dict(bytes=n,sha256=d),65536)
        slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_8f40a81c214708e952acaf46c6aa741fd855bbc8086b1ab64e707d03f5d2e61c')
        need(slot==slot.resolve() and slot.is_dir(),'WP5 R5 consumed oracle reservation')
        stopped=exact_json(read_packet(slot/'stop.json',dict(bytes=2346,
            sha256='6d3f3a5b2dea1a637dbe914fd6f2a907f4b21516af8470a2d8f03db16a4ede3d'),65536))
        marker=exact_json(read_packet(slot/'wp5_stop.json',dict(bytes=237,
            sha256='b648675ea8990ca577669cd9cb2ee3d32a8b1beda8839134b9fd67141b606c53'),4096))
        read_packet(slot/'monitor'/'worker.log',dict(bytes=24831,
            sha256='aee06c7bd9016fc455e9d3de4c0c6c3e545fcd46931af8115a07ab5f0a720675'),65536)
        account=stopped['stop_accounting']
        need(stopped['auth']['plan_sha256']==marker['plan_sha256']==slot.name[len('lf1_wp5_once_'):] and
             stopped['child']['group_quiescent'] is True and stopped['retry_allowed'] is False and
             stopped['candidate_review_complete'] is False and account['journals']==37 and
             account['training_prefix'] is None and account['committed_optimizer_updates']==0 and
             account['recorded_complete_counts']==dict(lane_forwards=2368,lane_integrations=0,
                 solver_attempts=15660,positive_trials=15660) and marker['phase']=='initializing' and
             marker['current']==[36,-1] and marker['retry_allowed'] is False,'WP5 R5 consumed producer precision STOP')
        for k,n,d in (
            ('docs/research_rules/LF1_WP5_R5_STABLE_STATIC_SEAL.json',20450,
             '9a4b70547bfef7f664eab423f917e93e52ab375134b1fa0f8af73eac61a36456'),
            ('docs/research_rules/LF1_WP5_R5_STABLE_OWNER_ONCE.json',821,
             '9b39b2527c527e772ffda02d7bd2570ffcb7ccb81e184dcfd0453f7df5d492f5')):
            result[k]=read_packet(Path(root)/k,dict(bytes=n,sha256=d),65536)
        slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_2b01850bd84a87cacc8981b0088440fb14c1f9dccd6d4675bc8379325a566bec')
        need(slot==slot.resolve() and slot.is_dir(),'WP5 R5 consumed stable reservation')
        stopped=exact_json(read_packet(slot/'stop.json',dict(bytes=2702,
            sha256='d9aee253e12b01884a89f7aa7d53b570a251e53cf7d085d15e48ab48e962532b'),65536))
        marker=exact_json(read_packet(slot/'wp5_stop.json',dict(bytes=233,
            sha256='4b0492149547d9e90bb2284e74bf96f74aff20639bc04701e351359346fd38da'),4096))
        read_packet(slot/'monitor'/'worker.log',dict(bytes=22966,
            sha256='2ffe7396b31441dd1b4e1c3f6e199c0e61d0aa989cfb2e57a98a9413a783dd12'),65536)
        for name,n,d in (
            ('physical_packet_00.leaf',2680328,'23b92f03f06d57581ed308d810ba6b8f679783c8dba79bfc2f1a60157464e917'),
            ('physical_pre_00.leaf',1622181,'967ea5c7605322163f5ceef2ae4b6ce885a117b3188fb9fe2131baf47600281d'),
            ('control_00.operations/events.jsonl',452,'e35f2d4a96c1da5ea7ce544ad209827e52be5e278cff106f042b82195b0787d4')):
            read_packet(slot/'shard_000'/name,dict(bytes=n,sha256=d),4194304)
        account=stopped['stop_accounting']
        need(stopped['auth']['plan_sha256']==marker['plan_sha256']==slot.name[len('lf1_wp5_once_'):] and
             stopped['child']['group_quiescent'] is True and stopped['retry_allowed'] is False and
             stopped['candidate_review_complete'] is False and account['journals']==129 and
             account['training_prefix']['completed_collection_controls']==0 and
             account['committed_optimizer_updates']==0 and
             account['recorded_complete_counts']==dict(lane_forwards=8256,lane_integrations=0,
                 solver_attempts=54655,positive_trials=54655) and marker['phase']=='collecting' and
             marker['current']==[0,0] and marker['retry_allowed'] is False,'WP5 R5 consumed motion STOP')
    return result


def wp2_retained_r3(root,r3_archive,*,r2_unavailable=False):
    """One canonical R3 retention verification for CPU and future worker."""
    import io,zipfile
    from pathlib import Path
    from . import native_qualification as nq,lf1_r4_diagnostic_binding as b
    from .lf1_r3_archive import regular,safe_path
    from .lf1_p1_chain import read_packet
    root=Path(root).resolve()
    with regular(Path(r3_archive).absolute()) as (f,st):
        need(st.st_size==144536,'WP2 R3 archive size')
        raw=f.read(144537)
    evidence=wp2_r3_archive(raw)
    # Preserve every consumed slot file, including the binary pending packet.
    prefix=next(k.split('/')[1] for k in evidence['metadata'])
    slot=safe_path(root,'m463_runs/'+prefix)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries={n[5:]:z.read(n) for n in z.namelist() if n.startswith('slot/')}
    actual=set()
    need(slot.is_dir(),'WP2 consumed R3 reservation missing')
    for q in slot.rglob('*'):
        need(not q.is_symlink(),'WP2 R3 retention symlink')
        if q.is_file():actual.add(q.relative_to(slot).as_posix())
        else:need(q.is_dir(),'WP2 R3 retention nonregular')
    need(actual==set(entries),'WP2 R3 retained slot inventory')
    for name,value in entries.items():
        path=safe_path(root,'m463_runs/'+prefix+'/'+name)
        need(read_packet(path,dict(bytes=len(value),sha256=b.sha(value)),4*1024*1024)==value,
             'WP2 R3 retained slot identity '+name)
    # Match an optional outer review only by exact bytes in the frozen scan.
    # Unknown JSON is still rejected by the original verifier.
    review=evidence['outer_review'];matches=[]
    for name in nq.seed_scope_paths(root):
        if not name.startswith('m463_runs/') or name in evidence['metadata']:continue
        path=safe_path(root,name)
        if path.stat().st_size!=len(review):continue
        with regular(path) as (f,st):
            if f.read(len(review)+1)==review:matches.append(name)
    need(len(matches)<=1,'WP2 ambiguous outer review retention')
    outer=matches[0] if matches else None
    extra=wp2_r3_archive(raw,root=root,outer_review_path=outer,r2_unavailable=r2_unavailable)['metadata']
    print('WP2_R3_RETENTION '+b.canon(dict(files=len(entries),outer_review_path=outer,
        metadata_count=len(extra),archive_sha256=b.sha(raw),runtime_authorized=False)).decode(),flush=True)
    return raw,evidence,extra


def wp2_cpu_argv(root,r3_archive,r15_archive,kwargs):
    """Canonical CPU child command, reused for exact dispatch verification."""
    import sys
    from pathlib import Path
    from .lf1_r4_diagnostic_binding import canon
    args=[str(Path(root).resolve()),str(Path(r3_archive).absolute()),
          '' if r15_archive is None else str(Path(r15_archive).absolute())]
    code=("from research.locomotion_foundation.lf1_r4_candidate import wp2_final_static;"
          "import sys,json; a=sys.argv[1:]; kw=dict(r15_archive=a[2] or None);"
          "kw.update(json.loads(a[3])); wp2_final_static(a[0],a[1],**kw)")
    return [sys.executable,'-B','-c',code,*args,canon(kwargs).decode()]


def wp2_final_static(root, r3_archive, *, r15_archive=None, abstract_log=None, abstract_out=None, abstract_log_identity=None, integrated_out=None,wp3_archive=None,wp3_m1_archive=None,wp3_full_archive=None):
    """Integrated CPU host admission or exact-source abstract model preflight.

    Default route retains the original full test suite. An explicit accepted
    static log selects the CPU-only model/template trace route. Neither
    branch authorizes a numerical candidate forward, Euler, reset or SGD.
    """
    import os,sys,hashlib,zipfile,io
    from pathlib import Path
    from . import native_qualification as nq
    from . import lf1_r4_diagnostic_binding as b,lf1_r4_diagnostic_runtime as old
    from .lf1_r3_archive import regular,safe_path
    from .lf1_p1_chain import read_packet
    from .lf1_seed_scope import _r15_function,verify_lf1_seeds
    from .lf1_r4_r15_raw_research import f32_json
    from .source_inventory import inventory,host_bootstrap_identity
    import numpy as np
    root=Path(root).resolve()
    forbidden={'jax','jaxlib','mujoco','mujoco_playground','brax','optax','flax'}
    def fresh():
        need(not any(k.split('.')[0] in forbidden for k in sys.modules),
             'WP2 pre-test import boundary')
    need(Path.cwd()==root==Path(__file__).resolve().parents[2] and
         os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'WP2 fresh CPU checkout')
    fresh()
    full_control=wp3_m1_archive is not None
    canonical=wp3_full_archive is not None
    need(canonical==full_control,'WP3 corrected full-control requires consumed archive')
    need(not full_control or wp3_archive is not None,'WP3 full-control requires both historical archives')
    if integrated_out is not None:
        # One host invocation, two fresh CPU interpreters. Do not import
        # JAX in this coordinator or launch the second stage after STOP.
        from .lf1_p1_transaction import _exclusive_directory,_run_monitored_child
        from .lf1_p1_chain import write_packet
        from .lf1_r4_diagnostic_binding import canon
        import shutil
        need(abstract_log is None and abstract_out is None and abstract_log_identity is None,
             'WP2 integrated route arguments')
        out=Path(integrated_out).absolute()
        need(out==out.resolve() and not out.is_relative_to(root),'WP2 external integrated evidence')
        out=_exclusive_directory(out)
        reports=[]
        for stage in ('static','abstract'):
            kwargs={}
            if stage=='abstract':
                path=out/'static'/'worker.log'
                identity=reports[0]['artifacts']['worker.log']
                kwargs=dict(abstract_log=str(path),abstract_log_identity=identity,
                            abstract_out=str(_exclusive_directory(out/'model')))
            if wp3_archive is not None:kwargs['wp3_archive']=str(Path(wp3_archive).absolute())
            if full_control:kwargs['wp3_m1_archive']=str(Path(wp3_m1_archive).absolute())
            if canonical:kwargs['wp3_full_archive']=str(Path(wp3_full_archive).absolute())
            argv=wp2_cpu_argv(root,r3_archive,r15_archive,kwargs)
            child=_run_monitored_child(_exclusive_directory(out/stage),argv,cwd=root,
                environ=dict(os.environ),sample=lambda:dict(free_bytes=shutil.disk_usage(out).free,
                    cpu_only=True),deadline_seconds=3600,interval_seconds=2,log_cap=16777216)
            reports.append(child)
            need(child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0
                 and child['group_quiescent'] is True,'WP2 integrated '+stage+' STOP')
        receipt=dict(static=reports[0],abstract=reports[1],native_authorized=False,
                     production_authorized=False,scientific_acceptance=False)
        write_packet(out/'integrated.json',canon(receipt),16777216)
        print('WP2_INTEGRATED_CPU_RECEIPT '+canon(receipt).decode(),flush=True)
        return receipt
    boot=host_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    need(not boot['reasons'],'WP2 pinned CPU bootstrap '+str(boot['reasons']))
    need(not inventory()['reasons'],'WP2 installed dependencies')
    def git(*args):return nq.git(root,*args).decode().strip()
    source=git('rev-parse','HEAD');tree=git('rev-parse','HEAD^{tree}')
    need(git('symbolic-ref','--short','HEAD')==nq.BRANCH and
         not git('status','--porcelain','--untracked-files=no'),'WP2 static clean branch')
    for py in sorted((root/'research'/'locomotion_foundation').glob('*.py')):
        compile(py.read_bytes(),str(py),'exec',dont_inherit=True)
    print('WP2_SOURCE_COMPILE_PASS',flush=True)
    c_raw=nq.git(root,'show','HEAD:'+nq.CONTRACT)
    need(b.sha(c_raw)==old.CONTRACT_SHA,'WP2 frozen contract identity')
    c=nq.validate_contract(nq.exact_json(c_raw))
    raw,evidence,extra=wp2_retained_r3(root,r3_archive)
    inputs=b.prepare_inputs(root,r15_archive)
    old.historical_check(inputs)
    old.inspect_binding(evidence['binding'],inputs)
    old.inspect_setup(evidence['setup'],inputs)
    targets={}
    for lane in (4,5,7):
        row=inputs['selected_rows'][b.ROWS.index((lane,0))]
        target=f32_json(np,row['extras']['lf0_target'],(29,))
        targets[str(lane)]=b.sha(target.tobytes(order='C'))
    from .lf1_r4_solver_exit_witness import WP2_PACKET_CAPS
    packet_total=6*WP2_PACKET_CAPS[0]+2*WP2_PACKET_CAPS[1]
    need(packet_total<c['resources']['artifact_bytes'],'WP2 total proposed packet cap')
    plan=dict(schema='LF1_WP2_MATCHED_STATIC_2',source=source,tree=tree,
        contract_sha256=b.sha(c_raw),r3_archive_sha256=b.sha(raw),
        r15_historical_plan_sha256=b.sha(b.canon(inputs['plan'])),
        r15_input_receipts=inputs['receipts'],
        lane_digests={str(k):v for k,v in b.LANE_DIGESTS.items()},target_sha256=targets,
        modes=['M1','M2'],lane_order=[4,5,7],tick=0,research_cap=12,
        positive_trials_per_iteration=6,host_controls=8,lane_controls=12,
        host_forwards=88,lane_forwards=132,host_integrations=80,lane_integrations=120,
        solver_attempts=1584,positive_trials=9504,reset=0,actor=0,optimizer_updates=0,
        static_model_constructions=0,proposed_native_model_constructions=1,
        proposed_resource_ceiling=dict(gpu_total_mib=c['resources']['gpu_total_mib'],
            gpu_used_mib_exclusive=c['resources']['gpu_used_mib_exclusive'],
            deadline_seconds=3600,scalar_packet_bytes=WP2_PACKET_CAPS[0],
            batch_packet_bytes=WP2_PACKET_CAPS[1],packet_total_bytes=packet_total,
            artifact_bytes=c['resources']['artifact_bytes'],
            log_bytes=c['resources']['log_bytes'],sample_interval_seconds=c['resources']['sample_interval_seconds']),
        runtime_authorized=False,scientific_acceptance=False)
    candidate=None
    if wp3_archive is not None:
        from .lf1_r4_solver_exit_witness import read_wp3_stop_archive,WP3_STOP_SHA
        path=Path(wp3_archive).absolute()
        need(path==path.resolve() and not path.is_relative_to(root),'WP3 external prior STOP archive')
        reference=read_wp3_stop_archive(read_packet(path,dict(bytes=68741,sha256=WP3_STOP_SHA),68741),
                                        retained_root=Path.home(),inputs=inputs)
        extra.update(wp3_retired_markers(root,full_control=full_control,canonical=canonical))
        plan=wp3_plan(plan,full_control=full_control,canonical=canonical)
        candidate=np.frombuffer(bytes.fromhex(plan['candidate_target_hex']),dtype=np.float32).copy()
        print('WP3_RETAINED_REFERENCE '+b.canon(reference).decode(),flush=True)
        if full_control:
            from .lf1_r4_solver_exit_witness import read_wp3_m1_evidence,WP3_M1_NATIVE_SHA
            m1_path=Path(wp3_m1_archive).absolute()
            need(m1_path==m1_path.resolve() and not m1_path.is_relative_to(root),'WP3 external M1 archive')
            requested=f32_json(np,inputs['selected_rows'][b.ROWS.index((4,0))]['extras']['lf0_target'],(29,))
            m1=read_wp3_m1_evidence(read_packet(m1_path,dict(bytes=128814,sha256=WP3_M1_NATIVE_SHA),128814),
                                    requested,retained_root=Path.home())
            need(m1['next_successor_conditional_feasible'] is True,'WP3 M1 next-step conditional HOLD')
            print('WP3_M1_RETAINED_REFERENCE '+b.canon(m1).decode(),flush=True)
            if canonical:
                from .lf1_r4_solver_exit_witness import read_wp3_full_stop_archive,WP3_FULL_STOP_SHA
                path=Path(wp3_full_archive).absolute()
                need(path==path.resolve() and not path.is_relative_to(root),'WP3 external full STOP archive')
                stop=read_wp3_full_stop_archive(read_packet(path,dict(bytes=193714,sha256=WP3_FULL_STOP_SHA),193714),
                    requested,retained_root=Path.home())
                print('WP3_FULL_STOP_RETAINED_REFERENCE '+b.canon(stop).decode(),flush=True)
    print('WP2_MATCHED_STATIC_PLAN '+b.canon(plan).decode(),flush=True)
    if abstract_log is not None:
        # The previous exact host run is retained as a prerequisite, never
        # relabeled as a PASS for changed source.
        from contextlib import ExitStack
        import traceback
        from .lf1_r4_r3_held import WarningWitness
        from . import model_binding as mb
        from .lf1_p1_chain import directory
        import re
        from .lf1_p1_transaction import gradient_test_inventory
        need(type(abstract_log_identity) is dict and set(abstract_log_identity)=={'bytes','sha256'},
             'WP2 exact current static log identity required')
        accepted=source;accepted_tree=tree
        log=read_packet(Path(abstract_log).absolute(),abstract_log_identity,16777216)
        lines=log.decode().splitlines()
        count=gradient_test_inventory(root,log)
        need(count>0 and sum(bool(re.fullmatch(r'Ran '+str(count)+r' tests? in [0-9.]+s',s))
             for s in lines)==1 and lines.count('OK')==1,'WP2 exact current regression evidence')
        def entry(tag):
            rows=[x[len(tag)+1:] for x in log.decode().splitlines() if x.startswith(tag+' ')]
            need(len(rows)==1,'WP2 retained receipt '+tag)
            return nq.exact_json(rows[0].encode())
        prior=entry('WP2_MATCHED_STATIC_PLAN')
        final=entry('WP2_FINAL_STATIC_HOST_RECEIPT')
        seed0=entry('LF0_HISTORICAL_SEED_RECEIPT')
        need(entry('LF0_STATIC_ADMISSION_PASS')==dict(source_head=source,source_tree=tree,
             contract_sha256=b.sha(c_raw),focused_count=count),'WP2 current static source receipt')
        archived=entry('LF0_R15_ARCHIVED_CPU_REPLAY')
        need(set(archived)=={'N4','N5'},'WP2 current archived replay inventory')
        for name,n in (('N4',512),('N5',262144)):
            row=archived[name]
            need(row['rows']==n and row['pass'] is True and row['invalid_flat_ids']==[]
                 and row['action_domain'] is True and 0<=row['action_max_error']<=1e-6,
                 'WP2 current archived behavior')
            for key in ('independent','matched','stacked'):
                v=row[key]
                need(v['violations']==v['nonfinite']==0 and v['first_failures']==[]
                     and 0<=v['max_error']<=1e-4,'WP2 current archived numerical replay')
        need(prior==dict(plan,source=accepted,tree=accepted_tree)
             and final==dict(plan_sha256=b.sha(b.canon(prior)),source=accepted,tree=accepted_tree,
                seed_receipt_sha256=b.sha(b.canon(seed0)),integrated_static_regression=True,
                archived_input_identity=True,actual_model_binding=False,actual_abstract_interface=False,
                native_authorized=False,production_authorized=False,scientific_acceptance=False),
             'WP2 exact prior static identity')
        need(git('rev-parse',accepted+'^{tree}')==accepted_tree,'WP2 prior tree')
        # Only this held entrypoint and governance documents may differ.
        changed=git('diff','--name-only','13c8e0a9bd7cacf79935fd5c82dc6bb0e31a146c',source).splitlines()
        permitted={'research/locomotion_foundation/lf1_r4_candidate.py',
            'research/locomotion_foundation/test_lf1_r4_candidate.py',
            'research/locomotion_foundation/lf1_r4_solver_exit_witness.py',
            'docs/research_rules/CURRENT_STATE.md','docs/research_rules/ACTIVE_EXPERIMENT.md',
            'docs/research_rules/TASK_LEDGER.md','docs/research_rules/CHANGELOG.md',
            'docs/research_rules/EVIDENCE_INDEX.md','docs/research_rules/LF1_P1_R4_DESIGN.md'}
        if wp3_archive is not None:permitted.update((WP2_SEAL,WP2_GRANT))
        if full_control:permitted.update((WP3_SEAL,WP3_GRANT))
        if canonical:permitted.update((WP3_FULL_SEAL,WP3_FULL_GRANT))
        need(set(changed)<=permitted and git('rev-parse','HEAD:G1_RESEARCH_RULES.md')==nq.ROOT_BLOB,
             'WP2 abstract source scope')
        need(git('merge-base',source,'a3b9f64d4521f4400070298322dea0b7413b7bdf')==
             'a3b9f64d4521f4400070298322dea0b7413b7bdf','WP2 reviewed precision ancestry')
        seed=verify_lf1_seeds(root,c,extra=extra)
        need(b.canon(seed)==b.canon(seed0),'WP2 abstract seed drift')
        fresh()
        out=directory(Path(abstract_out).resolve())
        need(not out.is_relative_to(root) and not any(out.iterdir()),'WP2 fresh external abstract evidence')
        # Reuse canonical loader projection; the only semantic changes are
        # its explicit CPU backend/bootstrap and its CPU-only admission.
        # Do not call or grant any historical native role.
        def guard():
            need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
                 and 'LF0_NATIVE_ROLE' not in os.environ and git('rev-parse','HEAD')==source,
                 'WP2 CPU abstract guard')
        loader=_cpu_abstract_loader(guard)
        print('WP2_ABSTRACT_MODEL_BEGIN '+b.canon(dict(model_constructions=1,templates=1,
              reset=0,logical_candidate_forwards=0,integrations=0,native_authorized=False)).decode(),flush=True)
        api=loader(root,c,out)
        jax=api['jax']
        need(jax.__version__=='0.4.35' and not jax.config.x64_enabled,'WP2 abstract baseline precision')
        from jax.experimental import enable_x64
        from mujoco.mjx._src import types
        with ExitStack() as stack:
            # Same process-local adapter installation as the historical
            # diagnostic, restricted to the installers' legacy role check.
            # No historical worker/loader/authorization is invoked.
            guard()
            os.environ['LF0_NATIVE_ROLE']='worker'
            try:
                for key,installer in [('collision_adapter',mb.install_plane_box_adapter),
                    ('solver_adapter',mb.install_cpu_style_solver_adapter),
                    ('spatial_force_adapter',mb.install_spatial_force_adapter)]:
                    api[key],restore=installer(root,c,api);stack.callback(restore)
            finally:
                os.environ.pop('LF0_NATIVE_ROLE',None)
            guard()
            model=api['env'].mjx_model
            need(int(types.DisableBit.EULERDAMP)==int(api['mj'].mjtDisableBit.mjDSBL_EULERDAMP)
                 ==b.EULERDAMP_BIT==int(model.opt.disableflags),'WP2 abstract Euler enum')
            binding=old.binding_record(inputs,api)
            template=api['mjx'].make_data(model)
            pairs,structure=jax.tree_util.tree_flatten_with_path(template)
            need(len(pairs)==122 and b.sha(str(structure).encode())==old.TREE,'WP2 actual template tree')
            need(b.canon(old._layout(template,inputs))==b.canon(evidence['setup']['layout']),
                 'WP2 actual template topology')
            print('WP2_ABSTRACT_TEMPLATE '+b.canon(dict(binding_sha256=b.sha(b.canon(binding)),
                tree_sha256=old.TREE,leaves=len(pairs),layout=old._layout(template,inputs))).decode(),flush=True)
            reports={}
            with enable_x64():
                bound=bind_wp2_model(api,root,inputs,raw,research_cap=12)
                for mode in plan['modes']:
                    witness=WarningWitness()
                    try:
                        with witness:
                            reports[mode]=bound['archived_interface'](template,research_carry=mode,candidate_target=candidate,full_control=full_control)
                    except (ValueError,TypeError,RuntimeError,NotImplementedError) as exc:
                        traceback.print_exc()
                        reports[mode]=dict(fixed_schema=False,error=type(exc).__name__+': '+str(exc)[:4096])
                    reports[mode]['warning_witness']=witness.receipt()
                    reports[mode]['precision_warning_free']=not any(
                        'scatter inputs have incompatible types' in w['message']
                        for w in reports[mode]['warning_witness']['warnings'])
                    print('WP2_ABSTRACT_MODE '+b.canon(dict(mode=mode,report=reports[mode])).decode(),flush=True)
            need(not jax.config.x64_enabled,'WP2 x64 scope restored')
        guard()
        eligible=[k for k,v in reports.items() if v.get('fixed_schema') is True
                  and v.get('precision_warning_free') is True
                  and v.get('candidate_axis0_roundtrip_verified') is True
                  and v.get('candidate_static_structure_verified') is True
                  and all(x['conservative_packet_bound_bytes']<=WP2_PACKET_CAPS[int(k=='batch')]
                          for k,x in v['interfaces'].items())]
        receipt=dict(source=source,tree=tree,prior_static_source=accepted,
            prior_static_log_sha256=b.sha(log),plan_sha256=b.sha(b.canon(plan)),
            seed_receipt_sha256=b.sha(b.canon(seed)),binding_sha256=b.sha(b.canon(binding)),
            actual_model_binding=True,actual_template_leaves=122,abstract_eligible_modes=eligible,
            historical_fullstate_restored=False,historical_static_aux_identity_verified=False,
            actual_abstract_interface=bool(eligible),both_modes_fixed_schema=len(eligible)==2,
            model_constructions=1,templates=1,reset=0,actor=0,optimizer_updates=0,
            actual_candidate_forward_calls=0,actual_integrations=0,
            native_authorized=False,production_authorized=False,scientific_acceptance=False)
        print('WP2_ABSTRACT_RECEIPT '+b.canon(receipt).decode(),flush=True)
        need(eligible==plan['modes'],'WP2/WP3 abstract interface HOLD')
        return receipt
    need(abstract_out is None and abstract_log_identity is None,'WP2 abstract output without prior log')
    del inputs
    # The original suite owns its own fresh pinned CPU bootstrap.
    seed_receipts=[]
    def verify(path,contract):
        seed=verify_lf1_seeds(path,contract,extra=extra)
        seed_receipts.append(b.sha(b.canon(seed)))
        fresh()
        return seed
    fresh()
    _r15_function(nq.static_admission,verify_seeds=verify)(root)
    import jax,jaxlib
    need(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu'
         and all(d.platform=='cpu' for d in jax.devices()),'WP2 static CPU backend')
    need(len(seed_receipts)==1 and git('rev-parse','HEAD')==source and
         git('rev-parse','HEAD^{tree}')==tree and
         not git('status','--porcelain','--untracked-files=no'),'WP2 static source/seed drift')
    receipt=dict(plan_sha256=b.sha(b.canon(plan)),source=source,tree=tree,
        seed_receipt_sha256=seed_receipts[0],integrated_static_regression=True,
        archived_input_identity=True,actual_model_binding=False,actual_abstract_interface=False,
        native_authorized=False,production_authorized=False,scientific_acceptance=False)
    print('WP2_FINAL_STATIC_HOST_RECEIPT '+b.canon(receipt).decode(),flush=True)
    return receipt


# Distinct WP4 qualification only. No marker is issued by these builders.
# R1 files are immutable consumed authority. New source requires new R2 CPU
# evidence and a distinct Owner GO; no reuse of the old reservation.
WP4_R1_SEAL='docs/research_rules/LF1_WP4_PRE_SGD_STATIC_SEAL.json'
WP4_R1_GRANT='docs/research_rules/LF1_WP4_PRE_SGD_OWNER_ONCE.json'
WP4_R2_SEAL='docs/research_rules/LF1_WP4_PRE_SGD_R2_STATIC_SEAL.json'
WP4_R2_GRANT='docs/research_rules/LF1_WP4_PRE_SGD_R2_OWNER_ONCE.json'
WP4_R3_SEAL='docs/research_rules/LF1_WP4_PRE_SGD_R3_STATIC_SEAL.json'
WP4_R3_GRANT='docs/research_rules/LF1_WP4_PRE_SGD_R3_OWNER_ONCE.json'
WP4_R3_SLOT='lf1_wp4_pre_sgd_once_bb49586f1011546060e199c596d539407ecb8b962c1d4285a40173b8f1e45763'
WP4_SEAL='docs/research_rules/LF1_WP4_PRE_SGD_R4_STATIC_SEAL.json'
WP4_GRANT='docs/research_rules/LF1_WP4_PRE_SGD_R4_OWNER_ONCE.json'
WP4_LEARNER_PACKET_RULE='EXACT_HOST_INT_COUNTER_AND_TYPED_ARRAY_V1'
WP4_SEARCH_RULE='DYADIC_FIRST_FIVE_PREDICTED_LAST_TRIAL_V1'
# Historical full-control scope; not the prospective R4 retained scope.
WP4_SCOPE='TWO_DYNAMIC_M1_CONTROLS_ONE_BACKWARD_ZERO_SGD'
WP4_RETAINED_SCOPE='RETAINED_R3_TRAJECTORY_ONE_BACKWARD_ZERO_PHYSICS_ZERO_SGD'
# Only the actual reserved worker initializes this process-local context,
# before native imports. It never substitutes for per-dispatch Git/claim checks.
_WP4_ACTIVE_WORKER=None


def wp4_native_seal(root,cpu_out,cpu_identity,r3_archive,wp3_pass_archive,r15_archive=None,*,wp5=False,r5_fresh=False):
    """Rebuild a prospective seal from current CPU evidence and retained archives."""
    # C2 correction, codec and collector transport are held engineering
    # paths. No G1 native binding or approved correction resource contract.
    # Do not seal the old point mapping or a held C2 result.
    need(not r5_fresh,'WP5 motion-aware runtime target binding HELD')
    from pathlib import Path
    from . import native_qualification as nq,lf1_r4_diagnostic_binding as b
    from . import lf1_r4_diagnostic_runtime as old
    from .lf1_p1_chain import read_packet
    from .lf1_r4_solver_exit_witness import read_wp4_cpu_admission,read_wp3_pass_archive,WP3_CANON_PASS_SHA,read_wp4_initial
    from .lf1_r4_r15_raw_research import source_reader
    from .source_projection import prepare_native_source
    root=Path(root).resolve()
    def path(x,external=False):
        p=Path(x)
        need(p.is_absolute() and p==p.resolve() and (not external or not p.is_relative_to(root)),
             'WP4 canonical evidence path')
        return str(p)
    cpu_out=path(cpu_out,True);r3_archive=path(r3_archive)
    wp3_pass_archive=path(wp3_pass_archive,True)
    r15_archive=None if r15_archive is None else path(r15_archive)
    out=Path(cpu_out)
    receipt=nq.exact_json(read_packet(out/'integrated.json',cpu_identity,16777216))
    need(type(r5_fresh) is bool and (not r5_fresh or wp5),'WP5 R5 seal scope')
    need(receipt['schema']==('LF1_WP5_R5_FRESH_CPU_1' if r5_fresh else 'LF1_WP5_INTEGRATED_CPU_2' if wp5 else 'LF1_WP4_INTEGRATED_CPU_2') and receipt['status']=='CPU_BOUNDARIES_COMPLETE'
         and receipt['review_error'] is None and receipt['retry_allowed'] is False,
         'WP4 actual integrated CPU receipt')
    for k in ('final_static_admission','runtime_authorized','production_authorized','scientific_acceptance'):
        need(receipt[k] is False,'WP4 CPU receipt scope '+k)
    source=receipt['source'];tree=receipt['tree']
    def git(*x):return nq.git(root,*x)
    need(nq.is_sha(source,40) and nq.is_sha(tree,40) and git('rev-parse',source+'^{tree}').decode().strip()==tree
         and git('symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH
         and git('rev-parse','HEAD:G1_RESEARCH_RULES.md').decode().strip()==nq.ROOT_BLOB
         and not git('status','--porcelain','--untracked-files=no'),'WP4 seal source identity')
    # Only the two prospective authority files may differ from tested source.
    need(set(git('diff','--name-only',source,'HEAD').decode().splitlines())<=({WP5_R5_FRESH_SEAL,WP5_R5_FRESH_GRANT} if r5_fresh else {WP5_SEAL,WP5_GRANT} if wp5 else {WP4_SEAL,WP4_GRANT}),
         'WP4 seal source drift')
    reports=receipt['stages']
    argv={k:wp4_cpu_argv(root,r3_archive,wp3_pass_archive,r15_archive,out,k,
          None if k=='static' else reports['static']['artifacts']['worker.log'],wp5=wp5,r5_fresh=r5_fresh) for k in ('static','abstract')}
    review=read_wp4_cpu_admission(root,out,source,tree,argv,reports,wp5=wp5,r5_fresh=r5_fresh)
    need(review==receipt['independent_review'],'WP4 independent CPU review identity')
    def marker(stage,tag):
        raw=read_packet(out/stage/'worker.log',reports[stage]['artifacts']['worker.log'],16777216)
        rows=[x[len(tag)+1:] for x in raw.decode().splitlines() if x.startswith(tag+' ')]
        need(len(rows)==1,'WP4 seal marker '+tag)
        return nq.exact_json(rows[0].encode())
    p=marker('static','WP4_HELD_PLAN')
    need(p.get('retained_learning',{}).get('scope')==WP4_RETAINED_SCOPE,
         'WP4 R4 requires retained learning-only seal')
    abstract=marker('abstract','WP4_ABSTRACT_BOUNDARY')
    host=marker('static','WP4_HELD_STATIC_RECEIPT')
    need(b.sha(b.canon(p))==review['plan_sha256'],'WP4 plan receipt identity')
    raw=git('show',source+':'+nq.CONTRACT)
    need(b.sha(raw)==old.CONTRACT_SHA==p['contract_sha256'],'WP4 frozen contract')
    c=nq.validate_contract(nq.exact_json(raw))
    caps=dict(controls=0,forwards=0,integrations=0,solver_attempts=0,positive_trials=0,
        policy_draws=0,rng_replay_draws=0,backward_attempts=1,resets=0,optimizer_updates=0,
        committed_training_transitions=0)
    if wp5:
        need(p['frozen_limits']==c['limits'] and p['control_dt']==.02 and p['sim_dt']==.002
             and p['learner_packet_rule']==WP4_LEARNER_PACKET_RULE and p['wp5_contract']==wp5_contract(),
             'WP5 proposal seal binding')
    else:need(p['proposed_caps']==caps and p['proposed_resource_ceiling']==c['resources']
         and p['frozen_limits']==c['limits'] and p['lanes']==1 and p['unroll']==2 and p['mode']=='M1'
         and p['control_dt']==.02 and p['sim_dt']==.002 and p['solver_cap']==12
         and p['target_rule']=='TYPED_C1_CURRENT_POSITION_FIXED_TARGET_STRICT_SAME_SOLVE_STOP'
         and p.get('search_rule')==WP4_SEARCH_RULE
         and p.get('learner_packet_rule')==WP4_LEARNER_PACKET_RULE
         and abstract.get('actual_learner_packet_roundtrip') is True
         and abstract.get('actual_retained_input_roundtrip') is True
         and abstract.get('actual_retained_gradient_abstract') is True
         and p['proposed_leaf_payload_ceiling_bytes']==156*1048576+131072
         and p['proposed_evidence_packet_caps']==dict(physical=4194304,dynamic_target=65536,carry=4194304,learner=16777216),
         'WP4 exact bounded numerical plan')
    r3_raw,evidence,_=wp2_retained_r3(root,r3_archive)
    inputs=b._historical_inputs(root,r15_archive)
    old.historical_check(inputs);old.inspect_binding(evidence['binding'],inputs);old.inspect_setup(evidence['setup'],inputs)
    with source_reader(root,r15_archive) as get:
        initial_raw=get('N4_initial.leaf',7051706)
        _,initial=read_wp4_initial(initial_raw,inputs)
    _,_,prior=read_wp3_pass_archive(read_packet(wp3_pass_archive,
        dict(bytes=320373,sha256=WP3_CANON_PASS_SHA),320373),retained_root=Path.home(),
        inputs=inputs,limits=c['limits'],metadata=evidence['setup'])
    prepared=prepare_native_source()
    projected=wp4_host_projection((root/'research/locomotion_foundation/native_binding.py').read_bytes(),
                                   Path(prepared['source_path']).read_bytes())
    need(p['r3_archive_sha256']==b.sha(r3_raw) and p['r15_input_receipts']==inputs['receipts']
         and p['prior_pass']==prior and p['initial_evidence']==initial
         and p['projection_sha256']=={k:b.sha(v.encode()) for k,v in projected.items()},
         'WP4 exact retained archive and projection binding')
    wp3_retired_markers(root,full_control=True,canonical=True,wp4=True,wp5=wp5,r5_reset=r5_fresh)
    from .lf1_r4_solver_exit_witness import read_wp4_retained_physical,read_wp4_carry
    retained=Path.home()/WP4_R3_SLOT;ci=p['retained_learning']['collection']
    carry=read_wp4_carry(retained/'collection',ci,initial_raw=initial_raw,inputs=inputs)
    need(carry==p['retained_learning']['archived_carry'],'WP4 seal retained carry identity')
    read_wp4_retained_physical(retained,inputs,c['limits'],evidence['setup'],ci)
    if wp5:
        batch=wp4_host_projection((root/'research/locomotion_foundation/native_binding.py').read_bytes(),
                                   Path(prepared['source_path']).read_bytes(),research_batch=True)
        need(not review['replay_deadline_risk'],'WP5 resource risk blocks static seal')
        need(p['wp5_projection_sha256']=={k:b.sha(v.encode()) for k,v in batch.items()},
             'WP5 sealed batch projection')
        from .lf1_p1_transaction import FRESH_TRAIN_ROOT,STAGE_PLAN_SHA
        numerical=dict(scope=p['wp5_contract']['scope'],solver=p['search_rule'],target=p['target_rule'],
            limits=c['limits'],contract_sha256=b.sha(raw),actor_dtype='float32',physics='M1',
            solver_cap=p['solver_cap'],control_dt=p['control_dt'],sim_dt=p['sim_dt'],
            reset_source='LF0_FRESH_ONLY',training_parent=None,retained_training_rows=0,
            train_root=FRESH_TRAIN_ROOT,seed_plan_sha256=STAGE_PLAN_SHA,
            shape=[p['lanes'],p['unroll']],minibatch=abstract['wp5']['learning']['minibatch_shape'],
            requirements=p['wp5_contract'],gpu_uuid=c['resources']['gpu_uuid'],
            actual_binding=abstract['actual_model_binding_sha256'],trace_sha256=b.sha(b.canon(abstract['wp5'])),
            monitored_review_sha256=b.sha(b.canon(review)),cpu_packet_sha256=cpu_identity['sha256'])
        if r5_fresh:
            need(p['search_rule']==WP5_R5_SEARCH_RULE and p['reset_contract']==wp5_r5_reset_contract(),
                 'WP5 R5 fresh sealed reset gate')
            numerical.update(initial_reset_gate=p['reset_contract'],reference_capacity_scope='HISTORICAL_R4_PACKET_PROXY_NOT_R5_NATIVE')
        return dict(schema='LF1_WP5_R5_FRESH_STATIC_SEAL_1' if r5_fresh else 'LF1_WP5_CPU_STATIC_SEAL_2',source=source,tree=tree,
            numerical=numerical,numerical_sha256=b.sha(b.canon(numerical)),
            cpu_out=cpu_out,r3_archive=r3_archive,wp3_pass_archive=wp3_pass_archive,r15_archive=r15_archive,
            plan_sha256=review['plan_sha256'],cpu_review=review,cpu_identity=cpu_identity,
            contract=p['wp5_contract'],projection=p['wp5_projection_sha256'],
            binding_sha256=abstract['actual_model_binding_sha256'],seed_receipt_sha256=host['seed_receipt_sha256'],
            native_authorized=False,production_authorized=False)
    resources=dict(c['resources'],deadline_seconds=min(3600,c['resources']['deadline_seconds']))
    need(p['proposed_leaf_payload_ceiling_bytes']+2*resources['log_bytes']<resources['artifact_bytes'],
         'WP4 aggregate cap headroom')
    acceptance=dict(scope=WP4_RETAINED_SCOPE,strict_physical_excess=0,forbidden_contacts=0,
        retained_input=p['retained_learning']['input'],new_physics=0,gradient_comparison_required=True,
        gradient_numerical_gate=None,
        endpoint_reprojection=False,partial_control_commit=False,reset=0,optimizer_updates=0,
        frozen_limits=c['limits'],quaternion_transport=WP3_CANON_TRANSPORT,
        independent_gradient_origin_required_for_production=True,failure_policy='GLOBAL_STOP_NO_RETRY')
    return dict(schema='LF1_WP4_PRE_SGD_STATIC_SEAL_1',scope=WP4_RETAINED_SCOPE,source=source,tree=tree,
        plan=p,plan_sha256=review['plan_sha256'],cpu_review=review,cpu_identity=cpu_identity,cpu_out=cpu_out,
        r3_archive=r3_archive,wp3_pass_archive=wp3_pass_archive,r15_archive=r15_archive,
        binding_sha256=abstract['actual_model_binding_sha256'],seed_receipt_sha256=host['seed_receipt_sha256'],
        resources=resources,acceptance=acceptance,native_authorized=False,production_authorized=False)


def verify_wp5_owner_chain(root,seal,seal_commit,head,*,reserved=False,r5_fresh=False):
    """Check distinct single-file edges. Never create a marker or activate a worker."""
    from . import native_qualification as nq,lf1_r4_diagnostic_runtime as old
    from .lf1_r4_diagnostic_binding import canon,sha
    def git(*args):return nq.git(root,*args)
    need(type(r5_fresh) is bool,'WP5 R5 authority scope')
    seal_path,grant_path=(WP5_R5_FRESH_SEAL,WP5_R5_FRESH_GRANT) if r5_fresh else (WP5_SEAL,WP5_GRANT)
    need(seal['schema']==('LF1_WP5_R5_FRESH_STATIC_SEAL_1' if r5_fresh else 'LF1_WP5_CPU_STATIC_SEAL_2') and seal['contract']==wp5_contract()
         and nq.is_sha(head,40) and nq.is_sha(seal_commit,40) and nq.is_sha(seal['source'],40)
         and git('rev-parse','HEAD').decode().strip()==head and git('symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH
         and not git('status','--porcelain','--untracked-files=no'),'WP5 authority source')
    old.verify_git_edge(git,seal['source'],seal_commit,seal_path,seal)
    # Rebuild from the exact monitored artifacts, not caller flags or a
    # previously accepted WP4 proposal. No allocation or marker consumption.
    rebuilt=wp4_native_seal(root,seal['cpu_out'],seal['cpu_identity'],seal['r3_archive'],
                           seal['wp3_pass_archive'],seal['r15_archive'],wp5=True,r5_fresh=r5_fresh)
    need(canon(seal)==canon(rebuilt),'WP5 retained CPU seal drift')
    grant=dict(schema='LF1_WP5_R5_FRESH_OWNER_ONCE_1' if r5_fresh else 'LF1_WP5_OWNER_ONCE_2',scope=seal['contract']['scope'],seal_commit=seal_commit,
               numerical_sha256=seal['numerical_sha256'],source=seal['source'],tree=seal['tree'],
               cpu_sha256=seal['cpu_identity']['sha256'],max_rollouts=1,production_authorized=False,
               seal_sha256=sha(canon(seal)),plan_sha256=seal['plan_sha256'],
               learner_acceptance_sha256=sha(canon(seal['contract']['learner_acceptance'])),
               prospective_resource_only=True,actual_resource_qualified=False,
               numerical_approved=True,retry_allowed=False)
    if r5_fresh:
        need(seal['numerical']['solver']==WP5_R5_SEARCH_RULE and
             seal['numerical']['initial_reset_gate']==wp5_r5_reset_contract(),'WP5 R5 fresh authority numerical scope')
    old.verify_git_edge(git,seal_commit,head,grant_path,grant)
    need(not rebuilt['cpu_review']['replay_deadline_risk'],'WP5 pre-update replay projects beyond the deadline')
    from .lf1_p1_transaction import wp5_evidence_parent
    contract=seal['contract']
    parent=wp5_evidence_parent(attempt_bytes=contract['attempt_bytes'],reserve_bytes=contract['reserve_bytes'])
    from pathlib import Path
    # The plan digest binds the existing collector, journals and cold STOP.
    # A previous numerical-digest reservation must not be revived either.
    need(nq.is_sha(seal['plan_sha256'],64) and nq.is_sha(seal['numerical_sha256'],64),
         'WP5 reservation digest')
    slot=Path(parent['path'])/('lf1_wp5_once_'+seal['plan_sha256'])
    legacy_slot=Path(parent['path'])/('lf1_wp5_once_'+seal['numerical_sha256'])
    need(type(reserved) is bool and not legacy_slot.is_symlink() and
         (legacy_slot==slot or not legacy_slot.exists()) and not slot.is_symlink() and
         (slot.is_dir() if reserved else not slot.exists()),'WP5 consumed one-use reservation')
    # The exact Owner edge approves the proposal for one bounded attempt.
    # Static resource feasibility is not actual transaction qualification.
    probe=rebuilt['cpu_review'].get('learner_probe',{})
    projection=rebuilt['cpu_review'].get('combined_reference_projection_ns')
    need(contract['resource_qualified'] is False and contract['numerical_approved'] is False
         and all(probe.get(k) is True for k in ('forward_parity','gradient_proposal_pass',
                                               'adam_proposal_pass','loss_proposal_pass'))
         and type(projection) is int and 0<projection<contract['reference_budget_seconds']*10**9
         and rebuilt['cpu_review'].get('native_overhead_measured') is False,
         'WP5 prospective numerical/resource preflight HELD')
    return slot



# Distinct bounded WP5 scope; no LF1 production authorization.
_WP5_ACTIVE_WORKER=None
_WP5_C2_PHYSICAL_WORKER=None
WP5_PILOT_SCOPE='LF1_WP5_DIRECT_SCRATCH_PPO_256_ONCE'
WP5_CONTINUATION_SCOPE='LF1_WP5_TRAINED_PARENT_CONTINUATION_1'
WP5_CONTINUATION_BRANCH='research/lf1-throughput-storage'


def _wp5_pilot_active():
    return (_WP5_ACTIVE_WORKER is not None and
            _WP5_ACTIVE_WORKER[1][4].get('scope')==WP5_PILOT_SCOPE)


def _wp5_continuation_active():
    return (_WP5_ACTIVE_WORKER is not None and
            _WP5_ACTIVE_WORKER[1][4].get('scope')==WP5_CONTINUATION_SCOPE)


WP5_RETAINED_GROUPED_PROFILE='retained_grouped_v1'


def wp5_grouped_profile_schedule():
    """Exact unpadded 512-input workload, warm and measured at each width."""
    return tuple((width,rep,tuple(range(start,start+width//64)))
                 for width in (64,128,256,512) for rep in (0,1)
                 for start in range(1,9,width//64))


def _wp5_grouped_profile_reserve(journals):
    """Reserve a unique measured group under the existing supervised claim."""
    _,_,slot,seal,auth,_,_=wp5_live_worker()
    profile=seal.get('hardware_profile',{})
    need(profile.get('schema')=='LF1_RETAINED_GROUPED_PROFILE_1' and
         auth.get('hardware_profile') is True and auth['optimizer_updates']==0,
         'WP5 grouped actual profile distinct claim')
    stage=_WP5_ACTIVE_WORKER[4]
    dispatched=stage['dispatches'];schedule=wp5_grouped_profile_schedule()
    offset=int(('recovery',11,60) in dispatched)
    need(stage['rollout']==-1 and 0<=len(dispatched)-offset<len(schedule),'WP5 grouped profile dispatch cap')
    width,rep,ids=schedule[len(dispatched)-offset]
    base=slot/'grouped_probe'/('w%03d_r%d'%(width,rep))
    need(len(journals)==len(ids) and all(isinstance(j,WP2OperationJournal) and
        j.out==base/('shard_%03d'%i)/'control_00.operations' and j.plan==auth['plan_sha256']
        and j.index==0 and j.lanes==64 and j.wp5 and j.full_control and j.compact and
        j.c2_held and j.lane_local and not j.scan_held and not j.wp5_reset and
        j.next==0 and not j.pending and not j.failed
        for j,i in zip(journals,ids)),'WP5 grouped exact per-shard journal scope')
    key=(width,rep,ids)
    need(key not in dispatched,'WP5 grouped repeated dispatch')
    dispatched.add(key)


def _wp5_argv(role,*,r5_fresh=False,pilot_sha256=None,continuation_sha256=None,profile_window=None):
    import sys
    need(role in ('wp5_native_worker','wp5_native_supervise'),'WP5 process role')
    need(type(r5_fresh) is bool,'WP5 R5 process scope')
    need(profile_window is None or (continuation_sha256 is not None and
         (profile_window==WP5_RETAINED_GROUPED_PROFILE or type(profile_window) is int and profile_window in (0,1,2,4,8))),
         'WP5 hardware profile process scope')
    if continuation_sha256 is not None:
        from .lf1_p0 import digest
        need(not r5_fresh and pilot_sha256 is None and digest(continuation_sha256),
             'WP5 continuation process digest')
        return [sys.executable,'-B','-c','from '+__name__+' import '+role+'; '+role+
                '(continuation_sha256='+repr(continuation_sha256)+
                (',profile_window='+repr(profile_window) if profile_window is not None else '')+')']
    if pilot_sha256 is not None:
        from .lf1_p0 import digest
        need(not r5_fresh and digest(pilot_sha256),'WP5 pilot process digest')
        return [sys.executable,'-B','-c','from '+__name__+' import '+role+'; '+role+
                '(pilot_sha256='+repr(pilot_sha256)+')']
    return [sys.executable,'-B','-c','from '+__name__+' import '+role+'; '+role+('(r5_fresh=True)' if r5_fresh else '()')]


def wp5_pilot_plan(root,*,continuation=False,profile_window=None):
    """Bind pilot or distinct trained-parent plan using shared immutable inputs."""
    from pathlib import Path
    from . import native_qualification as nq,model_binding as mb,lf1_p1_transaction as t
    from .lf1_p1_chain import read_packet
    from .lf1_r4_diagnostic_binding import bind_sources,canon,sha
    from .lf1_seed_scope import verify_lf1_seeds
    from .source_projection import prepare_native_source
    root=Path(root)
    need(type(continuation) is bool and (profile_window is None or
         (continuation and (profile_window==WP5_RETAINED_GROUPED_PROFILE or
          type(profile_window) is int and profile_window in (0,1,2,4,8)))),
         'WP5 plan scope')
    branch=WP5_CONTINUATION_BRANCH if continuation else nq.BRANCH
    def git(*args):return nq.git(root,*args)
    source=git('rev-parse','HEAD').decode().strip()
    tree=git('rev-parse','HEAD^{tree}').decode().strip()
    need(root==Path.cwd()==Path(__file__).resolve().parents[2]
         and git('symbolic-ref','--short','HEAD').decode().strip()==branch
         and git('hash-object','G1_RESEARCH_RULES.md').decode().strip()==nq.ROOT_BLOB
         and not git('status','--porcelain','--untracked-files=no'),'WP5 pilot exact source')
    git('merge-base','--is-ancestor','2c7895722c8995688ee34c543ad5a6acf3926087',source)
    raw=git('show','HEAD:'+nq.CONTRACT)
    need(sha(raw)=='db248e2f2f03a5c57556ab954b890ba31d0216424ab226b2151f4539e594ff9a',
         'WP5 pilot frozen physical limits')
    c=nq.validate_contract(nq.exact_json(raw))
    directory=root/'research/locomotion_foundation'
    bind_sources(directory,crb_binding=True)
    r15=root/'m463_runs/lf0_native_r15_capture_994612acbec56389dcc05e64a32d63f414ea8b4c.zip'
    r15_pin=dict(bytes=503361785,sha256='9b27715fe59fc2f01dc70f71e4db8bcaaf90b0bd28ecff39f97c8f0efdfb4774')
    read_packet(r15,r15_pin,512<<20,verify_only=True)
    r3=Path.home()/'lf1_r4_r3_native_a1dec3857e04_tImeWM7K.zip'
    retained,evidence,extra=wp2_retained_r3(root,r3,r2_unavailable=True)
    extra.update(wp3_retired_markers(root,full_control=True,canonical=True,wp4=True,wp5=True,r5_reset=True))
    seed=4042379913 if profile_window is not None else 4042379912 if continuation else 4042379911
    need(seed!=t.FRESH_TRAIN_ROOT,'WP5 separate training/reset root')
    seed_receipt=verify_lf1_seeds(root,c,extra=extra,fresh_seed_availability=True,pilot_seed=seed)
    prepared=prepare_native_source()
    projection=wp4_host_projection((directory/'native_binding.py').read_bytes(),
        Path(prepared['source_path']).read_bytes(),research_batch=True,pilot_held=not continuation,
        continuation_held=continuation,viability_terminal=True,
        viability_rule='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3',lane_local=True)
    contract=wp5_contract(continuation=continuation,pilot_native=not continuation)
    if not continuation:
        t.wp5_evidence_parent(attempt_bytes=contract['attempt_bytes'],reserve_bytes=contract['reserve_bytes'])
    crb=mb.spatial_force_source_witness(root,c,deterministic_crb=True)['deterministic_crb']
    launcher=Path.home()/'Downloads'/('lf1_retained_grouped_profile.sh' if profile_window==WP5_RETAINED_GROUPED_PROFILE else
                                     'lf1_hardware_profile.sh' if profile_window is not None else
                                     'lf1_continuous_ppo.sh' if continuation else 'lf1_direct_scratch_ppo.sh')
    need(launcher.resolve()==launcher and launcher.is_file(),'WP5 pilot launcher identity')
    script=t._stop_log_bytes(launcher)
    need(0<len(script)<=16384,'WP5 pilot launcher size')
    plan=dict(schema=WP5_CONTINUATION_SCOPE if continuation else WP5_PILOT_SCOPE,source=source,tree=tree,contract=contract,
        r3_archive=str(r3),r3_sha256=sha(retained),r15_archive=str(r15),r15_receipt=r15_pin,
        binding_sha256='0518619bde99a16696387ef7bd85d0032266ef20531f764b1fb4def8a8874a02',
        frozen_contract_sha256=sha(raw),seed=seed,seed_sha256=sha(canon(seed_receipt)),
        launcher=dict(path=str(launcher),bytes=len(script),sha256=sha(script)),
        seed_tags=dict(reset=0xC2000002,policy=0xC2000003),
        projection={k:sha(v.encode()) for k,v in projection.items()},crb_adapter=crb,
        search_rule=WP5_R5_SEARCH_RULE,interior_projection='C2_COUPLED_CONTACT_TANGENT',
        scan_point_rule='HOST_POINT_RECHECK_V1',gpu_uuid=c['resources']['gpu_uuid'],
        forward_compile_rule='LAZY_EXACT_ABI_V1',
        joint_proposal_rule='SAME_STATE_JOINT_BRAKING_V1',
        closing_gap_proposal_steps=11,
        point_joint_braking='PREVIOUS_SOLVE_STOPPING_DISTANCE_MULTI_V2',
        joint_hull_proposal_reserve_rad=0.,
        previous_control_joint_braking=True,
        viability_terminal_rule='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3',
        lane_local_rule='ACCEPTED_PREFIX_EVENT_V1',
        retained_training_rows=0,learning_rate=.0001,runtime_authorized=False,
        production_authorized=False,retry_allowed=False)
    if continuation:
        from .lf1_p1_state import PILOT_PARENT_DIRECTORY,PILOT_PARENT_RECEIPT,PILOT_PARENT_FULLSTATE
        from .lf1_p0 import continuation_block_contract
        parent=Path(PILOT_PARENT_DIRECTORY)
        read_packet(parent/'parent.json',PILOT_PARENT_RECEIPT,16777216,verify_only=True)
        read_packet(parent/'parent.leaf',PILOT_PARENT_FULLSTATE,1073741824,verify_only=True)
        plan.update(branch=branch,parent_directory=str(parent),parent_receipt=PILOT_PARENT_RECEIPT,
            parent_fullstate=PILOT_PARENT_FULLSTATE,block_contract=continuation_block_contract(1),
            seed_tags=dict(reset=0xC2000002),policy_rng_rule='RESTORE_EXACT_NO_FOLD_IN',
            reset_rule='RESTORE_256_APPEND_7936_THEN_RETAIN_8192',
            retention_rule='RETAIN_ALL_RAW_UNTIL_APPROVED_COMPACTION')
        if profile_window is not None:
            import os,subprocess
            gpu=subprocess.check_output(['nvidia-smi','-i',plan['gpu_uuid'],
                '--query-gpu=uuid,name,driver_version,memory.total','--format=csv,noheader,nounits'],
                text=True,timeout=5).strip().split(',')
            need(len(gpu)==4 and gpu[0].strip()==plan['gpu_uuid'] and int(gpu[3].strip())==12288,
                 'WP5 hardware profile exact GPU identity')
            allocator={k:os.environ.get(k) for k in ('XLA_PYTHON_CLIENT_PREALLOCATE',
                'XLA_PYTHON_CLIENT_MEM_FRACTION','XLA_PYTHON_CLIENT_ALLOCATOR','TF_GPU_ALLOCATOR','XLA_FLAGS',
                'OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')}
            need(allocator['XLA_PYTHON_CLIENT_PREALLOCATE']=='false' and
                 all(allocator[k] is None for k in ('XLA_PYTHON_CLIENT_MEM_FRACTION',
                      'XLA_PYTHON_CLIENT_ALLOCATOR','TF_GPU_ALLOCATOR')),
                 'WP5 hardware profile explicit allocator environment')
            wp5_reader_environment(os.environ)
            plan['hardware_profile']=dict(schema='LF1_HARDWARE_PROFILE_1',resident_shards=profile_window,
                hardware=dict(gpu_uuid=gpu[0].strip(),gpu_name=gpu[1].strip(),driver=gpu[2].strip(),
                              total_mib=int(gpu[3].strip()),allocator_environment=allocator),
                physical_kernel_lanes=WP5_SHARD,logical_lanes=contract['lanes'],controls=2,
                warmup_controls=1,optimizer_updates=0,training_rows=0,
                total_vram_target_mib=9830,deadline_seconds=contract['rollout_deadline_seconds'],
                storage_cap=128<<30,seed_rule='SAME_PROFILE_ROOT_NO_TRAINING_REUSE')
            if profile_window==WP5_RETAINED_GROUPED_PROFILE:
                from .lf1_r4_solver_exit_witness import wp5_retained_grouped_inputs,read_wp5_stage1_first_solve_stop
                retained_inputs=wp5_retained_grouped_inputs()
                original=Path('/data/nguyenbui/iarl')/('lf1_wp5_continuation_'+retained_inputs['source_plan'])
                recovery=read_wp5_stage1_first_solve_stop(original,retained_inputs['source_plan'],shard=11,recovery_probe=True)
                candidates=recovery['rows'][0]['recovery_probe']['candidates']
                selected=next((x for x in candidates if x['frozen_gradient_screen'] and x['frozen_balance_screen']),None)
                plan['hardware_profile'].update(schema='LF1_RETAINED_GROUPED_PROFILE_1',controls=1,warmup_controls=0,
                    retained_control_shard=1,control_storage_cap=1<<30,max_control_lane_forwards=51*64,
                    max_control_lane_integrations=640,
                    physical_kernel_lanes=512,logical_lanes=512,retained_inputs=retained_inputs,
                    recovery_reference=recovery,recovery_candidate=selected,
                    widths=[64,128,256,512],repeats=2,max_grouped_lane_forwards=4096,
                    max_recovery_lane_forwards=1 if selected is not None else 0,
                    seed_rule='NO_RESET_NO_POLICY_NO_RNG',storage_cap=4<<30)
    return plan,c,retained,evidence


def wp5_recovery_plan(root,evidence):
    """Bind the independently accepted consumed rollout to one optimizer-only run."""
    import re
    from pathlib import Path
    from . import native_qualification as nq,lf1_p1_transaction as t
    from .lf1_p0 import digest,read_journal,replay
    from .lf1_p1_chain import read_packet,PACKET_CAP
    from .lf1_r4_diagnostic_binding import canon,sha
    root=Path(root);evidence=Path(evidence)
    contract=wp5_contract(pilot_native=True);storage=Path(contract['storage'])
    need(root==Path.cwd()==Path(__file__).resolve().parents[2] and evidence.resolve()==evidence and
         evidence.parent==storage and evidence.name.startswith('lf1_pre_sgd_recovery_') and
         not nq.git(root,'status','--porcelain','--untracked-files=no') and
         nq.git(root,'symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH and
         nq.git(root,'hash-object','G1_RESEARCH_RULES.md').decode().strip()==nq.ROOT_BLOB,
         'WP5 recovery exact source and evidence root')
    def inspect(path):
        raw=t._stop_log_bytes(path)
        value=nq.exact_json(raw)
        need(raw==canon(value),'WP5 recovery canonical receipt '+path.name)
        return value,dict(bytes=len(raw),sha256=sha(raw))
    restored,restoration=inspect(evidence/'restoration.json')
    original=restored['original_plan_sha256']
    need(digest(original) and restored['optimizer_updates']==restored['new_physics']==0 and
         restored['reset_seed_bound'] is restored['collector_key_split_verified'] is True and
         restored['runtime_authorized'] is False,'WP5 recovery restored lineage')
    slot=storage/('lf1_wp5_once_'+original)
    parent,parent_receipt=inspect(slot/'plan.json')
    claim,claim_receipt=inspect(slot/'claim.json')
    stop,stop_receipt=inspect(slot/'stop.json')
    stop_phase,stop_phase_receipt=inspect(slot/'wp5_stop.json')
    failure,failure_receipt=inspect(slot/'rollout_00'/'failure.json')
    inventory,inventory_receipt=inspect(evidence/'inventory.json')
    operations,operation_receipt=inspect(evidence/'operation_receipts.json')
    latest,audit=inspect(evidence/'pre_sgd_report.json')
    _,rng_replay=inspect(evidence/'policy_rng_cpu_replay.json')
    journal=read_journal(slot/'journal.jsonl');header=journal[0]['event']['value'];status=replay(header,journal)
    accounting=inventory['stop']
    count=accounting['recorded_complete_counts']
    need(parent_receipt['sha256']==original and parent['schema']==WP5_PILOT_SCOPE and
         parent['contract']==contract and parent['lane_local_rule']=='ACCEPTED_PREFIX_EVENT_V1' and
         header['source']==claim['auth']['head']==parent['source'] and header['contract']==original and
         stop['auth']==claim['auth'] and stop['retry_allowed'] is False and
         stop['child']['group_quiescent'] is True and stop['child']['worker_rc']!=0 and
         stop_phase['phase']=='collected' and stop_phase['plan_sha256']==original and
         stop_phase['error']==failure['type']=='TypeError' and
         failure['message']=='memoryview: casts are restricted to C-contiguous views' and
         status==accounting['training_prefix'] and status['pending']=='pre_sgd' and
         status['charged_control_cap']==contract['controls'] and status['attempted_updates']==0 and
         status['completed_rollouts']==0 and accounting['within_limits'] is True and
         accounting['completed_physical_controls']==contract['controls'] and not accounting['issues'] and
         not accounting['pending'] and not accounting['incomplete_pairs'] and
         latest['pre_sgd_measurements_pass'] is latest['same_solve_viability_verified'] is True and
         latest['rows']==contract['controls'] and latest['physical_plan_sha256']==original and
         latest['lane_integrations']==count['lane_integrations'] and
         latest['partial_terminal_count']==accounting['partial_terminal_count'] and
         len(latest['physical'])==contract['unroll'] and latest['runtime_authorized'] is False,
         'WP5 recovery old STOP and independent acceptance')
    paths=dict(initial='initial_fullstate.leaf',recovered='recovered_fullstate.leaf',
               indexed='collected_boundary.leaf',learner_inputs='learner_inputs.leaf')
    artifacts={k:restored[k] for k in paths}
    for k,name in paths.items():read_packet(evidence/name,artifacts[k],t.CAP,verify_only=True)
    initial=slot/'states'/'boundary_00.leaf'
    initial_receipt=dict(bytes=initial.stat().st_size,sha256=header['initial'])
    read_packet(initial,initial_receipt,t.CAP,verify_only=True)
    rollout,rollout_receipt=inspect(slot/'rollout_00'/'manifest.json')
    need(rollout_receipt['sha256']==inventory['rollout_manifest_sha256'] and
         len(rollout['artifacts'])==inventory['rollout_manifest_entries'] and
         rollout['artifacts']==failure['artifacts'] and
         rollout['artifacts']['weights.leaf']['sha256']==latest['weights_sha256'] and
         (rollout['lanes'],rollout['unroll'])==(contract['lanes'],contract['unroll']),
         'WP5 recovery manifest and rollout dimensions')
    for name,receipt in rollout['artifacts'].items():
        read_packet(slot/'rollout_00'/name,receipt,PACKET_CAP,verify_only=True)
    shards={('shard_%03d'%i) for i in range(contract['lanes']//contract['shard_lanes'])}
    need(set(inventory['shards'])==shards,'WP5 recovery physical shard inventory')
    for shard,files in inventory['shards'].items():
        directory=slot/shard
        need(directory.resolve()==directory and set(files)=={f.name for f in directory.glob('*.leaf')},
             'WP5 recovery physical packet inventory')
        for name,receipt in files.items():
            need(re.fullmatch(r'[a-z0-9_\-]+\.leaf',name) is not None and
                 t._stop_log_bytes(directory/(name+'.receipt'))==canon(receipt),'WP5 recovery packet sidecar')
            read_packet(directory/name,receipt,PACKET_CAP,verify_only=True)
    need(set(operations)=={str(f.relative_to(slot)) for shard in shards
                          for d in (slot/shard).glob('*.operations') for f in d.iterdir()},
         'WP5 recovery operation inventory')
    for name,receipt in operations.items():
        need(re.fullmatch(r'shard_00[0-3]/(?:control|reset)_[0-9]{2}\.operations/[a-z0-9_.]+',name) is not None,
             'WP5 recovery operation path')
        path=slot/name
        need(path.resolve()==path,'WP5 recovery exact operation path')
        read_packet(path,receipt,16777216,verify_only=True)
    raw_contract=nq.git(root,'show','HEAD:'+nq.CONTRACT)
    need(sha(raw_contract)==parent['frozen_contract_sha256'],'WP5 recovery frozen physical contract')
    c=nq.validate_contract(nq.exact_json(raw_contract))
    launcher=Path(parent['launcher']['path'])
    read_packet(launcher,{k:parent['launcher'][k] for k in ('bytes','sha256')},16384,verify_only=True)
    t.wp5_evidence_parent(attempt_bytes=contract['auxiliary_bytes'],reserve_bytes=contract['reserve_bytes'])
    return dict(schema='LF1_WP5_CONTINUE_PRE_SGD_ONCE',source=nq.git(root,'rev-parse','HEAD').decode().strip(),
        tree=nq.git(root,'rev-parse','HEAD^{tree}').decode().strip(),
        contract=wp5_contract(pilot_native=True,scale_aware_ratio=True),
        original_plan_sha256=original,original_claim=claim_receipt,original_stop=stop_receipt,
        original_stop_phase=stop_phase_receipt,original_failure=failure_receipt,
        original_journal_sha256=status['journal_sha256'],original_boundary=initial_receipt,
        original_source=parent['source'],seed=parent['seed'],seed_sha256=parent['seed_sha256'],
        launcher=parent['launcher'],evidence=str(evidence),inventory=inventory_receipt,audit=audit,
        operations=operation_receipt,
        restoration=restoration,policy_rng_cpu_replay=rng_replay,restored=artifacts,rollout_manifest=rollout_receipt,
        physical_accounting=dict(lane_integrations=count['lane_integrations'],
            partial_terminal_count=accounting['partial_terminal_count'],
            correction_lane_forwards=accounting['c2_completed_correction_lane_forwards']),
        recovered_training_rows=contract['controls'],new_collection_controls=0,new_reset_lanes=0,new_policy_draws=0,
        new_lane_forwards=0,new_lane_integrations=0,optimizer_updates=contract['updates'],
        jax_platforms='cuda,cpu',
        runtime_authorized=False,production_authorized=False,retry_allowed=False),c


def wp5_native_context(*,reserved=False,r5_fresh=False,pilot_sha256=None,continuation_sha256=None,profile_window=None):
    """Reconcile the exact WP5 source/seal/grant before any allocation."""
    import os
    from pathlib import Path
    from . import native_qualification as nq,lf1_p1_transaction as t
    from .lf1_r4_diagnostic_binding import canon,sha
    from .lf1_seed_scope import verify_lf1_seeds
    root=Path.cwd()
    need(root==Path(__file__).resolve().parents[2] and 'LF0_NATIVE_ROLE' not in os.environ,
         'WP5 isolated checkout')
    need(type(r5_fresh) is bool and (profile_window is None or continuation_sha256 is not None),
         'WP5 R5 context scope')
    if continuation_sha256 is not None:
        from .lf1_p0 import digest
        need(not r5_fresh and pilot_sha256 is None and digest(continuation_sha256),
             'WP5 exact distinct continuation plan digest')
        plan,c,raw,evidence=wp5_pilot_plan(root,continuation=True,profile_window=profile_window)
        need(sha(canon(plan))==continuation_sha256,'WP5 approved continuation identity')
        slot=Path(plan['contract']['storage'])/('lf1_wp5_continuation_'+continuation_sha256)
        need(slot.resolve()==slot and (slot.is_dir() if reserved else not slot.exists()),
             'WP5 continuation exclusive slot')
        auth=dict(head=plan['source'],scope=WP5_CONTINUATION_SCOPE,plan_sha256=continuation_sha256,
            search_rule=WP5_R5_SEARCH_RULE,branch=plan['branch'],
            parent_sha256=plan['parent_fullstate']['sha256'],
            learner_acceptance_sha256=sha(canon(plan['contract']['learner_acceptance'])),
            prospective_resource_only=True,production_authorized=False)
        if profile_window is not None:auth.update(hardware_profile=True,optimizer_updates=0)
        return root,c,slot,plan,auth,raw,evidence
    if pilot_sha256 is not None:
        from .lf1_p0 import digest
        need(not r5_fresh and digest(pilot_sha256),'WP5 pilot explicit Owner plan SHA256')
        storage=Path(wp5_contract(pilot_native=True)['storage'])
        proposal=storage/('lf1_wp5_recovery_plan_'+pilot_sha256+'.json')
        if proposal.exists() or proposal.is_symlink():
            raw=t._stop_log_bytes(proposal)
            need(sha(raw)==pilot_sha256,'WP5 recovery approved digest')
            requested=nq.exact_json(raw)
            plan,c=wp5_recovery_plan(root,requested['evidence'])
            need(canon(plan)==raw,'WP5 recovery exact plan')
            slot=storage/('lf1_wp5_once_'+pilot_sha256)
            need(slot.resolve()==slot and (slot.is_dir() if reserved else not slot.exists()),
                 'WP5 continuation exclusive slot')
            auth=dict(head=plan['source'],scope=WP5_PILOT_SCOPE,plan_sha256=pilot_sha256,
                original_plan_sha256=plan['original_plan_sha256'],
                learner_acceptance_sha256=sha(canon(plan['contract']['learner_acceptance'])),
                prospective_resource_only=True,production_authorized=False)
            return root,c,slot,plan,auth,None,None
        plan,c,raw,evidence=wp5_pilot_plan(root)
        need(sha(canon(plan))==pilot_sha256,'WP5 pilot approved plan identity')
        slot=Path(plan['contract']['storage'])/('lf1_wp5_once_'+pilot_sha256)
        need(slot.resolve()==slot and (slot.is_dir() if reserved else not slot.exists()),
             'WP5 pilot exclusive slot')
        auth=dict(head=plan['source'],scope=WP5_PILOT_SCOPE,plan_sha256=pilot_sha256,
            search_rule=WP5_R5_SEARCH_RULE,
            learner_acceptance_sha256=sha(canon(plan['contract']['learner_acceptance'])),
            prospective_resource_only=True,production_authorized=False)
        return root,c,slot,plan,auth,raw,evidence
    seal_path,grant_path=(WP5_R5_FRESH_SEAL,WP5_R5_FRESH_GRANT) if r5_fresh else (WP5_SEAL,WP5_GRANT)
    try:
        sb=t._stop_log_bytes(root/seal_path);gb=t._stop_log_bytes(root/grant_path)
    except (OSError,ValueError) as exc:
        raise RuntimeError('WP5 HELD: distinct static seal and Owner grant required') from exc
    seal=nq.exact_json(sb)
    head=nq.git(root,'rev-parse','HEAD').decode().strip()
    seal_commit=nq.git(root,'rev-parse','HEAD^').decode().strip()
    slot=verify_wp5_owner_chain(root,seal,seal_commit,head,reserved=reserved,r5_fresh=r5_fresh)
    c=nq.validate_contract(nq.exact_json(nq.git(root,'show','HEAD:'+nq.CONTRACT)))
    raw,evidence,extra=wp2_retained_r3(root,seal['r3_archive'])
    extra.update(wp3_retired_markers(root,full_control=True,canonical=True,wp4=True,wp5=True,r5_reset=r5_fresh))
    need(not set(extra)&{seal_path,grant_path},'WP5 metadata collision')
    seed=verify_lf1_seeds(root,c,extra={**extra,seal_path:sb,grant_path:gb})
    need(sha(canon(seed))==seal['seed_receipt_sha256'],'WP5 exact seed receipt')
    auth=dict(head=head,seal_commit=seal_commit,seal_sha256=sha(sb),grant_sha256=sha(gb),
        plan_sha256=seal['plan_sha256'],scope=seal['contract']['scope'],
        learner_acceptance_sha256=sha(canon(seal['contract']['learner_acceptance'])),
        numerical_approved=True,prospective_resource_only=True,production_authorized=False)
    if r5_fresh:auth['search_rule']=WP5_R5_SEARCH_RULE
    return root,c,slot,seal,auth,raw,evidence


# Physical-only C2 admission is deliberately disjoint from WP5 scratch PPO.
# The Owner executes the exact pinned launcher; no historical grant is used.
WP5_C2_PHYSICAL_SCOPE='WP5_R6_C2_COUPLED_PHYSICAL_ONLY_ONCE_10'
WP5_C2_SCAN_PHYSICAL_SCOPE='LF1_WP5_C2_SCAN_RETAINED_PHYSICAL_ONCE'


def wp5_scan_physical_plan(root,cpu_directory,r3_archive,r15_archive,source):
    """Bind the first native scan diagnostic to one exact earlier control."""
    import re
    from pathlib import Path
    from . import native_qualification as nq,model_binding as mb
    from .lf1_r4_diagnostic_binding import bind_sources,canon,sha
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_p1_chain import read_packet
    from .lf1_seed_scope import verify_lf1_seeds
    from .lf1_p0 import digest
    root=Path(root); cpu=Path(cpu_directory)
    need(root==Path.cwd()==Path(__file__).resolve().parents[2] and
         nq.git(root,'rev-parse','HEAD').decode().strip()==source and
         nq.git(root,'symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH and
         nq.git(root,'hash-object','G1_RESEARCH_RULES.md').decode().strip()==nq.ROOT_BLOB and
         not nq.git(root,'status','--porcelain','--untracked-files=no'),'WP5 scan exact source')
    nq.git(root,'merge-base','--is-ancestor','b29ba673228bde146bff1d2a75c01ae4106c6e21',source)
    tree=nq.git(root,'rev-parse','HEAD^{tree}').decode().strip()
    need(cpu==cpu.resolve() and cpu.is_relative_to(Path('/data/nguyenbui/iarl')) and cpu.is_dir(),
         'WP5 scan canonical CPU evidence directory')
    receipt=_stop_log_bytes(cpu/'receipt.txt');lines=receipt.decode().splitlines()
    names={'terminal.log','source.txt','evidence/integrated.json','evidence/model/c2_retained_forward.leaf'}
    names.update(f'evidence/{stage}/{file}' for stage in ('static','abstract') for file in
                 ('child_result.json','dispatch.json','resource.jsonl','worker.log'))
    rows=re.findall(r'^([0-9a-f]{64})  (.+)$',receipt.decode(),re.M)
    need(len(rows)==len(names) and {n for _,n in rows}==names and
         all(x in lines for x in ('BODY_RC=0','TEE_RC=0','ZERO_NATIVE=1','ZERO_PPO_SGD=1')),
         'WP5 scan CPU receipt')
    pins=dict((n,h) for h,n in rows)
    def artifact(name,*,verify_only=False):
        path=cpu/name
        need(name in pins and path.resolve()==path and path.is_file(),'WP5 scan CPU artifact identity')
        return read_packet(path,dict(bytes=path.stat().st_size,sha256=pins[name]),268435456,
                           verify_only=verify_only)
    raw=artifact('evidence/integrated.json'); integrated=nq.exact_json(raw)
    need(integrated['source']==source and integrated['tree']==tree and integrated['status']=='CPU_BOUNDARIES_COMPLETE'
         and integrated['review_error'] is None and set(integrated['stages'])=={'static','abstract'} and
         all(integrated[k] is True for k in ('crb_binding','r2_unavailable','fresh_seed_availability')) and
         all(integrated[k] is False for k in ('runtime_authorized','production_authorized','final_static_admission',
                                            'scientific_acceptance','retry_allowed')),
         'WP5 scan matching CPU boundary')
    for stage,child in integrated['stages'].items():
        need(child==nq.exact_json(artifact(f'evidence/{stage}/child_result.json')) and
             child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0 and child['group_quiescent'] is True and
             child['cleanup_error'] is None and child['runtime_authorized'] is False and
             child['committed'] is False,'WP5 scan CPU stage completion')
        for name,pin in child['artifacts'].items():
            location=f'evidence/{stage}/{name}'
            need(pins.get(location)==pin['sha256'] and (cpu/location).stat().st_size==pin['bytes'],
                 'WP5 scan CPU child artifact identity')
    for name in names:artifact(name,verify_only=True)
    q=integrated['independent_review']
    need(q['source']==source and q['tree']==tree and all(q.get(k) is True for k in
         ('cpu_boundaries_verified','c2_first_retry_pass','c2_retained_cpu_fk_disposition_match',
          'pilot_learner_abi_256_32_held','storage_device_matched')) and
         all(q.get(k) is False for k in ('runtime_authorized','production_authorized','resource_qualified','replay_deadline_risk')),
         'WP5 scan independent CPU boundaries')
    def marker(stage,tag):
        found=[s[len(tag)+1:] for s in artifact(f'evidence/{stage}/worker.log').decode().splitlines()
               if s.startswith(tag+' ')]
        need(len(found)==1,'WP5 scan CPU marker '+tag)
        return nq.exact_json(found[0].encode())
    host=marker('static','WP4_HELD_STATIC_RECEIPT');abstract=marker('abstract','WP4_ABSTRACT_BOUNDARY')
    need(host['source']==source and host['tree']==tree and host['c2_scan_resume_witness'] is True and
         host['integrated_static_regression'] is True and q['host_test_count']==500 and
         host['search_rule']==WP5_R5_SEARCH_RULE,'WP5 scan CPU plan identity')
    lower=q['r5_reset_review']['c2_selective_lowering']
    need(lower['device_scan']['rule']==WP5_M1_SCAN_CONTRACT['rule'] and
         lower['device_scan']['actual_integrations']==0 and lower['device_scan_resume']['scan_dispatches']==0 and
         0<lower['device_scan_resume']['witness_output_bytes']<=268435456,
         'WP5 scan exact suffix lowering')
    need(all(Path(p).is_file() and Path(p)==Path(p).resolve() for p in (r3_archive,r15_archive)),
         'WP5 scan canonical R3/R15 archive paths')
    r15_pin=dict(bytes=503361785,sha256='9b27715fe59fc2f01dc70f71e4db8bcaaf90b0bd28ecff39f97c8f0efdfb4774')
    read_packet(r15_archive,r15_pin,512<<20,verify_only=True)
    c=nq.validate_contract(nq.exact_json(nq.git(root,'show','HEAD:'+nq.CONTRACT)))
    bind_sources(root/'research/locomotion_foundation',crb_binding=True)
    crb=mb.spatial_force_source_witness(root,c,deterministic_crb=True)['deterministic_crb']
    need(crb==host['crb_binding'],'WP5 scan deterministic CRB pin')
    r3,evidence,extra=wp2_retained_r3(root,r3_archive,r2_unavailable=True)
    extra.update(wp3_retired_markers(root,full_control=True,canonical=True,wp4=True,wp5=True,r5_reset=True))
    seed=verify_lf1_seeds(root,c,extra=extra,fresh_seed_availability=True)
    need(sha(canon(seed))==host['seed_receipt_sha256'] and sha(r3)==host['r3_archive_sha256'],
         'WP5 scan historical seed and R3 pin')
    prior=Path('/data/nguyenbui/iarl/lf1_wp5_once_8a66e79147f2aad61bcf2f36e353b124e1bfd1eb5c3dc84d743b8bae54abfd60')
    pins_scope10={'claim.json':(11840,'ee34b261c1b832640253e8466688274726c1e1b2241d1ca6caf4d895924fa203'),
        'qualification.result.json':(31234,'1862a5cf9ea681cde46b561853f60dd43052c15680561b60105d3b9b14c5b413'),
        'binding.json':(32214,'0518619bde99a16696387ef7bd85d0032266ef20531f764b1fb4def8a8874a02'),
        'shard_001/physical_packet_04.leaf':(15361759,'fb72f2020e71af1fbb9c9771bff01cc159ee4414cc34b805cc765b698f12855a')}
    for name,(size,pin) in pins_scope10.items():
        read_packet(prior/name,dict(bytes=size,sha256=pin),32<<20,verify_only=True)
    physical_pre=prior/'shard_001/physical_pre_04.leaf'
    pre_pin=dict(bytes=2068913,sha256='0f80ed2752ed572871d58abfa50609b355ab4c9bff05fa6ff64e6939aafbdfe7')
    read_packet(physical_pre,pre_pin,32<<20,verify_only=True)
    need(abstract['actual_model_binding_sha256']==pins_scope10['binding.json'][1] and
         all(digest(v) for v in host['wp5_projection_sha256'].values()),'WP5 scan model/collector pin')
    base=wp5_contract();lanes=WP5_SHARD
    forwards=51*lanes;repro=2*sum((64,16,8,4,2,1))
    binding=nq.exact_json(_stop_log_bytes(prior/'binding.json'))
    parents=binding['identity']['spatial_force_adapter']['topology']['body_parentid']
    return dict(schema=WP5_C2_SCAN_PHYSICAL_SCOPE,source=source,tree=tree,prior_cpu_sha256=sha(raw),
        cpu_archive=str(cpu),r3_archive=str(r3_archive),r15_archive=str(r15_archive),r15_receipt=r15_pin,
        retained_source=str(physical_pre),retained_source_pin=pre_pin,retained_logical_sha256='7047484a33dab64181c451975cfba566823dd786fe08c0b66aa20f57d6c296d7',
        seed_receipt_sha256=host['seed_receipt_sha256'],binding_sha256=abstract['actual_model_binding_sha256'],
        projection=host['wp5_projection_sha256'],search_rule=WP5_R5_SEARCH_RULE,
        interior_projection='C2_COUPLED_CONTACT_TANGENT',crb_adapter=crb,crb_parents=parents,
        dense_factor_reference='FP64_DENSE_BACKWARD_ERROR_V1',newton_direction_reference='FP64_NEWTON_DIRECTION_BACKWARD_ERROR_V1',
        cross_width_rule='LF1_CROSS_WIDTH_EQUIVALENCE_V1',scan_point_rule='HOST_POINT_RECHECK_V1',
        compiled_repro_widths=[64,16,8,4,2,1],compiled_repro_lane_order=[59,56,57,58,2,3,6,7,8,9,10,53,55,62,63,28],
        compiled_repro_packet_cap=32<<20,max_repro_lane_forwards=repro,max_repro_solver_attempts=12*repro,
        max_repro_positive_trials=72*repro,max_total_lane_forwards=forwards+repro,
        max_total_solver_attempts=12*(forwards+repro),max_total_positive_trials=72*(forwards+repro),
        retained_batches=1,fresh_batches=0,shard_lanes=lanes,max_lane_forwards=forwards,
        max_lane_integrations=10*lanes,max_solver_attempts=12*forwards,max_positive_trials=72*forwards,
        max_reset_batches=0,max_reset_lanes=0,max_policy_draws=0,correction_cap=40*lanes,
        shard_bytes=base['shard_bytes'],reserve_bytes=base['reserve_bytes'],attempt_bytes=base['shard_bytes']+(1<<30),
        deadline_seconds=3600,minimum_available_ram_bytes=2<<30,packet_cap=base['packet_cap'],
        gpu_uuid=c['resources']['gpu_uuid'],gpu_used_mib_exclusive=base['gpu_used_mib_exclusive'],
        retained_training_rows=0,backward_attempts=0,optimizer_updates=0,committed_training_transitions=0,
        runtime_authorized=False,training_authorized=False,production_authorized=False,retry_allowed=False),c,r3,evidence


def wp5_c2_physical_plan(root,cpu_archive,r3_archive,r15_archive,source,*,review_only=False):
    """Bind the bounded physical scope, or inspect its inputs on the CPU worktree."""
    import io,os,tarfile
    from pathlib import Path
    from . import native_qualification as nq
    from .lf1_r4_diagnostic_binding import canon,sha
    from .lf1_p1_chain import read_packet
    from .lf1_seed_scope import verify_lf1_seeds
    root=Path(root)
    base='1bcfd85de4c42cf4a832a6fd6c9f4963c41ac395'
    prior_resident_source='38a8a7dcb7e7ceaf712d2b882c1566084130a810'
    need(root==Path.cwd()==Path(__file__).resolve().parents[2] and
         nq.git(root,'rev-parse','HEAD').decode().strip()==source and
         nq.git(root,'symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH and
         nq.git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md').decode().strip()==nq.ROOT_BLOB and
         nq.git(root,'hash-object','G1_RESEARCH_RULES.md').decode().strip()==nq.ROOT_BLOB,
         'WP5 C2 physical exact source')
    need(type(review_only) is bool,'WP5 C2 plan review scope')
    if review_only:
        need(source==prior_resident_source and os.environ.get('JAX_PLATFORMS')=='cpu'
             and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'LF0_NATIVE_ROLE' not in os.environ,
             'WP5 C2 worktree evidence review only')
        source_diff=sha(nq.git(root,'diff','--binary','HEAD','--','research'))
    else:
        need(not nq.git(root,'status','--porcelain','--untracked-files=no'),
             'WP5 C2 physical requires clean tracked source')
    prior_native='4afd1a60f06c639ddb5dafa85ead466b077ac683'
    prior_geometry='b89a792ea4d8cb4622713e71e93c511d5a2b3938'
    prior_compiled='4b870f071bd6bcbbecc94aefaee333c617893fd9'
    prior_crb_source='c322ed814cc5b4bfc39425a34820fb26f12d9ed8'
    prior_pin_repair='66f813d4c846d87061929bd45068492008812420'
    prior_dynamics_source='092ba2920d707c07c67954af4a219f969c5f7ad8'
    prior_ordered_source='b6f6f13d2cc86b012124e44d9dfe4a62aca33e87'
    prior_dense_source='e9dea0daf9f6f546c4caba031f01547abf860ab4'
    prior_newton_source='a55b6dd8350053a9f5f916bf71939acb919e27e3'
    prior_fresh_source='18253bdc07b0c6316ab655864a16c4da7e28e7d3'
    # Previous revision stopped in CPU preflight, before any physical claim.
    prior_interior_preflight='7ec2dd815c68bb1a7429cee66433a5c1c848b390'
    ancestors=(prior_resident_source,prior_interior_preflight,prior_fresh_source,prior_newton_source,prior_dense_source,
               prior_ordered_source,prior_dynamics_source,prior_pin_repair,prior_crb_source,prior_compiled,prior_geometry,prior_native,base)
    need(all(nq.git(root,'rev-parse','HEAD'+'^'*depth).decode().strip()==expected
             for depth,expected in enumerate(ancestors,0 if review_only else 1)),
         'WP5 C2 physical requires exact STOP and streaming CPU ancestors')
    prior_slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_23c27839e677fc183a0351687e99fb4b976904d9d144d1bfcfc46beea3c94189')
    prior_stop=dict(bytes=4081,sha256='228fd8c956fb74e711af74d66aa8fcf6d92649a906e7082a747a5dbdbc4b5aa0')
    stopped=nq.exact_json(read_packet(prior_slot/'qualification.result.json',prior_stop,16777216))
    need(stopped['plan']['source']==prior_native and stopped['full_control_pass'] is False and
         stopped['retry_allowed'] is False and stopped['cold_accounting']['c2_completed_correction_lane_forwards']==207,
         'WP5 C2 exact consumed STOP')
    read_packet(prior_slot/'shard_000'/'physical_packet_00.leaf',
        dict(bytes=16325753,sha256='40c42df05d0ab5a30ff2ca6d98dc32119a0e6394627faea3ec4d3dc2d606a8d9'),
        268435456,verify_only=True)
    geometry_slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_63d897460b30d546e191a7e99654dcd3c2f225f61c0dd118820c63b4b28987ae')
    geometry_stop=dict(bytes=5257,sha256='96fdfc43279bc3486f17fa2f18504bb873c8724cf95e6abb5866b3fb051a5831')
    old_geometry=nq.exact_json(read_packet(geometry_slot/'qualification.result.json',geometry_stop,16777216))
    need(old_geometry['plan']['source']==prior_geometry and not old_geometry['full_control_pass'] and
         not old_geometry['retry_allowed'] and
         old_geometry['cold_accounting']['recorded_complete_counts']==dict(lane_forwards=936,lane_integrations=640,
             positive_trials=4371,solver_attempts=4371),'WP5 C2 exact consumed geometry STOP')
    read_packet(geometry_slot/'shard_000'/'physical_packet_00.leaf',
        dict(bytes=17881653,sha256='df0bb9cd88c7e3c2b70cac463e7f060df074f12c1a2faf7c214bba05c714e6a5'),
        268435456,verify_only=True)
    compiled_slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_9fef8c6fee8906c9c4d9eddaa2ffeea8c3219277af6743e34b17936371751a51')
    compiled_stop=dict(bytes=9893,sha256='25732fd14918cd81bbca9f7b4efb57d9a34c781fe5bbcc389668bb47c8e9034d')
    old_compiled=nq.exact_json(read_packet(compiled_slot/'qualification.result.json',compiled_stop,16777216))
    prior_repro=old_compiled['compiled_repro']
    need(old_compiled['plan']['source']==prior_compiled and not old_compiled['full_control_pass']
         and not old_compiled['retry_allowed'] and not prior_repro['exact'] and
         prior_repro['completed_lane_forwards']==128 and prior_repro['solver_attempts']==748 and
         prior_repro['positive_trials']==748 and prior_repro['diagnostic_integrations']==0 and
         old_compiled['cold_accounting']['recorded_complete_counts']==dict(lane_forwards=0,
             lane_integrations=0,positive_trials=0,solver_attempts=0),
         'WP5 C2 exact consumed compiled STOP')
    prior_packets={
        'input_64.leaf':dict(bytes=5883652,sha256='8b055ca7855ef99926386431c287265cb43c72035568e7941b987cc78da3a8cf'),
        'w64_r0.leaf':dict(bytes=9522680,sha256='a03ac3e5ca2195ebd1d082a7c122357891951c458a2a61f7976282b96c436761'),
        'w64_r1.leaf':dict(bytes=9522680,sha256='8b7f67fc5eab62620b280a5a91084f5e52fe9487c26a760ead3eac568a556987')}
    for name,pin in prior_packets.items():
        read_packet(compiled_slot/'compiled_repro'/name,pin,32<<20,verify_only=True)
    raw_binding=read_packet(compiled_slot/'binding.json',
        dict(bytes=32214,sha256='0518619bde99a16696387ef7bd85d0032266ef20531f764b1fb4def8a8874a02'),16777216)
    parents=nq.exact_json(raw_binding)['identity']['spatial_force_adapter']['topology']['body_parentid']
    need(parents==[0,0,1,2,3,4,5,6,1,8,9,10,11,12,1,14,15,16,17,18,19,20,21,22,16,24,25,26,27,28,29],
         'WP5 C2 exact CRB body topology')
    dynamics_slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_dd2acb41c79ef3e5fdc579207210cce057b4de382dc8bbfb17f37c69ac36b96d')
    dynamics_stop=dict(bytes=12166,sha256='64b938f8a1a6753d19c13fa0b426bc2a379375d0021072e33f49f41ecb93d5d2')
    old_dynamics=nq.exact_json(read_packet(dynamics_slot/'qualification.result.json',dynamics_stop,16777216))
    repro=old_dynamics['compiled_repro']
    need(old_dynamics['plan']['source']==prior_dynamics_source and
         old_dynamics['plan_sha256']==dynamics_slot.name.removeprefix('lf1_wp5_once_') and
         not old_dynamics['retry_allowed'] and not old_dynamics['full_control_pass'] and
         not repro['exact'] and repro['completed_lane_forwards']==128 and
         repro['solver_attempts']==repro['positive_trials']==748 and repro['diagnostic_integrations']==0 and
         len(repro['ordered_crb_checks'])==2 and
         all(x['exact'] and x['body_values']==19840 for x in repro['ordered_crb_checks']) and
         old_dynamics['cold_accounting']['recorded_complete_counts']==dict(lane_forwards=0,
             lane_integrations=0,positive_trials=0,solver_attempts=0),'WP5 C2 exact consumed ordered CRB STOP')
    dynamics_packets={
        'compiled_repro/input_64.leaf':prior_packets['input_64.leaf'],
        'compiled_repro/w64_r0.leaf':dict(bytes=9522680,sha256='56fceda137100beb2f1d62da4b35879a3a499c6165f0f81237e02507ad1cb495'),
        'compiled_repro/w64_r1.leaf':dict(bytes=9522680,sha256='9954158434e92cf8d79da6a6080c9a4d21c5cc52c056f7a5f53e16511ef10fa0'),
        'crb_binding.json':dict(bytes=694,sha256='a8fd0919816d37ff57df43f24f2a532c88a209f3712df50a89f7f87258f21b8f')}
    for name,pin in dynamics_packets.items():
        read_packet(dynamics_slot/name,pin,32<<20,verify_only=True)
    ordered_slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_ca5ceb89cc12cd1ac1e14bdc55dacf0bfab9f8acea5c5cd95c2f61033c678fef')
    ordered_stop=dict(bytes=16092,sha256='28400c08cc768be92ef3f710b179eaa88d7df395726c3d81f917bdf58d51c3f6')
    old_ordered=nq.exact_json(read_packet(ordered_slot/'qualification.result.json',ordered_stop,16777216))
    prior_exact=old_ordered['compiled_repro']
    need(old_ordered['plan']['source']==prior_ordered_source and
         old_ordered['plan_sha256']==ordered_slot.name.removeprefix('lf1_wp5_once_') and
         not old_ordered['retry_allowed'] and not old_ordered['full_control_pass'] and
         prior_exact['complete'] and prior_exact['same_executable_exact'] and prior_exact['ordered_crb_exact'] and
         not prior_exact['cross_width_exact'] and not prior_exact['exact'] and
         prior_exact['completed_lane_forwards']==190 and
         prior_exact['solver_attempts']==prior_exact['positive_trials']==1126 and
         prior_exact['diagnostic_integrations']==0 and
         [x['width'] for x in prior_exact['rows']]==[64,16,8,4,2,1] and
         all(x['repeat_exact'] for x in prior_exact['rows']) and
         all(x['cross_width']['exact'] for x in prior_exact['rows'][1:-1]) and
         prior_exact['rows'][-1]['cross_width']['mismatched_lanes']==[59] and
         old_ordered['cold_accounting']['recorded_complete_counts']==dict(lane_forwards=0,
             lane_integrations=0,positive_trials=0,solver_attempts=0),
         'WP5 C2 exact consumed cross-width STOP')
    ordered_packets={
        'compiled_repro/input_64.leaf':prior_packets['input_64.leaf'],
        'compiled_repro/w64_r0.leaf':dict(bytes=9522680,sha256='15abbece4269a9572871498826fe2b93f6ef85fdbc946ea8bfeb2da09414fb08'),
        'compiled_repro/w64_r1.leaf':dict(bytes=9522680,sha256='15abbece4269a9572871498826fe2b93f6ef85fdbc946ea8bfeb2da09414fb08'),
        'compiled_repro/input_01.leaf':dict(bytes=109842,sha256='d98580334d9a5c106d2b5beb0eb9d7a852cd2b6507f9f1556f0651119832ac83'),
        'compiled_repro/w01_r0.leaf':dict(bytes=173363,sha256='c8265808ab3a58245d062e26862adafeb297894ea5508779d0dd0298ccf32795'),
        'compiled_repro/w01_r1.leaf':dict(bytes=173363,sha256='c8265808ab3a58245d062e26862adafeb297894ea5508779d0dd0298ccf32795'),
        'compiled_repro.review.json':dict(bytes=6759,sha256='ccc7bad6c9d3d5d7ae6132ff2bcbd5dfe77fd4fcef19e7f1b5df5042af1645ba'),
        'crb_binding.json':dict(bytes=1085,sha256='65ac3e9ccb06230dada1b0ed0913adc8011d79e5c80bbee3ba0ecf1d9d5b10e1')}
    for name,pin in ordered_packets.items():
        read_packet(ordered_slot/name,pin,32<<20,verify_only=True)
    dense_slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_eeb3c93484ca5d1414e1533dd0f696046e96d70be4ae1dfe7fc248ccac5046f7')
    dense_stop=dict(bytes=22235,sha256='41c3e520453ec88cfbb4f87ed93fe2920263d4ce419f9f0dea98e56b77addd0b')
    old_dense=nq.exact_json(read_packet(dense_slot/'qualification.result.json',dense_stop,16777216))
    dense_repro=old_dense['compiled_repro']
    need(old_dense['plan']['source']==prior_dense_source and
         old_dense['plan_sha256']==dense_slot.name.removeprefix('lf1_wp5_once_') and
         not old_dense['retry_allowed'] and not old_dense['full_control_pass'] and
         dense_repro['complete'] and dense_repro['same_executable_exact'] and
         dense_repro['ordered_crb_exact'] and dense_repro['dense_factor_pass'] and
         not dense_repro['cross_width_exact'] and not dense_repro['exact'] and
         dense_repro['completed_lane_forwards']==190 and
         dense_repro['solver_attempts']==dense_repro['positive_trials']==1126 and
         dense_repro['diagnostic_integrations']==0 and
         [x['width'] for x in dense_repro['rows']]==[64,16,8,4,2,1] and
         all(x['repeat_exact'] for x in dense_repro['rows']) and
         all(x['cross_width']['exact'] for x in dense_repro['rows'][1:-1]) and
         dense_repro['rows'][-1]['cross_width']['mismatched_lanes']==[59] and
         old_dense['cold_accounting']['recorded_complete_counts']==dict(lane_forwards=0,
             lane_integrations=0,positive_trials=0,solver_attempts=0),
         'WP5 C2 exact consumed dense-factor STOP')
    dense_packets={
        'compiled_repro/input_64.leaf':prior_packets['input_64.leaf'],
        'compiled_repro/w64_r0.leaf':dict(bytes=9522680,sha256='f7fb81376027b1368b88bca4d932093b9def9b522dc763a1dacd28b99ee410ae'),
        'compiled_repro/w64_r1.leaf':dict(bytes=9522680,sha256='f7fb81376027b1368b88bca4d932093b9def9b522dc763a1dacd28b99ee410ae'),
        'compiled_repro/input_01.leaf':dict(bytes=109842,sha256='d98580334d9a5c106d2b5beb0eb9d7a852cd2b6507f9f1556f0651119832ac83'),
        'compiled_repro/w01_r0.leaf':dict(bytes=173363,sha256='4667dfbc5b3fbb1fc10b070dee975c6b749cf012fbb3fb95688b09602a1eb02b'),
        'compiled_repro/w01_r1.leaf':dict(bytes=173363,sha256='4667dfbc5b3fbb1fc10b070dee975c6b749cf012fbb3fb95688b09602a1eb02b'),
        'compiled_repro.review.json':dict(bytes=11256,sha256='b54f9b29f7b994f4e378d32f1f5756ad9015bd55cb48bf181c5d173e15badbcc'),
        'crb_binding.json':dict(bytes=1452,sha256='af30bb5384ab24af24a4bc2e92ec7451a3da9c1ed8cda6ac9a85f47a19a277d5')}
    for name,pin in dense_packets.items():
        read_packet(dense_slot/name,pin,32<<20,verify_only=True)
    newton_slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_5b057f77e25d8ddc195fa4d79892a382338aa44e66a8c3486c78895f61ece19d')
    newton_stop=dict(bytes=25750,sha256='1abeec6580fbaa9a516e39e8058901740fef4e2cc1adc11b2ff3dac3755a560e')
    old_newton=nq.exact_json(read_packet(newton_slot/'qualification.result.json',newton_stop,16777216))
    nr=old_newton['compiled_repro']
    need(old_newton['plan']['source']==prior_newton_source and
         old_newton['plan_sha256']==newton_slot.name.removeprefix('lf1_wp5_once_') and
         not old_newton['retry_allowed'] and not old_newton['full_control_pass'] and
         all(nr[k] is True for k in ('complete','exact','same_executable_exact','cross_width_exact',
             'ordered_crb_exact','dense_factor_pass','newton_direction_pass')) and
         nr['completed_lane_forwards']==190 and nr['solver_attempts']==nr['positive_trials']==1126 and
         nr['diagnostic_integrations']==0 and
         old_newton['cold_accounting']['recorded_complete_counts']==dict(lane_forwards=933,
             lane_integrations=640,positive_trials=4359,solver_attempts=4359),
         'WP5 C2 exact consumed fresh policy scope STOP')
    newton_packets={
        'compiled_repro/input_64.leaf':prior_packets['input_64.leaf'],
        'compiled_repro/w64_r0.leaf':dict(bytes=9522680,sha256='cbb368edf12be56ec99ff35f6243c1148cf991a6f3c212498a0956937ca6f4f8'),
        'compiled_repro/w01_r0.leaf':dict(bytes=173363,sha256='b3161807253749ecbe8a58bcca57818f45c45a725acf7b6c28311174cad9ced4'),
        'compiled_repro.review.json':dict(bytes=12870,sha256='a7631dbba9cd6f9e4d0f511a7191e74178cbd34ba0417a1aea9626d1e2acf60d'),
        'crb_binding.json':dict(bytes=1936,sha256='2a07a7b4205e9566409c5144dc8e87baf2780245e19b3739b85d2b34a62d3a0d'),
        'retained.review.json':dict(bytes=5351,sha256='65b53037794af88882862c8f7277aab439d192508298aec24ef5f23a7141fab7')}
    for name,pin in newton_packets.items():
        read_packet(newton_slot/name,pin,32<<20,verify_only=True)
    retained_review=nq.exact_json(read_packet(newton_slot/'retained.review.json',
        newton_packets['retained.review.json'],16777216))
    need(all(retained_review[k] is True for k in ('accepted_control','all_attempts_replayed','geometry_replayed')) and
         retained_review['compiled_repro']['exact'] is True and
         retained_review['correction_lane_forwards']==229,'WP5 C2 prior retained acceptance')
    fresh_slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_89d819026814781a115aaa7b5d8cca53d53ce81fbd3033ca100e1edded4b5d42')
    fresh_stop=dict(bytes=27132,sha256='ea185b6730393bf601b09df35913fa1fccce5d7093f6334f7c97bfc5a2abf1eb')
    old_fresh=nq.exact_json(read_packet(fresh_slot/'qualification.result.json',fresh_stop,16777216))
    need(old_fresh['plan']['source']==prior_fresh_source and
         old_fresh['plan_sha256']==fresh_slot.name.removeprefix('lf1_wp5_once_') and
         not old_fresh['retry_allowed'] and not old_fresh['full_control_pass'] and
         old_fresh['compiled_repro']['exact'] is True and
         old_fresh['cold_accounting']['recorded_complete_counts']==dict(lane_forwards=2124,
            lane_integrations=1280,positive_trials=10102,solver_attempts=10102) and
         old_fresh['cold_accounting']['c2_completed_correction_lane_forwards']==588,
         'WP5 C2 exact consumed fresh projection STOP')
    fresh_packets={
        'fresh.initial.json':dict(bytes=100,sha256='facdca53fce8518d253528cb67d024bc76a72111bc7b9b35346c01c7a9c46893'),
        'fresh_00.review.json':dict(bytes=5683,sha256='8758abb89d6e112a293d5299df0cf9cfeed1bc847a2e15037650f8d76ada6a20'),
        'fresh_01.preaccept.json':dict(bytes=422,sha256='e448f1cbd8e6bab36d6c601b90e67215ae2c932ba96aff6a32120acc3dcb9d98'),
        'shard_001/physical_packet_01.leaf':dict(bytes=2855015,sha256='52ff9d73cf72d21fd86c24ecb17673940db624eccd821dcdf76c1bea9c712c10'),
        'shard_001/c2_group_01_00.leaf':dict(bytes=6322780,sha256='1ea67cad73877d13148fefd6e3d427cb57063cdbb93f0fb13ab0440a4f7cecf4'),
        'shard_001/physical_pre_01.leaf':dict(bytes=2097244,sha256='2fa287f6c10ef011ea3eebde1a2307bfd4f145834b0b87496f70944335bbfa64'),
        'compiled_repro.review.json':dict(bytes=12870,sha256='9a029ac27a9263414df32d3b6ac614931d6ad88e12462b4ac3bec63449f63a07')}
    for name,pin in fresh_packets.items():
        read_packet(fresh_slot/name,pin,32<<20,verify_only=True)
    a=nq.exact_json(read_packet(fresh_slot/'fresh_00.review.json',fresh_packets['fresh_00.review.json'],16777216))
    b=nq.exact_json(read_packet(fresh_slot/'fresh_01.preaccept.json',fresh_packets['fresh_01.preaccept.json'],16777216))
    need(all(a[k] is True for k in ('accepted_control','full_Data_transport_verified',
         'learning_transport_verified','all_attempts_replayed','geometry_replayed')) and
         a['correction_lane_forwards']==220 and b['accepted_control'] is False and
         b['correction_lane_forwards']==139,'WP5 C2 prior fresh acceptance and STOP')
    resident_digest='1920aa85886b222ee035f0f5cb334985656ea08cb1f35ea8e33dc8b3ce2213bc'
    resident_slot=fresh_slot.with_name('lf1_wp5_once_'+resident_digest)
    resident_stop=dict(bytes=28609,sha256='2869a12e8dc6540dda2fa461dd82039d9a952014e5e9637b0550fb69da463502')
    old_resident=nq.exact_json(read_packet(resident_slot/'qualification.result.json',resident_stop,16777216))
    need(old_resident['schema']=='WP5_R6_C2_INTERIOR_RESIDENT_PHYSICAL_ONLY_ONCE_9' and
         old_resident['plan']['source']==prior_resident_source and
         old_resident['plan_sha256']==resident_digest==sha(canon(old_resident['plan'])) and
         old_resident['plan']['interior_projection']=='FP32_INWARD_EXCESS_V1' and
         all(old_resident[k] is False for k in ('retry_allowed','training_authorized','full_control_pass')) and
         old_resident['compiled_repro']['exact'] is True and
         old_resident['cold_accounting']['committed_optimizer_updates']==0 and
         old_resident['cold_accounting']['recorded_complete_counts']==dict(lane_forwards=2837,
             lane_integrations=1920,positive_trials=12311,solver_attempts=12311),
         'WP5 C2 exact consumed resident STOP')
    resident_packets={
        'claim.json':dict(bytes=10966,sha256='e628ba8dbe914c2dc0fffcf6722fee0249209d77469729ec26e283f328c8ee6e'),
        'shard_001/physical_pre_02.leaf':dict(bytes=2059854,sha256='f5b7afcfcb789a66641b9774bdbc1a9e57bf8c1b5e201edda8909702ce885da7'),
        'shard_001/physical_packet_02.leaf':dict(bytes=2692358,sha256='b54ae16891e700e332a7ef51ce5e68fca826f1bf4e2c20480683e4b026054409'),
        'shard_001/c2_group_02_00.leaf':dict(bytes=5014616,sha256='1a82705aedc7bf426041202c0d18edad1caa23cd7f9fb20733baf917805182db')}
    for name,pin in resident_packets.items():
        read_packet(resident_slot/name,pin,32<<20,verify_only=True)
    tree=nq.git(root,'rev-parse','HEAD^{tree}').decode().strip()
    for x in (cpu_archive,r3_archive,r15_archive):
        p=Path(x);need(p.is_absolute() and p==p.resolve() and p.is_file(),'WP5 C2 physical archive path')
    r15_pin=dict(bytes=503361785,sha256='9b27715fe59fc2f01dc70f71e4db8bcaaf90b0bd28ecff39f97c8f0efdfb4774')
    read_packet(Path(r15_archive),r15_pin,512<<20,verify_only=True)
    prior=dict(bytes=10770246,sha256='60c7760f9eee01f395805ff6fa4e75f303be7d52f75f8e08c7e59f02b56b163f')
    raw=read_packet(Path(cpu_archive),prior,16777216)
    prefix='wp5_r6_canonical_cpu_20261214_133106_fj08zS/'
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as z:
        # This is a digest-pinned archive. Do not extract paths to disk.
        def get(name):return z.extractfile(prefix+name).read()
        lines=get('receipt.txt').decode().splitlines()
        pairs=[x.split('  ',1) for x in lines if '  ' in x]
        need(len(pairs)==12 and len({n for _,n in pairs})==12 and
             all(sha(get(n))==d for d,n in pairs) and
             all(x in lines for x in ('BODY_RC=0','TEE_RC=0','ZERO_NATIVE=1','ZERO_PPO_SGD=1')),
             'WP5 C2 prior CPU archive receipt')
        iraw=get('evidence/integrated.json')
        need(sha(iraw)=='b20039e41bb1c818342e37e61cc91b090814b25bb5808b190b3aeabbb278d463',
             'WP5 C2 prior CPU integrated identity')
        integrated=nq.exact_json(iraw)
        def marker(stage,tag):
            rows=[x[len(tag)+1:] for x in get('evidence/'+stage+'/worker.log').decode().splitlines()
                  if x.startswith(tag+' ')]
            need(len(rows)==1,'WP5 C2 prior CPU marker '+tag)
            return nq.exact_json(rows[0].encode())
        host=marker('static','WP4_HELD_STATIC_RECEIPT')
        abstract=marker('abstract','WP4_ABSTRACT_BOUNDARY')
    review=integrated['independent_review']
    need(integrated['source']==base and integrated['tree']=='dbd8e0aba34c88efd0f67a02b8cd9ae3902d8f9a'
         and integrated['status']=='CPU_BOUNDARIES_COMPLETE' and integrated['review_error'] is None
         and all(integrated[k] is False for k in ('runtime_authorized','production_authorized','scientific_acceptance'))
         and review['c2_first_retry_pass'] and review['c2_compact_actual_parity']
         and review['c2_segmented_shape_bound_within_caps'] and not review['c2_resource_qualified']
         and host['search_rule']==WP5_R5_SEARCH_RULE,
         'WP5 C2 prior physical boundary')
    c=nq.validate_contract(nq.exact_json(nq.git(root,'show','HEAD:'+nq.CONTRACT)))
    from .model_binding import spatial_force_source_witness
    from .lf1_r4_diagnostic_binding import bind_sources
    bind_sources(root/'research/locomotion_foundation',crb_binding=True)
    crb=spatial_force_source_witness(root,c,deterministic_crb=True)['deterministic_crb']
    need(sha(raw_binding)==abstract['actual_model_binding_sha256'],'WP5 C2 historical binding identity')
    r3,evidence,extra=wp2_retained_r3(root,r3_archive)
    extra.update(wp3_retired_markers(root,full_control=True,canonical=True,wp4=True,wp5=True,r5_reset=True))
    seed=verify_lf1_seeds(root,c,extra=extra)
    need(sha(canon(seed))==host['seed_receipt_sha256'] and sha(r3)==host['r3_archive_sha256'],
         'WP5 C2 physical frozen seed and retained identity')
    base_contract=wp5_contract()
    # 1 retained control, 8 fresh controls. Every possible natural fresh
    # reset is charged, even if no episode actually closes.
    n=WP5_SHARD;fresh=8;batches=1+fresh;resets=(1+fresh)*n
    forwards=(51*batches*n+resets)
    plan=dict(schema=WP5_C2_PHYSICAL_SCOPE,source=source,tree=tree,prior_cpu=prior,
        prior_integrated_sha256=sha(iraw),prior_cpu_source=base,prior_native_stop=prior_stop,
        prior_stop_slot=str(prior_slot),prior_geometry_stop=geometry_stop,prior_geometry_slot=str(geometry_slot),
        prior_compiled_stop=compiled_stop,prior_compiled_slot=str(compiled_slot),prior_compiled_packets=prior_packets,
        prior_dynamics_stop=dynamics_stop,prior_dynamics_slot=str(dynamics_slot),prior_dynamics_packets=dynamics_packets,
        prior_ordered_stop=ordered_stop,prior_ordered_slot=str(ordered_slot),prior_ordered_packets=ordered_packets,
        prior_dense_stop=dense_stop,prior_dense_slot=str(dense_slot),prior_dense_packets=dense_packets,
        prior_newton_stop=newton_stop,prior_newton_slot=str(newton_slot),prior_newton_packets=newton_packets,
        prior_fresh_stop=fresh_stop,prior_fresh_slot=str(fresh_slot),prior_fresh_packets=fresh_packets,
        prior_resident_stop=resident_stop,prior_resident_slot=str(resident_slot),prior_resident_packets=resident_packets,
        interior_projection='C2_COUPLED_CONTACT_TANGENT',resident_correction='COMPILED_TREE_CHUNKS_V1',
        crb_adapter=crb,crb_parents=parents,dense_factor_reference='FP64_DENSE_BACKWARD_ERROR_V1',
        newton_direction_reference='FP64_NEWTON_DIRECTION_BACKWARD_ERROR_V1',
        compiled_repro_widths=[64,16,8,4,2,1],
        compiled_repro_lane_order=[59,56,57,58,2,3,6,7,8,9,10,53,55,62,63,28],
        compiled_repro_packet_cap=32<<20,max_repro_lane_forwards=190,
        max_repro_solver_attempts=2280,max_repro_positive_trials=13680,
        max_total_lane_forwards=forwards+190,max_total_solver_attempts=12*(forwards+190),
        max_total_positive_trials=72*(forwards+190),
        geometry_rule='LF0_SELF_GAPS_ONE_STEP_AND_LINEAR_10MS_V1',
        correction_partition=[64,16,8,4,2,1],
        geometry_record_bound_per_attempt=65536,
        max_geometry_fk_evaluations=2*batches*n*(50*61+20),
        max_control_kernel_invocations=batches*(11+40*7),
        max_reset_kernel_invocations=(1+fresh)*7,max_repro_kernel_invocations=12,
        cpu_archive=str(cpu_archive),r3_archive=str(r3_archive),r15_archive=str(r15_archive),r15_receipt=r15_pin,
        seed_receipt_sha256=host['seed_receipt_sha256'],binding_sha256=abstract['actual_model_binding_sha256'],
        projection=host['wp5_projection_sha256'],search_rule=WP5_R5_SEARCH_RULE,
        retained_batches=1,fresh_batches=fresh,shard_lanes=n,
        max_lane_integrations=10*batches*n,max_lane_forwards=forwards,
        max_solver_attempts=12*forwards,max_positive_trials=72*forwards,
        max_reset_lanes=resets,max_reset_batches=1+fresh,max_policy_draws=fresh,
        correction_cap=40*batches*n,shard_bytes=base_contract['shard_bytes'],
        reserve_bytes=base_contract['reserve_bytes'],attempt_bytes=2*base_contract['shard_bytes']+(1<<30),
        deadline_seconds=3600,minimum_available_ram_bytes=2<<30,
        packet_cap=base_contract['packet_cap'],gpu_uuid=c['resources']['gpu_uuid'],
        gpu_used_mib_exclusive=base_contract['gpu_used_mib_exclusive'],
        reference_projection_ns=review['combined_reference_projection_ns'],
        qualification_seed_domain=0xC2000001,retained_training_rows=0,
        backward_attempts=0,optimizer_updates=0,committed_training_transitions=0,
        training_authorized=False,production_authorized=False,retry_allowed=False)
    if review_only:
        need(sha(nq.git(root,'diff','--binary','HEAD','--','research'))==source_diff,
             'WP5 C2 worktree source changed during evidence review')
        plan.update(review_only=True,working_source_diff_sha256=source_diff)
    return plan,c,r3,evidence


def wp5_reader_environment(environ):
    """Shared pre-import reader guard, also enforced before one-use reservation."""
    need(all(environ.get(k)=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')),
         'WP5 CPU reader thread limits')
    return dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')


def _wp5_c2_physical_argv(slot,digest):
    import sys
    return [sys.executable,'-B','-c','from '+__name__+' import wp5_c2_physical_worker; wp5_c2_physical_worker('+repr(str(slot))+','+repr(digest)+')']


def wp5_c2_physical_live(*,out=None,plan_sha256=None,operation=None):
    """Validate C2 access through its physical-only or scratch claim."""
    import os,time
    from pathlib import Path
    from . import lf1_p1_transaction as t
    from .lf1_r4_diagnostic_binding import canon,sha
    if _wp5_pilot_active() or _wp5_continuation_active():
        _,_,slot,plan,auth,_,_=wp5_live_worker(operation=operation)
        continuation=auth['scope']==WP5_CONTINUATION_SCOPE
        if continuation:
            active=_WP5_ACTIVE_WORKER[4]['rollout']
            need(active>=0,'WP5 continuation physical rollout not selected')
            part=slot/('physical_%02d'%active)
        else:part=slot
        if out is not None:
            if plan.get('hardware_profile',{}).get('schema')=='LF1_RETAINED_GROUPED_PROFILE_1':
                need(Path(out)==part/'shard_001','WP5 grouped retained C2 shard only')
            need(Path(out) in {part/('shard_%03d'%i) for i in range(128 if continuation else 4)} and
                 (plan_sha256 is None or plan_sha256==auth['plan_sha256']),'WP5 bounded C2 shard')
        else:need(plan_sha256 is None,'WP5 pilot digest without shard')
        return dict(slot=slot,claim=dict(plan=plan),digest=auth['plan_sha256'])
    ctx=_WP5_C2_PHYSICAL_WORKER
    need(ctx is not None and _WP5_ACTIVE_WORKER is None and ctx['pid']==os.getpid()
         and os.getppid()==ctx['parent'] and os.getsid(0)==os.getpid() and
         time.monotonic()<ctx['claim']['deadline'],'WP5 C2 physical-only worker HELD')
    slot=ctx['slot'];plan=ctx['claim']['plan'];digest=ctx['digest']
    scan=plan['schema']==WP5_C2_SCAN_PHYSICAL_SCOPE
    need(t._stop_log_bytes(slot/'claim.json')==canon(ctx['claim']) and
         t._stop_log_bytes(slot/'monitor'/'dispatch.json')==canon(dict(schema='LF1_HELD_CHILD_1',
             argv_sha256=sha(canon(_wp5_c2_physical_argv(slot,digest))),
             supervisor_pid=ctx['parent'],runtime_authorized=False)) and
         t._stop_log_bytes(slot/'worker_once.json')==canon(dict(pid=ctx['pid'],plan_sha256=digest)),
         'WP5 C2 physical claim drift')
    if out is not None:
        out=Path(out)
        need(out in ((slot/'shard_000',) if scan else (slot/'shard_000',slot/'shard_001')) and
             (plan_sha256 is None or plan_sha256==digest),'WP5 C2 physical shard scope')
    else:need(plan_sha256 is None,'WP5 C2 physical plan without shard')
    if operation is not None:
        need(isinstance(operation,WP2OperationJournal) and operation.wp5 and operation.compact
             and operation.plan==digest and operation.next==0 and not operation.pending and not operation.failed,
             'WP5 C2 physical journal scope')
        part=operation.out.parent
        retained=part==slot/'shard_000'
        fresh=part==slot/'shard_001'
        reset=operation.wp5_reset
        need(operation.scan_held is scan and (not scan or retained and not reset) and
             (retained and not reset and operation.index==0 or fresh and
              0<=operation.index<(plan['max_reset_batches'] if reset else plan['fresh_batches']))
             and operation.c2_held is (not reset) and
             (1<=operation.lanes<=plan['shard_lanes'] if reset and operation.index>0 else
              operation.lanes==plan['shard_lanes']) and
             operation.out.name==('%s_%02d.operations'%('reset' if reset else 'control',operation.index)),
             'WP5 C2 physical bounded dispatch')
        from . import native_qualification as nq
        root=Path.cwd()
        need(nq.git(root,'rev-parse','HEAD').decode().strip()==plan['source'] and
             nq.git(root,'rev-parse','HEAD^{tree}').decode().strip()==plan['tree'] and
             not nq.git(root,'status','--porcelain','--untracked-files=no'),
             'WP5 C2 physical live source drift')
        key=(part.name,reset,operation.index)
        need(key not in ctx['dispatches'],'WP5 C2 physical duplicate dispatch')
        ctx['dispatches'].add(key)
    return ctx


def wp5_c2_fresh_policy_init(jax,jp,networks,stats,specs,seed_domain):
    """One FP32 initialization path for CPU preflight and the physical worker.

    No environment, reset, forward, policy draw or optimizer dispatch.
    Preserve the existing qualification seed and five-way split.
    """
    from .lf1_p1_learner import make_production_network
    from .lf1_p1_transaction import FRESH_TRAIN_ROOT
    need(jax.config.x64_enabled and seed_domain==0xC2000001,
         'WP5 C2 fresh policy outer precision/seed scope')
    with jax.experimental.disable_x64():
        base=make_production_network(jax,jp,networks,stats)
        qual_key=jax.random.fold_in(jax.random.PRNGKey(FRESH_TRAIN_ROOT),seed_domain)
        ak,vk,rk,ck,_=jax.random.split(qual_key,5)
        actor=base.policy_network.init(ak)
        critic=base.value_network.init(vk)
        normalizer=stats.init_state({'state':specs.Array((103,),jp.float32),
                                    'privileged_state':specs.Array((216,),jp.float32)})
        _,key=jax.random.split(ck)
        need(all(x.dtype==jp.float32 for x in jax.tree_util.tree_leaves((actor,critic))),
             'WP5 C2 fresh parameter precision')
        for field in (normalizer.mean,normalizer.std):
            need(set(field)=={'state','privileged_state'} and
                 field['state'].shape==(103,) and field['privileged_state'].shape==(216,) and
                 all(x.dtype==jp.float32 for x in field.values()),
                 'WP5 C2 fresh normalizer precision')
    network=bind_candidate_network(jax,jp,base,wp4_sampling=True)
    need(jax.config.x64_enabled and
         network.policy_network.init is base.policy_network.init and network.value_network is base.value_network,
         'WP5 C2 fresh candidate binding identity')
    return network,(normalizer,actor,critic),rk,key


def wp5_c2_physical_worker(slot,digest):
    """Bounded actual GPU physical qualification, not a learner transaction."""
    import ctypes,os,resource,signal,time
    from pathlib import Path
    from contextlib import ExitStack
    from . import native_qualification as nq,lf1_p1_transaction as t
    from . import lf1_r4_diagnostic_runtime as old,lf1_r4_diagnostic_binding as b,model_binding as mb
    from .lf1_p1_chain import write_packet
    from .fullstate import leaf_packet
    from .lf1_r4_r3_held import WarningWitness
    from .lf1_r4_solver_exit_witness import wp5_reader_group,read_wp2_operations
    from .source_projection import prepare_native_source
    global _WP5_C2_PHYSICAL_WORKER
    root=Path.cwd();slot=Path(slot);pid=os.getppid()
    need(_WP5_C2_PHYSICAL_WORKER is None and _WP5_ACTIVE_WORKER is None and pid>1 and
         ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==pid,
         'WP5 C2 physical parent guard')
    claim=nq.exact_json(t._stop_log_bytes(slot/'claim.json'));p=claim['plan']
    scan=p['schema']==WP5_C2_SCAN_PHYSICAL_SCOPE
    builder=wp5_scan_physical_plan if scan else wp5_c2_physical_plan
    plan,c,r3,evidence=builder(root,p['cpu_archive'],p['r3_archive'],p['r15_archive'],p['source'])
    need(plan==p and b.sha(b.canon(plan))==digest and slot==Path('/data/nguyenbui/iarl')/('lf1_wp5_once_'+digest)
         and claim['parent']==pid and claim['approval']==plan['schema'] and
         0<claim['deadline']-time.monotonic()<=plan['deadline_seconds'] and os.getsid(0)==os.getpid(),
         'WP5 C2 physical claimed plan')
    t._gradient_cmdline(os.getpid(),_wp5_c2_physical_argv(slot,digest))
    wp5_reader_environment(os.environ)
    t.gradient_dependency_inventory(root)
    def save(name,value):return write_packet(slot/name,b.canon(value),16777216)
    save('worker_once.json',dict(pid=os.getpid(),plan_sha256=digest))
    _WP5_C2_PHYSICAL_WORKER=dict(pid=os.getpid(),parent=pid,slot=slot,claim=claim,digest=digest,dispatches=set())
    witness=WarningWitness()
    started=time.monotonic_ns()
    try:
        with witness,ExitStack() as stack:
            wp5_c2_physical_live()
            inputs=b._historical_inputs(root,plan['r15_archive'],crb_binding=True)
            old.historical_check(inputs)
            prepared=prepare_native_source()
            projected=wp4_host_projection((root/'research/locomotion_foundation/native_binding.py').read_bytes(),
                Path(prepared['source_path']).read_bytes(),research_batch=True)
            need({k:b.sha(v.encode()) for k,v in projected.items()}==plan['projection'],'WP5 C2 physical projection')
            scope=dict(vars(nq),require_grant=wp5_c2_physical_live)
            exec(compile(old._loader_source(),'<WP5 C2 physical loader>','exec',dont_inherit=True),scope)
            save('model.begin',dict(model_constructions=1,optimizer_updates=0,physical_only=True))
            api=scope['load_diagnostic'](root,c,slot)
            os.environ['LF0_NATIVE_ROLE']='worker'
            try:
                for key,installer in [('collision_adapter',mb.install_plane_box_adapter),
                    ('solver_adapter',mb.install_cpu_style_solver_adapter),
                    ('spatial_force_adapter',mb.install_spatial_force_adapter)]:
                    if key=='spatial_force_adapter':
                        receipt,undo=installer(root,c,api,deterministic_crb=True)
                        stack.callback(undo)
                        crb=receipt.pop('deterministic_crb')
                        need(crb==plan['crb_adapter'] and receipt['topology']['body_parentid']==plan['crb_parents'],
                             'WP5 C2 actual deterministic CRB binding')
                        # Keep the frozen LF0 spatial receipt intact; bind the
                        # new arithmetic intervention separately, never relabel R15.
                        api[key]=receipt
                        save('crb_binding.json',dict(projection=crb,parents=plan['crb_parents'],
                            legacy_binding_sha256=plan['binding_sha256'],plan_sha256=digest))
                    else:
                        api[key],undo=installer(root,c,api);stack.callback(undo)
            finally:os.environ.pop('LF0_NATIVE_ROLE',None)
            jax,jp,np=api['jax'],api['jp'],api['np']
            need(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and not jax.config.x64_enabled,
                 'WP5 C2 actual GPU identity')
            binding=old.binding_record(inputs,api)
            need(b.sha(b.canon(binding))==plan['binding_sha256'],'WP5 C2 actual binding')
            save('binding.json',binding)
            with jax.experimental.enable_x64():
                if scan:
                    bound=bind_wp2_model(api,root,inputs,r3,research_cap=12,search_rule=WP5_R5_SEARCH_RULE)
                    ledger=dict(limit=plan['correction_cap'],charged=0,pending=None)
                    retained=t.WP5EvidenceCapture(t._exclusive_directory(slot/'shard_000'),jax,np,
                        attempt_bytes=plan['shard_bytes'],reserve_bytes=plan['reserve_bytes'],packet_cap=plan['packet_cap'],
                        external=True,compact=True,c2_segmented=True,c2_budget=ledger)
                    timing={}
                    with wp5_reader_group(timing=timing):
                        row=bound['retained_c2_control'](retained,digest,c['limits'])
                    ms=jax.devices()[0].memory_stats() or {}
                    save('retained.review.json',dict(row,plan_sha256=digest,pool_timing=timing,
                        evidence_resources=retained.resource_report(),
                        worker_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                        allocator_peak_bytes_in_use=ms.get('peak_bytes_in_use'),optimizer_updates=0,
                        retained_training_rows=0))
                    need(row['accepted_control'] is True and ledger['pending'] is None and
                         ledger['charged']==row['correction_lane_forwards'] and
                         retained.resource_report()['within_budget'],'WP5 scan retained physical STOP')
                    wp5_c2_physical_live()
                    need(not any('scatter inputs have incompatible types' in x['message'] for x in witness.receipt()['warnings']),
                         'WP5 C2 native precision warning')
                    return
                # Fail before any retained/native physical forward if the fresh
                # policy initialization or precision binding cannot be constructed.
                network,params,rk,key=wp5_c2_fresh_policy_init(jax,jp,api['networks'],api['stats'],
                    api['specs'],plan['qualification_seed_domain'])
                policy=api['networks'].make_inference_fn(network)(params)
                jax.block_until_ready(params)
                bound=bind_wp2_model(api,root,inputs,r3,research_cap=12,search_rule=WP5_R5_SEARCH_RULE)
                ledger=dict(limit=plan['correction_cap'],charged=0,pending=None)
                def sink(i):
                    return t.WP5EvidenceCapture(t._exclusive_directory(slot/('shard_%03d'%i)),jax,np,
                        attempt_bytes=plan['shard_bytes'],reserve_bytes=plan['reserve_bytes'],
                        packet_cap=plan['packet_cap'],external=True,compact=True,c2_segmented=True,c2_budget=ledger)
                retained=sink(0)
                timing={}
                with wp5_reader_group(live=True,timing=timing):
                    row=bound['retained_c2_control'](retained,digest,c['limits'])
                    save('retained.review.json',row)
                    need(row['accepted_control'] is True and row['all_attempts_replayed'] is True and
                         row['geometry_replayed'] is True and
                         row['compiled_repro']['exact'] is True and
                         row['correction_lane_forwards']>0,'WP5 C2 retained actual full-control STOP')
                    # New namespace, new LF0 state, new policy. Never pass
                    # retained Data, target, reset key or trajectory here.
                    actor_receipt=write_packet(slot/'fresh_actor.leaf',
                        leaf_packet(jax,np,dict(normalizer=params[0],policy=params[1]),16777216),16777216)
                    fresh=sink(1)
                    def held(*args):raise ValueError('WP5 C2 scalar reset prohibited')
                    env,factory=bound['bind_dynamic_environment'](projected,prepared,c['limits'],canonical_reset=held)
                    provider=bound['dynamic_provider'](fresh.out,digest,c['limits'],wp5_capture=fresh,c2_held=True)
                    tick_measure={}
                    def reset(*args,**kwargs):
                        start=time.monotonic_ns()
                        result=provider['reset'](*args,**kwargs)
                        jax.block_until_ready(result)
                        tick_measure['canonical_reset_ns']=time.monotonic_ns()-start
                        return result
                    def control(*args,**kwargs):
                        start=time.monotonic_ns()
                        result=provider['control'](*args,**kwargs)
                        jax.block_until_ready(result)
                        tick_measure['control_ns']=time.monotonic_ns()-start
                        return result
                    def accept(capture,tick):
                        start=time.monotonic_ns();result=provider['physical_accept'](capture,tick)
                        q=result['physical_review']
                        tick_measure.update(preaccept_ns=time.monotonic_ns()-start,
                            accepted_control=q['accepted_control'],all_attempts_replayed=q.get('all_attempts_replayed',False),
                            geometry_replayed=q.get('geometry_replayed',False),
                            correction_lane_forwards=q.get('correction_lane_forwards',0),
                            streaming=q.get('c2_streaming'),physical_review_sha256=b.sha(b.canon(q)))
                        # STOP evidence must exist even if collector aborts.
                        save('fresh_%02d.preaccept.json'%tick,dict(tick_measure))
                        return result
                    def finalize(capture,tick):
                        start=time.monotonic_ns();result=provider['physical_finalize'](capture,tick)
                        tick_measure.update(finalize_ns=time.monotonic_ns()-start,
                            full_Data_transport_verified=result['full_Data_transport_verified'],
                            learning_transport_verified=result['learning_transport_verified'],
                            reset_lineage=result['reset_lineage'])
                        return result
                    init,step=factory(jax,jp,api['types'],env,lanes=plan['shard_lanes'],unroll=32,offset=0,
                        qualification_only=True,limits=c['limits'],operation=fresh.lifecycle,batch_reset=reset,
                        canonical_control=control,physical_accept=accept,physical_finalize=finalize,c2_held=True)
                    begin=time.monotonic_ns()
                    carry=init(rk,evidence=fresh)
                    provider['initial_accept'](plan['shard_lanes'])
                    save('fresh.initial.json',dict(lanes=plan['shard_lanes'],elapsed_ns=time.monotonic_ns()-begin,
                        canonical_reset_ns=tick_measure['canonical_reset_ns'],
                        distribution_domain=plan['qualification_seed_domain'],initial_reset_accepted=True))
                    rows=[]
                    for tick in range(plan['fresh_batches']):
                        wp5_c2_physical_live(out=fresh.out,plan_sha256=digest)
                        tick_measure.clear();begin=time.monotonic_ns()
                        source=key;key,_=jax.random.split(key)
                        carry,data,valid=step(carry,policy,source,evidence=fresh,stream_tick=tick)
                        jax.block_until_ready((carry,data,valid))
                        need(bool(jp.all(valid)) and not fresh.failed and fresh.pending is None,
                             'WP5 C2 fresh collector STOP')
                        ops=read_wp2_operations(fresh.out/('control_%02d.operations'%tick),digest,tick,
                            full_control=True,wp5_lanes=plan['shard_lanes'],c2_held=True)
                        elapsed=time.monotonic_ns()-begin
                        accounted=sum(tick_measure[k] for k in ('control_ns','preaccept_ns','finalize_ns'))
                        accounted+=tick_measure.get('canonical_reset_ns',0)
                        need(0<accounted<=elapsed,'WP5 C2 fresh exclusive timing order')
                        result=dict(tick_measure,tick=tick,elapsed_ns=elapsed,unattributed_ns=elapsed-accounted,
                            operations=ops,closed_lanes_total=int(jp.sum(carry['episodes'])),
                            root_receipt=fresh.receipts['physical_packet_%02d.leaf'%tick],
                            actor_input_receipts={name:fresh.receipts[name+'_%02d.leaf'%tick]
                                                  for name in ('pre','transition')})
                        save('fresh_%02d.review.json'%tick,result);rows.append(result)
                        del data,valid
                        need(fresh.resource_report()['within_budget'],'WP5 C2 physical shard resource STOP')
                need(ledger['pending'] is None and ledger['charged']==row['correction_lane_forwards']+
                     sum(x['correction_lane_forwards'] for x in rows),'WP5 C2 physical quota settlement')
                ms=jax.devices()[0].memory_stats() or {}
                report=dict(schema=WP5_C2_PHYSICAL_SCOPE,plan_sha256=digest,retained=row,fresh=rows,
                    fresh_actor_receipt=actor_receipt,
                    fresh_initial_lanes=plan['shard_lanes'],natural_fresh_reset_lanes=int(jp.sum(carry['episodes'])),
                    pool_timing=timing,correction_charged=ledger['charged'],
                    retained_resources=retained.resource_report(),fresh_resources=fresh.resource_report(),
                    worker_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                    allocator_peak_bytes_in_use=int(ms['peak_bytes_in_use']) if 'peak_bytes_in_use' in ms else None,
                    elapsed_ns=time.monotonic_ns()-started,retained_training_rows=0,
                    backward_attempts=0,optimizer_updates=0,committed_training_transitions=0,
                    training_authorized=False,production_authorized=False,retry_allowed=False)
                save('physical.review.json',report)
        wp5_c2_physical_live()
    finally:
        _WP5_C2_PHYSICAL_WORKER=None
        save('warnings.json',witness.receipt())
    need(not any('scatter inputs have incompatible types' in x['message'] for x in witness.receipt()['warnings']),
         'WP5 C2 native precision warning')


def wp5_c2_physical_supervise(cpu_archive,r3_archive,r15_archive,source,approval,*,approved_plan_sha256=None):
    """One physical-only dispatch. No seal, optimizer call or training grant."""
    import json,os,time
    from pathlib import Path
    from . import lf1_p1_transaction as t
    from .lf1_r4_diagnostic_binding import canon,sha
    from .lf1_p1_chain import write_packet,read_packet,read_wp5_packet
    from .lf1_r4_solver_exit_witness import (read_wp5_stop,read_wp5_c2_compiled_repro,
        read_wp5_c2_fresh_actor,read_wp5_scan_retained)
    root=Path.cwd()
    need(approval in (WP5_C2_PHYSICAL_SCOPE,WP5_C2_SCAN_PHYSICAL_SCOPE),'WP5 C2 explicit physical-only approval')
    from .lf1_p0 import digest as valid_digest
    need(valid_digest(approved_plan_sha256),'WP5 C2 explicit approved plan SHA256 required')
    scan=approval==WP5_C2_SCAN_PHYSICAL_SCOPE
    builder=wp5_scan_physical_plan if scan else wp5_c2_physical_plan
    plan,c,_,evidence=builder(root,cpu_archive,r3_archive,r15_archive,source)
    digest=sha(canon(plan))
    need(digest==approved_plan_sha256,'WP5 C2 approved plan identity')
    # Fail before creating an exclusive claim; both readers inherit the
    # pinned thread limits from a fresh interpreter, not after NumPy import.
    reader_env=wp5_reader_environment(os.environ)
    t._gradient_remote_head(source);t.gradient_dependency_inventory(root)
    storage=t.wp5_evidence_parent(attempt_bytes=plan['attempt_bytes'],reserve_bytes=plan['reserve_bytes'])
    gpu=t.production_gpu_sample(c)
    mem={x.split(':',1)[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()
         if x.startswith(('MemTotal:','MemAvailable:'))}
    need(mem['MemAvailable']>=plan['minimum_available_ram_bytes'],'WP5 C2 host memory reserve STOP before claim')
    print('WP5_C2_PRECLAIM '+canon(dict(plan_sha256=digest,reader_environment=reader_env,
        gpu=gpu,host_memory=mem,storage=storage,runtime_authorized=False)).decode(),flush=True)
    slot=Path('/data/nguyenbui/iarl')/('lf1_wp5_once_'+digest)
    started=time.monotonic()
    deadline=started+plan['deadline_seconds']
    t._exclusive_directory(slot)
    claim=dict(plan=plan,parent=os.getpid(),deadline=deadline,approval=approval)
    write_packet(slot/'claim.json',canon(claim),16777216)
    print('WP5_C2_PHYSICAL_SLOT='+str(slot),flush=True)
    def sample():
        gpu=t.production_gpu_sample(c)
        mem={x.split(':',1)[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()
             if x.startswith(('MemTotal:','MemAvailable:'))}
        need(mem['MemAvailable']>=plan['minimum_available_ram_bytes'],'WP5 C2 host memory reserve STOP')
        _,_,allocated,serialized=t.WP5EvidenceCapture.allocation(slot)
        v=os.statvfs(slot);free=v.f_bavail*v.f_frsize
        need(max(allocated,serialized)<plan['attempt_bytes'] and free>=plan['reserve_bytes'],
             'WP5 C2 physical storage STOP')
        # Sample only this child's own session. Sum RSS is not unique PSS
        # (shared pages can be counted repeatedly); record separately.
        group_rss=None;processes=0
        once=slot/'worker_once.json'
        try:leader=int(json.loads(once.read_bytes())['pid'])
        except (OSError,ValueError,KeyError,TypeError):leader=None
        if leader is not None:
            group_rss=0
            for proc in Path('/proc').iterdir():
                if not proc.name.isdecimal():continue
                try:
                    stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
                    if int(stat[2])!=leader:continue
                    status=(proc/'status').read_text().splitlines()
                    rss=next((int(x.split()[1])*1024 for x in status if x.startswith('VmRSS:')),0)
                    group_rss+=rss;processes+=1
                except (OSError,ValueError,IndexError):continue
        return dict(gpu=gpu,host_memory=mem,allocated_bytes=allocated,serialized_bytes=serialized,free_bytes=free,
                    sampled_group_rss_sum_bytes=group_rss,sampled_group_processes=processes)
    child=t._run_monitored_child(t._exclusive_directory(slot/'monitor'),_wp5_c2_physical_argv(slot,digest),
        cwd=root,environ=dict(os.environ),sample=sample,deadline_seconds=deadline-time.monotonic(),
        interval_seconds=wp5_contract()['sample_interval_seconds'],log_cap=16777216,deadline_at=deadline,
        exit_grace_seconds=2.)
    accounting=review=resources=profiles=repro=screen=actor=error=None
    physical_pass=passed=False
    try:
        need(child['group_quiescent'] is True,'WP5 C2 physical group quiescence')
        accounting=read_wp5_stop(slot,digest,c2_held=True,scan_held=scan)
        repro=read_wp5_c2_compiled_repro(slot,plan,digest)
        artifact=child['artifacts'].get('resource.jsonl')
        if artifact is not None and artifact['bytes']>0:
            samples=[json.loads(line) for line in read_packet(slot/'monitor'/'resource.jsonl',artifact,16777216).splitlines()]
            need(len(samples)==child['samples'] and all(a['elapsed']<=z['elapsed'] for a,z in zip(samples,samples[1:])),
                 'WP5 C2 sampled resource inventory')
            values=[x['sample'] for x in samples]
            need(all(x['gpu']['uuid']==plan['gpu_uuid'] and 0<=x['gpu']['used_mib']<plan['gpu_used_mib_exclusive']
                 and x['host_memory']['MemAvailable']>=plan['minimum_available_ram_bytes']
                 and x['free_bytes']>=plan['reserve_bytes'] and
                 max(x['allocated_bytes'],x['serialized_bytes'])<plan['attempt_bytes'] for x in values),
                 'WP5 C2 monitored resource identity')
            resources=dict(samples=len(values),sampled_gpu_peak_mib=max(x['gpu']['used_mib'] for x in values),
                min_available_ram_bytes=min(x['host_memory']['MemAvailable'] for x in values),
                sampled_group_rss_sum_peak_bytes=max((x['sampled_group_rss_sum_bytes'] for x in values
                    if x['sampled_group_rss_sum_bytes'] is not None),default=None),
                peak_allocated_bytes=max(x['allocated_bytes'] for x in values),
                peak_serialized_bytes=max(x['serialized_bytes'] for x in values),
                min_free_storage_bytes=min(x['free_bytes'] for x in values),
                instantaneous_gpu_peak_verified=False)
        if scan:
            from .native_qualification import exact_json
            need(child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0 and child['cleanup_error'] is None and
                 repro['complete'] and repro.get('admission_pass',repro['exact']) and repro['completed_lane_forwards']==plan['max_repro_lane_forwards'] and
                 resources is not None and time.monotonic()<deadline,'WP5 scan retained worker/repro STOP')
            need(sha(t._stop_log_bytes(slot/'binding.json'))==plan['binding_sha256'] and
                 exact_json(t._stop_log_bytes(slot/'crb_binding.json'))==dict(projection=plan['crb_adapter'],
                     parents=plan['crb_parents'],legacy_binding_sha256=plan['binding_sha256'],plan_sha256=digest),
                 'WP5 scan cold model binding')
            review=exact_json(t._stop_log_bytes(slot/'retained.review.json'))
            start=time.monotonic_ns()
            cold=read_wp5_scan_retained(root,slot,plan,digest,c['limits'],evidence['setup'])
            replay_ns=time.monotonic_ns()-start
            storage=os.statvfs(slot)
            free_after_replay=storage.f_bavail*storage.f_frsize
            counts=accounting['recorded_complete_counts']
            ops=cold['operations'];times=review['scan_timing']
            need(review['plan_sha256']==digest and review['optimizer_updates']==review['retained_training_rows']==0 and
                 cold['physical_review']['accepted_control'] is True and cold['physical_review']['all_attempts_replayed'] is True and
                 cold['physical_review']['geometry_replayed'] is True and
                 cold['review_sha256']==review['review_sha256'] and cold['root_receipt']==review['root_receipt'] and
                 canon(ops)==canon(review['operations']) and ops['operation_sequence_complete'] is True and
                 [x['start'] for x in times]==[x['start'] for x in ops['scan_segments']] and 1<=len(times)<=11 and
                 times[0]['compile_ns']>0 and all(x['compile_ns']==0 for x in times[1:]) and
                 all(type(x['execute_ns']) is int and x['execute_ns']>0 for x in times),
                 'WP5 scan independent accepted control and timing')
            need(accounting['within_limits'] and not accounting['issues'] and not accounting['pending'] and
                 accounting['incomplete_pairs']==0 and accounting['training_prefix'] is None and
                 accounting['committed_optimizer_updates']==0 and accounting['missing_shards']==0 and
                 accounting['c2_completed_correction_lane_forwards']==review['correction_lane_forwards']<=plan['correction_cap'] and
                 counts['lane_integrations']==plan['max_lane_integrations'] and
                 all(counts[k]==ops[k] and counts[k]<=plan['max_'+k] for k in counts) and
                 all(counts[k]+repro[r]<=plan['max_total_'+k] for k,r in
                     (('lane_forwards','completed_lane_forwards'),('solver_attempts','solver_attempts'),('positive_trials','positive_trials'))) and
                 max(accounting['allocated_bytes'],accounting['serialized_bytes'])+16777216<=plan['attempt_bytes'] and
                 free_after_replay>=plan['reserve_bytes']+16777216 and
                 time.monotonic()<deadline,'WP5 scan cold operation/resource caps')
            result=dict(schema=plan['schema'],plan=plan,plan_sha256=digest,child=child,cold_accounting=accounting,
                compiled_repro=repro,review=review,independent_replay_ns=replay_ns,sampled_resources=resources,
                retained_physical_pass=True,full_rollout_measured=False,resource_qualified=False,optimizer_updates=0,
                elapsed_seconds=time.monotonic()-started,free_after_replay_bytes=free_after_replay,
                training_authorized=False,production_authorized=False,retry_allowed=False)
            write_packet(slot/'qualification.result.json',canon(result),16777216)
            print('WP5_C2_SCAN_RETAINED_PASS '+str(slot),flush=True)
            return result
        log_artifact=child['artifacts'].get('worker.log')
        if log_artifact is not None and log_artifact['bytes']>0:
            log=read_packet(slot/'monitor'/'worker.log',log_artifact,16777216).decode()
            def rows(tag):return [json.loads(x[len(tag)+1:]) for x in log.splitlines() if x.startswith(tag+' ')]
            forwards=rows('WP5_C2_FORWARD_PROFILE');resets=rows('WP5_C2_RESET_FORWARD_PROFILE')
            geometry=rows('WP5_C2_GEOMETRY_PROFILE')
            controls=rows('WP5_C2_CONTROL_PROFILE')
            phase_fields=('point_ns','forward_ns','gate_ns','euler_and_post_ns','capture_ns','endpoint_ns','unattributed_ns')
            keys=[(x['shard'],x['control']) for x in controls]
            need(len(keys)==len(set(keys)) and all(
                x['shard'] in ('shard_000','shard_001') and type(x['control']) is int and
                0<=x['control']<plan['fresh_batches'] and type(x['stage']) is int and x['stage'] in range(9) and
                all(type(x[k]) is int and x[k]>=0 for k in phase_fields) and
                x['elapsed_ns']==sum(x[k] for k in phase_fields) for x in controls),
                'WP5 C2 exclusive control phase coverage')
            by_width={}
            for row in repro['rows']:
                k=str(row['width']);first,repeat=row['first_profile'],row['repeat_profile']
                by_width[k]=dict(lower_ns=first['lower_ns'],compile_ns=first['compile_ns'],
                    diagnostic_first_execute_ns=first['execute_ns'],diagnostic_repeat_execute_ns=repeat['execute_ns'],
                    control_execute_ns=0,reset_execute_ns=0,control_calls=0,reset_calls=0)
            def execution_rows(items,kind,*,record_widths=True):
                lane_total=kernel_total=gather_ns=transport_ns=merge_ns=execute_ns=validation_ns=solve_wall_ns=resident_calls=0
                forward_next={}
                for row in items:
                    key=(row['shard'],row['control'])
                    need(row['forward']==forward_next.get(key,0),'WP5 C2 compiled profile forward order')
                    forward_next[key]=row['forward']+1
                    need(tuple(x['width'] for x in row['chunks'])==wp5_c2_forward_widths(row['lanes']),
                         'WP5 C2 compiled partition widths')
                    for k in ('gather_ns','transport_ns','merge_ns','validation_ns','solve_wall_ns'):
                        need(type(row[k]) is int and row[k]>=0,'WP5 C2 compiled transport timing')
                    gather_ns+=row['gather_ns'];transport_ns+=row['transport_ns'];merge_ns+=row['merge_ns']
                    validation_ns+=row['validation_ns'];solve_wall_ns+=row['solve_wall_ns']
                    need(type(row['device_resident']) is bool,'WP5 resident profile flag')
                    resident_calls+=int(row['device_resident'])
                    lane_total+=row['lanes'];kernel_total+=len(row['chunks'])
                    for x in row['chunks']:
                        k=str(x['width'])
                        need(k in by_width and x['cache_hit'] is True and x['lower_ns']==x['compile_ns']==0 and
                             type(x['execute_ns']) is int and x['execute_ns']>0,
                             'WP5 C2 actual cached execution identity')
                        if record_widths:
                            by_width[k][kind+'_execute_ns']+=x['execute_ns']
                            by_width[k][kind+'_calls']+=1
                        execute_ns+=x['execute_ns']
                return dict(logical_forwards=len(items),evaluated_lanes=lane_total,
                    kernel_invocations=kernel_total,gather_ns=gather_ns,transport_ns=transport_ns,
                    merge_ns=merge_ns,execute_ns=execute_ns,validation_ns=validation_ns,
                    solve_wall_ns=solve_wall_ns,resident_calls=resident_calls)
            control_profile=execution_rows(forwards,'control');reset_profile=execution_rows(resets,'reset')
            need(control_profile['kernel_invocations']<=plan['max_control_kernel_invocations'] and
                 reset_profile['kernel_invocations']<=plan['max_reset_kernel_invocations'],
                 'WP5 C2 compiled kernel dispatch cap')
            need(all(x['shard'] in ('shard_000','shard_001') for x in forwards+resets),'WP5 C2 physical profile shard identity')
            fresh_profile=execution_rows([x for x in forwards if x['shard']=='shard_001'],'control',record_widths=False)
            retained_profile=execution_rows([x for x in forwards if x['shard']=='shard_000'],'control',record_widths=False)
            # Preserve actual fresh control timing even when a later control
            # or independent acceptance fails. Stage 0 is producer completion,
            # NOT independent acceptance, and omits transaction overhead.
            completed=[x for x in controls if x['shard']=='shard_001' and x['stage']==0]
            stopped=[x for x in controls if x['shard']=='shard_001' and x['stage']!=0]
            fresh_wall=dict(completed_controls=len(completed),stopped_controls=len(stopped),
                completed_elapsed_ns=sum(x['elapsed_ns'] for x in completed),
                max_completed_control_ns=max((x['elapsed_ns'] for x in completed),default=None),
                mean_completed_control_ns=(sum(x['elapsed_ns'] for x in completed)/len(completed)
                                           if completed else None),
                phase_totals_ns={k:sum(x[k] for x in completed) for k in phase_fields},
                producer_completion_only=True,full_rollout_measured=False,resource_qualified=False)
            profiles=dict(control=control_profile,reset=reset_profile,fresh_control=fresh_profile,
                retained_control=retained_profile,observed_widths=sorted(map(int,by_width)),
                control_wall=controls,fresh_completed_control_wall=fresh_wall,
                timings_by_width=by_width,geometry_evaluations=len(geometry),
                geometry_elapsed_ns=sum(x['elapsed_ns'] for x in geometry),
                risk_lane_events=sum(len(x['risk_lanes']) for x in geometry),
                explicit_lower_compile_measured=bool(repro['complete']),
                exact_cross_width_native_parity_verified=bool(repro['exact']),
                all_inputs_qualified=False,cache_misses_after_repro=0)
        need(repro['complete'] and repro['exact'] and repro['ordered_crb_exact'] and repro['dense_factor_pass'] and
             repro['newton_direction_pass'] and
             repro['completed_lane_forwards']==plan['max_repro_lane_forwards'],
             'WP5 C2 compiled reproducibility STOP')
        from .native_qualification import exact_json
        need(exact_json(t._stop_log_bytes(slot/'crb_binding.json'))==dict(projection=plan['crb_adapter'],
             parents=plan['crb_parents'],legacy_binding_sha256=plan['binding_sha256'],plan_sha256=digest) and
             sha(t._stop_log_bytes(slot/'binding.json'))==plan['binding_sha256'],
             'WP5 C2 deterministic CRB cold binding')
        need(exact_json(t._stop_log_bytes(slot/'compiled_repro.review.json'))==repro,
             'WP5 C2 compiled live/cold review identity')
        need(child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0 and child['cleanup_error'] is None,
             'WP5 C2 physical worker STOP')
        from .native_qualification import exact_json
        review=exact_json(t._stop_log_bytes(slot/'physical.review.json'))
        counts=accounting['recorded_complete_counts']
        control_batches=plan['retained_batches']+plan['fresh_batches']
        reset_lanes=counts['lane_forwards']-11*control_batches*plan['shard_lanes']-review['correction_charged']
        reset_batches=accounting['journals']-control_batches
        need(resources is not None and profiles is not None and
             profiles['control']['evaluated_lanes']==counts['lane_forwards']-reset_lanes and
             profiles['control']['logical_forwards']==review['retained']['operations']['host_forwards']+
                 sum(x['operations']['host_forwards'] for x in review['fresh']) and
             profiles['reset']['evaluated_lanes']==reset_lanes and profiles['reset']['logical_forwards']==reset_batches and
             profiles['geometry_evaluations']==profiles['control']['logical_forwards']-control_batches and
             reset_lanes==plan['shard_lanes']+review['natural_fresh_reset_lanes'] and
             plan['shard_lanes']<=reset_lanes<=plan['max_reset_lanes'] and 1<=reset_batches<=plan['max_reset_batches'],
             'WP5 C2 physical fresh reset journal counts')
        controls=profiles['control_wall']
        need([(x['shard'],x['control'],x['stage']) for x in controls]==
             [('shard_000',0,0)]+[('shard_001',i,0) for i in range(plan['fresh_batches'])] and
             all(x['elapsed_ns']<=y['control_ns'] for x,y in zip(controls[1:],review['fresh'])),
             'WP5 C2 completed control phase binding')
        need(review['retained']['accepted_control'] is True and review['retained']['all_attempts_replayed'] is True and
             review['retained']['geometry_replayed'] is True and
             all(x['tick']==i and all(x[k] is True for k in ('accepted_control','all_attempts_replayed','geometry_replayed',
                  'full_Data_transport_verified','learning_transport_verified')) for i,x in enumerate(review['fresh'])),
             'WP5 C2 actual accepted control and lifecycle coverage')
        need(review['plan_sha256']==digest and review['schema']==WP5_C2_PHYSICAL_SCOPE and
             len(review['fresh'])==plan['fresh_batches'] and
             accounting['within_limits'] and not accounting['issues'] and not accounting['pending'] and
             accounting['incomplete_pairs']==0 and accounting['training_prefix'] is None and
             accounting['missing_shards']==126 and
             max(accounting['allocated_bytes'],accounting['serialized_bytes'])+16777216<=plan['attempt_bytes'] and
             counts['lane_integrations']==plan['max_lane_integrations'] and
             counts['lane_forwards']<=plan['max_lane_forwards'] and
             counts['solver_attempts']<=plan['max_solver_attempts'] and
             counts['positive_trials']<=plan['max_positive_trials'] and
             counts['lane_forwards']+repro['completed_lane_forwards']<=plan['max_total_lane_forwards'] and
             counts['solver_attempts']+repro['solver_attempts']<=plan['max_total_solver_attempts'] and
             counts['positive_trials']+repro['positive_trials']<=plan['max_total_positive_trials'] and
             review['retained']['compiled_repro']['exact'] is True and
             review['correction_charged']==accounting['c2_completed_correction_lane_forwards']<=plan['correction_cap'] and
             all(review[k]==0 for k in ('backward_attempts','optimizer_updates','retained_training_rows','committed_training_transitions'))
             and all(review[k] is False for k in ('training_authorized','production_authorized','retry_allowed')),
             'WP5 C2 physical cold accounting')
        v=os.statvfs(slot)
        need(v.f_bavail*v.f_frsize>=plan['reserve_bytes']+16777216 and time.monotonic()<deadline,
             'WP5 C2 final physical storage/deadline')
        physical_pass=True
        # CPU-only arithmetic on the authenticated fresh rows after worker
        # exit. Use the Actor tied to the worker's own frozen initialization.
        from .fullstate import decode_leaf_packet
        import numpy as np
        start=time.monotonic_ns()
        weights=decode_leaf_packet(np,read_packet(slot/'fresh_actor.leaf',review['fresh_actor_receipt'],16777216))[1]
        shard=slot/'shard_001'
        actor_rows=[]
        for i,row in enumerate(review['fresh']):
            need(time.monotonic()<deadline,'WP5 C2 fresh Actor review deadline')
            inputs={}
            for phase in ('pre','transition'):
                name=phase+'_%02d.leaf'%i
                receipt=row['actor_input_receipts'][phase]
                sidecar=canon(receipt)
                read_packet(shard/(name+'.receipt'),dict(bytes=len(sidecar),sha256=sha(sidecar)),4096,verify_only=True)
                inputs[phase]=decode_leaf_packet(np,read_wp5_packet(shard/name,receipt,plan['packet_cap']))[1]
            actor_rows.append(read_wp5_c2_fresh_actor(np,weights,inputs['pre'],inputs['transition'],c['limits']))
        actor=dict(ticks=actor_rows,weights=review['fresh_actor_receipt'],elapsed_ns=time.monotonic_ns()-start,
                   rows=sum(x['rows'] for x in actor_rows))
        need(actor['rows']==plan['fresh_batches']*plan['shard_lanes'] and time.monotonic()<deadline,
             'WP5 C2 independent fresh Actor coverage')
        # Measured fresh-only sensitivity, not a certified 8192x32 bound.
        # Do not convert retained diagnostic cost or a tiny sample into a seal.
        fresh=review['fresh'];calls=wp5_contract()['control_batches']
        fresh_extra=sum(x['correction_lane_forwards'] for x in fresh)
        screen=dict(fresh_control_batches=len(fresh),fresh_diagnostic_transitions=len(fresh)*plan['shard_lanes'],
            fresh_correction_lane_forwards=fresh_extra,
            fresh_mean_extra_lane_forwards_per_control=fresh_extra/len(fresh),
            fresh_max_extra_lane_forwards_per_control=max(x['correction_lane_forwards'] for x in fresh),
            fresh_max_control_ns=max(x['control_ns'] for x in fresh),
            fresh_max_total_tick_ns=max(x['elapsed_ns'] for x in fresh),
            fresh_control_profile=profiles['fresh_control'],
            fresh_mean_tick_ns=sum(x['elapsed_ns'] for x in fresh)/len(fresh),
            fresh_correction_fraction=fresh_extra/(11*len(fresh)*plan['shard_lanes']),
            exceeds_transaction_average_budget=(
                sum(x['elapsed_ns'] for x in fresh)*calls >
                wp5_contract()['deadline_seconds']*1_000_000_000*len(fresh)),
            extrapolated_control_only_ns=max(x['control_ns'] for x in fresh)*calls,
            extrapolated_tick_ns=max(x['elapsed_ns'] for x in fresh)*calls,
            correction_quota_approved=False,full_rollout_measured=False)
        passed=True
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        error=type(exc).__name__+': '+str(exc)[:1024]
    final=dict(schema=plan['schema'],plan=plan,plan_sha256=digest,child=child,
        cold_accounting=accounting,compiled_repro=repro,review=review,sampled_resources=resources,
        native_profiles=profiles,fresh_resource_sensitivity=screen,independent_fresh_actor=actor,
        error=error,full_control_pass=physical_pass,physical_qualification_pass=passed,
        natural_fresh_reset_covered=bool(physical_pass and review['natural_fresh_reset_lanes']>0),
        sampled_gpu_only=True,full_rollout_measured=False,c2_resource_qualified=False,
        training_authorized=False,production_authorized=False,retry_allowed=False,
        elapsed_seconds=plan['deadline_seconds']-(deadline-time.monotonic()))
    if scan:
        final.update(retained_physical_pass=False,resource_qualified=False,optimizer_updates=0)
    write_packet(slot/'qualification.result.json',canon(final),16777216)
    print('WP5_C2_PHYSICAL_RESULT '+canon(dict(slot=str(slot),full_control_pass=physical_pass,
        physical_qualification_pass=passed,
        natural_fresh_reset_covered=final['natural_fresh_reset_covered'],training_authorized=False,error=error)).decode(),flush=True)
    need(passed,'WP5 C2 bounded physical qualification STOP')
    return final


def wp5_live_worker(*,capture=None,plan_sha256=None,operation=None):
    """Bound physical and optimizer dispatch to the same claimed process."""
    import os,time,re
    from . import lf1_p1_transaction as t
    from .lf1_r4_diagnostic_binding import canon,sha
    if _WP5_ACTIVE_WORKER is None or _WP5_ACTIVE_WORKER[0]!=os.getpid():
        raise RuntimeError('WP5 actual runtime HELD: no claimed WP5 worker')
    _,context,pid,deadline,*extra=_WP5_ACTIVE_WORKER
    root,c,slot,seal,auth,_,_=context
    pilot=auth.get('scope')==WP5_PILOT_SCOPE
    continuation=auth.get('scope')==WP5_CONTINUATION_SCOPE
    if 'original_plan_sha256' in auth:
        need(capture is None and operation is None and plan_sha256 is None and
             seal['original_plan_sha256']==auth['original_plan_sha256'],
             'WP5 continuation prohibits physical dispatch')
    shards=4 if pilot else 128
    if pilot or continuation:
        need(_WP5_C2_PHYSICAL_WORKER is None and len(extra)==1 and
             sha(canon(seal))==auth['plan_sha256'],'WP5 live bounded plan')
    active=slot
    if seal.get('hardware_profile',{}).get('schema')=='LF1_RETAINED_GROUPED_PROFILE_1':
        part=slot/'physical_00'/'shard_001'
        if capture is not None:
            need(extra[0]['rollout']==0 and capture.out==part,'WP5 grouped retained capture scope')
        if operation is not None:
            need(extra[0]['rollout']==0 and operation.out==part/'control_00.operations' and
                 operation.index==0 and not operation.wp5_reset,'WP5 grouped retained control only')
    if continuation:
        stage=extra[0]
        need(type(stage) is dict and set(stage)=={'rollout','dispatches'} and
             type(stage['rollout']) is int and
             -1<=stage['rollout']<(1 if 'hardware_profile' in seal else seal['contract']['rollouts']),
             'WP5 continuation active rollout')
        if stage['rollout']>=0:active=slot/('physical_%02d'%stage['rollout'])
        else:need(capture is None and operation is None,'WP5 continuation before first rollout')
    need(os.getppid()==pid and os.getsid(0)==os.getpid() and time.monotonic()<deadline,
         'WP5 live worker/deadline')
    need(t._stop_log_bytes(slot/'claim.json')==canon(dict(auth=auth,pid=pid,deadline=deadline)),
         'WP5 live claim drift')
    dispatch=t._stop_log_bytes(slot/'monitor'/'dispatch.json')
    need(dispatch==canon(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=pid,
         argv_sha256=sha(canon(_wp5_argv('wp5_native_worker',
             r5_fresh=not (pilot or continuation) and auth.get('search_rule')==WP5_R5_SEARCH_RULE,
             pilot_sha256=auth['plan_sha256'] if pilot else None,
             continuation_sha256=auth['plan_sha256'] if continuation else None,
             profile_window=seal.get('hardware_profile',{}).get('resident_shards')))),runtime_authorized=False)) and
         t._stop_log_bytes(slot/'worker_once.json')==canon(dict(pid=os.getpid(),auth=auth,
         dispatch_sha256=sha(dispatch))),'WP5 live worker receipt drift')
    if capture is not None:
        need(type(capture) is t.WP5EvidenceCapture and capture.external and not capture.failed and
             capture.out.parent==active and re.fullmatch(r'shard_[0-9]{3}',capture.out.name) and
             int(capture.out.name[6:])<shards and plan_sha256==auth['plan_sha256'] and
             (not (pilot or continuation) or capture.c2_segmented),'WP5 live capture scope')
    else:need(plan_sha256 is None,'WP5 plan without capture')
    if operation is not None:
        need(isinstance(operation,WP2OperationJournal) and operation.wp5 and operation.compact and
             operation.plan==auth['plan_sha256'] and operation.out.parent.parent==active and
             re.fullmatch(r'shard_[0-9]{3}',operation.out.parent.name) and
             int(operation.out.parent.name[6:])<shards and operation.next==0 and not operation.pending and
             not operation.failed and operation.out.name==('%s_%02d.operations'%
             ('reset' if operation.wp5_reset else 'control',operation.index)),
             'WP5 live operation scope')
        if pilot or continuation:
            from . import native_qualification as nq
            reset=operation.wp5_reset
            key=(operation.out.parent.name,reset,operation.index)
            dispatches=extra[0]['dispatches'] if continuation else extra[0]
            need(operation.c2_held is (not reset) and operation.scan_held is (not reset)
                 and operation.lane_local is (not reset and seal.get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1')
                 and 0<=operation.index<((seal['hardware_profile']['controls']+1 if reset else seal['hardware_profile']['controls'])
                     if 'hardware_profile' in seal else (33 if reset else 32))
                 and (1<=operation.lanes<=64 if reset and (continuation or operation.index>0) else operation.lanes==64)
                 and key not in dispatches
                 and (continuation or (nq.git(root,'rev-parse','HEAD').decode().strip()==seal['source']
                      and not nq.git(root,'status','--porcelain','--untracked-files=no'))),
                 'WP5 bounded operation cap, source or repeat')
            dispatches.add(key)
    return context


def wp5_native_worker(*,r5_fresh=False,pilot_sha256=None,continuation_sha256=None,profile_window=None):
    """Run the exact claimed scratch worker."""
    import os,time,signal,ctypes,math,resource
    from contextlib import ExitStack
    from pathlib import Path
    from . import native_qualification as nq,lf1_p1_transaction as t
    from . import lf1_r4_diagnostic_runtime as old,lf1_r4_diagnostic_binding as b,model_binding as mb
    from .lf1_p1_chain import write_packet
    from .lf1_p0 import header
    from .lf1_r4_r3_held import WarningWitness
    from .source_projection import prepare_native_source
    global _WP5_ACTIVE_WORKER
    pid=os.getppid()
    need(_WP5_ACTIVE_WORKER is None and pid>1 and
         ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==pid,
         'WP5 worker parent death guard')
    pilot=pilot_sha256 is not None
    continuation=continuation_sha256 is not None
    training=pilot or continuation
    argv=dict(r5_fresh=r5_fresh,pilot_sha256=pilot_sha256,continuation_sha256=continuation_sha256,profile_window=profile_window)
    context=wp5_native_context(reserved=True,**argv)
    root,c,slot,seal,auth,raw,evidence=context
    t._gradient_cmdline(pid,_wp5_argv('wp5_native_supervise',**argv))
    t._gradient_cmdline(os.getpid(),_wp5_argv('wp5_native_worker',**argv))
    if training:
        wp5_reader_environment(os.environ)
        t.gradient_dependency_inventory(root)
        need(t._stop_log_bytes(slot/'plan.json')==b.canon(seal),'WP5 reserved training plan')
    claim=nq.exact_json(t._stop_log_bytes(slot/'claim.json'))
    deadline=claim['deadline']
    need(type(deadline) in (int,float) and math.isfinite(deadline) and
         0<deadline-time.monotonic()<=seal.get('hardware_profile',seal['contract'])['deadline_seconds'] and
         claim==dict(auth=auth,pid=pid,deadline=deadline) and os.getsid(0)==os.getpid(),
         'WP5 exact claimed worker')
    dispatch=t._stop_log_bytes(slot/'monitor'/'dispatch.json')
    need(dispatch==b.canon(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=pid,
         argv_sha256=b.sha(b.canon(_wp5_argv('wp5_native_worker',**argv))),runtime_authorized=False)),
         'WP5 dispatch identity')
    def save(name,value):return write_packet(slot/name,b.canon(value),16777216)
    save('worker_once.json',dict(pid=os.getpid(),auth=auth,dispatch_sha256=b.sha(dispatch)))
    _WP5_ACTIVE_WORKER=(os.getpid(),context,pid,deadline,dict(rollout=-1,dispatches=set())) if continuation else (
        (os.getpid(),context,pid,deadline,set()) if pilot else (os.getpid(),context,pid,deadline))
    seal_path,grant_path=(WP5_R5_FRESH_SEAL,WP5_R5_FRESH_GRANT) if r5_fresh else (WP5_SEAL,WP5_GRANT)
    def live():
        wp5_live_worker()
        need(nq.git(root,'rev-parse','HEAD').decode().strip()==auth['head'] and
             not nq.git(root,'status','--porcelain','--untracked-files=no') and
             (t._stop_log_bytes(slot/'plan.json')==b.canon(seal) if training else
              b.sha(t._stop_log_bytes(root/seal_path))==auth['seal_sha256'] and
              b.sha(t._stop_log_bytes(root/grant_path))==auth['grant_sha256']),'WP5 live source drift')
    witness=WarningWitness()
    try:
        if 'original_plan_sha256' in auth:
            with witness:
                live()
                prepared=prepare_native_source()
                t.apply_lf1_nvcc_compat(root)
                # The launcher authenticates CUDA-only bootstrap. Enable the
                # additional restore device before JAX resolves any backend.
                import jax
                jax.config.update('jax_platforms',seal['jax_platforms'])
                import jax.numpy as jp,numpy as np,optax,mujoco
                from mujoco import mjx
                from mujoco_playground._src import mjx_env
                from brax.training import types
                from brax.training.acme import running_statistics as stats,specs
                from brax.training.agents.ppo import networks,losses
                need(jax.default_backend()=='gpu' and not jax.config.x64_enabled,'WP5 recovery accelerator binding')
                save('optimizer_binding.json',t.bind_installed_optimizer(optax))
                original=slot.parent/('lf1_wp5_once_'+seal['original_plan_sha256'])
                original_plan=nq.exact_json(t._stop_log_bytes(original/'plan.json'))
                inputs=b._historical_inputs(root,original_plan['r15_archive'],crb_binding=True)
                rollout=t.WP5Rollout.consumed_reader(jax,np,original,seal['original_plan_sha256'],
                    inputs,c['limits'],None,None)
                api=dict(jp=jp,optax=optax,types=types,env_state=mjx_env.State,networks=networks,
                         losses=losses,stats=stats,specs=specs)
                with jax.default_device(jax.devices('cpu')[0]):
                    template=mjx.make_data(mjx.put_model(mb.compile_flat_model(mujoco,prepared['asset_root'])))
                    with jax.experimental.enable_x64():restored=rollout.restore_consumed(api,template)
                with jax.default_device(jax.devices('cuda')[0]),jax.experimental.enable_x64():
                    h,candidate,result=rollout.continue_transaction(api,restored)
                plan=seal['contract']
                need(candidate['env_steps']==plan['controls'] and candidate['optimizer_updates']==plan['updates']
                     and candidate['rollouts']==1 and result['committed'] is False,'WP5 recovered candidate counters')
                measured=save('pilot_worker_metrics.json',dict(resources=rollout.resource_report(),
                    correction_lane_forwards=seal['physical_accounting']['correction_lane_forwards'],
                    recovered_training_rows=seal['recovered_training_rows'],new_physics_controls=0,
                    worker_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                    allocator_peak_bytes_in_use=(jax.devices()[0].memory_stats() or {}).get('peak_bytes_in_use')))
                receipt=save('candidate.json',dict(header=h,transaction=result['transaction'],collected=result['collected'],
                    candidate=result['candidate'],independent_review=result['independent_review'],
                    candidate_transitions=plan['controls'],candidate_updates=plan['updates'],pilot_worker_metrics=measured,
                    committed=False,production_authorized=False,scientific_acceptance=False))
                print('WP5_COLD_REVIEW_RECEIPT '+b.canon(dict(auth=auth,candidate=receipt)).decode(),flush=True)
                live()
            need(time.monotonic()<deadline and not any('scatter inputs have incompatible types' in x['message']
                 for x in witness.receipt()['warnings']),'WP5 continuation deadline or precision warning')
            return
        with witness,ExitStack() as stack:
            inputs=b._historical_inputs(root,seal['r15_archive'],crb_binding=training)
            old.historical_check(inputs)
            # Source inventory explicitly requires a fresh interpreter.
            # Authenticate the sealed projection before the loader imports native packages.
            prepared=prepare_native_source()
            projected=wp4_host_projection((root/'research/locomotion_foundation/native_binding.py').read_bytes(),
                Path(prepared['source_path']).read_bytes(),research_batch=True,pilot_held=pilot,
                continuation_held=continuation,
                viability_terminal=training and seal.get('viability_terminal_rule') is not None,
                viability_rule=seal.get('viability_terminal_rule','ACCEPTED_BOUNDARY_OUTWARD_20MS_V1'),
                lane_local=training and seal.get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1')
            need({k:b.sha(v.encode()) for k,v in projected.items()}==seal['projection'],'WP5 projection identity')
            scope=dict(vars(nq),require_grant=live)
            exec(compile(old._loader_source(),'<WP5 exact held loader>','exec',dont_inherit=True),scope)
            live();save('model.begin',dict(model_constructions=1,reset=0,optimizer_updates=0))
            api=scope['load_diagnostic'](root,c,slot)
            os.environ['LF0_NATIVE_ROLE']='worker'
            try:
                for key,installer in [('collision_adapter',mb.install_plane_box_adapter),
                    ('solver_adapter',mb.install_cpu_style_solver_adapter),
                    ('spatial_force_adapter',mb.install_spatial_force_adapter)]:
                    if training and key=='spatial_force_adapter':
                        api[key],undo=installer(root,c,api,deterministic_crb=True)
                        stack.callback(undo)
                        crb=api[key].pop('deterministic_crb')
                        need(crb==seal['crb_adapter'],'WP5 pilot deterministic CRB binding')
                        save('crb_binding.json',crb)
                    else:
                        api[key],undo=installer(root,c,api);stack.callback(undo)
            finally:os.environ.pop('LF0_NATIVE_ROLE',None)
            jax,jp,np=api['jax'],api['jp'],api['np']
            need(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and not jax.config.x64_enabled,
                 'WP5 baseline native precision')
            binding=old.binding_record(inputs,api)
            need(b.sha(b.canon(binding))==seal['binding_sha256'],'WP5 model binding')
            save('binding.json',binding)
            save('optimizer_binding.json',t.bind_installed_optimizer(api['optax']))
            plan=seal['contract']
            with jax.experimental.enable_x64():
                bound=bind_wp2_model(api,root,inputs,raw,research_cap=12,adaptive=not (r5_fresh or training),
                    search_rule=WP5_R5_SEARCH_RULE if r5_fresh or training else None)
                if profile_window==WP5_RETAINED_GROUPED_PROFILE:
                    result=bound['retained_grouped_profile']()
                    receipt=save('grouped_profile.json',dict(result,auth=auth))
                    print('WP5_RETAINED_GROUPED_RECEIPT '+b.canon(dict(auth=auth,receipt=receipt)).decode(),flush=True)
                    live()
                    need(time.monotonic()<deadline and not any('scatter inputs have incompatible types' in x['message']
                         for x in witness.receipt()['warnings']),'WP5 grouped profile deadline or precision warning')
                    return
                if continuation:
                    from .lf1_p0 import JournalWriter,read_journal,replay
                    from .lf1_p1_chain import manifest
                    from .lf1_p1_state import continuation_counters
                    stage=_WP5_ACTIVE_WORKER[4]
                    state=None;learner=None;journal=None;previous=None;pins=[]
                    block_started=time.monotonic()
                    try:
                        for local in range(1 if profile_window is not None else plan['rollouts']):
                            live()
                            need(stage['rollout']==local-1,'WP5 continuation monotonic rollout')
                            stage['rollout']=local;stage['dispatches'].clear()
                            part=t._exclusive_directory(slot/('physical_%02d'%local))
                            c2_budget=dict(limit=plan['max_extra_lane_forwards'],charged=0,pending=None)
                            captures=[t.WP5EvidenceCapture(t._exclusive_directory(part/('shard_%03d'%i)),jax,np,
                                attempt_bytes=plan['shard_bytes'],reserve_bytes=plan['reserve_bytes'],
                                packet_cap=plan['packet_cap'],external=True,compact=True,c2_segmented=True,c2_budget=c2_budget)
                                for i in range(plan['lanes']//plan['shard_lanes'])]
                            rollout=t.WP5Rollout(api,bound,projected,prepared,c['limits'],inputs,evidence['setup'],
                                auth['plan_sha256'],captures,c2_held=True,continuation_held=True)
                            rollout.deadline=min(deadline,time.monotonic()+plan['rollout_deadline_seconds'])
                            reset_key=jax.random.fold_in(jax.random.PRNGKey(seal['seed']),seal['seed_tags']['reset'])
                            if local==0:
                                with jax.experimental.disable_x64():
                                    model_data=api['mjx'].make_data(api['env'].mjx_model)
                                state=rollout.initialize_continuation_parent(api,model_data,reset_key)
                                if profile_window is not None:
                                    from .lf1_r4_solver_exit_witness import wp5_reader_group
                                    with wp5_reader_group(live=True):
                                        profile=rollout.hardware_profile(api,state)
                                    need(c2_budget['pending'] is None,'WP5 profile unsettled corrections')
                                    need(not any('scatter inputs have incompatible types' in x['message']
                                             for x in witness.receipt()['warnings']),'WP5 profile precision warning')
                                    receipt=save('hardware_profile.json',dict(profile,auth=auth,
                                        initialization_and_profile_seconds=time.monotonic()-block_started))
                                    print('WP5_HARDWARE_PROFILE_RECEIPT '+b.canon(dict(auth=auth,receipt=receipt)).decode(),flush=True)
                                    live()
                                    return
                                learner=rollout._learner
                                initial=t.pack(jax,np,rollout.boundary(state,False),t.CAP)
                                h=header(1,auth['parent_sha256'],t.sha(initial),seal['source'],
                                         auth['plan_sha256'],seal['seed_sha256'],continuation=True)
                                journal=JournalWriter(slot/'journal.jsonl',h)
                            else:
                                prev=manifest(slot/'checkpoints'/('reviewed_%02d.json'%local),previous,t.MANIFEST_CAP)
                                m=manifest(slot/'checkpoints'/('rollout_%02d'%local)/'manifest.json',
                                           prev['checkpoint'],t.MANIFEST_CAP)
                                restored=tuple(jax.tree_util.tree_map(lambda x:x[i:i+rollout.size],state['environment'])
                                               for i in range(0,rollout.lanes,rollout.size))
                                hashes=tuple(row['logical_sha256'] for row in m['shards'])
                                rollout._learner=learner
                                state=dict(state,environment=rollout.initialize(reset_key,restored=restored,restored_hashes=hashes))
                                del restored
                            state,result=rollout.transaction(api,state,h,journal=journal,local_rollout=local,previous=previous)
                            previous=result['reviewed_boundary'];pins.append(previous)
                            need(c2_budget['pending'] is None and
                                 all(state[k]==v for k,v in continuation_counters(local+2).items()),
                                 'WP5 continuation accepted counters')
                            live()
                            # Drop per-rollout audit objects; only bound model,
                            # executable cache, learner and accepted carry persist.
                            del result,rollout,captures
                        need(read_journal(journal.path)==journal.records,'WP5 continuation final journal')
                        status=replay(h,journal.records)
                        need(status['structural_complete'] and status['completed_rollouts']==plan['rollouts'],
                             'WP5 continuation final block inventory')
                    finally:
                        if journal is not None:journal.close()
                    elapsed=time.monotonic()-block_started
                    memory=jax.devices()[0].memory_stats() or {}
                    receipt=save('candidate.json',dict(schema='LF1_WP5_CONTINUATION_WORKER_RESULT_1',
                        auth=auth,header=h,reviewed_boundaries=pins,counters=continuation_counters(plan['rollouts']+1),
                        journal_sha256=status['journal_sha256'],elapsed_seconds=elapsed,
                        training_worker_sps=plan['block_controls']/elapsed,
                        worker_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                        allocator_peak_bytes_in_use=memory.get('peak_bytes_in_use'),
                        committed=False,production_authorized=False,scientific_acceptance=False))
                    print('WP5_CONTINUATION_COLD_RECEIPT '+b.canon(dict(auth=auth,candidate=receipt)).decode(),flush=True)
                    live()
                    need(time.monotonic()<deadline and not any('scatter inputs have incompatible types' in x['message']
                         for x in witness.receipt()['warnings']),'WP5 continuation deadline or precision warning')
                    return
                c2_budget=dict(limit=plan['max_extra_lane_forwards'],charged=0,pending=None) if pilot else None
                captures=[t.WP5EvidenceCapture(t._exclusive_directory(slot/('shard_%03d'%i)),jax,np,
                    attempt_bytes=plan['shard_bytes'],reserve_bytes=plan['reserve_bytes'],
                    packet_cap=plan['packet_cap'],external=True,compact=True,c2_segmented=pilot,c2_budget=c2_budget)
                    for i in range(plan['lanes']//plan['shard_lanes'])]
                rollout=t.WP5Rollout(api,bound,projected,prepared,c['limits'],inputs,evidence['setup'],
                                    auth['plan_sha256'],captures,c2_held=pilot,pilot_held=pilot)
                rollout.deadline=deadline
                if pilot:
                    seed,seed_sha=seal['seed'],seal['seed_sha256']
                else:
                    seed,seed_sha=seal['numerical']['train_root'],seal['numerical']['seed_plan_sha256']
                    need(seed==t.FRESH_TRAIN_ROOT and seed_sha==t.STAGE_PLAN_SHA,'WP5 sealed fresh seed')
                state=rollout.initialize_state(api,seed)
                live()
                initial=t.pack(jax,np,rollout.boundary(state,False),t.CAP)
                h=header(1,auth['plan_sha256'],t.sha(initial),seal['source'],auth['plan_sha256'],
                         seed_sha,pilot_held=pilot)
                candidate,result=rollout.transaction(api,state,h)
                need(candidate['env_steps']==plan['controls'] and candidate['optimizer_updates']==plan['updates']
                     and candidate['rollouts']==1 and result['committed'] is False,'WP5 candidate counters')
                if pilot:
                    memory=jax.devices()[0].memory_stats() or {}
                    need(c2_budget['pending'] is None,'WP5 pilot unsettled corrections')
                    measured=save('pilot_worker_metrics.json',dict(resources=rollout.resource_report(),
                        correction_lane_forwards=c2_budget['charged'],scan_timing=bound['scan_timing'],
                        worker_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                        allocator_peak_bytes_in_use=memory.get('peak_bytes_in_use')))
                receipt=save('candidate.json',dict(header=h,transaction=result['transaction'],collected=result['collected'],
                    candidate=result['candidate'],independent_review=result['independent_review'],
                    candidate_transitions=plan['controls'],candidate_updates=plan['updates'],
                    committed=False,production_authorized=False,scientific_acceptance=False,
                    **(dict(pilot_worker_metrics=measured) if pilot else {})))
                print('WP5_COLD_REVIEW_RECEIPT '+b.canon(dict(auth=auth,candidate=receipt)).decode(),flush=True)
            need(not jax.config.x64_enabled,'WP5 scoped x64 restored')
        live()
    finally:
        _WP5_ACTIVE_WORKER=None
        save('warnings.json',witness.receipt())
    need(not any('scatter inputs have incompatible types' in x['message'] for x in witness.receipt()['warnings']),
         'WP5 native precision warning')
    need(time.monotonic()<deadline,'WP5 final worker deadline')


def wp5_native_supervise(*,r5_fresh=False,pilot_sha256=None,continuation_sha256=None,profile_window=None):
    """Held one-use supervisor, using the existing bounded process monitor."""
    import os,time
    from pathlib import Path
    from . import lf1_p1_transaction as t,lf1_r4_diagnostic_binding as b,native_qualification as nq
    from .lf1_p1_chain import write_packet
    from .lf1_r4_solver_exit_witness import read_wp5_stop,read_wp5_exit
    pilot=pilot_sha256 is not None
    continuation=continuation_sha256 is not None
    training=pilot or continuation
    argv=dict(r5_fresh=r5_fresh,pilot_sha256=pilot_sha256,continuation_sha256=continuation_sha256,profile_window=profile_window)
    root,c,slot,seal,auth,_,_=wp5_native_context(**argv)
    t._gradient_cmdline(os.getpid(),_wp5_argv('wp5_native_supervise',**argv))
    t._gradient_remote_head(auth['head'],continuation=continuation);t.gradient_dependency_inventory(root)
    plan=seal['contract']
    if training:wp5_reader_environment(os.environ)
    if continuation:
        t.wp5_evidence_parent(attempt_bytes=seal.get('hardware_profile',{}).get('storage_cap',plan['attempt_bytes']),
                              reserve_bytes=plan['reserve_bytes'])
    storage_cache={}
    def sample():
        gpu=t.production_gpu_sample(c)
        if not training:return gpu
        available=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()
                       if x.startswith('MemAvailable:'))
        _,_,allocated,serialized=(t.WP5EvidenceCapture.continuation_allocation(slot,storage_cache)
                                   if continuation else t.WP5EvidenceCapture.allocation(slot))
        fs=os.statvfs(slot);free=fs.f_bavail*fs.f_frsize
        profile=seal.get('hardware_profile')
        need(available>=plan['minimum_available_ram_bytes'] and free>=plan['reserve_bytes']
             and max(allocated,serialized)<(profile['storage_cap'] if profile else plan['attempt_bytes'])
             and (profile is None or gpu['used_mib']<=profile['total_vram_target_mib']),
             'WP5 sampled resources STOP')
        return dict(gpu=gpu,available_ram_bytes=available,free_bytes=free,
                    allocated_bytes=allocated,serialized_bytes=serialized)
    deadline=time.monotonic()+seal.get('hardware_profile',plan)['deadline_seconds']
    t._exclusive_directory(slot)
    def save(name,value):return write_packet(slot/name,b.canon(value),16777216)
    save('claim.json',dict(auth=auth,pid=os.getpid(),deadline=deadline))
    if training:save('plan.json',seal)
    print('WP5_SLOT='+str(slot),flush=True)
    child=t._run_monitored_child(t._exclusive_directory(slot/'monitor'),_wp5_argv('wp5_native_worker',**argv),
        cwd=root,environ=dict(os.environ),sample=sample,
        deadline_seconds=deadline-time.monotonic(),interval_seconds=plan['sample_interval_seconds'],
        log_cap=plan['stop_bytes'],deadline_at=deadline,
        resource_cap=plan.get('monitor_resource_bytes',t.MANIFEST_CAP),continuation_progress=continuation)
    if profile_window is not None:
        from .lf1_r4_solver_exit_witness import read_wp5_hardware_profile
        review=None;error=None
        try:
            if profile_window==WP5_RETAINED_GROUPED_PROFILE:
                from .lf1_r4_solver_exit_witness import read_wp5_retained_grouped_profile
                review=read_wp5_retained_grouped_profile(slot,auth,seal,child,c,_wp5_argv('wp5_native_worker',**argv))
            else:review=read_wp5_hardware_profile(slot,auth,seal,child,c,_wp5_argv('wp5_native_worker',**argv))
            need(time.monotonic()<deadline,'WP5 profile deadline')
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            error=type(exc).__name__+': '+str(exc)[:1024]
        report=dict(schema='LF1_HARDWARE_PROFILE_EXIT_1',auth=auth,child=child,review=review,error=error,
                    optimizer_updates=0,committed=False,training_authorized=False,retry_allowed=False)
        if error is None and review is not None:
            save('exit.json',report)
            print('LF1_HARDWARE_PROFILE_EXIT '+b.canon(review).decode(),flush=True)
            return report
        save('stop.json',report)
        raise RuntimeError('WP5 hardware profile STOP; no retry')
    if continuation:
        from .lf1_r4_solver_exit_witness import read_wp5_continuation_exit
        error=None;review=None
        if child['group_quiescent'] is True:
            try:
                review=read_wp5_continuation_exit(slot,auth,seal,child,c,
                    _wp5_argv('wp5_native_worker',**argv))
                need(time.monotonic()<deadline,'WP5 continuation final review deadline')
                need(nq.git(root,'rev-parse','HEAD').decode().strip()==auth['head']
                     and not nq.git(root,'status','--porcelain','--untracked-files=no'),
                     'WP5 continuation final source drift')
            except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                error=type(exc).__name__+': '+str(exc)[:1024]
        success=(error is None and review is not None and review['block_review_complete'] is True)
        report=dict(schema='LF1_WP5_CONTINUATION_SUPERVISOR_1',auth=auth,child=child,
            exit_review=review,error=error,within_deadline=time.monotonic()<deadline,
            candidate_eligible=False,committed=False,production_authorized=False,
            scientific_acceptance=False,retry_allowed=False)
        if success and report['within_deadline']:
            pin=save('exit.json',report)
            elapsed=time.monotonic()-(deadline-plan['deadline_seconds'])
            print('WP5_CONTINUATION_FINAL_EXIT '+b.canon(dict(auth=auth,receipt=pin,
                fresh_training_steps=plan['block_controls'],new_optimizer_updates=plan['block_updates'],
                elapsed_seconds=elapsed,end_to_end_sps=plan['block_controls']/elapsed,
                candidate_eligible=False,committed=False)).decode(),flush=True)
            need(time.monotonic()<deadline,'WP5 continuation receipt watchdog')
            return report
        save('stop.json',report)
        raise RuntimeError('WP5 continuation independent supervisor STOP; no retry')
    accounting=None;monitor=None;exit_review=None;error=None
    if child['group_quiescent'] is True:
        try:
            accounting=read_wp5_stop(slot,auth['plan_sha256'],c2_held=pilot,scan_held=pilot,pilot_native=pilot)
            if child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0:
                monitor=t.read_gradient_monitor(slot/'monitor',_wp5_argv('wp5_native_worker',**argv),c,
                    b.sha(t._stop_log_bytes(slot/'monitor'/'dispatch.json')),
                    b.sha(t._stop_log_bytes(slot/'monitor'/'child_result.json')),wp5=True,pilot_plan=plan if pilot else None)
                exit_review=read_wp5_exit(slot,auth,monitor,accounting)
                need(time.monotonic()<deadline,'WP5 final exit review deadline')
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            error=type(exc).__name__+': '+str(exc)[:1024]
    # The exit record is deliberately not an admitted checkpoint. An exact
    # zero supervisor exit, receipt marker, no STOP and independent Owner
    # review are required before the candidate can even be considered.
    report=dict(schema='LF1_WP5_HELD_WORKER_RESULT_1',auth=auth,child=child,monitor=monitor,
        stop_accounting=accounting,exit_review=exit_review,error=error,within_deadline=time.monotonic()<deadline,
        committed=False,production_authorized=False,scientific_acceptance=False,retry_allowed=False)
    if error is None and exit_review is not None and report['within_deadline']:
        try:
            # Physical evidence is immutable after group quiescence; only the
            # auxiliary namespace grows during final review/receipt writing.
            import math
            started=deadline-plan['deadline_seconds']
            need(math.isfinite(started) and time.monotonic()<deadline,'WP5 final clock')
            physical_alloc=accounting['allocated_bytes']-accounting['auxiliary_bytes']
            physical_serial=accounting['serialized_bytes']-accounting['auxiliary_serialized_bytes']
            need(0<=physical_alloc<=plan['physical_bytes'] and
                 0<=physical_serial<=plan['physical_bytes'],'WP5 final physical storage')
            shards={'shard_%03d'%i for i in range(plan['lanes']//plan['shard_lanes'])}
            def final_storage():
                _,_,allocated,serialized=t.WP5EvidenceCapture.allocation(slot,shards)
                fs=os.statvfs(slot)
                need(max(allocated,serialized)+plan['stop_bytes']<=plan['auxiliary_bytes']
                     and max(physical_alloc+allocated,physical_serial+serialized)+plan['stop_bytes']<=plan['attempt_bytes']
                     and fs.f_bavail*fs.f_frsize>=plan['reserve_bytes']+plan['stop_bytes']
                     and time.monotonic()<deadline,'WP5 final auxiliary storage/deadline')
                return dict(allocated_bytes=allocated,serialized_bytes=serialized,
                            free_bytes=fs.f_bavail*fs.f_frsize)
            final_storage()
            report.update(schema='LF1_WP5_FINAL_WORKER_RESULT_1',candidate_review_complete=True,
                resource_policy='SAMPLED_GPU_DURABLE_STORAGE_ABSOLUTE_DEADLINE',
                actual_resource_qualified_pending_zero_exit=True,candidate_eligible=False)
            receipt=save('exit.json',report)
            storage=final_storage()
            result=dict(schema='LF1_WP5_FINAL_EXIT_RECEIPT_1',auth=auth,receipt=receipt,
                final_storage=storage,elapsed_seconds=time.monotonic()-started,
                sampled_gpu_limits_verified=True,instantaneous_gpu_peak_verified=False,
                actual_resource_qualified_pending_zero_exit=True,candidate_eligible=False,
                committed=False,production_authorized=False,scientific_acceptance=False,retry_allowed=False)
            if pilot:
                result.update(pilot_accepted=True,accepted_training_transitions=plan['controls'],
                    optimizer_updates=plan['updates'])
                if 'original_plan_sha256' in auth:
                    result.update(recovered_training_rows=seal['recovered_training_rows'],new_collection_controls=0)
                else:result['transitions_per_second']=plan['controls']/result['elapsed_seconds']
            print('WP5_FINAL_EXIT_RECEIPT '+b.canon(result).decode(),flush=True)
            need(time.monotonic()<deadline,'WP5 final receipt watchdog')
            return result
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            report.update(error=type(exc).__name__+': '+str(exc)[:1024])
    report.update(candidate_review_complete=False,actual_resource_qualified_pending_zero_exit=False,
                  candidate_eligible=False,within_deadline=time.monotonic()<deadline)
    save('stop.json',report)
    raise RuntimeError('WP5 final independent learning/resource admission STOP; no retry')


def wp4_native_grant(seal_commit,seal):
    """Pure prospective Owner payload; never writes or approves a grant."""
    from .lf1_p0 import digest
    from .lf1_r4_diagnostic_binding import canon,sha
    need(digest(seal_commit,40) and seal['schema']=='LF1_WP4_PRE_SGD_STATIC_SEAL_1'
         and seal['scope']==WP4_RETAINED_SCOPE and seal['native_authorized'] is False
         and seal['production_authorized'] is False and sha(canon(seal['plan']))==seal['plan_sha256']
         and seal['plan'].get('search_rule')==WP4_SEARCH_RULE
         and seal['plan'].get('learner_packet_rule')==WP4_LEARNER_PACKET_RULE,
         'WP4 distinct prospective grant scope')
    need(seal['plan'].get('retained_learning',{}).get('scope')==WP4_RETAINED_SCOPE,
         'WP4 R4 retained learning-only grant required')
    need(all(type(v) is int for v in seal['plan']['proposed_caps'].values()) and
         seal['plan']['proposed_caps']==dict(controls=0,forwards=0,integrations=0,solver_attempts=0,
         positive_trials=0,policy_draws=0,rng_replay_draws=0,backward_attempts=1,resets=0,
         optimizer_updates=0,committed_training_transitions=0),'WP4 exact grant budget')
    return dict(schema='LF1_WP4_PRE_SGD_OWNER_ONCE_1',scope=WP4_RETAINED_SCOPE,seal_commit=seal_commit,
        seal_sha256=sha(canon(seal)),plan_sha256=seal['plan_sha256'],
        acceptance_sha256=sha(canon(seal['acceptance'])),resources_sha256=sha(canon(seal['resources'])),
        caps=seal['plan']['proposed_caps'],model_constructions=1,templates=1,
        retry_allowed=False,production_authorized=False)


def wp4_native_context():
    """Exact separate source->seal->Owner grant, including CPU and seed evidence."""
    import os
    from pathlib import Path
    from . import native_qualification as nq,lf1_r4_diagnostic_runtime as old
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_diagnostic_binding import canon,sha
    from .lf1_seed_scope import verify_lf1_seeds
    root=Path.cwd()
    need(root==Path(__file__).resolve().parents[2] and 'LF0_NATIVE_ROLE' not in os.environ,
         'WP4 isolated native checkout')
    def git(*x):return nq.git(root,*x)
    need(git('symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH
         and not git('status','--porcelain','--untracked-files=no'),'WP4 clean official branch')
    try:
        sb=_stop_log_bytes(root/WP4_SEAL);gb=_stop_log_bytes(root/WP4_GRANT)
    except (OSError,ValueError) as exc:
        raise RuntimeError('WP4 HELD: distinct static seal and Owner grant required') from exc
    seal=nq.exact_json(sb);grant=nq.exact_json(gb)
    head=git('rev-parse','HEAD').decode().strip();seal_commit=git('rev-parse','HEAD^').decode().strip()
    need(grant==wp4_native_grant(seal_commit,seal),'WP4 exact Owner grant')
    old.verify_git_edge(git,seal['source'],seal_commit,WP4_SEAL,seal)
    old.verify_git_edge(git,seal_commit,head,WP4_GRANT,grant)
    need(seal==wp4_native_seal(root,seal['cpu_out'],seal['cpu_identity'],seal['r3_archive'],
         seal['wp3_pass_archive'],seal['r15_archive']),'WP4 independent static seal reconciliation')
    c=nq.validate_contract(nq.exact_json(git('show','HEAD:'+nq.CONTRACT)))
    raw,evidence,extra=wp2_retained_r3(root,seal['r3_archive'])
    extra.update(wp3_retired_markers(root,full_control=True,canonical=True,wp4=True))
    need(not set(extra)&{WP4_SEAL,WP4_GRANT},'WP4 metadata collision')
    seed=verify_lf1_seeds(root,c,extra={**extra,WP4_SEAL:sb,WP4_GRANT:gb})
    need(sha(canon(seed))==seal['seed_receipt_sha256'],'WP4 exact seed receipt')
    slot=Path.home()/('lf1_wp4_pre_sgd_once_'+sha(gb))
    need(slot==slot.resolve() and not slot.is_relative_to(root),'WP4 external one-use namespace')
    auth=dict(head=head,seal_commit=seal_commit,seal_sha256=sha(sb),grant_sha256=sha(gb),
        plan_sha256=grant['plan_sha256'],scope=WP4_RETAINED_SCOPE,production_authorized=False)
    return root,c,slot,seal,auth,raw,evidence


def _wp4_argv(role):
    import sys
    need(role in ('wp4_native_worker','wp4_native_supervise'),'WP4 process role')
    return [sys.executable,'-B','-c','from '+__name__+' import '+role+'; '+role+'()']


def wp4_live_worker(*,reserved=False):
    """No caller capability flag can substitute for the actual claimed process."""
    import os
    from . import lf1_p1_transaction as t,lf1_r4_diagnostic_binding as b
    if reserved:
        need(_WP4_ACTIVE_WORKER is None,'WP4 worker already initialized')
        context=wp4_native_context()
    else:
        need(_WP4_ACTIVE_WORKER is not None and _WP4_ACTIVE_WORKER[0]==os.getpid(),
             'WP4 actual worker context required before native dispatch')
        context=_WP4_ACTIVE_WORKER[1]
    root,c,slot,seal,auth,_,_=context
    from . import native_qualification as nq
    need(nq.git(root,'rev-parse','HEAD').decode().strip()==auth['head'] and
         nq.git(root,'symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH and
         not nq.git(root,'status','--porcelain','--untracked-files=no') and
         b.sha(t._stop_log_bytes(root/WP4_SEAL))==auth['seal_sha256'] and
         b.sha(t._stop_log_bytes(root/WP4_GRANT))==auth['grant_sha256'],
         'WP4 live source/seal/grant drift')
    pid=os.getppid()
    t._gradient_cmdline(pid,_wp4_argv('wp4_native_supervise'))
    t._gradient_cmdline(os.getpid(),_wp4_argv('wp4_native_worker'))
    need(pid>1 and os.getsid(0)==os.getpid() and
         t._stop_log_bytes(slot/'claim.json')==b.canon(dict(auth=auth,pid=pid)),
         'WP4 claimed isolated worker')
    dispatch=t._stop_log_bytes(slot/'monitor'/'dispatch.json')
    need(dispatch==b.canon(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=pid,
         argv_sha256=b.sha(b.canon(_wp4_argv('wp4_native_worker'))),runtime_authorized=False)),
         'WP4 dispatch identity')
    if not reserved:
        need(t._stop_log_bytes(slot/'worker_once.json')==b.canon(dict(pid=os.getpid(),
             dispatch_sha256=b.sha(dispatch),auth=auth)),'WP4 exclusive worker identity')
    return context


def wp4_native_worker():
    """One admitted model/template and retained backward; no new physics or optimizer."""
    import os,signal,ctypes
    from pathlib import Path
    from contextlib import ExitStack
    from . import native_qualification as nq,lf1_p1_transaction as t
    from . import lf1_r4_diagnostic_runtime as old,lf1_r4_diagnostic_binding as b,model_binding as mb
    from .lf1_p1_chain import write_packet
    from .lf1_r4_r3_held import WarningWitness
    from .lf1_r4_r15_raw_research import source_reader
    from .lf1_p1_learner import make_production_network,training_fullstate_template
    from .lf1_r4_solver_exit_witness import wp4_artifact_total
    global _WP4_ACTIVE_WORKER
    pid=os.getppid()
    need(pid>1 and ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==pid,
         'WP4 worker parent death guard')
    context=wp4_live_worker(reserved=True)
    root,c,slot,seal,auth,raw,evidence=context
    def save(name,value):return write_packet(slot/name,b.canon(value),16777216)
    save('worker_once.json',dict(pid=os.getpid(),dispatch_sha256=b.sha(t._stop_log_bytes(slot/'monitor'/'dispatch.json')),auth=auth))
    _WP4_ACTIVE_WORKER=(os.getpid(),context)
    def live():
        need(os.getppid()==pid and nq.git(root,'rev-parse','HEAD').decode().strip()==auth['head']
             and not nq.git(root,'status','--porcelain','--untracked-files=no')
             and t._stop_log_bytes(slot/'claim.json')==b.canon(dict(auth=auth,pid=pid)),
             'WP4 live worker drift')
        wp4_artifact_total(slot,seal['resources']['artifact_bytes']-16777216)
    inputs=b._historical_inputs(root,seal['r15_archive'])
    old.historical_check(inputs)
    need(inputs['receipts']==seal['plan']['r15_input_receipts'],'WP4 runtime archive identity')
    with source_reader(root,seal['r15_archive']) as get:initial_raw=get('N4_initial.leaf',7051706)
    need(auth['scope']==WP4_RETAINED_SCOPE,'WP4 retained worker scope')
    historical=Path.home()/WP4_R3_SLOT
    retained_plan=seal['plan']['retained_learning']
    activity_out=t._exclusive_directory(slot/'activity')
    order=[('backward',0,'begin'),('backward',0,'end')]
    events=[]
    def activity(kind,i,phase):
        live()
        need(len(events)<len(order) and (kind,i,phase)==order[len(events)],'WP4 activity order')
        write_packet(activity_out/('%02d.json'%len(events)),b.canon(dict(plan_sha256=auth['plan_sha256'],
            kind=kind,index=i,phase=phase)),4096)
        events.append((kind,i,phase))
    witness=WarningWitness()
    try:
        with witness,ExitStack() as stack:
            scope=dict(vars(nq),require_grant=live)
            exec(compile(old._loader_source(),'<WP4 exact held loader>','exec',dont_inherit=True),scope)
            live();save('model.begin',dict(model_constructions=1,reset=0,optimizer_updates=0))
            api=scope['load_diagnostic'](root,c,slot)
            os.environ['LF0_NATIVE_ROLE']='worker'
            try:
                for key,installer in [('collision_adapter',mb.install_plane_box_adapter),
                    ('solver_adapter',mb.install_cpu_style_solver_adapter),
                    ('spatial_force_adapter',mb.install_spatial_force_adapter)]:
                    api[key],undo=installer(root,c,api);stack.callback(undo)
            finally:os.environ.pop('LF0_NATIVE_ROLE',None)
            jax,jp,np=api['jax'],api['jp'],api['np']
            need(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and not jax.config.x64_enabled,
                 'WP4 baseline native precision')
            from jax.experimental import enable_x64
            env=api['env']
            network=make_production_network(jax,jp,api['networks'],api['stats'])
            save('template.begin',dict(templates=1,reset=0))
            template=training_fullstate_template(jax,jp,api['optax'],network,api['losses'],
                         api['stats'],api['specs'],env,qualification_only=True,lanes=16)
            live()
            with enable_x64():
                state,restore=wp4_restore_initial(jax,jp,np,template,initial_raw,inputs)
                save('restore.json',restore)
                network=bind_candidate_network(jax,jp,network,wp4_sampling=True)
                binding=old.binding_record(inputs,api)
                need(b.sha(b.canon(binding))==seal['binding_sha256'],'WP4 retained model binding')
                save('binding.json',binding)
                from .lf1_p1_chain import read_packet
                from .lf1_r4_solver_exit_witness import read_wp4_carry
                packet=read_packet(historical/'backward'/'input.leaf',retained_plan['input'],16777216)
                retained=wp4_restore_retained(jax,np,api['types'],state,packet)
                carry=read_wp4_carry(historical/'collection',retained_plan['collection'],
                                     initial_raw=initial_raw,inputs=inputs)
                live()
                learned=wp4_pre_sgd(jax,jp,np,network,api['losses'],state,retained['data'],
                    retained['key'],c['limits'],sampling=retained['sampling'],evidence_out=slot/'backward',
                    collection_out=historical/'collection',collection_receipt=retained_plan['collection'],
                    initial_raw=initial_raw,inputs=inputs,physical_out=historical/'physical',
                    plan_sha256=retained_plan['historical_physical_plan_sha256'],
                    physical_metadata=evidence['setup'],activity=activity,adaptive=True,
                    retained_input=retained_plan['input'])
                need(events==order and learned['optimizer_updates']==0,'WP4 complete pre-SGD operation inventory')
                save('candidate.json',dict(collection=retained_plan['collection'],backward=learned['evidence_manifest'],
                    carry=carry,physical=learned['physical_review'],transport=learned['backward_transport'],
                    forward=learned['independent_forward'],sampling=learned['sampling_review'],gradient_norm=learned['gradient_norm'],
                    optimizer_updates=0,committed_training_transitions=0,independent_gradient_origin_verified=False,
                    production_authorized=False,scientific_acceptance=False))
            need(not jax.config.x64_enabled,'WP4 x64 scope restored')
    finally:
        _WP4_ACTIVE_WORKER=None
        save('warnings.json',witness.receipt())
    need(not any('scatter inputs have incompatible types' in x['message'] for x in witness.receipt()['warnings']),
         'WP4 native precision warning')
    live()


def wp4_native_supervise():
    """One exclusive monitored attempt, independent reader only after quiescence."""
    import os
    from . import lf1_p1_transaction as t,lf1_r4_diagnostic_binding as b
    from .lf1_p1_chain import write_packet
    from .lf1_r4_solver_exit_witness import read_wp4_runtime,read_wp4_stop,wp4_artifact_total
    root,c,slot,seal,auth,raw,evidence=wp4_native_context()
    t._gradient_cmdline(os.getpid(),_wp4_argv('wp4_native_supervise'))
    t._gradient_remote_head(auth['head']);t.gradient_dependency_inventory(root)
    r=seal['resources']
    t._exclusive_directory(slot)
    def save(name,value):return write_packet(slot/name,b.canon(value),16777216)
    save('claim.json',dict(auth=auth,pid=os.getpid()))
    def sample():
        wp4_artifact_total(slot,r['artifact_bytes']-16777216)
        return t.production_gpu_sample(c)
    child=t._run_monitored_child(t._exclusive_directory(slot/'monitor'),_wp4_argv('wp4_native_worker'),
        cwd=root,environ=dict(os.environ),sample=sample,deadline_seconds=r['deadline_seconds'],
        interval_seconds=r['sample_interval_seconds'],log_cap=r['log_bytes'])
    review=None;monitor=None;accounting=None;error=None
    if child['group_quiescent'] is True:
        try:
            accounting=read_wp4_stop(slot,auth['plan_sha256'],retained=True)
            if child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0:
                monitor=t.read_gradient_monitor(slot/'monitor',_wp4_argv('wp4_native_worker'),c,
                    b.sha(t._stop_log_bytes(slot/'monitor'/'dispatch.json')),
                    b.sha(t._stop_log_bytes(slot/'monitor'/'child_result.json')))
                review=read_wp4_runtime(root,slot,seal,auth,c,evidence)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            error=type(exc).__name__+': '+str(exc)[:1024]
    complete=bool(review and monitor and error is None and accounting and accounting['activity_complete']
        and review['gradient_comparison']['comparison']['comparison_complete'])
    result=dict(schema='LF1_WP4_PRE_SGD_RESULT_1',auth=auth,child=child,monitor=monitor,
        review=review,stop_accounting=accounting,error=error,pre_sgd_probe_complete=complete,
        independent_gradient_origin_verified=False,scientific_acceptance=False,
        production_authorized=False,optimizer_updates=0,committed_training_transitions=0,retry_allowed=False)
    # Reserve the final receipt itself within the aggregate cap before writing.
    try:wp4_artifact_total(slot,r['artifact_bytes']-len(b.canon(result)))
    except (OSError,ValueError) as exc:
        complete=False;result.update(pre_sgd_probe_complete=False,error='WP4 final aggregate cap: '+str(exc)[:512])
        # Retain the STOP receipt even if the cap was already exceeded by
        # failed evidence; never delete or truncate evidence to meet the cap.
    save('exit.json' if complete else 'stop.json',result)
    print('WP4_NATIVE_RESULT '+b.canon(result).decode(),flush=True)
    need(complete,'WP4 native STOP; no retry')
    return result
