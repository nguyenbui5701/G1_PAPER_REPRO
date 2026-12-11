"""Held LF1 R4 component candidates; no native, optimizer or production path."""
from dataclasses import replace
import math

SIZES=(103,512,256,64,58)
ROW_BLOCK=2048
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

def bind_candidate_network(jax,jp,network):
    """Distinct held binder; historical learner and R15 untouched."""
    from .behavior_numerics import StableDensity
    need(jax.config.x64_enabled,'R4 scope')
    # The production factory already owns the validated R15 density adapter.
    need(type(network.parametric_action_distribution) is StableDensity,
         'R4 requires exact production StableDensity')
    return replace(network,policy_network=replace(network.policy_network,apply=actor_apply(jax,jp)))

def density_reference(np,raw,logits):
    z=np.asarray(raw,np.float64);p=np.asarray(logits,np.float64)
    need(z.shape[-1:]==(29,) and p.shape==z.shape[:-1]+(58,) and np.isfinite(z).all() and np.isfinite(p).all(),'R4 density input')
    mu,s=np.split(p,2,axis=-1);sigma=np.logaddexp(0.,s)+.001
    result=(-.5*((z-mu)/sigma)**2-.5*math.log(2*math.pi)-np.log(sigma)-2*(math.log(2)-z-np.logaddexp(0.,-2*z))).sum(axis=-1)
    need(np.isfinite(result).all(),'R4 density nonfinite')
    return result

def model_arrays(np,model):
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
    need(all(np.isfinite(x).all() for x in (n,g,j,c,f)) and all(x.shape==(29,2) and np.all(x[:,0]<x[:,1]) for x in (j,c,f)) and np.all(f[:,0]<0) and np.all(f[:,1]>0),'R4 bounds')
    lo=np.maximum(np.maximum(j[:,0],c[:,0]),n-.5);hi=np.minimum(np.minimum(j[:,1],c[:,1]),n+.5)
    need(np.all(lo<=hi),'R4 static interval')
    return n,g,j,c,f,lo,hi

def projection_inputs(np,action,q,v,reach_lo,reach_hi):
    a=np.asarray(action);q,v,l,h=(np.asarray(x,np.float64) for x in (q,v,reach_lo,reach_hi))
    need(a.dtype==np.float32 and a.shape[-1:]==(29,) and a.size>0 and np.isfinite(a).all() and np.all(abs(a)<=1) and all(x.shape==a.shape and np.isfinite(x).all() for x in (q,v,l,h)) and np.all(l<=q) and np.all(q<=h),'R4 projection input')
    return a,q,v,l,h

def project_c1(np,model,action,q,v,reach_lo,reach_hi):
    """Conditional constant target. Supplied interval is NOT certified reachability."""
    n,g,j,c,f,slo,shi=model_arrays(np,model)
    a,q,v,x,y=projection_inputs(np,action,q,v,reach_lo,reach_hi)
    center=n.astype(np.float32);ctrl=c.astype(np.float32);w=abs(a)
    req=(np.float32(1)-w)*center+w*np.where(a>=0,np.minimum(ctrl[:,1],center+np.float32(.5)),np.maximum(ctrl[:,0],center-np.float32(.5)))
    lo=np.maximum(slo,y+f[:,0]/g);hi=np.minimum(shi,x+f[:,1]/g)
    need(np.all(lo<=hi),'R4 empty interval')
    l=lo.astype(np.float32);h=hi.astype(np.float32)
    l=np.where(l.astype(np.float64)<lo,np.nextafter(l,np.float32(np.inf)),l)
    h=np.where(h.astype(np.float64)>hi,np.nextafter(h,np.float32(-np.inf)),h)
    need(np.isfinite(l).all() and np.isfinite(h).all() and np.all(l<=h),'R4 FP32 interval')
    u=np.minimum(np.maximum(req,l),h)
    return dict(schema=SCHEMA,requested=req,applied=u,lower=l,upper=h,correction=u.astype(np.float64)-req,
                neutral_conflict=(n<l)|(n>h),initial_outside=(q<j[:,0])|(q>j[:,1]),
                outward_risk=(q+.02*v<j[:,0])|(q+.02*v>j[:,1]),
                reach_within_joint=(x>=j[:,0])&(y<=j[:,1]),reachability_certified=False,runtime_authorized=False)

def read_projection(np,model,action,q,v,reach_lo,reach_hi,p):
    """Independent scalar arithmetic, never calls the projection producer."""
    n,g,j,c,f,slo,shi=model_arrays(np,model)
    a,q,v,x,y=projection_inputs(np,action,q,v,reach_lo,reach_hi)
    fields={'requested':np.float32,'applied':np.float32,'lower':np.float32,'upper':np.float32,'correction':np.float64,
            'neutral_conflict':np.bool_,'initial_outside':np.bool_,'outward_risk':np.bool_,'reach_within_joint':np.bool_}
    need(set(p)==set(fields)|{'schema','reachability_certified','runtime_authorized'} and p['schema']==SCHEMA and p['reachability_certified'] is False and p['runtime_authorized'] is False,'R4 packet')
    for k,d in fields.items():need(isinstance(p[k],np.ndarray) and p[k].shape==a.shape and p[k].dtype==d and np.isfinite(p[k]).all(),'R4 packet '+k)
    for ix in np.ndindex(a.shape):
        i=ix[-1];low=max(float(slo[i]),float(y[ix])+float(f[i,0])/float(g[i]));high=min(float(shi[i]),float(x[ix])+float(f[i,1])/float(g[i]))
        l,h=map(np.float32,(low,high))
        if float(l)<low:l=np.nextafter(l,np.float32(np.inf))
        if float(h)>high:h=np.nextafter(h,np.float32(-np.inf))
        need(low<=high and l<=h and p['lower'][ix]==l and p['upper'][ix]==h,'R4 read interval')
        z=a[ix];w=abs(z);m=np.float32(n[i])
        edge=min(np.float32(c[i,1]),m+np.float32(.5)) if z>=0 else max(np.float32(c[i,0]),m-np.float32(.5))
        req=(np.float32(1)-w)*m+w*edge;u=min(max(req,l),h)
        need(p['requested'][ix]==req and p['applied'][ix]==u and p['correction'][ix]==float(u)-float(req),'R4 read target')
        need(p['neutral_conflict'][ix]==(n[i]<l or n[i]>h) and p['initial_outside'][ix]==(q[ix]<j[i,0] or q[ix]>j[i,1])
             and p['outward_risk'][ix]==(q[ix]+.02*v[ix]<j[i,0] or q[ix]+.02*v[ix]>j[i,1])
             and p['reach_within_joint'][ix]==(x[ix]>=j[i,0] and y[ix]<=j[i,1]),'R4 read flags')
    return dict(measurement_valid=True,physical_safety_qualified=False,scientific_acceptance=False,runtime_authorized=False)

def substep_screen(np,model,applied,q,v,ctrl,requested_force,actuator_force,joint_force,transmission,reach_lo,reach_hi):
    """Independent raw 10-substep + endpoint screen; no provenance claim."""
    _,g,j,c,f,_,_=model_arrays(np,model)
    u,q,v,a,b=map(np.asarray,(applied,q,v,reach_lo,reach_hi))
    values=list(map(np.asarray,(ctrl,requested_force,actuator_force,joint_force,transmission)))
    need(u.shape==(29,) and u.dtype==np.float32 and q.shape==v.shape==(11,29) and a.shape==b.shape==(29,) and np.all(a<=q[0]) and np.all(q[0]<=b)
         and all(x.shape==(10,29) for x in values) and all(np.isfinite(x).all() for x in (u,q,v,a,b,*values)),'R4 substep inputs')
    need(np.array_equal(values[0],np.broadcast_to(u,(10,29))),'R4 constant target')
    ab=np.asarray([r['actuator_force_range'] for r in model['rows']],np.float32);al=np.asarray([r['actuator_force_limited'] for r in model['rows']])
    jb=np.asarray([r['joint_force_range'] for r in model['rows']],np.float32)
    def bad(x,b):return (x<b[:,0])|(x>b[:,1])
    qb=bad(q,np.asarray(j,np.float32))
    counts=dict(ctrl=int(bad(values[0],np.asarray(c,np.float32)).sum()),joint=int(qb.sum()),
                requested=int((bad(values[1],ab)&al).sum()),applied=int((bad(values[2],ab)&al).sum()),
                joint_applied=int(bad(values[3],jb).sum()),transmission=int(bad(values[4],jb).sum()),
                analytic_demand=int(bad(g*(u-q[:-1].astype(np.float64)),f).sum()))
    escape=int(((q<a)|(q>b)).sum())
    return dict(measurement_valid=True,counts=counts,reach_escape=escape,new_crossing=int((~qb[:-1]&qb[1:]).sum()),initial_outside=int(qb[0].sum()),
                demand_model_max_error=float(np.max(abs(values[1]-g*(u-q[:-1].astype(np.float64))))),
                strict_range_screen_pass=not any(counts.values()) and escape==0,
                physical_safety_qualified=False,scientific_acceptance=False,runtime_authorized=False)

def warning_operand(np,x,destination,*,active,site):
    from .lf1_p1 import cast_witness
    need(type(site) is str and 0<len(site)<=256 and isinstance(x,np.ndarray) and x.size<=65536,'R4 cast scope')
    r=cast_witness(np,x,destination,active=active)
    r.update(site=site,actual_r2_warning_origin_verified=False,runtime_authorized=False)
    return r


# Held dynamic envelope: bounds are explicit external assumptions, never a
# certificate of candidate dynamics. No bound inferred from old endpoints.
MOTION_SCHEMA='LF1_R4_CONDITIONAL_MOTION_1'

def motion_inputs(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi):
    q,v,dv_lo,dv_hi,defect_lo,defect_hi=map(np.asarray,(q,v,dv_lo,dv_hi,defect_lo,defect_hi))
    need(q.shape==v.shape==(29,) and q.dtype==v.dtype==np.float32
         and all(x.shape==(10,29) and x.dtype==np.float64
                 for x in (dv_lo,dv_hi,defect_lo,defect_hi))
         and all(np.isfinite(x).all() for x in (q,v,dv_lo,dv_hi,defect_lo,defect_hi))
         and np.all(dv_lo<=dv_hi) and np.all(defect_lo<=defect_hi),'R4 motion input')
    return q,v,dv_lo,dv_hi,defect_lo,defect_hi

def conditional_motion_envelope(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi):
    """Outward-rounded conditional box for eleven states of ten 2 ms steps.

    Assumptions: each actual velocity increment is in supplied dv bounds
    and each actual q_next-q-dt*v_next in supplied defect bounds.
    They must hold for the selected target and coupled contact dynamics.
    This is not a controller, a source of bounds, or a safety certificate.
    """
    q,v,dl,dh,el,eh=motion_inputs(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi)
    ql=[q.astype(np.float64)];qh=[ql[0].copy()]
    vl=[v.astype(np.float64)];vh=[vl[0].copy()]
    def down(x):return np.nextafter(x,-np.inf)
    def up(x):return np.nextafter(x,np.inf)
    with np.errstate(over='raise',invalid='raise'):
        for k in range(10):
            vl.append(down(vl[-1]+dl[k]));vh.append(up(vh[-1]+dh[k]))
            ql.append(down(down(ql[-1]+down(.002*vl[-1]))+el[k]))
            qh.append(up(up(qh[-1]+up(.002*vh[-1]))+eh[k]))
    ql,qh,vl,vh=map(np.stack,(ql,qh,vl,vh))
    need(all(np.isfinite(x).all() for x in (ql,qh,vl,vh))
         and np.all(ql<=qh) and np.all(vl<=vh),'R4 motion arithmetic')
    return dict(schema=MOTION_SCHEMA,q_lower=ql,q_upper=qh,v_lower=vl,v_upper=vh,
                reach_lo=ql.min(axis=0),reach_hi=qh.max(axis=0),
                bounds_verified=False,reachability_certified=False,runtime_authorized=False)

def read_motion_envelope(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi,packet):
    """Independent scalar replay, including every intermediate state."""
    q,v,dl,dh,el,eh=motion_inputs(np,q,v,dv_lo,dv_hi,defect_lo,defect_hi)
    fields=('q_lower','q_upper','v_lower','v_upper','reach_lo','reach_hi')
    need(type(packet) is dict and set(packet)==set(fields)|{'schema','bounds_verified','reachability_certified','runtime_authorized'}
         and packet['schema']==MOTION_SCHEMA and all(packet[k] is False for k in ('bounds_verified','reachability_certified','runtime_authorized')),'R4 motion packet')
    for k in fields:
        x=packet[k];shape=(29,) if k.startswith('reach_') else (11,29)
        need(isinstance(x,np.ndarray) and x.dtype==np.float64 and x.shape==shape and np.isfinite(x).all(),'R4 motion field '+k)
    for i in range(29):
        a=b=float(q[i]);c=d=float(v[i]);lower=a;upper=b
        def check(k):
            need(tuple(float(packet[n][k,i]) for n in fields[:4])==(a,b,c,d),'R4 motion scalar replay')
        check(0)
        for k in range(10):
            c=math.nextafter(c+float(dl[k,i]),-math.inf)
            d=math.nextafter(d+float(dh[k,i]),math.inf)
            a=math.nextafter(math.nextafter(a+math.nextafter(.002*c,-math.inf),-math.inf)+float(el[k,i]),-math.inf)
            b=math.nextafter(math.nextafter(b+math.nextafter(.002*d,math.inf),math.inf)+float(eh[k,i]),math.inf)
            check(k+1);lower=min(lower,a);upper=max(upper,b)
        need(packet['reach_lo'][i]==lower and packet['reach_hi'][i]==upper,'R4 motion hull')
    return dict(measurement_valid=True,bounds_verified=False,reachability_certified=False,
                physical_safety_qualified=False,runtime_authorized=False)

def screen_motion_trace(np,q_trace,v_trace,dv_lo,dv_hi,defect_lo,defect_hi):
    """Exact rational check of a supplied FP32 trace, not its native provenance."""
    from fractions import Fraction
    q,v=map(np.asarray,(q_trace,v_trace))
    need(q.shape==v.shape==(11,29) and q.dtype==v.dtype==np.float32
         and np.isfinite(q).all() and np.isfinite(v).all(),'R4 motion trace')
    _,_,dl,dh,el,eh=motion_inputs(np,q[0],v[0],dv_lo,dv_hi,defect_lo,defect_hi)
    def f(x):return Fraction.from_float(float(x))
    dt=f(.002);bad_v=bad_q=0
    for k in range(10):
        for i in range(29):
            delta=f(v[k+1,i])-f(v[k,i])
            defect=f(q[k+1,i])-f(q[k,i])-dt*f(v[k+1,i])
            bad_v+=int(not f(dl[k,i])<=delta<=f(dh[k,i]))
            bad_q+=int(not f(el[k,i])<=defect<=f(eh[k,i]))
    return dict(velocity_increment_violations=bad_v,position_defect_violations=bad_q,
                samples=290,trace_within_supplied_bounds=bad_v==bad_q==0,
                native_provenance_verified=False,bounds_verified=False,
                reachability_certified=False,physical_safety_qualified=False,runtime_authorized=False)
