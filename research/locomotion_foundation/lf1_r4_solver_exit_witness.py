"""HELD, source-pinned single-solve exit witness; no native wiring or authority.

The original R15 solver and CPU-style line-search adapter are not modified.
This projection returns additional values from the *same* solve, not a
second solve or counterfactual. It is source preparation only.
"""
import ast
import hashlib
from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar
import numpy as np
from .lf1_r4_solver_witness import need
from .lf1_r4_candidate import WP5_SHARD,WP5_R5_SEARCH_RULE

SOLVER_SHA='4242b02a04faab36a3d27fb61d214c5ac2092790e2556868b888df1828c993b5'
SOLVER_BLOB='6d3d4f212223afeca8a0020f9e9c9c29855cd19b'
SERIAL_LOG_SHA='150c8d1f3c74b9d629f2f0630b39429d34f5d75a0aba0d48fa42361dd03843bb'
SERIAL_REPORT_SHA='c02abbe86b1050b025ae0ec71b2fa8a59cadb799b95872d4f54daa663a4ba66e'

def project_solve(raw):
    """Exact source projection; compile only, never execute or import MJX here."""
    need(type(raw) is bytes and hashlib.sha256(raw).hexdigest()==SOLVER_SHA,'pinned solver bytes')
    need(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==SOLVER_BLOB,'pinned solver blob')
    src=raw.decode('utf-8')
    nodes=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='solve']
    need(len(nodes)==1 and not nodes[0].decorator_list,'solver definition')
    n=nodes[0]
    original=''.join(src.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
    def replace(text,old,new):
        need(text.count(old)==1,'solver projection anchor')
        return text.replace(old,new)
    out=replace(original,'def solve(m: Model, d: Data) -> Data:', 'def solve_with_exit_witness(m: Model, d: Data):')
    # The future caller must bind warmstart-enabled R15 model (flags 16384).
    out=replace(out,'  # warmstart:\n  qacc = d.qacc_smooth',
        '  # warmstart:\n  warm_input = d.qacc_warmstart\n  qacc = d.qacc_smooth')
    out=replace(out,'  ctx = _Context.create(m, d)\n  if m.opt.iterations == 1:',
        '  ctx = _Context.create(m, d)\n  initial_ctx = ctx\n  if m.opt.iterations == 1:')
    out=replace(out,'  return d', '''  improvement = _rescale(m, ctx.prev_cost - ctx.cost)
  gradient = _rescale(m, math.norm(ctx.grad))
  return d, dict(
      warm_input=warm_input, warm_cost=warm.cost, smooth_cost=smth.cost,
      initial_qacc=initial_ctx.qacc, initial_cost=initial_ctx.cost,
      initial_grad=initial_ctx.grad, qacc=ctx.qacc, Ma=ctx.Ma,
      Jaref=ctx.Jaref, grad=ctx.grad, efc_force=ctx.efc_force,
      qfrc_constraint=ctx.qfrc_constraint, active=ctx.active,
      efc_D=d.efc_D, efc_frictionloss=d.efc_frictionloss,
      cost=ctx.cost, prev_cost=ctx.prev_cost, solver_niter=ctx.solver_niter,
      scaled_improvement=improvement, scaled_gradient=gradient,
      tolerance=jp.asarray(m.opt.tolerance), meaninertia=jp.asarray(m.stat.meaninertia),
      iteration_cap=ctx.solver_niter >= m.opt.iterations,
      improvement_stop=improvement < m.opt.tolerance,
      gradient_stop=gradient < m.opt.tolerance)''')
    compile(out,'<held-pinned-solver-projection>','exec')
    # No new solver call, while-loop, constraint update or search call.
    def calls(s):
        return sorted(ast.unparse(x.func) for x in ast.walk(ast.parse(s)) if isinstance(x,ast.Call))
    from collections import Counter
    added=Counter(calls(out))-Counter(calls(original))
    removed=Counter(calls(original))-Counter(calls(out))
    need(not removed and added==Counter({'_rescale':2,'math.norm':1,'dict':1,'jp.asarray':2}),'projection call drift')
    return out

def exit_flags(niter, improvement, gradient, tolerance, *, require_stop=True, iteration_cap=3):
    """Independent classification, not a solver convergence threshold change."""
    need(type(iteration_cap) is int and iteration_cap in (3,12),'exit research cap')
    need(type(niter) is int and 0<=niter<=iteration_cap,'solver iterations')
    need(np.isfinite(tolerance) and tolerance>0 and np.isfinite(gradient) and gradient>=0,'solver metric domain')
    need(np.isfinite(improvement) or (niter==0 and np.isposinf(improvement)),'solver improvement domain')
    flags=dict(iteration_cap=niter>=iteration_cap,improvement_stop=bool(improvement<tolerance),gradient_stop=bool(gradient<tolerance))
    if require_stop:need(any(flags.values()),'solver did not meet a termination predicate')
    return dict(flags=flags,negative_improvement=bool(improvement<0),
        solver_convergence_verified=False,causal_attribution_verified=False)

def read_exit_witness(w, mass, trace, *, require_stop=True, iteration_cap=3,research_wide=False):
    """Read a single observed solve, independent residuals, exact returned leaves.

    Raw +inf prev_cost is legitimate only at the initial context (niter=0).
    No new tolerance is introduced for force/gradient differences.
    """
    fields={'warm_input','warm_cost','smooth_cost','initial_qacc','initial_cost','initial_grad',
        'qacc','Ma','Jaref','grad','efc_force','qfrc_constraint','active','efc_D','efc_frictionloss',
        'cost','prev_cost','solver_niter','scaled_improvement','scaled_gradient','tolerance','meaninertia',
        'iteration_cap','improvement_stop','gradient_stop'}
    need(type(w) is dict and set(w)==fields,'exit witness inventory')
    need(type(research_wide) is bool,'exit research precision mode')
    dtype=np.float64 if research_wide else np.float32
    def arr(x,shape,kind='f',float_dtype=None):
        need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype.kind==kind
             and (kind!='f' or x.dtype==(dtype if float_dtype is None else float_dtype)),'exit array shape/type')
        return x
    def finite(x,shape,float_dtype=None):
        x=arr(x,shape,float_dtype=float_dtype);need(np.isfinite(x).all(),'exit finite');return x
    def coefficient(x,shape):
        if research_wide:
            need(isinstance(x,np.ndarray) and x.dtype in (np.float32,np.float64),'exit coefficient precision')
            return finite(x,shape,x.dtype)
        return finite(x,shape)
    v={k:finite(w[k],(35,)).astype(np.float64) for k in
        ('warm_input','initial_qacc','initial_grad','qacc','Ma','grad','qfrc_constraint')}
    f={k:finite(w[k],(96,)).astype(np.float64) for k in ('Jaref','efc_force','efc_D','efc_frictionloss')}
    arr(w['active'],(96,),'b')
    need(np.all(f['efc_D']>=0) and np.all(f['efc_frictionloss']>=0),'constraint parameters')
    for k,shape in (('qacc',(35,)),('qfrc_constraint',(35,)),('efc_force',(96,))):
        need(finite(trace[k],shape).tobytes()==w[k].tobytes(),'same solve '+k)
    n=arr(w['solver_niter'],(),'i').item()
    for k in ('warm_cost','smooth_cost','initial_cost','cost','scaled_gradient'):
        finite(w[k],())
    for k in ('tolerance','meaninertia'):
        finite(w[k],(),np.float32)
    prev=arr(w['prev_cost'],()).item(); imp=arr(w['scaled_improvement'],()).item()
    need(np.isfinite(prev) or (n==0 and np.isposinf(prev)),'previous cost')
    need(w['meaninertia'].item()>0,'inertia scale')
    result=exit_flags(n,imp,w['scaled_gradient'].item(),w['tolerance'].item(),require_stop=require_stop,iteration_cap=iteration_cap)
    for k,expected in result['flags'].items():
        need(arr(w[k],(),'b').item() is expected,'exit predicate '+k)
    warm=bool(w['warm_cost']<w['smooth_cost'])
    initial=w['warm_input'] if warm else coefficient(trace['qacc_smooth'],(35,)).astype(dtype)
    need(initial.tobytes()==w['initial_qacc'].tobytes(),'warmstart selection')
    m=coefficient(mass,(35,35)).astype(np.float64)
    need(np.array_equal(m,m.T),'mass symmetry')
    fs=coefficient(trace['qfrc_smooth'],(35,)).astype(np.float64)
    jac=coefficient(trace['efc_J'],(96,35)).astype(np.float64)
    aref=coefficient(trace['efc_aref'],(96,)).astype(np.float64)
    peak=lambda x:float(np.max(np.abs(x)))
    force_gradient=m@v['qacc']-fs-v['qfrc_constraint']
    scale=w['meaninertia'].item()*35
    return dict(**result,solver_niter=n,warmstart_selected=warm,
        cost=w['cost'].item(),previous_cost=None if np.isposinf(prev) else prev,
        previous_cost_positive_infinity=bool(np.isposinf(prev)),
        scaled_improvement=None if np.isposinf(imp) else imp,
        scaled_improvement_positive_infinity=bool(np.isposinf(imp)),
        scaled_gradient=w['scaled_gradient'].item(),
        gradient_norm=float(np.linalg.norm(v['grad'])),force_gradient_max=peak(force_gradient),
        Ma_residual=peak(v['Ma']-m@v['qacc']),
        Jaref_residual=peak(f['Jaref']-(jac@v['qacc']-aref)),
        context_gradient_residual=peak(v['grad']-(v['Ma']-fs-v['qfrc_constraint'])),
        force_gradient_residual=peak(v['grad']-force_gradient),
        constraint_force_residual=peak(jac.T@f['efc_force']-v['qfrc_constraint']),
        scaled_gradient_residual=abs(w['scaled_gradient'].item()-float(np.linalg.norm(v['grad']))/scale),
        scaled_improvement_residual=None if np.isposinf(prev) else abs(imp-(prev-w['cost'].item())/scale),
        measurement_only=True,runtime_authorized=False,scientific_acceptance=False)


def project_reference_solve(raw):
    """Versioned held projection: same solve, separate reference metadata."""
    out=project_solve(raw)
    anchor='gradient_stop=gradient < m.opt.tolerance)'
    need(out.count(anchor)==1,'reference projection anchor')
    out=out.replace(anchor,'''gradient_stop=gradient < m.opt.tolerance), dict(
      ne=jp.asarray(d.ne,dtype=jp.int32), nf=jp.asarray(d.nf,dtype=jp.int32),
      cone=jp.asarray(m.opt.cone,dtype=jp.int32),
      friction_enabled=jp.asarray((m.dof_hasfrictionloss.any() or m.tendon_hasfrictionloss.any())
          and not (m.opt.disableflags & DisableBit.FRICTIONLOSS),dtype=jp.bool_))''')
    compile(out,'<held-reference-solver-projection>','exec')
    return out


def reference_problem(mass, trace, witness, metadata,*,research_wide=False):
    """Frozen inputs; explicit held wide coefficients, scoped convex objective."""
    need(type(research_wide) is bool,'reference research precision mode')
    dtypes=(np.float32,np.float64) if research_wide else (np.float32,)
    def f(a,shape):
        need(isinstance(a,np.ndarray) and a.dtype in dtypes and a.shape==shape
             and np.isfinite(a).all(),'reference input')
        return a.astype(np.float64)
    need(type(metadata) is dict and set(metadata)=={'ne','nf','cone','friction_enabled'},'reference metadata')
    def scalar(k,dtype):
        a=metadata[k]
        need(isinstance(a,np.ndarray) and a.shape==() and a.dtype==dtype,'reference metadata '+k)
        return a.item()
    ne,nf,cone=(scalar(k,np.int32) for k in ('ne','nf','cone'))
    friction=scalar('friction_enabled',np.bool_)
    need(cone==0 and 0<=ne<=96 and 0<=nf<=96-ne,'reference row partition')
    m=f(mass,(35,35));need(np.array_equal(m,m.T),'reference symmetry')
    try: np.linalg.cholesky(m)
    except np.linalg.LinAlgError as exc: raise ValueError('reference mass not SPD') from exc
    fs=f(trace['qfrc_smooth'],(35,));sm=f(trace['qacc_smooth'],(35,))
    j=f(trace['efc_J'],(96,35));aref=f(trace['efc_aref'],(96,))
    d=f(witness['efc_D'],(96,));fl=f(witness['efc_frictionloss'],(96,))
    need(np.all(d>=0) and np.all(fl>=0),'reference coefficients')
    fr=(fl>0)&friction
    # Restrict scope to genuine friction-loss rows with positive D; the source
    # uses a minval denominator for D=0, which is not this convex Huber model.
    rows=np.arange(96)
    need(not np.any(fr&((rows<ne)|(rows>=ne+nf)|(d<=0))),'unsupported friction row')
    center=np.linalg.solve(m,fs)
    eig=float(np.linalg.eigvalsh(m)[0]);need(eig>0 and np.isfinite(eig),'reference inertia eigenvalue')
    return dict(m=m,fs=fs,sm=sm,j=j,aref=aref,d=d,fl=fl,fr=fr,
                bilateral=rows<ne+nf,center=center,lambda_min=eig)


def reference_eval(p,acc,*,returned=None):
    """Independent objective and optional returned dynamics boundary measurement.

    The optional packet preserves its actual dtype; no transport tolerance,
    native provenance or acceptance is implied by this measurement.
    """
    if type(p) is tuple:
        # Preserve the original per-problem BLAS dispatch and reduction order.
        # Stacked matmul is not bitwise portable across CPU/BLAS builds.
        need(1<=len(p)<=8 and isinstance(acc,np.ndarray)
             and acc.shape==(len(p),35) and np.isfinite(acc).all() and
             (returned is None or (type(returned) is tuple and len(returned)==len(p))),
             'WP5 batched reference evaluation')
        return [reference_eval(q,acc[i],returned=None if returned is None else returned[i])
                for i,q in enumerate(p)]
    a=np.asarray(acc,dtype=np.float64)
    need(a.shape==(35,) and np.isfinite(a).all(),'reference acceleration')
    m,j,d=p['m'],p['j'],p['d'];x=j@a-p['aref'];fr=p['fr'];fl=p['fl']
    active=p['bilateral']|(x<0)
    threshold=np.zeros(96,np.float64);threshold[fr]=fl[fr]/d[fr]
    linear=fr&(np.abs(x)>=threshold)
    active=active&~linear
    force=np.where(active,-d*x,0.)
    force[linear]=-fl[linear]*np.sign(x[linear])
    penalty=.5*np.sum(d[active]*x[active]**2)+np.sum(fl[linear]*(np.abs(x[linear])-.5*threshold[linear]))
    delta=a-p['center'];ma=m@a;constraint=j.T@force
    obj=.5*float(delta@(m@delta))+float(penalty)
    source_cost=.5*float((ma-p['fs'])@(a-p['sm']))+float(penalty)
    grad=ma-p['fs']-constraint
    h=m+(j.T*(d*active))@j
    need(np.isfinite([obj,source_cost]).all() and np.isfinite(grad).all() and np.isfinite(h).all(),'reference arithmetic')
    result=dict(objective=obj,source_cost=source_cost,gradient=grad,hessian=h,
                force=force,constraint_force=constraint,active=active)
    if returned is not None:
        need(type(returned) is dict and set(returned)=={'efc_force','qfrc_constraint'},'reference boundary fields')
        values=(acc,returned['efc_force'],returned['qfrc_constraint'])
        for v,shape in zip(values,((35,),(96,),(35,))):
            need(isinstance(v,np.ndarray) and v.dtype in (np.float32,np.float64)
                 and v.shape==shape and np.isfinite(v).all(),'reference boundary dtype/shape/value')
        efc,fc=(v.astype(np.float64) for v in values[1:])
        balance=ma-p['fs']-fc
        transmission=j.T@efc-fc
        constitutive=efc-force
        need(all(np.isfinite(v).all() for v in (balance,transmission,constitutive)),'reference boundary arithmetic')
        result['boundary']=dict(dtypes=tuple(str(v.dtype) for v in values),
            returned_balance=balance,transmission_error=transmission,constitutive_error=constitutive,
            runtime_authorized=False,scientific_acceptance=False)
    return result


def _wp5_exact_dyadic_batch(*values):
    """Independent exact common-denominator integers for finite binary64.

    NumPy broadcasts the original operands and extracts IEEE sign, exponent
    and significand. Object arrays use arbitrary-precision Python integers:
    no fixed-width multiply overflow, floating approximation or tolerance.
    The scale can be larger than as_integer_ratio's reduced denominator;
    both yield exactly the same rational comparisons. Scalar historical
    readers retain their original as_integer_ratio implementation.
    """
    arrays=np.broadcast_arrays(*(np.asarray(x,dtype=np.float64) for x in values))
    need(bool(arrays),'WP5 exact dyadic operands')
    mant=[];exponents=[]
    common=np.zeros(arrays[0].shape,np.int32)
    for a in arrays:
        need(np.isfinite(a).all(),'WP5 exact dyadic finite operands')
        bits=a.view(np.uint64)
        e=((bits>>np.uint64(52))&np.uint64(2047)).astype(np.int32)
        frac=(bits&np.uint64((1<<52)-1)).astype(np.int64)
        m=frac+np.where(e==0,0,1<<52)
        m=np.where((bits>>np.uint64(63))!=0,-m,m)
        exponent=np.where(e==0,-1074,e-1075).astype(np.int32)
        exponent=np.where(m==0,0,exponent).astype(np.int32)
        mant.append(m);exponents.append(exponent)
        common=np.minimum(common,exponent)
    scale=np.left_shift(np.ones(common.shape,dtype=object),(-common).astype(object))
    return [scale]+[np.left_shift(m.astype(object),(e-common).astype(object))
                    for m,e in zip(mant,exponents)]


def _wp5_exact_euler_batch(q,v,acc,dt,vl,vh,ql,qh):
    d,X,Y,Z,H,V0,V1,Q0,Q1=_wp5_exact_dyadic_batch(q,v,acc,dt,vl,vh,ql,qh)
    ev=Y*d+H*Z;eq=X*d*d+H*ev
    return (V0*d<=ev)&(ev<=V1*d)&(Q0*d*d<=eq)&(eq<=Q1*d*d)


def _wp5_exact_force_batch(applied,delta,gain,low,high,x,y):
    d,U,G,K,L,R,A,B=_wp5_exact_dyadic_batch(applied,delta,gain,low,high,x,y)
    return (L+G)*d<=K*(U-B),K*(U-A)<=(R-G)*d


def read_one_step_viability(model,requested,applied,q,v,acceleration,packet,*,research_carry,post=None,research_batch=False,detail=False,proof_cache=None,proof_tokens=None,_scalar_reference=False):
    """Independent Euler enclosure and projection replay, including raw lane batches.
    Optional post is measured wide/rounded joint q,v, not a new solve.
    Never treats a proposed replacement as the already evaluated target.
    """
    import math
    from .lf1_r4_candidate import read_projection
    need(research_carry in ('M1','M2'),'WP3 reader carry')
    dtype=np.float32 if research_carry=='M1' else np.float64
    need(type(research_batch) is bool and type(_scalar_reference) is bool and
         (not _scalar_reference or (research_batch and proof_cache is None)),
         'WP5 independent viability scope')
    need(type(detail) is bool and (not detail or (packet is None and post is None and not research_batch)),
         'WP5 raw viability detail scope')
    if research_batch:
        need(isinstance(q,np.ndarray) and q.ndim==2 and q.shape[1]==29 and
             1<=len(q)<=WP5_SHARD,'WP5 independent batch shape')
        for x,dt in ((requested,np.float32),(applied,np.float32),(q,dtype),(v,dtype),(acceleration,np.float64)):
            need(isinstance(x,np.ndarray) and x.shape==q.shape and x.dtype==dt and
                 np.isfinite(x).all(),'WP5 independent batch input')
        if packet is not None:
            need(type(packet) is dict and type(packet.get('lane_feasible')) is np.ndarray and
                 packet['lane_feasible'].shape==(len(q),) and packet['lane_feasible'].dtype==np.bool_ and
                 type(packet.get('applied_in_conditional_interval')) is bool,
                 'WP5 independent lane disposition')
        if post is not None:
            need(type(post) is dict and set(post)=={'wide_q','wide_v','carry_q','carry_v'} and
                 all(isinstance(x,np.ndarray) and x.shape==q.shape for x in post.values()),
                 'WP5 independent batch post shape')
    shape=q.shape if research_batch else (29,)
    for x,dt in ((requested,np.float32),(applied,np.float32),(q,dtype),(v,dtype),(acceleration,np.float64)):
        need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype==dt and np.isfinite(x).all(),
             'WP3 reader input')
    fields=('wide_q_lower','wide_q_upper','wide_v_lower','wide_v_upper',
            'carry_q_lower','carry_q_upper','carry_v_lower','carry_v_upper','reach_lo','reach_hi')
    supplied=packet is not None
    if supplied:
        batch_fields={'lane_feasible'} if research_batch else set()
        need(type(packet) is dict and set(packet)==set(fields)|batch_fields|{'research_carry','applied','projection',
         'applied_in_conditional_interval','actual_dynamics_verified','reachability_certified','runtime_authorized'}
         and packet['research_carry']==research_carry and all(packet[k] is False for k in
         ('actual_dynamics_verified','reachability_certified','runtime_authorized')),'WP3 reader inventory')
    same=lambda a,b:isinstance(a,np.ndarray) and a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    if supplied:
        need(same(packet['applied'],applied),'WP3 immutable evaluated target')
        for k in fields:
            x=packet[k];need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype==np.float64
                             and np.isfinite(x).all(),'WP3 reader envelope field')
    need(proof_cache is None or (research_batch and supplied and not detail and
         research_carry=='M1' and type(proof_cache) is dict and len(proof_cache)<=384),
         'WP5 exact proof cache scope')
    need(proof_tokens is None or (proof_cache is not None and type(proof_tokens) is list and
         len(proof_tokens)==len(q) and len(set(proof_tokens))==len(q)),
         'WP5 lane solve identity scope')
    if proof_cache is not None:
        # This ephemeral live preaccept cache is created empty by the canonical
        # control loop for one physical substep. Cold persisted replay does
        # not use it. Reuse only complete independently checked lane inputs,
        # never an approximate match, a lane ID, or a producer PASS alone.
        import json
        p=packet['projection']
        names=('requested','applied','lower','upper','correction','neutral_conflict',
               'initial_outside','outward_risk','reach_within_joint','force_rounding_bound')
        meta=('schema','reachability_certified','runtime_authorized')
        need(type(p) is dict and set(p)==set(names)|set(meta) and type(p['schema']) is str
             and p['reachability_certified'] is False and p['runtime_authorized'] is False,
             'WP5 cached projection inventory')
        need(all(isinstance(p[k],np.ndarray) and p[k].shape==shape and
                 np.isfinite(p[k]).all() for k in names),'WP5 cached projection arrays')
        need(packet['applied_in_conditional_interval'] is bool(packet['lane_feasible'].all()),
             'WP5 independent batch disposition')
        arrays=(requested,applied,q,v,acceleration,packet['applied'],
                *(packet[k] for k in fields),packet['lane_feasible'],*(p[k] for k in names))
        model_bytes=json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        header=(model_bytes,research_carry,p['schema'],
                tuple((x.dtype.str,x.shape[1:]) for x in arrays))
        keys=[(header, None if proof_tokens is None else proof_tokens[i],
               tuple(x[i].tobytes() for x in arrays)) for i in range(len(q))]
        accepted=np.empty(len(q),np.bool_)
        missing=[i for i,key in enumerate(keys) if key not in proof_cache]
        if missing:
            idx=np.asarray(missing,np.intp)
            subset={k:(x[idx] if isinstance(x,np.ndarray) else x) for k,x in packet.items()}
            subset['projection']={k:(x[idx] if isinstance(x,np.ndarray) else x) for k,x in p.items()}
            subset['applied_in_conditional_interval']=bool(subset['lane_feasible'].all())
            # Reuse the original independent mathematical implementation
            # for every new lane proof; no second arithmetic implementation.
            fresh=read_one_step_viability(model,requested[idx],applied[idx],q[idx],v[idx],
                acceleration[idx],subset,research_carry=research_carry,research_batch=True)
            for i,row in zip(missing,fresh['rows']):
                ok=row['applied_in_conditional_interval']
                accepted[i]=ok
                if len(proof_cache)<384:proof_cache[keys[i]]=ok
        for i,key in enumerate(keys):
            if key in proof_cache:
                need(type(proof_cache[key]) is bool,'WP5 cached proof disposition')
                accepted[i]=proof_cache[key]
        need(np.array_equal(packet['lane_feasible'],accepted),
             'WP5 independent cached lane disposition')
    else:
        dt=float(np.float32(model['timestep']));need(dt==float(np.float32(.002)),'WP3 reader timestep')
        # All finite IEEE inputs are dyadic. The largest denominator is a
        # common multiple, so integer cross-products retain exact comparisons.
        def scaled(*values):
            pairs=[float(x).as_integer_ratio() for x in values]
            scale=max(d for _,d in pairs)
            return [scale]+[n*(scale//d) for n,d in pairs]
        x=q.astype(np.float64);y=v.astype(np.float64)
        def outward(a,b,direction):
            return np.nextafter(a+np.nextafter(dt*b,direction),direction)
        vl=outward(y,acceleration,-np.inf);vh=outward(y,acceleration,np.inf)
        ql=outward(x,vl,-np.inf);qh=outward(x,vh,np.inf)
        cl,ch,cvl,cvh=(a.astype(dtype).astype(np.float64) for a in (ql,qh,vl,vh))
        expected=(ql,qh,vl,vh,cl,ch,cvl,cvh,np.minimum(np.minimum(x,ql),cl),np.maximum(np.maximum(x,qh),ch))
        need(np.isfinite(expected).all(),'WP3 reader finite enclosure')
        if supplied:
            need(all(np.array_equal(packet[k],z) for k,z in zip(fields,expected)),'WP3 independent Euler enclosure')
        else:packet=dict(zip(fields,expected))
        if research_batch and not _scalar_reference:
            need(np.all(_wp5_exact_euler_batch(x,y,acceleration,dt,vl,vh,ql,qh)),
                 'WP3 exact rational Euler enclosure')
        else:
            for values in zip(x.flat,y.flat,acceleration.flat,vl.flat,vh.flat,ql.flat,qh.flat):
                d,X,Y,Z,H,V0,V1,Q0,Q1=scaled(*values[:3],dt,*values[3:])
                ev=Y*d+H*Z
                eq=X*d*d+H*ev
                need(V0*d<=ev<=V1*d and Q0*d*d<=eq<=Q1*d*d,'WP3 exact rational Euler enclosure')
        # Independent raw-only route reconstructs the safety condition without
        # invoking the producer, so a failed projection can still be replayed.
        need(model.get('compiled_schema_pass') is True and model.get('actuator_gravity_compensation') is False
             and len(model['rows'])==29 and len(model['neutral'])==36,'WP3 reader model')
        if supplied:
            p=packet['projection']
            # Outside-hull batch packets may carry a force-only proposal.
            # The raw hull and force predicates below still decide viability.
            read_projection(np,model,requested,q,v,packet['reach_lo'],packet['reach_hi'],p,
                            archived_target=True,proposal_outside_joint=research_batch and
                            not bool(p['reach_within_joint'].all()),_scalar_reference=_scalar_reference)
            feasible=np.all((applied>=p['lower'])&(applied<=p['upper']),axis=-1)
        else:feasible=True
        # Independently check the evaluated target itself, not just the proposal:
        # exact rational arithmetic on device-typed gains/limits and hull edges.
        rows=model['rows']
        for i,row in enumerate(rows):
            k=float(row['gain'][0])
            need((row['joint'],row['actuator'],row['qpos'],row['dof'])==(i+1,i,i+7,i+6)
                 # MuJoCo actuator_gear is a six-component vector.
                 and tuple(row['gear'])==(1.,)+(0.,)*5 and k>0
                 and tuple(row['gain'])==(k,)+(0.,)*9 and tuple(row['bias'])==(0.,-k)+(0.,)*8
                 and type(row['actuator_force_limited']) is bool,'WP3 reader transmission')
        def bounds(name):
            b=np.asarray([r[name] for r in rows],np.float32).astype(np.float64)
            need(b.shape==(29,2) and np.isfinite(b).all(),'WP3 device force bounds')
            return b.T
        gain=np.asarray([r['gain'][0] for r in rows],np.float32).astype(np.float64)
        limited=np.asarray([r['actuator_force_limited'] for r in rows])
        low,high=bounds('joint_force_range')
        alo,ahi=bounds('actuator_force_range')
        low=np.where(limited,np.maximum(low,alo),low)
        high=np.where(limited,np.minimum(high,ahi),high)
        jlo,jhi=bounds('joint_range');clo,chi=bounds('control_range')
        neutral=np.asarray(model['neutral'][7:],np.float32).astype(np.float64)
        slo=np.maximum(np.maximum(jlo,clo),neutral-.5)
        shi=np.minimum(np.minimum(jhi,chi),neutral+.5)
        x,y=packet['reach_lo'],packet['reach_hi']
        span=np.maximum(np.abs(slo),np.abs(shi))+np.maximum(np.abs(x),np.abs(y))
        mag=gain*span
        need(np.all(np.isfinite(mag)&(mag<float(np.finfo(np.float32).max)/4)),'WP3 reader force arithmetic')
        unit=math.ldexp(1.,-24)
        delta=np.nextafter((4*unit/(1-4*unit))*gain*span+4*math.ldexp(1.,-126),np.inf)
        if supplied:need(np.array_equal(delta,p['force_rounding_bound']),'WP3 independent force guard')
        inside=(jlo<=x)&(x<=y)&(y<=jhi)&(slo<=applied)&(applied<=shi)
        violations=[]
        if research_batch and not _scalar_reference:
            lower_ok,upper_ok=_wp5_exact_force_batch(applied,delta,gain,low,high,x,y)
            forces=lower_ok&upper_ok
        else:
            forces=np.empty(shape,np.bool_)
            for i,values in enumerate(zip(applied.flat,delta.flat,np.broadcast_to(gain,shape).flat,
                                          np.broadcast_to(low,shape).flat,np.broadcast_to(high,shape).flat,x.flat,y.flat)):
                d,U,G,K,L,R,A,B=scaled(*values)
                lower_ok=(L+G)*d<=K*(U-B)
                upper_ok=K*(U-A)<=(R-G)*d
                forces.flat[i]=lower_ok and upper_ok
                if detail and not (inside.flat[i] and forces.flat[i]):
                    violations.append(dict(joint_index=i,position_hull_ok=bool(jlo[i]<=x[i]<=y[i]<=jhi[i]),
                        static_target_ok=bool(slo[i]<=applied[i]<=shi[i]),
                        lower_force_ok=bool(lower_ok),upper_force_ok=bool(upper_ok),
                        reach_lo=float(x[i]),reach_hi=float(y[i]),applied=float(applied[i]),
                        force_lower=float(low[i]),force_upper=float(high[i]),
                        lower_margin=float(gain[i]*(float(applied[i])-y[i])-delta[i]-low[i]),
                        upper_margin=float(high[i]-gain[i]*(float(applied[i])-x[i])-delta[i])))
        accepted=np.atleast_1d(np.all(inside&forces,axis=-1))&feasible
        if supplied:
            need(packet['applied_in_conditional_interval'] is bool(accepted.all()),'WP3 reader feasibility disposition')
            if research_batch:
                need(np.array_equal(packet['lane_feasible'],accepted),'WP5 independent lane feasibility disposition')
    observed=None
    if post is not None:
        need(type(post) is dict and set(post)=={'wide_q','wide_v','carry_q','carry_v'},'WP3 post inventory')
        observed=np.ones(len(accepted),np.bool_)
        for k in ('q','v'):
            wide,carry=post['wide_'+k],post['carry_'+k]
            need(isinstance(wide,np.ndarray) and wide.shape==shape and wide.dtype==np.float64
                 and isinstance(carry,np.ndarray) and carry.shape==shape and carry.dtype==dtype,
                 'WP3 post schema')
            bits=np.uint32 if dtype==np.float32 else np.uint64
            observed&=np.all(carry.view(bits)==wide.astype(dtype).view(bits),axis=-1)
            for label,value in (('wide',wide),('carry',carry)):
                observed&=np.all(np.isfinite(value)&(value>=packet[label+'_'+k+'_lower'])
                                  &(value<=packet[label+'_'+k+'_upper']),axis=-1)
    def report(ok,seen):
        return dict(measurement_valid=True,applied_in_conditional_interval=ok,post_inside_enclosure=seen,
                    conditional_step_accepted=ok and seen is True,
                    actual_dynamics_verified=False,reachability_certified=False,
                    physical_safety_qualified=False,scientific_acceptance=False,runtime_authorized=False)
    result=report(bool(accepted.all()),None if observed is None else bool(observed.all()))
    if detail:result['violations']=violations
    if research_batch:
        result['rows']=[report(bool(ok),None if observed is None else bool(observed[i]))
                        for i,ok in enumerate(accepted)]
    return result


def wp5_c2_accepted_observation(row):
    p=row['physics'];t=p['trace']
    keys=('qacc','qacc_smooth','qfrc_smooth','qfrc_constraint','efc_force','efc_J','efc_aref',
          'ctrl','qfrc_actuator','actuator_force','efc_type','time')
    return dict(solver=row['solver'],mass=p['mass'],raw_mass=p['raw_mass'],trace={k:t[k] for k in keys},
                qpos=t['pre_qpos'],qvel=t['pre_qvel'],physical=p['physical'],contact=p.get('contact',{}))

def wp5_c2_expand_observation(wire,anchor,*,remaining=None):
    """Independent bounded reconstruction; never infer omitted changed bytes."""
    import json
    need(type(wire) is dict and set(wire)=={'wire','lane_ids','dense_sha256','delta'},'WP5 C2 compact inventory')
    version,ids,want=map(np.asarray,(wire['wire'],wire['lane_ids'],wire['dense_sha256']))
    width=np.asarray(anchor['qpos']).shape[0]
    need(1<=width<=WP5_SHARD and version.shape==() and version.dtype==np.int32 and int(version)==1 and
         ids.ndim==1 and ids.dtype==np.int32 and ids.tolist()==sorted(set(ids.tolist())) and
         np.all((ids>=0)&(ids<width)) and want.shape==(32,) and want.dtype==np.uint8,
         'WP5 C2 compact header')
    changed=np.zeros(width,np.bool_);digest=hashlib.sha256()
    def restore(base,delta,path):
        if type(base) is dict:
            need(type(delta) is dict and set(delta)<=set(base),'WP5 C2 compact delta inventory')
            return {k:restore(base[k],delta.get(k,{} if type(base[k]) is dict else None),path+'['+repr(k)+']') for k in sorted(base)}
        a=np.asarray(base)
        need(a.ndim>0 and a.shape[0]==width and a.dtype.kind in 'biuf' and np.isfinite(a).all(),'WP5 C2 compact anchor')
        if delta is not None:
            need(isinstance(delta,np.ndarray) and delta.dtype==a.dtype and delta.shape==(len(ids),)+a.shape[1:] and
                 np.isfinite(delta).all(),'WP5 C2 compact delta leaf')
            row_bytes=a.nbytes//width
            different=np.any(np.frombuffer(delta.tobytes(),np.uint8).reshape(len(ids),row_bytes)!=
                np.frombuffer(a[ids].tobytes(),np.uint8).reshape(len(ids),row_bytes),axis=1)
            need(different.any(),'WP5 C2 redundant compact delta')
            changed[ids]|=different
            if remaining is not None:
                need(a.nbytes<=remaining[0],'WP5 C2 compact reconstruction allocation cap')
                remaining[0]-=a.nbytes
            a=a.copy();a[ids]=delta
        digest.update(json.dumps([path,a.dtype.str,list(a.shape)],separators=(',',':')).encode())
        digest.update(hashlib.sha256(a.tobytes()).digest())
        return a
    result=restore(anchor,wire['delta'],'')
    need(np.array_equal(np.flatnonzero(changed),ids) and digest.digest()==want.tobytes(),'WP5 C2 compact dense identity')
    return result


def read_wp5_c2_interior_target(applied,gate,geometry,*,coupled=False):
    """Independent scalar reconstruction of the bounded FP32 proposal.

    The mathematical and physical acceptance readers remain unchanged.
    A proposed target never establishes viability until its own solve.
    """
    result=geometry['replacement'].copy()
    lo,hi=gate['projection']['lower'],gate['projection']['upper']
    need(applied.dtype==result.dtype==lo.dtype==hi.dtype==np.float32 and
         applied.shape==result.shape==lo.shape==hi.shape and applied.ndim==2 and
         applied.shape[1]==29 and np.all(lo<=hi),'WP5 C2 interior reference schema')
    for i in range(len(applied)):
        if gate['lane_feasible'][i] or (not coupled and not geometry['lane_feasible'][i]):continue
        for j in range(29):
            x,l,h=map(float,(applied[i,j],lo[i,j],hi[i,j]))
            if x<l:
                result[i,j]=max(np.nextafter(lo[i,j],hi[i,j]),
                                min(hi[i,j],np.float32(2*l-x)))
            elif x>h:
                result[i,j]=min(np.nextafter(hi[i,j],lo[i,j]),
                                max(lo[i,j],np.float32(2*h-x)))
    need(np.all(result>=lo) and np.all(result<=hi),'WP5 C2 interior reference interval')
    return result


def read_wp5_previous_braking_anchor(out,tick,receipts,state,threatened,*,lane_local=False,journal_plan_sha256=None):
    """Authenticate the previous accepted endpoint for open predecessor lanes."""
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_packet,read_wp5_packet
    from .lf1_r4_diagnostic_binding import canon
    need(type(tick) is int and 0<tick<32 and threatened.dtype==np.bool_ and
         threatened.shape==state['qpos'].shape[:1],'WP5 previous braking anchor scope')
    need(type(lane_local) is bool and lane_local==(journal_plan_sha256 is not None),
         'WP5 previous braking lane-local journal scope')
    out=Path(out);index=tick-1
    def stored(phase):
        name=phase+'_%02d.leaf'%index
        receipt=receipts[name];side=canon(receipt)
        need(read_packet(out/(name+'.receipt'),dict(bytes=len(side),sha256=hashlib.sha256(side).hexdigest()),
                         4096)==side,'WP5 previous braking receipt')
        return read_wp5_packet(out/name,receipt,268435456)
    _,terminal=decode_leaf_packet(np,stored('terminal'))
    closed=terminal["['closed']"]
    need(closed.dtype==np.bool_ and closed.shape==threatened.shape,'WP5 previous braking reset mask')
    eligible=threatened&~closed
    if not eligible.any():return None,eligible
    ops=(read_wp2_operations(out/('control_%02d.operations'%index),journal_plan_sha256,index,
         full_control=True,wp5_lanes=len(eligible),c2_held=True,scan_held=True,lane_local=True)
         if lane_local else None)
    prior=decode_wp2_packet(stored('physical_packet'),batch=True,wp5_batch=True,c2_held=True,
        segment_context=(out,index,receipts),stream_c2=True,lane_local=lane_local,lane_local_operations=ops)
    need(int(prior['stage'])==0 and int(prior['integrations'])==10 and len(prior['prefix'])==10,
         'WP5 previous braking complete control')
    trace=prior['prefix'][-1]['physics']['trace'];endpoint=prior['endpoint']
    if lane_local:
        ids=np.asarray(ops['euler_lane_ids'][-1],np.int32)
        need(np.all(prior['lane_local']['accepted_substeps'][eligible]==10) and
             np.all(prior['lane_local']['terminal_at'][eligible]==-1) and
             np.all(np.isin(np.flatnonzero(eligible),ids)),
             'WP5 previous braking open predecessor coverage')
        select=eligible[ids]
    else:select=eligible
    for k,old in (('qpos',trace['post_qpos']),('qvel',trace['post_qvel']),
                  ('qacc_warmstart',trace['qacc'])):
        z=state[k];t=terminal["['state'].data."+k]
        need(z.shape==t.shape and old.shape==(len(select),)+z.shape[1:] and z.dtype==t.dtype==old.dtype and
             z[eligible].tobytes()==t[eligible].tobytes()==old[select].tobytes(),
             'WP5 previous braking accepted carry '+k)
    need(endpoint['qpos'][eligible,7:].tobytes()==state['qpos'][eligible,7:].tobytes() and
         endpoint['qvel'][eligible].tobytes()==state['qvel'][eligible].tobytes(),
         'WP5 previous braking endpoint position and velocity')
    return endpoint,eligible


def read_wp5_c2_braking_point(model,q,v,point,prior,*,allowed=None,multi_joint=False):
    """Independently reconstruct the bounded point target for the next solve."""
    need(type(multi_joint) is bool,'WP5 multi-joint proposal scope')
    bounds=np.asarray([row['joint_range'] for row in model['rows']],np.float32).astype(np.float64)
    gain=np.asarray([row['gain'][0] for row in model['rows']],np.float32).astype(np.float64)
    velocity=v.astype(np.float64);position=q.astype(np.float64)
    headroom=np.where(velocity<0,position-bounds[:,0],bounds[:,1]-position)
    threatened=(velocity!=0)&(headroom<np.abs(velocity)*(3./256.))
    if allowed is not None:threatened&=allowed[:,None]
    target=point['applied'].copy()
    trace=prior['trace'];solver=prior['solver']['exit']
    if allowed is not None:
        neutral=np.asarray(model['neutral'][7:],np.float32).astype(np.float64)
        controls=np.asarray([r['control_range'] for r in model['rows']],np.float32).astype(np.float64)
        force=np.asarray([r['joint_force_range'] for r in model['rows']],np.float32).astype(np.float64)
        limited=np.asarray([r['actuator_force_limited'] for r in model['rows']])
        actuator=np.asarray([r['actuator_force_range'] for r in model['rows']],np.float32).astype(np.float64)
        force[limited,0]=np.maximum(force[limited,0],actuator[limited,0])
        force[limited,1]=np.minimum(force[limited,1],actuator[limited,1])
        static_lo=np.maximum(np.maximum(bounds[:,0],controls[:,0]),neutral-.5)
        static_hi=np.minimum(np.minimum(bounds[:,1],controls[:,1]),neutral+.5)
    for lane in np.flatnonzero(threatened.any(axis=1)):
        ids=np.flatnonzero(threatened[lane])
        order=sorted(ids,key=lambda j:headroom[lane,j]/abs(velocity[lane,j]))
        J=trace['efc_J'][lane].astype(np.float64)
        weight=np.where(solver['active'][lane],solver['efc_D'][lane],0.)
        system=prior['mass'][lane]+(J.T*weight)@J
        drive=np.concatenate((np.zeros((6,29)),np.diag(gain)),axis=0)
        response=np.linalg.solve(system,drive)[6:]
        old=trace['ctrl'][lane].astype(np.float64)
        lo,hi=(point[k][lane].astype(np.float64) for k in ('lower','upper'))
        original=target[lane].copy()
        changed=False
        if multi_joint and len(order)>1:
            signs=np.array([1. if velocity[lane,j]<0 else -1. for j in order])
            axes=signs[:,None]*response[order]
            initial_acc=signs*trace['qacc'][lane,np.array(order)+6]
            required_all=np.array([float(velocity[lane,j])**2/(2.*float(headroom[lane,j]))
                                   if headroom[lane,j]>0 else np.inf for j in order])
            need(np.isfinite(axes).all() and np.isfinite(initial_acc).all(),'WP5 independent multi-joint tangent')
        for joint in (order if multi_joint else order[:1]):
            sign=1. if velocity[lane,joint]<0 else -1.
            row=sign*response[joint]
            need(np.isfinite(row).all(),'WP5 early joint reference contact response')
            current=target[lane].astype(np.float64)
            modeled_acceleration=sign*trace['qacc'][lane,joint+6]+row@(current-old)
            gap=float(headroom[lane,joint])
            requested_acceleration=float(velocity[lane,joint])**2/(2.*gap) if gap>0 else np.inf
            missing=requested_acceleration-modeled_acceleration
            if missing<=0:continue
            corner=np.array([hi[j] if x>0 else lo[j] if x<0 else current[j]
                             for j,x in enumerate(row)])
            scale=float(max(abs(row)))
            if scale==0:continue
            if row@(corner-current)<=missing:
                candidate=corner.astype(np.float32)
            else:
                ray=row/scale
                a,b=0.,max((corner[j]-current[j])/x for j,x in enumerate(ray) if x!=0)
                for _ in range(32):
                    mid=(a+b)*.5
                    bounded=np.minimum(np.maximum(current+mid*ray,lo),hi)
                    if row@(bounded-current)<missing:a=mid
                    else:b=mid
                candidate=np.minimum(np.maximum(current+b*ray,lo),hi).astype(np.float32)
            if multi_joint and len(order)>1 and changed:
                before=initial_acc+axes@(current-old)
                after=initial_acc+axes@(candidate.astype(np.float64)-old)
                if np.any(after<np.minimum(before,required_all)):continue
            target[lane]=candidate
            changed=True
        if allowed is not None and changed:
            dt=float(np.float32(model['timestep']))
            a=trace['qacc'][lane,6:]+response@(target[lane].astype(np.float64)-old)
            def edge(direction):
                v1=np.nextafter(velocity[lane]+np.nextafter(dt*a,direction),direction)
                return np.nextafter(position[lane]+np.nextafter(dt*v1,direction),direction)
            q0=position[lane]
            x,y=edge(-np.inf),edge(np.inf)
            x=np.minimum(np.minimum(q0,x),x.astype(np.float32))
            y=np.maximum(np.maximum(q0,y),y.astype(np.float32))
            span=np.maximum(abs(static_lo),abs(static_hi))+np.maximum(abs(x),abs(y))
            unit=2.**-24
            guard=np.nextafter((4*unit/(1-4*unit))*gain*span+4*2.**-126,np.inf)
            left=np.maximum(static_lo,y+(force[:,0]+guard)/gain)
            right=np.minimum(static_hi,x+(force[:,1]-guard)/gain)
            l,r=left.astype(np.float32),right.astype(np.float32)
            l=np.where(l.astype(np.float64)<left,np.nextafter(l,np.float32(np.inf)),l)
            r=np.where(r.astype(np.float64)>right,np.nextafter(r,np.float32(-np.inf)),r)
            if multi_joint:
                l=np.maximum(l,point['lower'][lane])
                r=np.minimum(r,point['upper'][lane])
            valid=(left<=right)&(l<=r)&np.isfinite(l)&np.isfinite(r)
            target[lane]=np.where(valid,np.minimum(np.maximum(l,target[lane]),r),target[lane])
        if multi_joint and len(order)>1 and changed:
            before=initial_acc+axes@(original.astype(np.float64)-old)
            after=initial_acc+axes@(target[lane].astype(np.float64)-old)
            if np.any(after<np.minimum(before,required_all)):
                target[lane]=original
    return target


def read_wp5_c2_coupled_geometry(model,gap_fn,obs,gate,*,force_only_first=False,recover_closing_gap=False,closing_gap_steps=None,joint_reserve=0.):
    """Reconstruct the held proposal from the archived same-solve operands.
    The optional force-only proposal does not change the geometry predicate.
    """
    need(type(force_only_first) is bool,'WP5 held force-only reference scope')
    need(type(recover_closing_gap) is bool and (not recover_closing_gap or force_only_first),
         'WP5 held closing-gap recovery reference scope')
    need(closing_gap_steps is None or
         (type(closing_gap_steps) is int and closing_gap_steps in (6,11) and recover_closing_gap),
         'WP5 pilot closing-gap reference horizon')
    need(joint_reserve==0. or (joint_reserve==0.0004 and closing_gap_steps==11),
         'WP5 C2 joint reference reserve')
    dt=float(np.float32(model['timestep']))
    clearance=model['reset_geometry']['collision_pose']['clearance']
    trace=obs['trace']
    u=trace['ctrl']
    pre=obs['qpos'].astype(np.float64)
    wide=pre.copy()
    wide[:,7:]=pre[:,7:]+dt*(obs['qvel'][:,6:].astype(np.float64)+dt*trace['qacc'][:,6:])
    current,following,carry=map(gap_fn,(pre,wide,wide.astype(np.float32).astype(np.float64)))
    need(all(x.shape==(len(u),3) and np.isfinite(x).all() for x in (current,following,carry)),
         'WP5 C2 coupled reference gaps')
    next_gap=np.minimum(following,carry)
    forecast=next_gap+4*np.minimum(next_gap-current,0.)
    safe=np.all(np.minimum(current,forecast)>=clearance,axis=1)
    lo,hi=gate['projection']['lower'],gate['projection']['upper']
    clipped=np.clip(u,lo,hi)
    clipped[gate['lane_feasible']]=u[gate['lane_feasible']]
    replacement=read_wp5_c2_interior_target(u,gate,dict(lane_feasible=safe,replacement=clipped),coupled=True)
    gain=np.array([r['gain'][0] for r in model['rows']],np.float32).astype(np.float64)
    solver=obs['solver']['exit']
    need(trace['efc_J'].shape==(len(u),96,35) and
         solver['active'].shape==solver['efc_D'].shape==(len(u),96) and
         solver['active'].dtype==np.bool_ and np.isfinite(trace['efc_J']).all() and
         np.isfinite(solver['efc_D']).all() and np.all(solver['efc_D']>=0),
         'WP5 C2 coupled reference contact tangent')
    joint_risk=~gate['projection']['reach_within_joint'].all(axis=1)
    if np.any(joint_risk):
        bounds=np.array([r['joint_range'] for r in model['rows']],np.float32)
        jlo,jhi=(np.nextafter(bounds[:,a],bounds[:,b]).astype(np.float64)
                 for a,b in ((0,1),(1,0)))
    for lane in range(len(u)):
        if safe[lane] and (gate['lane_feasible'][lane] or (force_only_first and not joint_risk[lane])):continue
        if np.any(current[lane]<clearance):
            replacement[lane]=clipped[lane]
            continue
        left=lo[lane].astype(np.float64)
        right=hi[lane].astype(np.float64)
        target=u[lane].astype(np.float64)
        point=replacement[lane].astype(np.float64)
        for j in range(29):
            if target[j]<left[j]:left[j]=point[j]
            if target[j]>right[j]:right[j]=point[j]
        poses=np.tile(wide[lane],(29,1))
        for j in range(29):
            poses[j,7+j]+=1e-4
        sample=gap_fn(poses)
        deriv=np.stack([(sample[j]-following[lane])/1e-4 for j in range(29)])
        jac=trace['efc_J'][lane].astype(np.float64)
        weight=np.where(solver['active'][lane],solver['efc_D'][lane],0.)
        lhs=obs['mass'][lane]+(jac.T*weight)@jac
        rhs=np.concatenate((np.zeros((6,29)),np.diag(gain)),axis=0)
        response=dt*dt*np.linalg.solve(lhs,rhs)[6:]
        transform=deriv.T@response
        span=np.stack((response*(left-target),response*(right-target)))
        min_shift=span.min(axis=0).sum(axis=1)
        max_shift=span.max(axis=0).sum(axis=1)
        for j in range(29):
            q=pre[lane,7+j];w=wide[lane,7+j]
            # The rounded endpoints still participate in an FP64
            # enclosure. Scalar min/max can return two FP32 operands.
            base_round=float(np.float32(w))
            qmin=w+min_shift[j];qmax=w+max_shift[j]
            change_lo=max(max(qmax,float(np.float32(qmax)))-max(q,w,base_round),0.)
            change_hi=min(min(qmin,float(np.float32(qmin)))-min(q,w,base_round),0.)
            if change_lo:
                bound=np.nextafter(np.float32(float(lo[lane,j])+change_lo),np.float32(np.inf))
                left[j]=max(left[j],bound)
            if change_hi:
                bound=np.nextafter(np.float32(float(hi[lane,j])+change_hi),np.float32(-np.inf))
                right[j]=min(right[j],bound)
        if np.any(left>right):continue
        point=np.clip(point,left,right)
        required=np.maximum(2*clearance,(2*clearance+4*current[lane])/5)
        if recover_closing_gap:
            # Independent scalar reconstruction of the held objective;
            # retain the exact original geometry acceptance above.
            for pair in range(3):
                if (next_gap[lane,pair]<current[lane,pair] and
                    min(current[lane,pair],next_gap[lane,pair],forecast[lane,pair])<clearance):
                    now=current[lane,pair]
                    opening=now
                    if closing_gap_steps is not None:
                        opening=(2*clearance+(closing_gap_steps-1)*now)/closing_gap_steps
                        if closing_gap_steps==11:
                            opening=min(opening,(2*clearance+5*now)/6+0.0003)
                    required[pair]=max(required[pair],opening)
        best=point.copy()
        if joint_risk[lane]:
            transform=np.vstack((transform,response,-response))
            lower_goal,upper_goal=jlo,jhi
            if joint_reserve:
                qlo,qhi=(bounds[:,i].astype(np.float64) for i in (0,1))
                lower_goal=jlo+np.clip(1.5*(qlo-gate['reach_lo'][lane]),0.,joint_reserve)
                upper_goal=jhi-np.clip(1.5*(gate['reach_hi'][lane]-qhi),0.,joint_reserve)
        def residual(x):
            pose=wide[lane].copy()
            pose[7:]+=response@(x-target)
            rounded=pose.astype(np.float32).astype(np.float64)
            wide_gap,carry_gap=gap_fn(np.stack((pose,rounded)))
            margins=np.minimum(wide_gap,carry_gap)-required
            if not joint_risk[lane]:return margins
            return np.r_[margins,np.minimum(pose[7:],rounded[7:])-lower_goal,
                         upper_goal-np.maximum(pose[7:],rounded[7:])]
        margins=residual(best)
        best_margin=float(min(margins))
        for _ in range(12):
            k=int(np.argmin(margins))
            if margins[k]>=0:break
            axis=transform[k]
            scale=float(max(abs(axis)))
            if scale==0:break
            corner=np.array([right[j] if a>0 else left[j] if a<0 else point[j] for j,a in enumerate(axis)])
            if axis@(corner-point)<=-margins[k]:
                proposal=corner
            else:
                ray=axis/scale
                low,high=0.,max((corner[j]-point[j])/a for j,a in enumerate(ray) if a!=0)
                for _ in range(32):
                    mid=(low+high)*.5
                    trial=np.minimum(np.maximum(point+mid*ray,left),right)
                    if axis@(trial-point)<-margins[k]:low=mid
                    else:high=mid
                proposal=np.minimum(np.maximum(point+high*ray,left),right)
            point=proposal.astype(np.float32).astype(np.float64)
            margins=residual(point)
            margin=float(min(margins))
            if margin>best_margin:best,best_margin=point.copy(),margin
            if np.array_equal(point,corner) and margins[k]<0:break
        replacement[lane]=best
    need(np.all(replacement>=lo) and np.all(replacement<=hi),'WP5 C2 coupled reference interval')
    return dict(current_gap=current,wide_gap=following,carry_gap=carry,forecast_gap=forecast,
                lane_feasible=safe,replacement=replacement)


def _wp5_c2_numeric_projection(p):
    from .lf1_r4_candidate import SCHEMA
    need(type(p) is dict and all(isinstance(x,np.ndarray) for x in p.values()),
         'WP5 C2 numeric projection inventory')
    return dict(p,schema=SCHEMA,reachability_certified=False,runtime_authorized=False)


def _wp5_c2_gate_packet(g):
    """Restore the existing numeric C2 wire for independent viability replay."""
    need(type(g) is dict and g,'WP5 C2 held missing gate')
    flag=g['applied_in_conditional_interval']
    need(isinstance(flag,np.ndarray) and flag.shape==() and flag.dtype==np.bool_,
         'WP5 C2 numeric gate disposition')
    return dict(g,projection=_wp5_c2_numeric_projection(g['projection']),research_carry='M1',
                applied_in_conditional_interval=bool(flag),actual_dynamics_verified=False,
                reachability_certified=False,runtime_authorized=False)


def read_c2_held_capture(model,requested,initial,record,*,operations=None,physical_context=None,initial_proposal=None,geometry_reference=None,interior_projection=False,coupled_projection=False,force_only_first=False,recover_closing_gap=False,closing_gap_steps=None,point_joint_braking=False,joint_reserve=0.,first_braking_target=None,multi_joint_braking=False,partial_stop=False,lane_local=False):
    """Replay a complete CPU-held C2 coordinator fixture.

    This independent target/solve lineage gate does not replace the persisted
    native packet/journal reader. No authority follows from this report.
    """
    from .lf1_r4_candidate import read_projection,wp5_c2_geometry_viability
    need(geometry_reference is None or callable(geometry_reference),'WP5 C2 geometry reference scope')
    need(type(interior_projection) is bool and (not interior_projection or geometry_reference is not None),
         'WP5 C2 interior reference scope')
    need(type(coupled_projection) is bool and
         (not coupled_projection or (geometry_reference is not None and not interior_projection)),
         'WP5 C2 coupled reference scope')
    # Historical readers retain their original proposal mode.
    need(type(force_only_first) is bool and type(recover_closing_gap) is bool and
         (not force_only_first or (coupled_projection and
          (physical_context is None or closing_gap_steps in (6,11)))) and
         (not recover_closing_gap or force_only_first),
         'WP5 held reader proposal mode')
    need(type(point_joint_braking) is bool and (not point_joint_braking or closing_gap_steps==11),
         'WP5 early joint proposal reader scope')
    need(type(multi_joint_braking) is bool and (not multi_joint_braking or point_joint_braking),
         'WP5 multi-joint reader scope')
    need(type(partial_stop) is bool and type(lane_local) is bool and
         ('lane_local' in record)==lane_local and not (partial_stop and lane_local),
         'WP5 C2 partial replay scope; lane-local acceptance HELD')
    if lane_local:
        # This reader grants no authority; the outer physical edge binds
        # the durable packet, journal, claim and learning lifecycle.
        need(type(record) is dict and int(record['stage'])==0 and not record['failed']
             and operations is not None and operations.get('scope')=='WP5_C2_LANE_LOCAL_M1'
             and operations.get('operation_sequence_complete') is True
             and (not point_joint_braking or (coupled_projection and closing_gap_steps==11))
             and (first_braking_target is None or point_joint_braking)
             and (physical_context is None or geometry_reference is not None),
             'WP5 C2 lane-local held replay scope')
    elif partial_stop:
        need(type(record) is dict and int(record['stage'])==7 and
             int(record['integrations'])==len(record['prefix'])<10 and
             len(record['c2_attempts'])==len(record['prefix'])+1 and
             bool(record['failed']) and not record['endpoint'] and
             physical_context is not None and operations is not None and geometry_reference is not None,
             'WP5 C2 partial STOP capture')
    else:
        need(type(record) is dict and int(record['stage'])==0 and int(record['integrations'])==10 and
             len(record['prefix'])==len(record['c2_attempts'])==10 and not record['failed'],
             'WP5 C2 held complete capture')
    def same(a,b):
        a,b=np.asarray(a),np.asarray(b)
        return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
    def equal_tree(a,b):
        if type(a) is dict:return type(b) is dict and set(a)==set(b) and all(equal_tree(a[k],b[k]) for k in a)
        return same(a,b)
    def normalized(raw,ev):
        if same(raw,ev):return True
        if raw.ndim==2:return raw.shape==ev.shape and all(read_wp3_normalized_carry(a,b) or same(a,b) for a,b in zip(raw,ev))
        return read_wp3_normalized_carry(raw,ev)
    req=np.asarray(requested)
    qpos=np.asarray(initial['qpos'] if type(initial) is dict else initial.qpos)
    qvel=np.asarray(initial['qvel'] if type(initial) is dict else initial.qvel)
    warm=np.asarray(initial['qacc_warmstart'] if type(initial) is dict else initial.qacc_warmstart)
    need(warm.dtype==np.float64 and warm.shape==qvel.shape and np.isfinite(warm).all(),
         'WP5 C2 initial warmstart schema')
    batch=req.ndim==2
    need(req.dtype==np.float32 and req.shape[-1:]==(29,) and req.shape==qpos[...,7:].shape,
         'WP5 C2 held requested target')
    forwards=0;targets=[];counts=[];step_forwards=[];rejected_solves=[];rejected_physical=[]
    target_changes=np.zeros(len(req) if batch else 1,np.int64)
    need(physical_context is None or (batch and operations is not None and
         set(physical_context)=={'limits','metadata','search_rule','tolerance'} and
         physical_context['search_rule']==WP5_R5_SEARCH_RULE),'WP5 C2 independent numerical scope')
    width=len(target_changes);all_ids=list(range(width));evaluated_ids=[]
    original_width=width;original_ids=all_ids;step_ids=all_ids
    if lane_local:
        need(batch,'WP5 C2 lane-local batch scope')
        life=record['lane_local']
        n,t,active,integrated=(np.asarray(life[k]) for k in
            ('accepted_substeps','terminal_at','step_active','step_integrated'))
        steps=len(record['c2_attempts']);clock=np.arange(steps)[:,None]
        need(n.dtype==t.dtype==np.int32 and n.shape==t.shape==(width,)
             and active.dtype==integrated.dtype==np.bool_
             and active.shape==integrated.shape==(steps,width) and 1<=steps<=10
             and np.all((t>=-1)&(t<10)) and np.array_equal(n,np.where(t<0,10,t))
             and np.array_equal(active,(t[None,:]<0)|(clock<=t[None,:]))
             and np.array_equal(integrated,clock<n[None,:]) and active.any(axis=1).all()
             and np.array_equal(integrated.sum(axis=0),n)
             and operations['accepted_substeps']==n.tolist() and operations['terminal_at']==t.tolist(),
             'WP5 C2 lane-local duration identity')
        full_req=req;full_q=qpos.copy();full_v=qvel.copy();full_warm=warm.copy()
        start_q=full_q.copy();start_v=full_v.copy()
        last_target=np.asarray(initial['ctrl'] if type(initial) is dict else initial.ctrl).copy()
        start_target=last_target.copy()
        need(last_target.shape==req.shape and last_target.dtype==np.float32,
             'WP5 C2 lane-local initial target')
        euler_ids=[];open_step=0
        masked_targets=np.zeros((10,width,29),np.float32)
    segments={} if operations is None else {s['start']:s for s in operations.get('scan_segments',())}
    def check_scan_input(tick):
        if tick in segments:
            h=hashlib.sha256()
            for value in (qpos,qvel,warm,req):h.update(value.tobytes())
            need(h.hexdigest()==segments[tick]['input_sha256'],'WP5 scan pre-state and warmstart identity')
    def account(obs,ids):
        evaluated_ids.append([step_ids[k] for k in ids] if lane_local else ids)
        if operations is not None:
            if physical_context is not None:
                tol=np.asarray(obs['solver']['exit']['tolerance'])
                need(tol.dtype==np.float32 and tol.shape==(width,) and
                     np.all(tol==physical_context['tolerance']),'WP2 packet frozen solver tolerance')
            h=obs['solver']['history']
            a,b=np.asarray(h['attempts']),np.asarray(h['history']['count'])
            counts.append(dict(attempts=int(np.sum(a[ids] if batch else a)),
                               positive_trials=int(np.sum(b[ids] if batch else b))))
    def select_lanes(x,ids):
        if type(x) is dict:return {k:select_lanes(v,ids) for k,v in x.items()}
        a=np.asarray(x)
        need(a.ndim>0 and a.shape[0]==width,'WP5 C2 observation lane axis')
        return a[ids]
    groups=record['c2_attempts']
    for j in range(len(groups)):
        final_stop=partial_stop and j==len(record['prefix'])
        if lane_local:
            step_ids=np.flatnonzero(active[j]).tolist()
            width=len(step_ids);all_ids=list(range(width))
            need(width==original_width or j not in segments,'WP5 scan after lane closure')
            req=full_req[step_ids];qpos=full_q[step_ids];qvel=full_v[step_ids];warm=full_warm[step_ids]
            keep=np.flatnonzero(integrated[j,step_ids]).tolist()
            closed=np.flatnonzero(~integrated[j,step_ids]).tolist()
            row=record['prefix'][len(euler_ids)] if keep else None
        else:row=None if final_stop else record['prefix'][j]
        check_scan_input(j)
        group=groups[j]
        if j==0 and initial_proposal is not None:
            need(all(same(v,initial_proposal[k]) for k,v in group['point'].items()),
                 'WP5 C2 persisted initial proposal identity')
        q,v=qpos[...,7:],qvel[...,6:];p=_wp5_c2_numeric_projection(group['point'])
        read_projection(np,model,req,q,v,q,q,p,archived_target=True)
        expected=p['applied'];attempts=group['attempts']
        if point_joint_braking and j:
            prior=wp5_c2_accepted_observation(record['prefix'][j-1])
            expected=read_wp5_c2_braking_point(model,q,v,p,prior,multi_joint=multi_joint_braking)
        elif first_braking_target is not None and j==0:
            expected=first_braking_target
        need(1<=len(attempts)<=5,'WP5 C2 held proposal cap')
        blocked=[s for s in segments.values() if s['blocking']==(j,7)]
        post_block=[s for s in segments.values() if s['blocking'] in ((j,2),(j,5),(j,8))]
        if post_block:
            need(len(post_block)==1 and post_block[0]['blocking']==(j,8)
                 and 'post' in post_block[0] and len(attempts)==1 and not final_stop
                 and geometry_reference is not None and width==original_width
                 and (not lane_local or not closed),'WP5 scan post-Euler recheck scope')
        # A zero-forward scan point rejection is not a rejected solve.
        # The canonical point proposal above was independently verified;
        # any subsequent host re-solve has its own operation witness.
        point_block=[s for s in blocked if s['rows'][j]==[0,0,0,0,7]]
        blocking=[s for s in blocked if s['rows'][j][0]>0]
        if segments and (not lane_local or len(step_ids)==original_width):
            need(len(blocked)<=1 and (bool(point_block) or
                 len(blocking)==int(len(attempts)>1 or final_stop or (lane_local and bool(closed)))),'WP5 scan correction witness chronology')
            if not same(expected,p['applied']):
                need(bool(point_block),'WP5 early joint proposal follows zero-forward scan')
        step_forwards.append(len(attempts))
        ids=all_ids;previous=None
        # The inactive solve and immutable warmstart are checked below, and
        # the proof cache also keys the exact target and persisted operands.
        proof_cache={} if closing_gap_steps is not None else None
        proof_tokens=list(range(width)) if proof_cache is not None else None
        for i,attempt in enumerate(attempts):
            source=np.asarray(attempt['source'])
            lane_ids=np.asarray(attempt['lane_ids'])
            need(lane_ids.dtype==np.int32 and lane_ids.shape==(len(ids),) and lane_ids.tolist()==ids,
                 'WP5 C2 selective lane identity')
            need(same(attempt['input_warmstart'],warm),'WP5 C2 same-prestate warmstart identity')
            need(source.shape==() and source.dtype==np.int32 and int(source)==int(i==len(attempts)-1 and not final_stop and (not lane_local or not closed))
                 and bool(attempt['observation'])==(int(source)==0),'WP5 C2 held accepted observation source')
            obs=wp5_c2_accepted_observation(row) if int(source)==1 else attempt['observation']
            inactive=[k for k in all_ids if k not in ids]
            if inactive:
                need(previous is not None and equal_tree(select_lanes(obs,inactive),select_lanes(previous,inactive)),
                     'WP5 C2 retained accepted solve identity')
            t=obs['trace'];u=np.asarray(t['ctrl'])
            need(same(obs['solver']['exit'].get('warm_input'),warm),
                 'WP5 C2 solver warmstart input identity')
            need(same(obs['raw_mass'],obs['mass']),'WP5 C2 raw/full dense mass')
            need(same(u,expected) and normalized(qpos,np.asarray(obs['qpos'])) and same(obs['qvel'],qvel),
                 'WP5 C2 held evaluated input/target identity')
            acc=np.asarray(t['qacc'])[...,6:];gate=_wp5_c2_gate_packet(attempt['gate'])
            if proof_tokens is not None:
                for lane in ids:proof_tokens[lane]=i*width+lane
            review=read_one_step_viability(model,req,u,q,v,acc,gate,research_carry='M1',
                research_batch=batch,proof_cache=proof_cache,proof_tokens=proof_tokens)
            accepted=review['applied_in_conditional_interval'] is True
            failed_ids=[k for k,r in enumerate(review['rows']) if not r['applied_in_conditional_interval']] if batch else ([] if accepted else [0])
            need(('geometry' in attempt)==(geometry_reference is not None),'WP5 C2 geometry witness required')
            if geometry_reference is not None:
                if coupled_projection:
                    geometry=read_wp5_c2_coupled_geometry(model,geometry_reference,obs,gate,
                        force_only_first=force_only_first,recover_closing_gap=recover_closing_gap,
                        closing_gap_steps=closing_gap_steps,joint_reserve=joint_reserve)
                else:
                    geometry=wp5_c2_geometry_viability(np,model,geometry_reference,
                        np.asarray(obs['qpos']),np.asarray(obs['qvel']),np.asarray(t['qacc']),
                        np.asarray(obs['mass']),u,gate)
                need(equal_tree(geometry,attempt['geometry']),'WP5 C2 independent geometry proposal identity')
                failed_ids=sorted(set(failed_ids)|set(np.flatnonzero(~geometry['lane_feasible']).tolist()))
                accepted=not failed_ids
            if i==0 and blocking:
                need(failed_ids==[k for k,c in enumerate(blocking[0]['lane_codes'][j]) if c==7],
                     'WP5 scan correction lane dispositions')
            last=i==len(attempts)-1
            need(accepted==(last and not final_stop and (not lane_local or not closed)),
                 'WP5 C2 held first feasible solve')
            if lane_local and last:
                need(failed_ids==closed,'WP5 C2 lane-local terminal disposition')
            need(set(failed_ids)<=set(ids),'WP5 C2 retained lane viability')
            if not accepted:
                expected=geometry['replacement'] if geometry_reference is not None else gate['projection']['applied']
                if interior_projection:
                    need(batch,'WP5 C2 interior batch reference')
                    expected=read_wp5_c2_interior_target(u,gate,geometry)
                if batch:expected=np.where(np.isin(np.arange(width),failed_ids)[:,None],expected,u)
                if (final_stop or (lane_local and closed)) and last:
                    need(i==4 or same(expected,u),'WP5 C2 STOP before available correction')
                else:
                    need(not same(expected,u),'WP5 C2 held correction progress')
                    # Count only changes that actually lead to another solve.
                    changed=np.any(expected.view(np.uint32)!=u.view(np.uint32),axis=-1)
                    if lane_local:target_changes[step_ids]+=np.atleast_1d(changed).astype(np.int64)
                    else:target_changes+=np.atleast_1d(changed).astype(np.int64)
            if physical_context is not None and not accepted:
                # Rejected target proposals are not integrations, but each
                # actual evaluated solve must pass the same numerical and
                # instantaneous physical gates as an accepted solve.
                frozen=physical_context['tolerance']
                need(np.asarray(obs['solver']['exit']['tolerance']).dtype==np.float32 and
                     np.asarray(obs['solver']['exit']['tolerance']).shape==(len(req),) and
                     np.all(obs['solver']['exit']['tolerance']==frozen),'WP5 C2 frozen rejected tolerance')
                # At the last STOP evaluate the merged solve for every lane.
                # Earlier attempts contribute only lanes actually superseded.
                checked_ids=all_ids if final_stop and last else failed_ids
                solve_reports=wp5_c2_rejected_solvers(obs,checked_ids,physical_context['search_rule'])
                rejected=select_lanes(obs,checked_ids)
                physical=read_wp2_physical(rejected['physical'],rejected['contact'],rejected['qpos'],rejected['qvel'],
                    rejected['trace'],model,physical_context['limits'],physical_context['metadata']['layout'])
                need(type(physical) is list and len(physical)==len(checked_ids)==len(solve_reports),
                     'WP5 C2 rejected physical lane coverage')
                rejected_solves.extend(solve_reports);rejected_physical.extend(physical)
            forwards+=1;account(obs,ids)
            previous=obs;ids=failed_ids
        if final_stop:
            # Bind the complete available solve witness to the raw unsigned
            # STOP payload, never to a synthesized endpoint.
            def match_failure(path,value):
                if type(value) is dict:
                    for k,v in value.items():match_failure(path+'['+repr(k)+']',v)
                    return
                value=np.asarray(value)
                bits=record['failed'].get(path+'|'+value.dtype.str)
                want=value.view(np.dtype('u'+str(value.dtype.itemsize))) if value.dtype.kind=='f' else value
                need(isinstance(bits,np.ndarray) and same(bits,want),'WP5 C2 STOP raw identity '+path)
            match_failure("['solver']",obs['solver'])
            for k,value in {**t,'qpos':obs['qpos'],'qvel':obs['qvel'],'qM':obs['raw_mass']}.items():
                match_failure("['data']."+k,value)
            for key,bits in record['failed'].items():
                path,sep,dt=key.partition('|')
                dtype=np.dtype(dt)
                need(sep=='|' and path.startswith(("['data'].","['solver']")) and
                     dtype.kind in 'biuf' and isinstance(bits,np.ndarray) and
                     bits.shape[:1]==(width,) and
                     bits.dtype==(np.dtype('u'+str(dtype.itemsize)) if dtype.kind=='f' else dtype),
                     'WP5 C2 STOP raw leaf inventory')
                if dtype.kind=='f':
                    need(np.isfinite(bits.view(dtype)).all(),'WP5 C2 STOP nonfinite raw leaf')
            need(all(abs(float(np.linalg.norm(p[3:7].astype(np.float64)))-1.)<=
                     physical_context['limits']['reset_quat_error'] for p in qpos) and
                 np.all(np.asarray(geometry_reference(qpos.astype(np.float64)))>=
                     model['reset_geometry']['collision_pose']['clearance']),
                 'WP5 C2 STOP actual prestate integrity')
            joint_failed=np.flatnonzero([not r['applied_in_conditional_interval'] for r in review['rows']]).tolist()
            geometry_failed=np.flatnonzero(~geometry['lane_feasible']).tolist()
            need(failed_ids==sorted(set(joint_failed)|set(geometry_failed)) and failed_ids,
                 'WP5 C2 STOP rejected lanes')
            break
        if lane_local and not keep:
            need(j==len(groups)-1 and len(closed)==width,'WP5 C2 lane-local all closed')
            open_step=len(attempts)
            break
        if lane_local and closed:
            # The final merged observation contains both rejected and
            # accepted lanes; compare only actual Euler lanes to the row.
            obs=select_lanes(obs,keep);t=obs['trace']
            u=np.asarray(t['ctrl']);acc=np.asarray(t['qacc'])[...,6:]
            req,qpos,qvel,warm,q,v=(a[keep] for a in (req,qpos,qvel,warm,q,v))
            p=gate['projection']
            gate={k:(x[keep] if isinstance(x,np.ndarray) else x) for k,x in gate.items()}
            gate['projection']={k:(x[keep] if isinstance(x,np.ndarray) else x) for k,x in p.items()}
            gate['applied_in_conditional_interval']=bool(gate['lane_feasible'].all())
            proof_cache=proof_tokens=None
            width=len(keep)
        raw=row['physics'];trace=raw['trace']
        need(same(raw['input_qpos'],qpos) and same(raw['input_qvel'],qvel) and
             same(trace['pre_qpos'],obs['qpos']) and same(trace['pre_qvel'],obs['qvel']) and
             same(trace['ctrl'],u) and same(raw['mass'],obs['mass']) and
             all(k in trace and same(trace[k],t[k]) for k in t) and
             equal_tree(row['solver'],obs['solver']),
             'WP5 C2 held accepted solve/physical identity')
        post=dict(wide_q=np.asarray(raw['wide_post_qpos'])[...,7:],wide_v=np.asarray(raw['wide_post_qvel'])[...,6:],
                  carry_q=np.asarray(trace['post_qpos'])[...,7:],carry_v=np.asarray(trace['post_qvel'])[...,6:])
        checked=read_one_step_viability(model,req,u,q,v,acc,gate,research_carry='M1',post=post,
            research_batch=batch,proof_cache=proof_cache,proof_tokens=proof_tokens)
        need(checked['conditional_step_accepted'] is True,'WP5 C2 held post enclosure')
        if geometry_reference is not None:
            clearance=model['reset_geometry']['collision_pose']['clearance']
            for pose in (raw['wide_post_qpos'],trace['post_qpos']):
                gaps=np.asarray(geometry_reference(np.asarray(pose)))
                need(gaps.shape==(width,3) and np.isfinite(gaps).all() and np.all(gaps>=clearance),
                     'WP5 C2 independent actual successor geometry')
            del geometry
        if post_block:
            operands=(obs['qpos'],obs['qvel'],t['qacc'],u,raw['wide_post_qpos'],raw['wide_post_qvel'],
                      trace['post_qpos'],trace['post_qvel'])
            h=hashlib.sha256()
            for value in operands:h.update(np.asarray(value).tobytes())
            need(h.hexdigest()==post_block[0]['post']['receipt']['sha256'],
                 'WP5 scan same-frame post-Euler operands')
        qpos,qvel=np.asarray(trace['post_qpos']),np.asarray(trace['post_qvel'])
        warm=np.asarray(trace['qacc'])
        targets.append(u.copy())
        if lane_local:
            retained=[step_ids[k] for k in keep]
            full_q[retained]=qpos;full_v[retained]=qvel;full_warm[retained]=warm
            last_target[retained]=u;masked_targets[j,retained]=u
            euler_ids.append(retained)
        # The last observation aliases accepted prefix; all rejected arrays
        # are dead before loading the next authenticated segment.
        del group,attempts,attempt,previous,obs,gate,p,expected,review,checked,source,lane_ids
        if physical_context is not None and 'rejected' in locals():del rejected
    if partial_stop:
        need(operations['pending'] is None and not operations['operation_sequence_complete'] and
             operations['host_forwards']==int(record['forwards'])==forwards and
             operations['host_integrations']==len(targets) and
             operations['lanes']==width and operations['forward_counts']==counts and
             operations['forward_lane_ids']==evaluated_ids and
             operations['lane_forwards']==sum(map(len,evaluated_ids)) and
             operations['forwards_per_step']==step_forwards[:-1] and
             operations['open_step_forwards']==step_forwards[-1] and
             sum(x['attempts'] for x in counts)==operations['solver_attempts'] and
             sum(x['positive_trials'] for x in counts)==operations['positive_trials'],
             'WP5 C2 partial STOP journal binding')
        return dict(measurement_valid=True,conditional_steps=len(targets),forward_calls=forwards,
            applied_targets=np.stack(targets) if targets else np.empty((0,width,29),np.float32),
            joint_force_rejected_lanes=joint_failed,geometry_rejected_lanes=geometry_failed,
            rejected_lanes=failed_ids,held_operation_counts_verified=True,
            rejected_solver_reports=rejected_solves,rejected_physical_reports=rejected_physical,
            runtime_authorized=False,scientific_acceptance=False)
    if lane_local:
        width=original_width;all_ids=original_ids;step_ids=original_ids
        qpos,qvel,warm,req=full_q,full_v,full_warm,full_req
    if lane_local and np.any(life['terminal_at']>=0):
        need(10 not in segments,'WP5 scan endpoint after lane closure')
    check_scan_input(10)
    end=record['endpoint']
    need(same(end['solver']['exit'].get('warm_input'),warm),
         'WP5 C2 endpoint solver warmstart input identity')
    need(same(end['trace']['ctrl'],last_target if lane_local else targets[-1]) and normalized(qpos,np.asarray(end['qpos'])) and same(end['qvel'],qvel) and
         int(record['forwards'])==forwards+1,'WP5 C2 held endpoint identity/count')
    account(end,all_ids)
    lane_forwards=sum(map(len,evaluated_ids))
    if lane_local:
        need(operations['pending'] is None and operations['host_forwards']==forwards+1
             and operations['host_integrations']==len(euler_ids)==len(record['prefix'])==int(record['integrations'])
             and operations['lanes']==width and operations['forward_counts']==counts
             and operations['forward_lane_ids']==evaluated_ids and operations['lane_forwards']==lane_forwards
             and operations['euler_lane_ids']==euler_ids and operations['lane_integrations']==int(n.sum())
             and operations['endpoint_lane_ids']==all_ids
             and operations['correction_lane_forwards']==lane_forwards-width-int(active.sum())
             and operations['forwards_per_step']==step_forwards[:len(euler_ids)]
             and operations['open_step_forwards']==open_step
             and sum(x['attempts'] for x in counts)==operations['solver_attempts']
             and sum(x['positive_trials'] for x in counts)==operations['positive_trials'],
             'WP5 C2 lane-local replay journal binding')
        report=dict(measurement_valid=True,conditional_steps=len(euler_ids),forward_calls=forwards+1,
            applied_targets=masked_targets,accepted_substeps=n.tolist(),terminal_at=life['terminal_at'].tolist(),
            lane_integrations=int(n.sum()),held_operation_counts_verified=True,
            correction_forwards=forwards-len(groups),
            correction_lane_forwards=lane_forwards-width-int(active.sum()),
            correction_target_changes_by_lane=target_changes.tolist(),
            runtime_authorized=False,scientific_acceptance=False,native_journal_verified=False,
            independent_solver_replay_verified=False)
        if physical_context is not None:
            # Use the canonical scalar reader for each real Euler prefix
            # plus the actual endpoint; never expand ragged rows to physics.
            limits=physical_context['limits'];metadata=physical_context['metadata']
            lane_reports=[]
            for lane in all_ids:
                prefix=tuple(_wp5_shared_select(row,ids.index(lane),None)
                    for row,ids in zip(record['prefix'],euler_ids) if lane in ids)
                count=int(n[lane])
                nf=sum(lane in ids for ids in evaluated_ids)
                lane_record=dict(mode=np.asarray(1,np.int32),stage=np.asarray(0,np.int32),
                    forwards=np.asarray(nf,np.int32),integrations=np.asarray(count,np.int32),
                    prefix=prefix,failed={},endpoint=_wp5_shared_select(end,lane,None))
                lane_reports.append(read_wp2_control(lane_record,None,lane,operations['control_index'],
                    dict(qpos=start_q[lane],qvel=start_v[lane]),model,limits,metadata,
                    research_carry='M1',research_cap=12,horizon=10,
                    candidate_target=masked_targets[:count,lane],full_control=True,
                    dynamic_requested=full_req[lane],wp5_batch_lane=True,
                    search_rule=physical_context['search_rule'],c2_held=True,
                    lane_local=True,initial_target=start_target[lane]))
            solves=rejected_solves+[s for row in lane_reports for s in row['solver_reports']]
            physics=rejected_physical+[p for row in lane_reports for p in row['physical_reports']]
            need(len(solves)==len(physics)==operations['lane_forwards']
                 and sum(x['attempts'] for x in solves)==operations['solver_attempts']
                 and sum(x['positive_trials'] for x in solves)==operations['positive_trials'],
                 'WP5 C2 lane-local independent solve inventory')
            healthy=all(x['measurement_valid'] and x['decision_agreement'] and
                x['frozen_gradient_comparison'] and x['frozen_returned_balance_comparison'] and
                all(y<=limits['force_abs'] for y in x['boundary_residual_max'].values()) for x in solves)
            healthy=healthy and all(x['contact_measurement_valid'] is True and
                x['range_error_max']<=limits['range_abs'] and x['force_error_max']<=limits['force_abs'] and
                x['strict_contact_screen'] is True and all(y==0 for y in x['range_excess_max'].values()) for x in physics)
            healthy=healthy and all(row['completed_integrations']==int(n[i]) and
                row['post_euler_joint_excess_max']==0 and
                max(row[k] for k in ('velocity_rounding_residual_max',
                    'translational_joint_rounding_residual_max','quaternion_rounding_residual_max'))<=limits['euler_abs']
                and row['quaternion_norm_error_max']<=limits['reset_quat_error'] for i,row in enumerate(lane_reports))
            need(healthy,'WP5 C2 lane-local independent physical replay STOP')
            report.update(independent_solver_replay_verified=True,
                independent_physical_replay_verified=True,geometry_replayed=True,
                lane_reports=lane_reports,rejected_solver_reports=rejected_solves,
                rejected_physical_reports=rejected_physical)
        if isinstance(groups,_WP5C2Groups):
            need(groups.stats['groups_loaded']==len(groups),'WP5 C2 lane-local streaming coverage')
            report['streaming']=dict(groups.stats)
        return report
    if operations is not None:
        need(operations.get('scope')=='WP5_C2_HELD_M1' and operations['operation_sequence_complete'] is True and
             operations['pending'] is None and operations['host_forwards']==forwards+1 and
             operations['host_integrations']==10 and operations['lanes']==(len(req) if batch else 1) and
             operations['forward_counts']==counts and operations['forward_lane_ids']==evaluated_ids and
             operations['lane_forwards']==lane_forwards and
             operations['forwards_per_step']==step_forwards and
             operations['open_step_forwards']==1,'WP5 C2 held journal/attempt count binding')
    return dict(measurement_valid=True,conditional_steps=10,forward_calls=forwards+1,
                correction_forwards=forwards-10,applied_targets=np.stack(targets),
                correction_lane_forwards=lane_forwards-11*width,
                correction_target_changes_by_lane=target_changes.tolist(),
                held_operation_counts_verified=operations is not None,
                **({'geometry_replayed':True} if geometry_reference is not None else {}),
                rejected_solver_reports=rejected_solves,rejected_physical_reports=rejected_physical,
                native_journal_verified=False,independent_solver_replay_verified=False,
                **(dict(streaming=dict(groups.stats)) if isinstance(groups,_WP5C2Groups) else {}),
                runtime_authorized=False,scientific_acceptance=False)


def reference_target_step(model,mass,trace,witness,metadata,*,research_carry='M1',proposal_cap=5,requested_target=None,horizon=1):
    """Bounded offline fixed-state counterfactual; reuse independent solver.

    Freeze mass, geometry, velocity, constraint parameters and non-actuator
    forces from the same observed solve. Restrict to actual unit transmission
    and no actuator-force clamp/gravity compensation. Anchor the force delta
    at the measured actuator force, assuming exact linear target-only delta.
    Re-solve for each changed target, never reuse old acceleration as proof.
    Not a device forward, rollout, runtime controller or authorization.
    """
    from .lf1_r4_candidate import model_arrays,project_c1,one_step_viability,read_projection
    need(type(proposal_cap) is int and 1<=proposal_cap<=5 and research_carry in ('M1','M2'),'WP3 reference cap')
    need(type(horizon) is int and horizon in (1,10) and (horizon==1 or research_carry=='M1'),
         'WP5 frozen forecast horizon')
    forecast_stop=None
    _,g,_,c,_,_,_=model_arrays(np,model,device_bounds=True)
    need(model.get('actuator_gravity_compensation') is False and
         all(not r['actuator_force_limited'] for r in model['rows']),'WP3 reference transmission scope')
    def arr(k,shape):
        x=trace[k];need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype in (np.float32,np.float64)
                         and np.isfinite(x).all(),'WP3 reference trace '+k);return x
    original=arr('ctrl',(29,));need(original.dtype==np.float32,'WP3 reference target dtype')
    # At later states the measured anchor may already be a projected target.
    # Keep the original policy request separate; never treat anchor as action.
    requested=original if requested_target is None else requested_target
    need(isinstance(requested,np.ndarray) and requested.shape==(29,) and
         requested.dtype==np.float32 and np.isfinite(requested).all(),'WP3 original request')
    q=arr('qpos',(36,))[7:];v=arr('qvel',(35,))[6:]
    dtype=np.float32 if research_carry=='M1' else np.float64
    need(q.dtype==v.dtype==dtype,'WP3 reference carry dtype')
    acc=arr('qacc',(35,));need(acc.dtype==np.float64,'WP3 reference acceleration dtype')
    moment=arr('actuator_moment',(29,35));length=arr('actuator_length',(29,))
    need(np.array_equal(moment,np.eye(35)[6:]) and np.array_equal(length,q),'WP3 reference unit transmission')
    tau=arr('actuator_force',(29,)).astype(np.float64)
    bounds=np.asarray([r['joint_force_range'] for r in model['rows']],np.float32).astype(np.float64)
    old=arr('qfrc_actuator',(35,)).astype(np.float64)
    need(np.array_equal(old,np.r_[np.zeros(6),np.clip(tau,bounds[:,0],bounds[:,1])]),'WP3 reference applied anchor')
    need(np.all(original>=c[:,0]) and np.all(original<=c[:,1]),'WP3 reference original control range')
    p=reference_problem(mass,trace,witness,metadata,research_wide=True)
    scale=float(np.float32(witness['meaninertia'])*np.float32(35))
    tol=float(witness['tolerance'])
    baseline=reference_eval(p,acc)
    need(np.isfinite(scale) and scale>0 and np.isfinite(tol) and tol>0 and
         np.linalg.norm(baseline['gradient'])/scale<tol,'WP3 reference original gradient')
    initial=project_c1(np,model,requested,q,v,q,q,archived_target=True)
    target=initial['applied'];history=[];fixed=False
    for i in range(proposal_cap):
        # Preserve measured old force exactly; target-dependent arithmetic
        # differences on a real device remain an explicit uncertainty.
        new_tau=tau+g*(target.astype(np.float64)-original.astype(np.float64))
        new_applied=np.r_[np.zeros(6),np.clip(new_tau,bounds[:,0],bounds[:,1])]
        smooth=p['fs']+new_applied-old
        center=np.linalg.solve(p['m'],smooth)
        case=dict(p,fs=smooth,center=center,sm=center)
        solved=solve_reference(case,acc,trace_metrics=True)
        grad=solved['gradient_norm']/scale
        if not solved['final_gradient_target_reached'] or not grad<tol:break
        a=solved['acceleration']
        try:
            gate=one_step_viability(np,model,requested,target,q,v,a[6:],research_carry=research_carry)
        except ValueError as exc:
            if horizon!=10 or str(exc) not in ('R4 conditional joint hull outside','R4 empty interval','R4 FP32 interval'):raise
            fixed=False;forecast_stop=str(exc)
            history.append(dict(target=target.copy(),acceleration=a.copy(),scaled_gradient=grad,
                reference_steps=solved['accepted_steps'],forecast_step_accepted=(),
                forecast_stop=forecast_stop,fixed_point=False))
            break
        read=read_one_step_viability(model,requested,target,q,v,a[6:],gate,research_carry=research_carry)
        proposed=gate['projection']['applied']
        fixed=bool(target.tobytes()==proposed.tobytes() and read['applied_in_conditional_interval'])
        row=dict(target=target.copy(),acceleration=a.copy(),scaled_gradient=grad,
            reference_steps=solved['accepted_steps'],gate=gate,fixed_point=fixed)
        if horizon==10:
            # Hypothetical constant acceleration forecast ONLY. Re-solve at
            # the frozen initial state when target changes; no future contact
            # dynamics or acceleration bound is inferred. Use exact device
            # timestep and the existing same-step enclosure for wide/carry.
            qk,vk=q.copy(),v.copy()
            lo=q.astype(np.float64);hi=lo.copy();checks=[]
            dt=float(np.float32(.002));fixed=False
            try:
                for _ in range(horizon):
                    step=one_step_viability(np,model,requested,target,qk,vk,a[6:],research_carry='M1')
                    vw=vk.astype(np.float64)+dt*a[6:];qw=qk.astype(np.float64)+dt*vw
                    post=dict(wide_q=qw,wide_v=vw,carry_q=qw.astype(np.float32),carry_v=vw.astype(np.float32))
                    r=read_one_step_viability(model,requested,target,qk,vk,a[6:],step,research_carry='M1',post=post)
                    need(r['post_inside_enclosure'] is True,'WP5 forecast Euler enclosure')
                    checks.append(r['conditional_step_accepted'])
                    lo=np.minimum(lo,step['reach_lo']);hi=np.maximum(hi,step['reach_hi'])
                    qk,vk=post['carry_q'],post['carry_v']
                motion=project_c1(np,model,requested,q,v,lo,hi,archived_target=True)
                read_projection(np,model,requested,q,v,lo,hi,motion,archived_target=True)
                proposed=motion['applied']
                fixed=bool(target.tobytes()==proposed.tobytes() and all(checks))
                row.update(forecast_hull_lo=lo,forecast_hull_hi=hi,forecast_projection=motion,
                           forecast_step_accepted=tuple(checks),fixed_point=fixed)
            except ValueError as exc:
                if str(exc) not in ('R4 conditional joint hull outside','R4 empty interval','R4 FP32 interval'):raise
                forecast_stop=str(exc)
                row.update(forecast_step_accepted=tuple(checks),forecast_stop=forecast_stop,fixed_point=False)
            history.append(row)
            if forecast_stop is not None:break
        else:history.append(row)
        if fixed:break
        target=proposed
    result=dict(history=tuple(history),fixed_point_found=fixed,
        candidate_target=history[-1]['target'] if fixed else None,
        counterfactual_fixed_state_only=True,actual_candidate_forward_calls=0,actual_integrations=0,
        runtime_authorized=False,scientific_acceptance=False)
    if horizon==10:
        result.update(forecast_horizon=10,forecast_rule='FROZEN_INITIAL_ACCELERATION_FORECAST_V1',
                      forecast_stop=forecast_stop,reachability_certified=False)
    return result


def reference_objective_delta(p, start, trial,*,batch=False):
    """Offline FP64 factored objective change on the actual rounded step.

    Separate arithmetic from reference_eval's total objective, not a runtime
    gate or a change to the historical independent Newton solver.
    """
    a=np.asarray(start,dtype=np.float64);b=np.asarray(trial,dtype=np.float64)
    if type(p) is tuple:
        need(batch is True and 1<=len(p)<=8 and a.shape==(len(p),35)
             and b.ndim==3 and b.shape[0]==len(p) and 1<=b.shape[1]<=6 and b.shape[2]==35
             and np.isfinite(a).all() and np.isfinite(b).all(),'WP5 cross-lane delta acceleration')
        # Independent lane dispatch only. Every trial uses the scalar oracle.
        return np.stack([reference_objective_delta(q,x,y,batch=True)
                         for q,x,y in zip(p,a,b)])
    need(type(batch) is bool and a.shape==(35,) and
         (b.ndim==2 and 1<=len(b)<=6 and b.shape[1]==35 if batch else b.shape==(35,))
         and np.isfinite(a).all() and np.isfinite(b).all(),
         'reference delta acceleration')
    if batch:
        return np.asarray([reference_objective_delta(p,a,row) for row in b],np.float64)
    v=b-a
    m,j,d,fl,fr,bi=(p[k] for k in ('m','j','d','fl','fr','bilateral'))
    x=j@a-p['aref'];dx=j@v;y=x+dx
    c0=np.where(bi,x,np.minimum(x,0.));c1=np.where(bi,y,np.minimum(y,0.))
    cd=np.where(bi|((x<0)&(y<0)),dx,c1-c0)
    penalty=.5*d*cd*(c1+c0)
    th=fl[fr]/d[fr];u0=np.abs(x[fr]);u1=np.abs(y[...,fr])
    c0=np.minimum(u0,th);c1=np.minimum(u1,th)
    friction_delta=.5*d[fr]*(c1-c0)*(c1+c0)+fl[fr]*(np.maximum(u1-th,0)-np.maximum(u0-th,0))
    # Inside one Huber region, use dx directly: x+dx may round back to x.
    xf,yf,df=x[fr],y[...,fr],dx[...,fr]
    quadratic=(u0<=th)&(u1<=th)
    saturated=(u0>=th)&(u1>=th)&(np.sign(xf)==np.sign(yf))
    penalty[...,fr]=np.where(quadratic,.5*d[fr]*df*(xf+yf),
                         np.where(saturated,fl[fr]*np.sign(xf)*df,friction_delta))
    delta=float(v@(m@a-p['fs'])+.5*v@(m@v)+np.sum(penalty,dtype=np.float64))
    need(np.isfinite(delta),'reference delta arithmetic')
    return delta


def evaluated_descent_candidate(p, acc, direction, points, selected):
    """Offline fallback candidate on evaluated points only; never a runtime gate."""
    need(isinstance(points,np.ndarray) and points.dtype==np.float32 and points.ndim==2
         and points.shape[1]==4 and 1<=len(points)<=7 and np.isfinite(points).all()
         and points[0,0]==0 and np.isfinite(selected),'evaluated descent points')
    need(np.any(points[:,0]==selected),'selected alpha not evaluated')
    acc=np.asarray(acc,dtype=np.float64);direction=np.asarray(direction,dtype=np.float64)
    need(acc.shape==direction.shape==(35,) and np.isfinite(direction).all(),'evaluated descent direction')
    start=reference_eval(p,acc);base=reference_eval(p,acc+float(selected)*direction)
    slope=float(start['gradient']@direction)
    eligible=np.flatnonzero((points[:,0]>0)&(points[:,1]<points[0,1]))
    candidate=None
    if selected==0 and points[0,2]<0 and slope<0 and eligible.size:
        i=int(eligible[np.argmin(points[eligible,1])]);alpha=float(points[i,0])
        trial=reference_eval(p,acc+alpha*direction)
        candidate=dict(index=i,alpha=alpha,recorded_cost_change=float(points[i,1])-float(points[0,1]),
                       objective_change=trial['objective']-base['objective'],
                       gradient_norm=float(np.linalg.norm(trial['gradient'])),
                       independently_improves=bool(trial['objective']<base['objective']))
    return dict(selected_alpha=float(selected),initial_directional_gradient=slope,
                baseline_objective=base['objective'],baseline_gradient_norm=float(np.linalg.norm(base['gradient'])),
                candidate=candidate,additional_native_evaluations=0,runtime_authorized=False,scientific_acceptance=False)


def solve_reference(p, start, *, step_cap=64, trial_cap=60, trace_metrics=False, factored_delta=False):
    """Bounded FP64 offline Newton/backtracking; never a production threshold.

    Defaults preserve the historical reference. Explicit smaller caps enable
    matched frozen-input research, not an MJX solver or a resource grant.
    """
    need(type(step_cap) is int and 1<=step_cap<=64 and type(trial_cap) is int
         and 1<=trial_cap<=60,'offline reference budget')
    need(type(trace_metrics) is bool and type(factored_delta) is bool,'offline reference trace flag')
    a=np.asarray(start,dtype=np.float64).copy()
    # Internal numerical stopping rule for this reference only. No LF1 gate.
    target=1e-10*max(1.,float(np.linalg.norm(p['fs'])))
    accepted=0;reason='ITERATION_CAP';history=[];point_counts=[];trajectory=[]
    for _ in range(step_cap):
        e=reference_eval(p,a);g=e['gradient'];history.append(e['objective'])
        if np.linalg.norm(g)<=target:reason='REFERENCE_GRADIENT_TARGET';break
        direction=np.linalg.solve(e['hessian'],-g);slope=float(g@direction)
        if not np.isfinite(slope) or slope>=0:reason='NO_DESCENT';break
        alpha=1.;moved=False;reason='BACKTRACK_CAP';n=1
        for _ in range(trial_cap):
            candidate=a+alpha*direction
            if np.array_equal(candidate,a):reason='ROUNDING_STAGNATION';break
            trial=reference_eval(p,candidate);n+=1
            # The optional retained recovery probe uses the existing factored
            # change on the actual rounded candidate rather than subtracting
            # two large total costs. Historical reference stays unchanged.
            actual_slope=float(g@(candidate-a)) if factored_delta else alpha*slope
            accepted_trial=(actual_slope<0 and reference_objective_delta(p,a,candidate)<=1e-4*actual_slope
                            if factored_delta else trial['objective']<=e['objective']+1e-4*alpha*slope)
            if accepted_trial:
                a=candidate;accepted+=1;moved=True;reason='ITERATION_CAP';break
            alpha*=.5
        point_counts.append(n)
        if not moved:break
        if trace_metrics:
            trajectory.append(dict(iteration=accepted,objective=trial['objective'],
                gradient_norm=float(np.linalg.norm(trial['gradient'])),
                force_residual_max=float(np.max(np.abs(trial['gradient']))),points=n))
    e=reference_eval(p,a)
    # Real-arithmetic strong convexity bound, evaluated numerically (not interval certified).
    gap=float(e['gradient']@e['gradient'])/(2*p['lambda_min'])
    result=dict(acceleration=a,evaluation=e,accepted_steps=accepted,stop_reason=reason,
                reference_gradient_target=target,gradient_norm=float(np.linalg.norm(e['gradient'])),
                objective_gap_upper_estimate=gap,objective_history=history,
                reference_only=True,interval_certified=False,runtime_authorized=False)
    if (step_cap,trial_cap)!=(64,60) or trace_metrics:result['line_search_points']=point_counts
    if trace_metrics:
        result.update(trajectory=trajectory,
                      final_gradient_target_reached=result['gradient_norm']<=target)
    return result


def compare_reference(w,mass,trace,metadata):
    """Bind same-solve leaves before comparison; no actual LF1 acceptance."""
    observed=read_exit_witness(w,mass,trace)
    p=reference_problem(mass,trace,w,metadata)
    initial=reference_eval(p,w['initial_qacc']);actual=reference_eval(p,w['qacc'])
    ref=solve_reference(p,w['initial_qacc']);e=ref['evaluation']
    peak=lambda x:float(np.abs(x).max())
    actual_gap=float(actual['gradient']@actual['gradient'])/(2*p['lambda_min'])
    return dict(exit=observed,reference_stop=ref['stop_reason'],reference_steps=ref['accepted_steps'],
        initial_objective=initial['objective'],actual_objective=actual['objective'],reference_objective=e['objective'],
        actual_minus_reference_objective=actual['objective']-e['objective'],
        actual_gap_upper_estimate=actual_gap,reference_gap_upper_estimate=ref['objective_gap_upper_estimate'],
        reference_gradient_norm=ref['gradient_norm'],reference_gradient_target=ref['reference_gradient_target'],
        acceleration_difference_max=peak(w['qacc'].astype(np.float64)-ref['acceleration']),
        constraint_force_difference_max=peak(w['qfrc_constraint'].astype(np.float64)-e['constraint_force']),
        source_cost_difference=abs(w['cost'].item()-actual['source_cost']),
        source_force_difference_max=peak(w['efc_force'].astype(np.float64)-actual['force']),
        source_gradient_difference_max=peak(w['grad'].astype(np.float64)-actual['gradient']),
        source_active_mismatch=int(np.count_nonzero(w['active']!=actual['active'])),
        smooth_balance_max=peak(p['m']@p['sm']-p['fs']),
        reference_lambda_min=p['lambda_min'],interval_certified=False,causal_attribution_verified=False,
        solver_convergence_verified=False,scientific_acceptance=False,runtime_authorized=False)


WP1_LOG_SHA='1350cd5eb004722e4d0fd6773681f716b070887e48f73ed6e58dc45c9451a244'
ADAPTER_BLOB='206b4e4b7a01966b4a00918a4fd63c6135a84943'
CRB_ADAPTER_BLOB='a3ff9742bc718d617e55c4162ac1ecb58a4b949d'
ITERATION_FIELDS=('qacc','Ma','Jaref','grad','search','efc_force','qfrc_constraint','cost')


def project_alpha_adapter(raw,*,crb_binding=False):
    """Historical pin by default; explicit WP5 CRB source pin, same solver body."""
    need(type(crb_binding) is bool,'adapter pin scope')
    expected=CRB_ADAPTER_BLOB if crb_binding else ADAPTER_BLOB
    need(type(raw) is bytes and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==expected,
         'pinned adapter blob')
    src=raw.decode('utf-8')
    nodes=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='make_cpu_style_linesearch']
    need(len(nodes)==1 and not nodes[0].decorator_list,'adapter definition')
    n=nodes[0];out=''.join(src.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
    def rep(old,new):
        nonlocal out
        need(out.count(old)==1,'adapter projection anchor')
        out=out.replace(old,new)
    rep('def make_cpu_style_linesearch(', 'def make_cpu_style_linesearch_with_alpha(')
    rep('return original(m,d,ctx)',"raise ValueError('held alpha adapter outside R15 scope')")
    rep('Jaref=ctx.Jaref+jv*alpha)', 'Jaref=ctx.Jaref+jv*alpha),alpha')
    compile(out,'<held-alpha-adapter>','exec')
    return out


def project_iteration_solve(raw):
    """Same solver body/iteration cap; fixed trace carry, no extra solve.

    Future caller must bind _linesearch_with_alpha to the reviewed adapter
    projection in a private namespace. No global monkeypatch or dispatch here.
    """
    out=project_reference_solve(raw)
    def rep(old,new):
        nonlocal out
        need(out.count(old)==1,'iteration projection anchor')
        out=out.replace(old,new)
    rep('def solve_with_exit_witness(m: Model, d: Data):','def solve_with_iteration_witness(m: Model, d: Data):')
    rep('  def body(ctx: _Context) -> _Context:\n    ctx = _linesearch(m, d, ctx)',
        '''  fields = ('qacc','Ma','Jaref','grad','search','efc_force','qfrc_constraint','cost')
  def record(history, ctx):
    return {**history, **{k: history[k].at[ctx.solver_niter].set(getattr(ctx,k)) for k in fields}}

  def body(carry):
    ctx, history = carry
    index = ctx.solver_niter
    ctx, alpha = _linesearch_with_alpha(m, d, ctx)
    history = {**history, 'alpha': history['alpha'].at[index].set(alpha),
               'valid': history['valid'].at[index].set(True)}''')
    rep('    return ctx\n\n  # warmstart:', '''    return ctx, record(history, ctx)

  if (m.nv!=35 or d.nefc!=96 or m.opt.iterations!=3 or m.opt.ls_iterations!=5
      or m.opt.cone!=ConeType.PYRAMIDAL or m.opt.solver!=SolverType.NEWTON
      or m.opt.disableflags & DisableBit.WARMSTART):
    raise ValueError('held iteration witness outside R15 scope')
  # warmstart:''')
    rep('  if m.opt.iterations == 1:\n    ctx = body(ctx)\n  else:\n    ctx = jax.lax.while_loop(cond, body, ctx)',
        '''  history = {k:jp.zeros((4,)+getattr(ctx,k).shape,dtype=getattr(ctx,k).dtype) for k in fields}
  history = {**history,'alpha':jp.zeros((3,),dtype=ctx.qacc.dtype),'valid':jp.zeros((3,),dtype=jp.bool_)}
  history = record(history,ctx)
  ctx, history = jax.lax.while_loop(lambda carry:cond(carry[0]),body,(ctx,history))''')
    rep('and not (m.opt.disableflags & DisableBit.FRICTIONLOSS),dtype=jp.bool_))',
        'and not (m.opt.disableflags & DisableBit.FRICTIONLOSS),dtype=jp.bool_)), history')
    compile(out,'<held-iteration-solver>','exec')
    return out


def read_iteration_trace(history,w,mass,trace,metadata):
    """Independent read of valid prefix; padding and endpoints exact.

    Cost/gradient/alpha arithmetic residuals are observations, not gates.
    Internal alpha selection evaluations are not yet recorded.
    """
    observed=read_exit_witness(w,mass,trace)
    p=reference_problem(mass,trace,w,metadata)
    n=observed['solver_niter']
    need(type(history) is dict and set(history)==set(ITERATION_FIELDS)|{'alpha','valid'},'iteration inventory')
    valid=history['valid']
    need(isinstance(valid,np.ndarray) and valid.dtype==np.bool_ and valid.shape==(3,)
         and np.array_equal(valid,np.arange(3)<n),'iteration valid prefix')
    shapes={'qacc':(35,),'Ma':(35,),'Jaref':(96,),'grad':(35,),
            'search':(35,),'efc_force':(96,),'qfrc_constraint':(35,),'cost':()}
    for k,shape in shapes.items():
        a=history[k]
        need(isinstance(a,np.ndarray) and a.dtype==np.float32 and a.shape==(4,)+shape
             and np.isfinite(a).all(),'iteration shape/finite '+k)
        need(a[n+1:].tobytes()==np.zeros_like(a[n+1:]).tobytes(),'iteration padding '+k)
    alpha=history['alpha']
    need(isinstance(alpha,np.ndarray) and alpha.dtype==np.float32 and alpha.shape==(3,)
         and np.isfinite(alpha).all() and alpha[n:].tobytes()==np.zeros_like(alpha[n:]).tobytes(),'iteration alpha')
    def exact(k,i,v):
        need(np.asarray(history[k][i]).tobytes()==v.tobytes(),'iteration boundary '+k)
    for k in ('qacc','grad','cost'):exact(k,0,w['initial_'+k])
    for k in ('qacc','Ma','Jaref','grad','efc_force','qfrc_constraint','cost'):exact(k,n,w[k])
    if n:exact('cost',n-1,w['prev_cost'])
    peak=lambda x:float(np.abs(x).max())
    evaluations=[]
    for i in range(n+1):
        e=reference_eval(p,history['qacc'][i])
        evaluations.append(dict(index=i,source_cost=float(history['cost'][i]),reference_source_cost=e['source_cost'],
            reference_objective=e['objective'],source_cost_difference=abs(float(history['cost'][i])-e['source_cost']),
            gradient_norm=float(np.linalg.norm(history['grad'][i].astype(np.float64))),
            gradient_difference_max=peak(history['grad'][i]-e['gradient']),
            Ma_difference_max=peak(history['Ma'][i]-p['m']@history['qacc'][i].astype(np.float64)),
            Jaref_difference_max=peak(history['Jaref'][i]-(p['j']@history['qacc'][i].astype(np.float64)-p['aref'])),
            force_difference_max=peak(history['efc_force'][i]-e['force']),
            generalized_force_difference_max=peak(history['qfrc_constraint'][i]-e['constraint_force'])))
    steps=[]
    for i in range(n):
        pre=history['qacc'][i].astype(np.float64);post=history['qacc'][i+1].astype(np.float64)
        direction=history['search'][i].astype(np.float64);step=float(alpha[i])
        steps.append(dict(index=i,alpha=step,step_residual_max=peak(post-pre-step*direction),
            cost_change=float(history['cost'][i+1])-float(history['cost'][i]),
            directional_gradient=float(history['grad'][i].astype(np.float64)@direction),
            reference_objective_change=evaluations[i+1]['reference_objective']-evaluations[i]['reference_objective']))
    return dict(iterations=n,states=evaluations,steps=steps,exit=observed,
                same_solve_boundary_verified=True,alpha_search_internals_verified=False,
                causal_attribution_verified=False,solver_convergence_verified=False,
                scientific_acceptance=False,runtime_authorized=False)


def read_wp2_search(p,start,gradient,direction,result,receipt,*,research_wide=False,adaptive=False,vectorized=False,gradient_out=None,search_rule=None):
    """Independent host replay of recorded rounded trials, not runtime admission.
    Invalid arithmetic cannot qualify; historical R3 receipt schema stays separate.
    Wide receipts require an explicit research-only opt-in.
    """
    need(type(research_wide) is bool,'WP2 reader precision mode')
    need(type(adaptive) is bool and (not adaptive or research_wide),'WP4 adaptive reader scope')
    need(search_rule is None or (type(search_rule) is str and
         search_rule==WP5_R5_SEARCH_RULE and research_wide and not adaptive),
         'WP5 R5 held reader scope')
    dtype=np.float64 if research_wide else np.float32
    def arr(x,shape,dtype):
        need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype==dtype,'WP2 receipt schema')
        return x
    a,g,v,b=(arr(x,(35,),dtype) for x in (start,gradient,direction,result))
    need(type(receipt) is dict and set(receipt)=={'status','count','points','representable','trials'},'WP2 receipt fields')
    status=arr(receipt['status'],(),np.int32).item();n=arr(receipt['count'],(),np.int32).item()
    points=arr(receipt['points'],(6,3),np.float64);moved=arr(receipt['representable'],(6,),np.bool_)
    trials=arr(receipt['trials'],(6,35),dtype)
    need(status in (1,2,3,4) and 0<=n<=6,'WP2 receipt status/count')
    need(not np.any(points[n:]) and not np.any(moved[n:]) and not np.any(trials[n:]),'WP2 receipt padding')
    if status==4:
        return dict(measurement_valid=False,decision_agreement=False,scientific_acceptance=False,runtime_authorized=False)
    need(all(np.isfinite(x).all() for x in (a,g,v,b,points,trials)),'WP2 receipt finite')
    need((status==1 and n>0) or (status==2 and n==0) or (status==3 and n==6),'WP2 exit prefix')
    direction_slope=float(g.astype(np.float64)@v.astype(np.float64))
    direction_agreement=bool((direction_slope>=0)==(status==2))
    changes=reference_objective_delta(p,a,trials[:n],batch=True) if vectorized and n>1 else None
    comparisons=[]
    if search_rule is not None and n:
        # Independent signs on ORIGINAL coefficients. A positive FP64
        # result is not authoritative near cancellation. Bound the nested
        # dot/clamp arithmetic, then use wider host arithmetic and exact
        # dyadic signs if ambiguous. No bracket widening.
        first=float(points[0,0])
        need(0<first<=1,'WP5 R5 held alpha oracle disagreement')
        lo,hi=max(0.,first-1e-10),min(1.,first+1e-10)
        inputs=(p['m'],p['j'],p['aref'],p['fs'],p['d'],p['fl'],a,v,np.array([lo,hi]))
        normal=all(not np.any((np.abs(t)>2.**100)|((np.abs(t)>0)&(np.abs(t)<2.**-100))) for t in inputs)
        certified=False
        if normal:
            for dt in (np.float64,np.longdouble):
                if dt is np.longdouble and np.finfo(dt).nmant<=np.finfo(np.float64).nmant:continue
                m,j,r,f,d,fl,z,direction=(np.asarray(t,dtype=dt) for t in inputs[:-1])
                bi,fr=p['bilateral'],p['fr']
                x=j@z-r;vrow=j@direction
                linear=direction@(m@z-f);curvature=direction@(m@direction)
                aw=np.abs(direction);aa=np.abs(z);aj=np.abs(j);am=np.abs(m)
                scale=aw@(am@(aa+aw)+np.abs(f))+(aj@aw)@(d*(aj@(aa+aw)+np.abs(r))+fl)
                bound=dt(2048)*np.finfo(dt).eps*scale+dt(4096)*np.finfo(dt).tiny
                def deriv(step):
                    y=x+dt(step)*vrow
                    force=np.where(fr,np.clip(d*y,-fl,fl),d*np.where(bi,y,np.minimum(y,0.)))
                    return linear+dt(step)*curvature+force@vrow
                d0,dl,dh=deriv(0.),deriv(lo),deriv(hi)
                if not np.isfinite([curvature,bound,d0,dl,dh]).all():continue
                need(not (d0>bound),'WP5 R5 independent derivative')
                need(not (dl>bound or (hi!=1. and dh< -bound)),'WP5 R5 held alpha oracle disagreement')
                if curvature>0 and d0< -bound and dl< -bound and (hi==1. or dh>bound):
                    certified=True;break
        if not certified:
            # Integer-scaled matvecs preserve exact dyadic sums without
            # Fraction per element product; remaining operations are exact.
            from fractions import Fraction
            def exact(x):return Fraction.from_float(float(x))
            def vector(xs):return [exact(x) for x in xs]
            def dot(xs,ys):return sum((x*y for x,y in zip(xs,ys)),Fraction(0))
            def ints(xs):
                q=[float(x).as_integer_ratio() for x in xs]
                den=max(d for _,d in q)
                return [n*(den//d) for n,d in q],den
            def matvec(rows,vec):
                vv,vd=vec
                return [Fraction(sum(x*y for x,y in zip(row,vv)),rd*vd) for row,rd in rows]
            av,vv=ints(a),ints(v)
            em,ej=[ints(row) for row in p['m']],[ints(row) for row in p['j']]
            ex=[x-r for x,r in zip(matvec(ej,av),vector(p['aref']))]
            ev=matvec(ej,vv);direction=vector(v)
            el=dot(direction,[x-f for x,f in zip(matvec(em,av),vector(p['fs']))])
            ec=dot(direction,matvec(em,vv))
            ed,ef=vector(p['d']),vector(p['fl'])
            def exact_deriv(step):
                t=exact(step);y=[x+t*z for x,z in zip(ex,ev)]
                force=[min(max(k*x,-l),l) if fr else k*(x if bi else min(x,Fraction(0)))
                       for x,k,l,fr,bi in zip(y,ed,ef,p['fr'],p['bilateral'])]
                return el+t*ec+dot(force,ev)
            need(ec>0 and exact_deriv(0.)<0,'WP5 R5 independent derivative')
            need(exact_deriv(lo)<=0 and (hi==1. or exact_deriv(hi)>=0),
                 'WP5 R5 held alpha oracle disagreement')
    for i in range(n):
        alpha,delta,slope=points[i];trial=trials[i]
        expected_alpha=2.**-i
        if search_rule is not None:expected_alpha*=first
        if adaptive and i==5:
            # Reconstruct the recorded schedule and independent oracle
            # schedule from the preceding evaluated point.
            prev=trials[4]
            oracle_delta=float(changes[4]) if changes is not None else reference_objective_delta(p,a,prev)
            oracle_slope=float(g.astype(np.float64)@(prev.astype(np.float64)-a.astype(np.float64)))
            choices=[]
            for change,prior_slope in ((float(points[4,1]),float(points[4,2])),(oracle_delta,oracle_slope)):
                denom=2.*(change-prior_slope)
                step=2.**-5
                if prior_slope<0 and np.isfinite(denom) and denom>0 and change+prior_slope>2e-4*prior_slope:
                    estimate=-prior_slope/(16.*denom)
                    step=max([2.**-k for k in range(5,11) if 2.**-k<=estimate] or [2.**-10])
                choices.append(step)
            need(choices[0]==choices[1],'WP4 adaptive schedule oracle disagreement')
            expected_alpha=choices[0]
        need(alpha==expected_alpha,'WP2 trial order')
        expected=a+dtype(alpha)*v
        displacement=trial.astype(np.float64)-a.astype(np.float64)
        actual_moved=bool(np.any(trial!=a))
        need(bool(moved[i])==actual_moved,'WP2 displacement flag')
        recorded=actual_moved and slope<0 and delta<0 and delta<=1e-4*slope
        need(recorded==(status==1 and i==n-1),'WP2 accepted prefix')
        oracle=float(changes[i]) if changes is not None else reference_objective_delta(p,a,trial)
        oracle_slope=float(g.astype(np.float64)@displacement)
        accepted=actual_moved and oracle_slope<0 and oracle<0 and oracle<=1e-4*oracle_slope
        rounded_match=bool(np.array_equal(expected,trial))
        if search_rule is not None and not rounded_match:
            # R5 alpha is not dyadic. Actual CPU JIT can contract multiply/add;
            # independently reconstruct correctly rounded binary64 FMA only
            # on differing coordinates. No ULP/absolute tolerance waiver.
            # This two-form arithmetic identity is held pending native review.
            from fractions import Fraction
            step=Fraction.from_float(float(alpha))
            rounded_match=all(float(Fraction.from_float(float(a[k]))+
                step*Fraction.from_float(float(v[k])))==trial[k]
                for k in np.flatnonzero(expected!=trial))
        comparisons.append(dict(rounded_trial_match=rounded_match,
            decision_match=bool(recorded==accepted),delta_error=float(delta-oracle),slope_error=float(slope-oracle_slope)))
    need(b.tobytes()==(trials[n-1] if status==1 else a).tobytes(),'WP2 result binding')
    residual=reference_eval(p,b)['gradient']
    if gradient_out is not None:gradient_out.append(residual)
    return dict(measurement_valid=True,decision_agreement=direction_agreement and all(x['decision_match'] and x['rounded_trial_match'] for x in comparisons),
        comparisons=comparisons,force_residual_max=float(np.max(np.abs(residual))),
        scientific_acceptance=False,runtime_authorized=False)


def read_wp2_solve(raw,mass,trace,*,research_cap=3,research_wide=False,adaptive=False,vectorized=False,search_rule=None):
    """Read candidate attempts and accepted Newton updates separately.

    Reuse common exit/FP64 reference checks; never apply historical R3
    improvement-stop acceptance to the candidate or authorize execution.
    """
    from .lf1_r4_r3_held import unpack_exit
    need(type(research_cap) is int and research_cap in (3,12),'WP2 reader research budget')
    need(type(research_wide) is bool,'WP2 solve reader precision mode')
    need(type(adaptive) is bool and (not adaptive or (research_wide and research_cap==12)),'WP4 adaptive solve reader scope')
    need(search_rule is None or (type(search_rule) is str and
         search_rule==WP5_R5_SEARCH_RULE and research_wide and research_cap==12 and not adaptive),
         'WP5 R5 held solve reader scope')
    dtype=np.float64 if research_wide else np.float32
    need(type(raw) is dict and set(raw)=={'exit','metadata','history'},'WP2 solve inventory')
    c=raw['history']
    need(type(c) is dict and set(c)=={'history','termination','status','attempts'},'WP2 candidate inventory')
    def arr(x,shape,dtype):
        need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype==dtype,'WP2 solve schema')
        return x
    term,status,attempts=(arr(c[k],(),np.int32).item() for k in ('termination','status','attempts'))
    need(1<=term<=5 and 0<=status<=4 and 0<=attempts<=research_cap,'WP2 termination domain')
    if term==5 or status==4:
        need(term==5 and status==4,'WP2 invalid termination')
        return dict(measurement_valid=False,decision_agreement=False,scientific_acceptance=False,runtime_authorized=False)
    if research_wide:
        # Historical R3 unpack_exit is pinned and only accepts FP32.
        # Decode the explicitly different FP64 sentinel without narrowing it.
        ex=dict(raw['exit'])
        n=arr(ex['solver_niter'],(),np.int32).item()
        for k in ('prev_cost','scaled_improvement'):
            flag=arr(ex.pop(k+'_initial_inf'),(),np.bool_).item()
            v=arr(ex[k],(),np.float64)
            need(np.isfinite(v) and flag==(n==0),'WP2 wide sentinel chronology')
            if flag:
                need(v.tobytes()==np.float64(0.).tobytes(),'WP2 wide sentinel payload')
                ex[k]=np.array(np.inf,np.float64)
    else:
        ex=unpack_exit(raw['exit'])
    observed=read_exit_witness(ex,mass,trace,require_stop=False,iteration_cap=research_cap,research_wide=research_wide)
    p=reference_problem(mass,trace,ex,raw['metadata'],research_wide=research_wide)
    n=observed['solver_niter'];h=c['history']
    schema={'status':((research_cap,),np.int32),'count':((research_cap,),np.int32),'points':((research_cap,6,3),np.float64),
            'representable':((research_cap,6),np.bool_),'trials':((research_cap,6,35),dtype),
            'scaled_gradient':((research_cap,),dtype),'post_Jaref':((research_cap,96),dtype),
            **{k:((research_cap,35),dtype) for k in ('start','grad','direction','result','post_Ma','post_grad')}}
    need(type(h) is dict and set(h)==set(schema),'WP2 solve history inventory')
    for k,(shape,dt) in schema.items():
        x=arr(h[k],shape,dt)
        need(np.isfinite(x).all() and x[attempts:].tobytes()==np.zeros_like(x[attempts:]).tobytes(),'WP2 solve padding '+k)
    statuses=h['status'][:attempts].tolist()
    need(attempts in (n,n+1) and statuses==[1]*n+([status] if attempts>n else [])
         and (status in (2,3) if attempts>n else status==(1 if n else 0)), 'WP2 attempt/accept chronology')
    tol=float(ex['tolerance']);scale=float(ex['meaninertia'])*35
    final_gradient=float(ex['scaled_gradient'])
    expected=3 if status==2 else 4 if status==3 else 1 if final_gradient<tol else 2
    need(term==expected and (term!=2 or n==research_cap),'WP2 final termination')
    equal=lambda x,y:x.tobytes()==y.tobytes()
    a,g=ex['initial_qacc'],ex['initial_grad'];reports=[]
    if vectorized:
        need(adaptive or search_rule is not None,'WP5 vectorized solve scope')
    for i in range(attempts):
        need(equal(a,h['start'][i]) and equal(g,h['grad'][i]),'WP2 solve continuity')
        metric=float(h['scaled_gradient'][i]);need(metric>=tol,'WP2 unreachable attempt')
        receipt={k:np.asarray(h[k][i]) for k in ('status','count','points','representable','trials')}
        b=h['result'][i]
        gradients=[]
        try:
            report=read_wp2_search(p,a,g,h['direction'][i],b,receipt,research_wide=research_wide,
                                   adaptive=adaptive,vectorized=vectorized,gradient_out=gradients,search_rule=search_rule)
        except ValueError as exc:
            if search_rule is None:raise
            raise ValueError('WP5 R5 Newton attempt %d: %s'%(i,exc)) from exc
        v=b.astype(np.float64)
        peak=lambda x:float(np.max(np.abs(x)))
        report.update(pre_gradient_metric_error=abs(metric-float(np.linalg.norm(g.astype(np.float64)))/scale),
            post_gradient_residual=peak(h['post_grad'][i]-gradients[0]))
        # Use the same validated scalar problem and reduction in every lane.
        report.update(post_Ma_residual=peak(h['post_Ma'][i]-p['m']@v),
            post_Jaref_residual=peak(h['post_Jaref'][i]-(p['j']@v-p['aref'])))
        if statuses[i]!=1:
            need(equal(a,b) and equal(g,h['post_grad'][i]) and metric==final_gradient,'WP2 rejected update changed state')
        a,g=b,h['post_grad'][i];reports.append(report)
    need(equal(a,ex['qacc']) and equal(g,ex['grad']),'WP2 final solve boundary')
    if attempts:
        need(equal(h['post_Ma'][attempts-1],ex['Ma']) and equal(h['post_Jaref'][attempts-1],ex['Jaref']),'WP2 final context')
    result=dict(measurement_valid=True,decision_agreement=all(x['decision_agreement'] for x in reports),
        attempts=attempts,accepted_steps=n,positive_trials=sum(int(x) for x in h['count'][:attempts]),
        termination=term,exit=observed,searches=reports,solver_convergence_verified=False,
        scientific_acceptance=False,runtime_authorized=False)
    if research_wide:
        ref=reference_eval(p,trace['qacc'],returned={k:trace[k] for k in ('efc_force','qfrc_constraint')})
        # Pinned _rescale multiplies the two FP32 scale operands before division.
        scale32=float(np.float32(ex['meaninertia'].item())*np.float32(35))
        need(np.isfinite(scale32) and scale32>0,'WP2 wide scale')
        norm=float(np.linalg.norm(ref['gradient']))/scale32
        returned=float(np.linalg.norm(ref['boundary']['returned_balance']))/scale32
        result.update(independent_scaled_gradient=norm,returned_scaled_balance=returned,
            frozen_returned_balance_comparison=bool(term==1 and returned<tol),
            frozen_gradient_comparison=bool(term==1 and norm<tol),
            boundary_residual_max={k:float(np.max(np.abs(ref['boundary'][k]))) for k in
                ('returned_balance','transmission_error','constitutive_error')})
    return result


def read_wp2_physical(p,contact,q,v,t,model,limits,layout):
    """Independent same-solve typed reference, not a safety acceptance gate.

    Reuse historical force/contact arithmetic without its FP32-only range
    adapter. The exact compiled R15 device bounds are binary32. Keep raw
    measured values at their original precision, even for an unsafe sample.
    """
    from pathlib import Path
    from types import FunctionType
    import hashlib
    from . import qualification_reader as qr
    raw=Path(qr.__file__).read_bytes()
    # LF1 elapsed substep/reward replay changed the file, while the reused
    # independent force and contact routines retain their R15 arithmetic.
    need(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==
         'f1f92e0e49efcba66c5022de9c6896a7cd560152','WP2 independent reader source')
    batch=q.ndim==2
    prefix=q.shape[:1] if batch else ()
    need((not batch or 1<=len(q)<=WP5_SHARD) and q.shape==prefix+(36,)
         and v.shape==prefix+(35,),'WP5 physical sample width')
    def same(a,b):
        return isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    def f(x,shape):
        need(isinstance(x,np.ndarray) and x.shape==prefix+shape and x.dtype in (np.float32,np.float64)
             and np.isfinite(x).all(),'WP2 typed physical array')
        return x
    for key,value in (('qpos',q[...,7:]),('qvel',v[...,6:]),('ctrl',t['ctrl']),
                      ('actuator_force',t['actuator_force']),('joint_applied_force',t['qfrc_actuator'][...,6:]),
                      ('contact_geom',contact['geom']),('contact_dist',contact['dist']),
                      ('contact_margin',contact['margin'])):
        need(same(p[key],value),'WP2 physical sample identity '+key)
    for key,value in (('qpos',q),('qvel',v),('ctrl',t['ctrl']),('qacc',t['qacc']),
                      ('efc_force',t['efc_force']),('efc_type',t['efc_type']),('time',t['time'])):
        need(same(contact[key],value),'WP2 contact same-solve '+key)
    for k,lk in (('efc_type','types'),('efc_address','address'),('dim','dim')):
        x=contact[k]
        need(isinstance(x,np.ndarray) and x.dtype.kind in 'iu' and
             np.array_equal(x,np.broadcast_to(layout[lk],prefix+(len(layout[lk]),))),'WP2 contact layout '+k)
    j=f(t['efc_J'],(96,35));aref=f(t['efc_aref'],(96,))
    acc=f(t['qacc'],(35,));vel=f(v,(35,))
    cj=f(contact['pyramid_J'],(14,4,35));ca=f(contact['pyramid_aref'],(14,4))
    rr=f(contact['pyramid_residual'],(14,4));rv=f(contact['pyramid_velocity'],(14,4))
    mean=f(contact['row_mean_velocity'],(14,))
    used=set()
    for i,(a,d) in enumerate(zip(layout['address'],layout['dim'])):
        need(type(a) is int and type(d) is int and d in (1,3,4,6),'WP2 contact row address')
        n=1 if d==1 else 2*(d-1)
        need(0<=a and a+n<=96 and not used.intersection(range(a,a+n)),'WP2 contact row overlap')
        used.update(range(a,a+n))
        need(np.all(t['efc_type'][...,a:a+n]==(5 if d==1 else 6)),'WP2 row type')
        if d==3:
            need(same(cj[...,i,:,:],j[...,a:a+4,:]) and same(ca[...,i,:],aref[...,a:a+4]),'WP2 contact J/aref transport')
        else:
            need(not np.any(cj[...,i,:,:]) and not np.any(ca[...,i,:]) and not np.any(rr[...,i,:]) and not np.any(rv[...,i,:]),
                 'WP2 unused pyramid row')
    need(used==set(np.flatnonzero(np.isin(layout['types'],(5,6)))),'WP2 contact row coverage')
    # Independent FP64 dot reference and the actual arithmetic precision's
    # roundoff bound (not a new physical/numerical acceptance tolerance).
    def dot(x,offset,observed):
        dt=np.result_type(cj.dtype,x.dtype,offset.dtype)
        need(observed.dtype==dt,'WP2 contact dot dtype')
        a=cj.astype(np.float64);b=x.astype(np.float64);o=offset.astype(np.float64)
        if batch:b=b[:,None,:,None]
        def product(m,v):
            return (m@v)[...,0] if batch else m@v
        expected=product(a,b)-o
        eps=max(np.finfo(np.result_type(cj.dtype,x.dtype)).eps,np.finfo(dt).eps)
        bound=(product(np.abs(a),np.abs(b))+np.abs(o))*(2*(35+2)*eps)
        error=np.abs(expected-observed.astype(np.float64))
        need(np.all(error<=bound),'WP2 contact dot arithmetic')
        return error.max(axis=(-2,-1))
    residual_error=dot(acc,ca,rr)
    velocity_error=dot(vel,np.zeros(prefix+(14,4),dtype=np.result_type(cj.dtype,vel.dtype)),rv)
    mean_error=np.abs(rv.astype(np.float64).mean(axis=-1)-mean.astype(np.float64))
    need(mean.dtype==rv.dtype and np.all(mean_error<=np.sum(np.abs(rv.astype(np.float64)),axis=-1)
         *4*np.finfo(rv.dtype).eps),'WP2 row mean arithmetic')
    # Historical model receipt holds CPU values; its independently checked
    # device copy is FP32. Represent these coefficients exactly before replay.
    model32={**model,'rows':[{**row,**{k:np.asarray(row[k],np.float32).astype(np.float64).tolist()
        for k in ('control_range','joint_range','actuator_force_range','joint_force_range','gain','bias','gear')}}
        for row in model['rows']]}
    families=(('ctrl','control_range','ctrl_excess'),('qpos','joint_range','joint_excess'),
        ('requested_force','actuator_force_range','requested_force_excess'),
        ('actuator_force','actuator_force_range','applied_force_excess'),
        ('joint_applied_force','joint_force_range','joint_applied_excess'),
        ('transmission_force','joint_force_range','transmission_force_excess'))
    peaks={};errors={}
    for key,bound,reported in families:
        x=f(p[key],(29,));y=f(p[reported],(29,))
        bounds=np.asarray([row[bound] for row in model32['rows']],np.float32)
        need(bounds.shape==(29,2) and np.isfinite(bounds).all() and np.all(bounds[:,0]<=bounds[:,1]),
             'WP2 range bounds')
        dt=np.result_type(x.dtype,bounds.dtype)
        need(y.dtype==dt and np.all(y>=0),'WP2 range receipt dtype/sign '+reported)
        limit=np.array([row['actuator_force_limited'] for row in model32['rows']],dtype=np.bool_) if bound=='actuator_force_range' else np.ones(29,np.bool_)
        expected=np.where(limit,np.maximum(np.maximum(bounds[:,0]-x,x-bounds[:,1]),np.zeros((),dt)),np.zeros((),dt))
        wide=x.astype(np.float64);bb=bounds.astype(np.float64)
        actual=np.where(limit,np.maximum(np.maximum(bb[:,0]-wide,wide-bb[:,1]),0.),0.)
        errors[reported]=np.max(np.abs(expected.astype(np.float64)-y.astype(np.float64)),axis=-1)
        peaks[reported]=actual.max(axis=-1)
    range_error=np.maximum.reduce(list(errors.values()))
    need(np.all(range_error<=limits['range_abs']),'WP2 typed range reconstruction')
    # Preserve the existing independently implemented force and geometry
    # arithmetic. Only replace its already-verified range subroutine locally.
    source=qr.replay_physical_sample
    need(source.__globals__ is vars(qr),'WP2 force reference identity')
    # Keep the pinned demand and support/slip oracle per sample. No
    # cross-frame reduction may mask a failing actuator or contact.
    def finish(i):
        replay=FunctionType(source.__code__,dict(vars(qr),replay_physical_ranges=lambda *args:float(range_error[i] if batch else range_error)),
                            source.__name__,source.__defaults__,source.__closure__)
        def get(x):return float(x[i] if batch else x)
        host={k:(x[i] if batch else x).tolist() for k,x in p.items()}
        force_error=float(replay(np,host,model32,limits))
        w={k:(x[i] if batch else x).tolist() for k,x in contact.items()}
        slip=qr.replay_slip(np,dict(lf0_contact_detail=w,lf0_physical=host,
            lf0_slip_by_foot=w['slip_by_foot'],lf0_load_bw=w['load_bw'],
            lf0_reward_raw={'feet_slip':w['slip']}),model32,limits)
        return dict(range_error_max=get(range_error),range_excess_max={k:get(v) for k,v in peaks.items()},force_error_max=force_error,
            row_residual_error_max=get(residual_error),row_velocity_error_max=get(velocity_error),
            slip=slip,contact_measurement_valid=True,strict_contact_screen=bool(host['non_foot_floor_contacts']==0 and not host['foot_foot_contact']),physical_safety_qualified=False)
    return [finish(i) for i in range(len(q))] if batch else finish(None)


# Proposed WP2 evidence sizes: not a new native grant or a change to
# the frozen LF0 total artifact/resource ceilings.
WP2_PACKET_CAPS=(4194304,8388608)


# Actual accepted CPU evidence, kept separate from future source admission.
WP2_CPU_EVIDENCE_SHA='0089cb2040a365bd7425755871092146cadac78a835ba89b38b90bc246b2ca37'
WP2_CPU_SOURCE='f0ba4d982f1c1009529e97cfa21acf3bc0659dcc'
WP2_CPU_TREE='ce1d77ee8874f62c098f1e12d8c203fe8e141fee'


def read_wp2_cpu_evidence(raw):
    """Exact retained actual CPU evidence. No model, native imports or grant.
    Digest locks the original ZIP, and independently recheck the critical
    links. This is not static admission for any changed source."""
    import io,json,zipfile,re
    def canon(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    def sha(v):return hashlib.sha256(v).hexdigest()
    need(type(raw) is bytes and len(raw)==31364 and sha(raw)==WP2_CPU_EVIDENCE_SHA,'WP2 actual CPU ZIP identity')
    prefix='wp2_integrated_cpu_Ue84yrwK/'
    pins={
        'receipt.txt':(346,'e5bc8b5ccce2bc18df061d749ffe83f22bc13b76efb54ad7819ff9ea793afa16'),
        'terminal.log':(1082,'0ccbd567fcd103f5df2e2f13a74856829a6c2c409623e14049dc9bd37838cea0'),
        'integrated/integrated.json':(948,'99a453c48830ad1f804632ba84ee84f4b906ec89ff3f198b4f4d6e752f041db3'),
        'integrated/static/child_result.json':(419,'86da7bc45263aecef14735fdd07bf5a7bc3a7e0cc84f7ca6cf8ecd474ed41832'),
        'integrated/static/resource.jsonl':(3908,'49efa5db8438fbfc034f2d81e0a84c4032eb419cf3eb8f7b7f71fece15fa2dc6'),
        'integrated/static/dispatch.json':(162,'567b245af2a6a4cc3d0ac1cf34ae64bb55978513c7073acdf11b0e7bd985e86c'),
        'integrated/static/worker.log':(98650,'6c2dc5255a0092cf9ff37116085fa4c33688b0232b8de73cbbb61e88ff624a85'),
        'integrated/abstract/child_result.json':(420,'52a89da2dc27c219ad907ff9df1faf2766c59e085bb35ef3cb7db046c3764812'),
        'integrated/abstract/resource.jsonl':(1796,'5f2ce7016ca247b4369cd6e28a6eee5bb66d4f2de9d6afeb6221115770d65a36'),
        'integrated/abstract/dispatch.json':(162,'f63cf6b17799acbb1194bfa21f50fd5d89c4f06a580f2b97b79d96fc6ca076a2'),
        'integrated/abstract/worker.log':(152634,'b206e91f424c423a6acf151c3452758aa3f85f0632e8a3e06d5702ebe2c7a87f')}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files=[x for x in z.infolist() if not x.is_dir()]
        need(len(files)==len(pins) and {x.filename for x in files}=={prefix+k for k in pins}
             and z.testzip() is None,'WP2 actual CPU ZIP inventory/CRC')
        values={}
        for k,(size,digest) in pins.items():
            need(z.getinfo(prefix+k).file_size==size,'WP2 CPU member size')
            v=z.read(prefix+k);need(len(v)==size and sha(v)==digest,'WP2 CPU member digest')
            values[k]=v
    def one(log,tag):
        rows=[x[len(tag)+1:] for x in log.decode().splitlines() if x.startswith(tag+' ')]
        need(len(rows)==1,'WP2 CPU marker '+tag)
        obj=json.loads(rows[0]);need(canon(obj)==rows[0].encode(),'WP2 CPU canonical marker '+tag)
        return obj
    integrated=json.loads(values['integrated/integrated.json'])
    need(all(integrated[k] is False for k in ('native_authorized','production_authorized','scientific_acceptance')),
         'WP2 CPU no authority')
    logs={}
    for stage in ('static','abstract'):
        base='integrated/'+stage+'/'
        child=json.loads(values[base+'child_result.json'])
        need(child==integrated[stage] and child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0
             and child['group_quiescent'] is True and child['error'] is None and child['cleanup_error'] is None,
             'WP2 CPU child result')
        for k in ('worker.log','resource.jsonl'):
            v=values[base+k]
            need(child['artifacts'][k]==dict(bytes=len(v),sha256=sha(v)),'WP2 CPU child artifact')
        logs[stage]=values[base+'worker.log']
    plan=one(logs['static'],'WP2_MATCHED_STATIC_PLAN')
    need(plan==one(logs['abstract'],'WP2_MATCHED_STATIC_PLAN') and
         plan['source']==WP2_CPU_SOURCE and plan['tree']==WP2_CPU_TREE and sha(canon(plan))==
         '913ccc89eb9b32d304977f8ef68f05ab45319869744a2e2c7e4f4787b2cb802a','WP2 CPU plan')
    static=one(logs['static'],'WP2_FINAL_STATIC_HOST_RECEIPT')
    final=one(logs['abstract'],'WP2_ABSTRACT_RECEIPT')
    seed=one(logs['static'],'LF0_HISTORICAL_SEED_RECEIPT')
    need(sha(canon(seed))==static['seed_receipt_sha256']==final['seed_receipt_sha256'] and
         static['plan_sha256']==final['plan_sha256']==sha(canon(plan)) and
         final['prior_static_log_sha256']==sha(logs['static']),'WP2 CPU receipt chain')
    lines=logs['static'].decode().splitlines()
    need(sum(bool(re.fullmatch(r'Ran 474 tests in [0-9.]+s',x)) for x in lines)==1 and lines.count('OK')==1
         and one(logs['static'],'LF0_STATIC_ADMISSION_PASS')['focused_count']==474,'WP2 CPU test result')
    modes={}
    for line in logs['abstract'].decode().splitlines():
        if not line.startswith('WP2_ABSTRACT_MODE '):continue
        m=json.loads(line.split(' ',1)[1]);mode=m['mode'];v=m['report']
        need(mode in ('M1','M2') and mode not in modes and v['carry']==mode and v['research_cap']==12
             and v['fixed_schema'] is True and v['precision_warning_free'] is True
             and v['candidate_axis0_roundtrip_verified'] is True and v['candidate_static_structure_verified'] is True
             and v['historical_fullstate_restored'] is False and v['historical_static_aux_identity_verified'] is False
             and v['actual_forward_calls']==v['actual_integrations']==0,'WP2 CPU mode evidence')
        need(set(v['interfaces'])=={'4','5','7','batch'},'WP2 CPU interface inventory')
        for k,x in v['interfaces'].items():
            cap=8388608 if k=='batch' else 4194304
            need(x['leaf_count']==122 and x['fixed_schema'] is True and not any(x['differences'].values())
                 and x['packet_cap_bytes']==cap and 0<x['complete_packet_fixture_bytes']<=x['conservative_packet_bound_bytes']<=cap,
                 'WP2 CPU interface evidence')
        modes[mode]=dict(warnings=v['warning_witness']['warning_count'],
                         interfaces={k:x['conservative_packet_bound_bytes'] for k,x in v['interfaces'].items()})
    need(set(modes)=={'M1','M2'} and modes['M1']['warnings']==2 and modes['M2']['warnings']==0
         and final['abstract_eligible_modes']==['M1','M2'] and final['both_modes_fixed_schema'] is True
         and final['actual_model_binding'] is True and final['actual_template_leaves']==122
         and final['actual_candidate_forward_calls']==final['actual_integrations']==final['reset']==final['actor']==final['optimizer_updates']==0
         and final['historical_fullstate_restored'] is False and final['native_authorized'] is False,'WP2 CPU final disposition')
    return dict(source=WP2_CPU_SOURCE,tree=WP2_CPU_TREE,archive_sha256=WP2_CPU_EVIDENCE_SHA,
         plan_sha256=sha(canon(plan)),seed_receipt_sha256=sha(canon(seed)),tests=474,interfaces=8,
         modes=modes,plan=plan,actual_abstract_interface=True,historical_fullstate_restored=False,
         native_authorized=False,scientific_acceptance=False)


WP3_STOP_SHA='10c994725f2277abe67f0410640903967fb1a0995af599d44189655ce36c8418'
WP3_TARGET_HEX='fe62a6bd0dfd76be7ddd51bce1208d3ffa585abeff7d343e5837003d315bcdbdbc7784bd2684913f5e08e2be99b134be198b7c3edff121be948fc1be365a6d3eb98c00bee7bba63d9e7d373f5bfcbbbe8b176a3d0e4cd03c90bc053fd95e1abfa6aaaa3ebe41553fb652c1bd933debbde9f9673e'
WP3_TARGET_SHA='ad88d38b3d1d6353c468e8a28b8339db37f18c8cf297bfba1d24f464f94945b6'
WP3_OLD_GRANT='a7283ff5258e51238a7248a7440c7ee989bb7c0ea27d03b35d7139d42b79df47'


def read_wp3_stop_archive(raw,*,retained_root=None,inputs=None):
    """Exact consumed WP2 STOP, optional on-disk retention and exact-source
    fixed-state reference replay. No model construction, native or fit."""
    import io,json,zipfile
    from pathlib import Path
    from .lf1_p1_chain import read_packet,directory
    from .lf1_r4_r15_raw_research import f32_json
    from .lf1_r4_diagnostic_runtime import inspect_binding
    need(type(raw) is bytes and len(raw)==68741 and hashlib.sha256(raw).hexdigest()==WP3_STOP_SHA,
         'WP3 retained native STOP archive')
    slot='lf1_wp2_once_'+WP3_OLD_GRANT
    outer='wp2_matched_native_xeEfJnc5/'
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members=[x.filename for x in z.infolist() if not x.is_dir()]
        need(len(members)==19 and len(set(members))==19 and z.testzip() is None
             and all(n.startswith((slot+'/',outer)) for n in members),'WP3 retained ZIP inventory')
        payload={n:z.read(n) for n in members}
    def value(name,size,sha):
        x=payload[slot+'/'+name]
        need(len(x)==size and hashlib.sha256(x).hexdigest()==sha,'WP3 retained member '+name)
        return x
    stop=json.loads(value('stop.json',1568,'8cc58e9bd6caea4bee539a61cfa7d11f6394f7d829c4f05b4c8b1f3d190e090d'))
    need(stop['auth']['head']=='fb3c49e61ab1f506d2f6ef30f993df3729acbbbc' and
         stop['auth']['grant_sha256']==WP3_OLD_GRANT and stop['retry_allowed'] is False
         and stop['matched_diagnostic_complete'] is False and stop['child']['group_quiescent'] is True
         and stop['review']['counts']==dict(host_forwards=1,host_integrations=0,lane_forwards=1,
                   lane_integrations=0,solver_attempts=6,positive_trials=7),'WP3 consumed disposition')
    raw_packet=value('controls/00/packet.leaf',184669,'680531d37c9555ede2eddade18ca4f8993eb1beceaced163fc9b1fe71d10e38a')
    record=decode_wp2_packet(raw_packet)
    need(tuple(int(record[k]) for k in ('mode','stage','forwards','integrations'))==(1,4,1,0)
         and not record['prefix'] and not record['endpoint'] and len(record['failed'])==192,
         'WP3 actual stage4 packet')
    binding=json.loads(value('binding.json',32214,'0518619bde99a16696387ef7bd85d0032266ef20531f764b1fb4def8a8874a02'))
    if retained_root is not None:
        base=directory(Path(retained_root)/slot)
        actual=set()
        for f in base.rglob('*'):
            need(not f.is_symlink(),'WP3 consumed reservation symlink')
            if f.is_file():actual.add(f.relative_to(base).as_posix())
            else:need(f.is_dir(),'WP3 consumed reservation type')
        wanted={n[len(slot)+1:]:v for n,v in payload.items() if n.startswith(slot+'/')}
        need(actual==set(wanted),'WP3 consumed reservation inventory')
        for k,v in wanted.items():
            need(read_packet(base/k,dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()),4194304)==v,
                 'WP3 consumed reservation bytes '+k)
    if inputs is None:return dict(archive_sha256=WP3_STOP_SHA,retained=retained_root is not None)
    inspect_binding(binding,inputs)
    d={}
    for key,bits in record['failed'].items():
        path,_,typestr=key.partition('|');dt=np.dtype(typestr)
        need(path not in d and dt.str==typestr and dt.kind in 'biuf' and
             bits.dtype==(np.dtype('u'+str(dt.itemsize)) if dt.kind=='f' else dt),
             'WP3 retained failure bits')
        d[path]=bits.view(dt) if dt.kind=='f' else bits
    trace={k:d["['data']."+k] for k in ('qpos','qvel','ctrl','qacc','qacc_smooth','qfrc_smooth',
        'actuator_moment','actuator_length','actuator_force','qfrc_actuator','efc_J','efc_aref')}
    row=next(x for x in inputs['selected_rows'] if (x['lane'],x['index'])==(4,0))
    for k in ('qpos','qvel'):
        need(trace[k].dtype==np.float32 and trace[k].tobytes()==inputs['candidates'][4]['.'+k].tobytes(),
             'WP3 exact archived start')
    need(trace['ctrl'].tobytes()==f32_json(np,row['extras']['lf0_target'],(29,)).tobytes(),'WP3 exact old target')
    excess=d["['physical']['transmission_force_excess']"]
    need(np.flatnonzero(excess).tolist()==[16,22,23,24,25] and
         float(excess.max())==18.776593565940857,'WP3 prior physical violation')
    witness={k:d["['solver']['exit']['"+k+"']"] for k in ('efc_D','efc_frictionloss','meaninertia','tolerance')}
    need(witness['tolerance'].dtype==np.float32 and witness['tolerance'].item()==
         np.float32(inputs['identity']['model_copy']['options']['tolerance']).item(),'WP3 frozen prior tolerance')
    metadata={k:d["['solver']['metadata']['"+k+"']"] for k in ('ne','nf','cone','friction_enabled')}
    result=reference_target_step(binding['model'],d["['data'].qM"],trace,witness,metadata,research_carry='M1')
    need(result['fixed_point_found'] and len(result['history'])<=5,'WP3 exact-source reference fixed point')
    target=result['candidate_target']
    need(target.dtype==np.float32 and target.shape==(29,) and target.tobytes().hex()==WP3_TARGET_HEX and
         hashlib.sha256(target.tobytes()).hexdigest()==WP3_TARGET_SHA,'WP3 exact-source candidate target identity')
    return dict(archive_sha256=WP3_STOP_SHA,target_hex=WP3_TARGET_HEX,target_sha256=WP3_TARGET_SHA,
        reference_solves=len(result['history']),fixed_point_found=True,retained=retained_root is not None,
        actual_candidate_forward_calls=0,actual_integrations=0,scientific_acceptance=False,runtime_authorized=False)


WP3_M1_NATIVE_SHA='22159046d0cf2fde77357516a373ce0d07ca29cebaa91f90214fa9fc1ce060be'
WP3_M1_NATIVE_GRANT='9e4b03b2b821ddeeb749efc590f3c143c0fb7cf26e6fc89ac567ba7f845858c4'


def read_wp3_m1_evidence(raw,requested,*,retained_root=None):
    """Retain consumed WP3 evidence and test next successor algebraically.
    No new solve; actual M1 endpoint is the next proposed forward state.
    A positive result does not certify 20 ms or resurrect the grant."""
    import io,json,zipfile
    from pathlib import Path
    from .lf1_p1_chain import directory,read_packet
    need(type(raw) is bytes and len(raw)==128814 and hashlib.sha256(raw).hexdigest()==WP3_M1_NATIVE_SHA,
         'WP3 M1 actual archive identity')
    need(isinstance(requested,np.ndarray) and requested.dtype==np.float32 and requested.shape==(29,) and
         hashlib.sha256(requested.tobytes()).hexdigest()=='4eb0026a141b4eea5657885d6535e9e382b2cfef55dc4a764f86030ebb4855e1',
         'WP3 M1 original requested target identity')
    slot='lf1_wp3_once_'+WP3_M1_NATIVE_GRANT+'/'
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[x.filename for x in z.infolist() if not x.is_dir()]
        need(len(set(z.namelist()))==len(z.namelist()) and len(names)==28 and z.testzip() is None
             and all(n.startswith((slot,'wp3_matched_native_V752uCUf/')) for n in names),'WP3 M1 archive inventory')
        payload={n[len(slot):]:z.read(n) for n in names if n.startswith(slot)}
        need(len(payload)==26,'WP3 M1 consumed reservation count')
        if retained_root is not None:
            base=directory(Path(retained_root)/slot.rstrip('/'))
            actual=set()
            for f in base.rglob('*'):
                need(not f.is_symlink(),'WP3 M1 reservation symlink')
                if f.is_file():actual.add(f.relative_to(base).as_posix())
                else:need(f.is_dir(),'WP3 M1 reservation type')
            need(actual==set(payload),'WP3 M1 reservation inventory')
            for k,v in payload.items():
                need(read_packet(base/k,dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()),4194304)==v,
                     'WP3 M1 reservation bytes '+k)
        def get(k):return z.read(slot+k)
        stop=json.loads(get('stop.json'));model=json.loads(get('binding.json'))['model']
        need(json.loads(get('claim.json'))['auth']==stop['auth']==json.loads(get('worker_once.json'))['auth']
             and json.loads(get('candidate.json'))==stop['review']
             and json.loads(get('monitor/child_result.json'))==stop['child'],'WP3 M1 retained receipt linkage')
        for k,r in stop['child']['artifacts'].items():
            v=get('monitor/'+k)
            need(r==dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()),'WP3 M1 monitor artifact identity')
        need(stop['auth']['grant_sha256']==WP3_M1_NATIVE_GRANT and
             stop['auth']['head']=='e5bfc1530a2e2f579324e40d8d05c96a7417d60a' and
             stop['retry_allowed'] is False and stop['matched_diagnostic_complete'] is False and
             stop['child']['group_quiescent'] is True and stop['review']['pending'] is None and
             stop['review']['counts']==dict(host_forwards=3,host_integrations=1,lane_forwards=3,
                 lane_integrations=1,solver_attempts=16,positive_trials=21),'WP3 M1 consumed disposition')
        packets=[]
        for i,digest,size,accepted in ((0,'531d6aeba455d5dbad9092315e21e0e920bae825a5dafdfbc9a7a1af109cc50b',303546,True),
                (1,'5f32758d9a8a8c93923e9b46fc0212479fb80cc2338f75e2f00e58352462da43',185395,False)):
            name='controls/%02d/'%i
            payload=get(name+'packet.leaf');decision=json.loads(get(name+'decision.json'))
            need(len(payload)==size and hashlib.sha256(payload).hexdigest()==digest and
                 decision['packet']==dict(bytes=size,sha256=digest) and decision['accepted'] is accepted and
                 stop['review']['completed'][i]==dict(index=i,packet=decision['packet'],accepted=accepted),
                 'WP3 M1 actual decision')
            packets.append(decode_wp2_packet(payload))
    first,other=packets
    need(tuple(int(first[k]) for k in ('mode','stage','forwards','integrations'))==(1,0,2,1) and
         tuple(int(other[k]) for k in ('mode','stage','forwards','integrations'))==(2,1,1,0),
         'WP3 M1 actual chronology')
    u=first['endpoint']['trace']['ctrl'];q=first['endpoint']['qpos'];v=first['endpoint']['qvel']
    need(hashlib.sha256(u.tobytes()).hexdigest()==WP3_TARGET_SHA and
         first['prefix'][0]['physics']['trace']['ctrl'].tobytes()==u.tobytes(),
         'WP3 M1 actual immutable target')
    e=first['endpoint']
    check=read_one_step_viability(model,requested,u,q[7:],v[6:],e['trace']['qacc'][6:],None,research_carry='M1')
    result=dict(archive_sha256=WP3_M1_NATIVE_SHA,prior_m1_accepted=True,prior_m2_stage=1,
        prior_grant_consumed=True,target_sha256=WP3_TARGET_SHA,
        next_successor_conditional_feasible=check['applied_in_conditional_interval'],
        next_successor_actual_integration=False,actual_new_forward_calls=0,actual_integrations=0,
        scientific_acceptance=False,runtime_authorized=False)
    if retained_root is not None:
        result.update(retained=True,retained_files=26)
    return result


WP3_FULL_STOP_SHA='1c1ad074eeb7fb08c11e53b888124032229d8807d7c2f625d6d770c5ba92c9fe'
WP3_FULL_STOP_GRANT='c8cbc964d5261db0f72bc469ba2083b0184ad6409129554847965889533efdec'


def read_wp3_full_stop_archive(raw,requested,*,retained_root):
    """Exact consumed 8 ms archive, independent numerical replay, no dispatch.

    Historical alpha deviations are reported, never passed to a corrected
    acceptance gate. The old STOP and the original bytes remain immutable.
    """
    import io,json,zipfile
    from pathlib import Path
    from .lf1_p1_chain import directory,read_packet
    sha=lambda v:hashlib.sha256(v).hexdigest()
    canon=lambda v:json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    need(type(raw) is bytes and len(raw)==193714 and sha(raw)==WP3_FULL_STOP_SHA,'WP3 full STOP archive identity')
    need(isinstance(requested,np.ndarray) and requested.dtype==np.float32 and requested.shape==(29,)
         and sha(requested.tobytes())=='4eb0026a141b4eea5657885d6535e9e382b2cfef55dc4a764f86030ebb4855e1',
         'WP3 full STOP requested target')
    slot='lf1_wp3_m1_full_once_'+WP3_FULL_STOP_GRANT+'/'
    outer='wp3_m1_full_native_I363oRJj/'
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[x.filename for x in z.infolist() if not x.is_dir()]
        need(len(set(z.namelist()))==len(z.namelist()) and len(names)==33 and z.testzip() is None
             and {n for n in names if not n.startswith(slot)}=={outer+'receipt.txt',outer+'terminal.log'},
             'WP3 full STOP archive inventory')
        payload={n[len(slot):]:z.read(n) for n in names if n.startswith(slot)}
        need(len(payload)==31,'WP3 full STOP reservation count')
        base=directory(Path(retained_root)/slot.rstrip('/'))
        actual=set()
        for f in base.rglob('*'):
            need(not f.is_symlink(),'WP3 full STOP reservation symlink')
            if f.is_file():actual.add(f.relative_to(base).as_posix())
            else:need(f.is_dir(),'WP3 full STOP reservation type')
        need(actual==set(payload),'WP3 full STOP retained inventory')
        for k,v in payload.items():
            need(read_packet(base/k,dict(bytes=len(v),sha256=sha(v)),4194304)==v,
                 'WP3 full STOP retained bytes '+k)
        need(sha(z.read(outer+'terminal.log'))=='ed0bce742a821b8c5d8c54aead8163e2609e4a22c1e30bb22680e038e65c4c24',
             'WP3 full STOP terminal identity')
    def parse(k):
        v=json.loads(payload[k]);need(canon(v)==payload[k],'WP3 full STOP canonical '+k);return v
    stop=parse('stop.json');claim=parse('claim.json');worker=parse('worker_once.json')
    auth=stop['auth'];child=stop['child'];dispatch=parse('monitor/dispatch.json')
    need(auth==claim['auth']==worker['auth'] and auth['grant_sha256']==WP3_FULL_STOP_GRANT
         and auth['head']=='ff1caa88d827c18c543bc5ce0357b83ad5d9e208'
         and auth['seal_commit']=='e198acc891e11e6e68918579a627d51cbb1f7622'
         and auth['seal_sha256']=='423c4be6fe5b7639a6ade639d872aa3c03e58cf2aac32f73d72ae922f8973794'
         and auth['plan_sha256']=='cee632054da754476541b6fdf9a22de3233e8b5b57fa8cf9dcbc758c4e86f301'
         and auth['production_authorized'] is False and stop['retry_allowed'] is False
         and stop['scientific_acceptance'] is False and stop['full_control_diagnostic_complete'] is False
         and stop['review'] is None and stop['error']=='ValueError: R4 solver witness: WP2 trial order'
         and child==parse('monitor/child_result.json') and child['status']=='STOP' and child['worker_rc']==1
         and child['group_quiescent'] is True and child['cleanup_error'] is None
         and dispatch['supervisor_pid']==claim['pid'] and worker['dispatch_sha256']==sha(payload['monitor/dispatch.json'])
         and worker['pid']!=claim['pid'],'WP3 full STOP consumed disposition')
    for k,v in child['artifacts'].items():
        b=payload['monitor/'+k];need(v==dict(bytes=len(b),sha256=sha(b)),'WP3 full STOP monitor artifact')
    ops=read_wp2_operations(base/'controls'/'00'/'operations',auth['plan_sha256'],0,full_control=True)
    counts=[dict(attempts=n,positive_trials=m) for n,m in ((6,7),(4,7),(7,14),(4,9),(5,15))]
    need(ops['pending'] is None and ops['host_forwards']==5 and ops['host_integrations']==4
         and ops['solver_attempts']==26 and ops['positive_trials']==52
         and ops['forward_counts']==counts and not ops['operation_sequence_complete'],'WP3 full STOP operations')
    packet=payload['controls/00/packet.leaf']
    need(parse('controls/00/receipt.json')==dict(bytes=809377,sha256='b654c63ce7aa256291d23c33db37382e86bd70d27c4aaba0c11e91fc30029d96')
         and len(packet)==809377 and sha(packet)==parse('controls/00/receipt.json')['sha256'],'WP3 full STOP packet')
    record=decode_wp2_packet(packet)
    need(tuple(int(record[k]) for k in ('mode','stage','forwards','integrations'))==(1,1,5,4)
         and len(record['prefix'])==4 and not record['endpoint'],'WP3 full STOP chronology')
    model=parse('binding.json')['model']
    need(sha(canon(model))=='46f0aebcbfd981fa7e0459f7858467bb900825c9a99e20cbf2b3a02031386956','WP3 full STOP model')
    data={};solver={}
    for key,bits in record['failed'].items():
        path,_,typestr=key.partition('|');dt=np.dtype(typestr)
        value=bits.view(dt) if dt.kind=='f' else bits
        if path.startswith("['data']."):
            data[path[len("['data']."):]]=value
        elif path.startswith("['solver']"):
            node=ast.parse('root'+path,mode='eval').body;keys=[]
            while isinstance(node,ast.Subscript):
                need(isinstance(node.slice,ast.Constant) and type(node.slice.value) is str,'WP3 full STOP solver path')
                keys.append(node.slice.value);node=node.value
            keys.reverse();need(keys[0]=='solver' and len(keys)>=3,'WP3 full STOP solver path scope')
            dst=solver
            for k in keys[1:-1]:dst=dst.setdefault(k,{})
            need(keys[-1] not in dst,'WP3 full STOP solver duplicate');dst[keys[-1]]=value
        else:raise ValueError('WP3 full STOP unexpected failure leaf')
    prev=record['prefix'][0]['physics'];q=prev['input_qpos'];v=prev['input_qvel']
    reports=[];dt=float(np.float32(.002))
    for i in range(5):
        if i<4:
            item=record['prefix'][i];p=item['physics'];trace=p['trace'];s=item['solver'];mass=p['mass']
            need(p['input_qpos'].tobytes()==q.tobytes()==trace['pre_qpos'].tobytes()
                 and p['input_qvel'].tobytes()==v.tobytes()==trace['pre_qvel'].tobytes(),'WP3 full STOP prefix state')
        else:
            trace=data;s=solver;mass=data['qM']
            need(data['qvel'].tobytes()==v.tobytes() and q.tobytes()!=data['qpos'].tobytes()
                 and read_wp3_normalized_carry(q,data['qpos']),'WP3 full STOP observed normalization')
        need(sha(trace['ctrl'].tobytes())==WP3_TARGET_SHA,'WP3 full STOP target')
        ex=s['exit'];h=s['history']['history'];n=int(s['history']['attempts'])
        need(n==counts[i]['attempts'] and int(s['history']['termination'])==1
             and float(ex['tolerance'])==float(np.float32(1e-8)),'WP3 full STOP solver state')
        problem=reference_problem(mass,trace,ex,s['metadata'],research_wide=True)
        ev=reference_eval(problem,trace['qacc'],returned={k:trace[k] for k in ('efc_force','qfrc_constraint')})
        scale=float(np.float32(ex['meaninertia'])*np.float32(35))
        grad=float(np.linalg.norm(ev['gradient']))/scale;balance=float(np.linalg.norm(ev['boundary']['returned_balance']))/scale
        need(grad<float(ex['tolerance']) and balance<float(ex['tolerance']),'WP3 full STOP numerical residual')
        trials=bad=0
        for k in range(n):
            start=h['start'][k];g=h['grad'][k];direction=h['direction'][k];count=int(h['count'][k])
            for j in range(count):
                alpha,delta,slope=h['points'][k,j];trial=h['trials'][k,j];expected=2.**-j
                if alpha!=expected:
                    need(j==4 and float(alpha).hex()=='0x1.fffffffffffffp-5','WP3 full STOP unexpected alpha')
                    bad+=1
                need(np.array_equal(start+alpha*direction,trial),'WP3 full STOP rounded trial')
                displacement=trial-start;actual=bool(np.any(displacement!=0))
                oracle=reference_objective_delta(problem,start,trial);oslope=float(g@displacement)
                accepted=actual and oslope<0 and oracle<0 and oracle<=1e-4*oslope
                recorded=actual and slope<0 and delta<0 and delta<=1e-4*slope
                need(accepted==recorded==(int(h['status'][k])==1 and j==count-1),'WP3 full STOP Armijo decision')
                trials+=1
        need(trials==counts[i]['positive_trials'] and bad==(0,0,1,1,2)[i],'WP3 full STOP trial inventory')
        reports.append(dict(attempts=n,trials=trials,alpha_identity_failures=bad,gradient=grad,balance=balance))
        if i<4:
            vn=v.astype(np.float64)+dt*trace['qacc'];qn=q.astype(np.float64)
            omega=vn[3:6];half=.5*dt*float(np.linalg.norm(omega))
            rot=np.r_[np.cos(half),.5*dt*np.sinc(half/np.pi)*omega]
            x=qn[3];u=qn[4:7];quat=np.r_[x*rot[0]-u@rot[1:],x*rot[1:]+rot[0]*u+np.cross(u,rot[1:])]
            quat/=np.linalg.norm(quat)
            expected=np.r_[qn[:3]+dt*vn[:3],quat,qn[7:]+dt*vn[6:]]
            q=trace['post_qpos'];v=trace['post_qvel']
            need(expected.astype(np.float32).tobytes()==q.tobytes()
                 and vn.astype(np.float32).tobytes()==v.tobytes(),'WP3 full STOP Euler replay')
    viability=read_one_step_viability(model,requested,data['ctrl'],data['qpos'][7:],data['qvel'][6:],data['qacc'][6:],None,research_carry='M1')
    need(viability['applied_in_conditional_interval'] is True,'WP3 full STOP conditional next step')
    return dict(archive_sha256=WP3_FULL_STOP_SHA,prior_grant_sha256=WP3_FULL_STOP_GRANT,
        retained=True,retained_files=31,stage=1,prior_disposition='STOP',forward_counts=counts,
        solver_records=5,trial_decisions=52,historical_alpha_identity_failures=4,euler_replays=4,
        observed_normalization_replayed=True,conditional_next_step_feasible=True,
        actual_candidate_forward_calls=0,actual_integrations=0,scientific_acceptance=False,runtime_authorized=False)


def review_wp2_current_cpu(root,out,expected,prior,r3_archive,r15_archive=None,*,wp3_archive=None,wp3_m1_archive=None,wp3_full_archive=None):
    """Independent review of current integrated CPU directory, before seal.
    A reviewed immutable receipt identity is mandatory; no producer PASS flag
    alone, and no relabeling the previous exact CPU archive."""
    import json,re
    from pathlib import Path
    from .lf1_p1_chain import directory,read_packet
    from .lf1_p1_transaction import gradient_test_inventory
    from .lf1_r4_candidate import wp2_cpu_argv,wp3_plan
    from .lf1_r3_archive import regular
    from . import native_qualification as nq
    full_control=wp3_m1_archive is not None
    canonical=wp3_full_archive is not None
    need(canonical==full_control,'WP3 corrected full-control independent archive scope')
    need(not full_control or wp3_archive is not None,'WP3 M1 independent archive scope')
    root=Path(root).resolve();out=directory(Path(out))
    need(out==out.resolve() and not out.is_relative_to(root),'WP2 external current CPU evidence')
    def canon(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    def sha(v):return hashlib.sha256(v).hexdigest()
    def parse(raw):
        obj=json.loads(raw);need(canon(obj)==raw,'WP2 current CPU canonical evidence');return obj
    def one(log,tag):
        rows=[x[len(tag)+1:] for x in log.decode().splitlines() if x.startswith(tag+' ')]
        need(len(rows)==1,'WP2 current CPU marker '+tag)
        return parse(rows[0].encode())
    integrated=parse(read_packet(out/'integrated.json',expected,16777216))
    need(set(integrated)=={'static','abstract','native_authorized','production_authorized','scientific_acceptance'}
         and all(integrated[k] is False for k in ('native_authorized','production_authorized','scientific_acceptance')),
         'WP2 current CPU authority')
    logs={};dispatch_digests={};supervisor=None
    need({x.name for x in out.iterdir()}=={'static','abstract','model','integrated.json'},
         'WP2 current CPU outer inventory')
    directory(out/'model')
    for stage in ('static','abstract'):
        child=integrated[stage];slot=directory(out/stage)
        need({x.name for x in slot.iterdir()}=={'dispatch.json','worker.log','resource.jsonl','child_result.json'},
             'WP2 current CPU monitor inventory')
        kwargs={} if stage=='static' else dict(abstract_log=str(out/'static'/'worker.log'),
            abstract_log_identity=integrated['static']['artifacts']['worker.log'],abstract_out=str(out/'model'))
        if wp3_archive is not None:kwargs['wp3_archive']=str(wp3_archive)
        if full_control:kwargs['wp3_m1_archive']=str(wp3_m1_archive)
        if canonical:kwargs['wp3_full_archive']=str(wp3_full_archive)
        argv=wp2_cpu_argv(root,r3_archive,r15_archive,kwargs)
        with regular(slot/'dispatch.json') as (f,st):
            need(0<st.st_size<=4096,'WP2 current CPU dispatch bound')
            dispatch=f.read(4097);need(len(dispatch)==st.st_size,'WP2 current CPU dispatch length')
        row=parse(dispatch)
        pid=row['supervisor_pid']
        need(type(pid) is int and pid>1 and (supervisor is None or supervisor==pid)
             and row==dict(schema='LF1_HELD_CHILD_1',supervisor_pid=pid,
                           argv_sha256=sha(canon(argv)),runtime_authorized=False),'WP2 current CPU dispatch identity')
        supervisor=pid;dispatch_digests[stage]=sha(dispatch)
        child_raw=canon(child)
        need(read_packet(slot/'child_result.json',dict(bytes=len(child_raw),sha256=sha(child_raw)),4096)==child_raw
             and child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0 and child['group_quiescent'] is True
             and child['error'] is None and child['cleanup_error'] is None and child['runtime_authorized'] is False,
             'WP2 current CPU child')
        need(set(child['artifacts'])=={'worker.log','resource.jsonl'},'WP2 current CPU artifacts')
        logs[stage]=read_packet(slot/'worker.log',child['artifacts']['worker.log'],16777216)
        resources=read_packet(slot/'resource.jsonl',child['artifacts']['resource.jsonl'],16777216)
        rows=[parse(x) for x in resources.splitlines()]
        need(len(rows)==child['samples']>=2 and all(x['sample']['cpu_only'] is True for x in rows)
             and all(0<=x['elapsed']<3600 for x in rows)
             and all(x['elapsed']<y['elapsed'] for x,y in zip(rows,rows[1:])),'WP2 current CPU monitor')
    p=one(logs['static'],'WP2_MATCHED_STATIC_PLAN')
    expected_plan=dict(prior['plan'],source=p['source'],tree=p['tree'])
    if wp3_archive is not None:
        expected_plan=wp3_plan(expected_plan,full_control=full_control,canonical=canonical)
        ref=one(logs['static'],'WP3_RETAINED_REFERENCE')
        need(ref==one(logs['abstract'],'WP3_RETAINED_REFERENCE') and ref['archive_sha256']==WP3_STOP_SHA
             and ref['target_sha256']==WP3_TARGET_SHA and ref['target_hex']==WP3_TARGET_HEX
             and ref['fixed_point_found'] is True and ref['retained'] is True
             and 1<=ref['reference_solves']<=5 and ref['actual_candidate_forward_calls']==ref['actual_integrations']==0
             and ref['scientific_acceptance'] is False and ref['runtime_authorized'] is False,'WP3 exact-source reference receipt')
        read_wp3_stop_archive(read_packet(wp3_archive,dict(bytes=68741,sha256=WP3_STOP_SHA),68741),
                              retained_root=Path.home())
        if full_control:
            from .lf1_r4_candidate import wp3_retired_markers
            from . import lf1_r4_diagnostic_binding as b
            from .lf1_r4_r15_raw_research import f32_json
            wp3_retired_markers(root,full_control=True,canonical=canonical)
            inputs=b._historical_inputs(root,r15_archive)
            requested=f32_json(np,inputs['selected_rows'][b.ROWS.index((4,0))]['extras']['lf0_target'],(29,))
            m1=read_wp3_m1_evidence(read_packet(wp3_m1_archive,dict(bytes=128814,sha256=WP3_M1_NATIVE_SHA),128814),
                                    requested,retained_root=Path.home())
            need(m1==one(logs['static'],'WP3_M1_RETAINED_REFERENCE')==one(logs['abstract'],'WP3_M1_RETAINED_REFERENCE')
                 and m1['next_successor_conditional_feasible'] is True,'WP3 M1 independent archive receipt')
            if canonical:
                full=read_wp3_full_stop_archive(read_packet(wp3_full_archive,dict(bytes=193714,sha256=WP3_FULL_STOP_SHA),193714),
                    requested,retained_root=Path.home())
                need(full==one(logs['static'],'WP3_FULL_STOP_RETAINED_REFERENCE')==one(logs['abstract'],'WP3_FULL_STOP_RETAINED_REFERENCE'),
                     'WP3 canonical independent full STOP receipt')
    need(p==one(logs['abstract'],'WP2_MATCHED_STATIC_PLAN') and p==expected_plan,'WP2 current CPU numerical plan')
    def git(*args):return nq.git(root,*args).decode().strip()
    need(git('rev-parse',p['source']+'^{tree}')==p['tree'] and
         git('merge-base',p['source'],WP2_CPU_SOURCE)==WP2_CPU_SOURCE,'WP2 current CPU source lineage')
    if canonical:
        need(git('merge-base',p['source'],'ff1caa88d827c18c543bc5ce0357b83ad5d9e208')==
             'ff1caa88d827c18c543bc5ce0357b83ad5d9e208','WP3 canonical consumed grant ancestry')
    # HEAD may be the later seal/grant commit; test source must be identical.
    need(not git('diff','--name-only',p['source'],'HEAD','research/locomotion_foundation'),
         'WP2 current CPU test source drift')
    count=gradient_test_inventory(root,logs['static'])
    lines=logs['static'].decode().splitlines()
    need(count>0 and sum(bool(re.fullmatch(r'Ran '+str(count)+r' tests? in [0-9.]+s',x)) for x in lines)==1
         and lines.count('OK')==1 and one(logs['static'],'LF0_STATIC_ADMISSION_PASS')==
         dict(source_head=p['source'],source_tree=p['tree'],contract_sha256=p['contract_sha256'],focused_count=count),
         'WP2 current CPU test receipt')
    seed=sha(canon(one(logs['static'],'LF0_HISTORICAL_SEED_RECEIPT')))
    static=one(logs['static'],'WP2_FINAL_STATIC_HOST_RECEIPT')
    final=one(logs['abstract'],'WP2_ABSTRACT_RECEIPT')
    plan_sha=sha(canon(p))
    need(seed==prior['seed_receipt_sha256']==static['seed_receipt_sha256']==final['seed_receipt_sha256']
         and static['source']==final['source']==p['source'] and static['tree']==final['tree']==p['tree']
         and static['plan_sha256']==final['plan_sha256']==plan_sha and static['integrated_static_regression'] is True
         and static['archived_input_identity'] is True and final['prior_static_log_sha256']==sha(logs['static'])
         and final['both_modes_fixed_schema'] is (not full_control) and final['abstract_eligible_modes']==p['modes']
         and final['actual_model_binding'] is True and final['actual_template_leaves']==122
         and final['historical_fullstate_restored'] is False and final['historical_static_aux_identity_verified'] is False
         and final['actual_candidate_forward_calls']==final['actual_integrations']==final['reset']==final['actor']==final['optimizer_updates']==0
         and all(not x[k] for x in (static,final) for k in ('native_authorized','production_authorized','scientific_acceptance')),
         'WP2 current CPU linked receipt')
    modes={}
    for line in logs['abstract'].decode().splitlines():
        if not line.startswith('WP2_ABSTRACT_MODE '):continue
        m=parse(line.split(' ',1)[1].encode());mode=m['mode'];v=m['report']
        need(mode in p['modes'] and mode not in modes and v['carry']==mode and v['research_cap']==12
             and all(v[k] is True for k in ('fixed_schema','precision_warning_free','candidate_axis0_roundtrip_verified','candidate_static_structure_verified'))
             and not any('scatter inputs have incompatible types' in w['message'] for w in v['warning_witness']['warnings'])
             and v['actual_forward_calls']==v['actual_integrations']==0,'WP2 current CPU mode')
        need(set(v['interfaces'])==({'4'} if wp3_archive is not None else {'4','5','7','batch'}),'WP2 current CPU cases')
        if wp3_archive is not None:
            need(v['candidate_target_sha256']==WP3_TARGET_SHA and v['horizon']==(10 if full_control else 1) and
                 "['physics']['wide_post_qvel']" in v['interfaces']['4']['abstract_capture_schema']['substep'],
                 'WP3 actual abstract viability boundary')
        for k,x in v['interfaces'].items():
            cap=8388608 if k=='batch' else 4194304
            need(x['leaf_count']==122 and x['fixed_schema'] is True and not any(x['differences'].values())
                 and x['packet_cap_bytes']==cap and 0<x['complete_packet_fixture_bytes']<=x['conservative_packet_bound_bytes']<=cap,
                 'WP2 current CPU interface')
        modes[mode]={k:x['conservative_packet_bound_bytes'] for k,x in v['interfaces'].items()}
    need(set(modes)==set(p['modes']),'WP2 current CPU mode inventory')
    return dict(plan=p,plan_sha256=plan_sha,seed_receipt_sha256=seed,tests=count,
                interfaces=1 if full_control else 2 if wp3_archive is not None else 8,binding_sha256=final['binding_sha256'],modes=modes,integrated=expected,
                dispatch_sha256=dispatch_digests,
                static_log_sha256=sha(logs['static']),abstract_log_sha256=sha(logs['abstract']),
                historical_fullstate_restored=False,native_authorized=False,scientific_acceptance=False)


@lru_cache(maxsize=4096)
def _wp2_path(path):
    """Cache only canonical field paths, never values or dispositions."""
    need(len(path)<=2048,'WP2 packet path bound')
    node=ast.parse('root'+path,mode='eval').body
    keys=[]
    while isinstance(node,ast.Subscript):
        key=node.slice
        need(isinstance(key,ast.Constant) and type(key.value) in (str,int),
             'WP2 packet path token')
        keys.append(key.value);node=node.value
    keys.reverse()
    need(isinstance(node,ast.Name) and node.id=='root' and 1<=len(keys)<=12
         and path==''.join('['+repr(k)+']' for k in keys),'WP2 packet path')
    need(keys[0] in ('mode','stage','forwards','integrations','prefix','failed','endpoint','c2_attempts','lane_local')
         and all(type(k) is str or
                 (i==1 and keys[0] in ('prefix','c2_attempts') and 0<=k<10) or
                 (i==3 and keys[0]=='c2_attempts' and keys[2]=='attempts' and 0<=k<5)
                 for i,k in enumerate(keys)),'WP2 packet path inventory')
    return tuple(keys)


class _WP5PacketView:
    """Give the pinned LF0 decoder bytes for JSON and read-only views for leaves."""
    def __init__(self,raw):
        from .fullstate import LEAF_MAGIC
        start=len(LEAF_MAGIC)+8
        self.payload=start+int.from_bytes(raw[len(LEAF_MAGIC):start],'big')
        self.raw=raw
        self.view=memoryview(raw)

    def startswith(self,magic):return self.raw.startswith(magic)
    def __len__(self):return len(self.raw)
    def __getitem__(self,key):
        return (self.view if key.start>=self.payload else self.raw)[key]


class _WP5C2Groups:
    """Non-caching ordered group source; each access reauthenticates the segment."""
    def __init__(self,count,load,stats=None):
        self.count=count;self.load=load;self.stats=stats

    def __len__(self):return self.count

    def __getitem__(self,index):
        if type(index) is not int or not 0<=index<self.count:raise IndexError(index)
        return self.load(index)


def wp5_c2_segment_leaves(raw,context,*,verify_only=False,stream=False):
    """Authenticate an ordered root/segment inventory before restoring any group.

    Legacy C2 packets remain readable. Root binds both stored and logical
    digests; no caller-supplied group count or path may expand the envelope.
    """
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_packet,read_wp5_packet
    from .lf1_r4_candidate import wp5_contract
    from .lf1_r4_diagnostic_binding import canon
    c=wp5_contract(c2_held=True)
    need(type(context) is tuple and len(context)==3 and type(context[1]) is int and
         0<=context[1]<32 and type(context[2]) is dict and type(verify_only) is bool and
         type(stream) is bool and not (stream and verify_only),'WP5 C2 segment reader scope')
    out,tick,receipts=context;out=Path(out)
    need(type(raw) is bytes and 0<len(raw)<=c['packet_cap'],'WP5 C2 root packet cap')
    _,leaves=decode_leaf_packet(np,_WP5PacketView(raw))
    prefix="['c2_segment_index']"
    index={k[len(prefix):]:v for k,v in leaves.items() if k.startswith(prefix)}
    stem='c2_group_%02d_'%tick
    names={k for k in receipts if k.startswith(stem)}
    disk={p.name for p in out.iterdir() if p.name.startswith(stem)}
    if not index:
        need(not names and not disk,'WP5 C2 orphan segment inventory')
        return (leaves,None) if stream else leaves
    need(set(index)=={"['stored_bytes']","['logical_bytes']","['stored_sha256']","['logical_sha256']"} and
         not any(k.startswith("['c2_attempts']") for k in leaves),'WP5 C2 segment root inventory')
    stored,logical,stored_sha,logical_sha=(index["['"+k+"']"] for k in
        ('stored_bytes','logical_bytes','stored_sha256','logical_sha256'))
    n=len(stored) if stored.ndim==1 else 0
    need(1<=n<=c['segment_max_groups'] and stored.dtype==logical.dtype==np.int64 and
         logical.shape==(n,) and stored_sha.dtype==logical_sha.dtype==np.uint8 and
         stored_sha.shape==logical_sha.shape==(n,32) and
         np.all((0<stored)&(stored<=logical)&(logical<=c['segment_group_cap'])) and
         len(raw)+sum(map(int,logical))<=c['segmented_control_cap'],'WP5 C2 segment bounds')
    expected={stem+'%02d.leaf'%i for i in range(n)}
    need(names==expected and disk==expected|{name+'.receipt' for name in expected},
         'WP5 C2 segment file inventory')
    leaves={k:v for k,v in leaves.items() if not k.startswith(prefix)}
    def read_group(i):
        need({k for k in receipts if k.startswith(stem)}==expected and
             {p.name for p in out.iterdir() if p.name.startswith(stem)}==expected|{x+'.receipt' for x in expected},
             'WP5 C2 segment file inventory')
        name=stem+'%02d.leaf'%i
        receipt=dict(bytes=int(stored[i]),sha256=stored_sha[i].tobytes().hex())
        need(receipts[name]==receipt,'WP5 C2 segment receipt binding')
        side=canon(receipt)
        need(read_packet(out/(name+'.receipt'),dict(bytes=len(side),sha256=hashlib.sha256(side).hexdigest()),
                         c['segment_sidecar_cap'])==side,'WP5 C2 segment sidecar')
        if verify_only:
            read_packet(out/name,receipt,c['segment_group_cap'],verify_only=True)
            return {}
        payload=read_wp5_packet(out/name,receipt,c['segment_group_cap'])
        need(len(payload)==int(logical[i]) and hashlib.sha256(payload).digest()==logical_sha[i].tobytes(),
             'WP5 C2 segment logical identity')
        _,group=decode_leaf_packet(np,_WP5PacketView(payload))
        p="['c2_attempts'][%d]"%i
        need(group and all(k.startswith(p+'[') for k in group) and not set(group)&set(leaves),
             'WP5 C2 segment group identity')
        return group
    if stream:return leaves,_WP5C2Groups(n,read_group)
    for i in range(n):leaves.update(read_group(i))
    return leaves


def decode_wp2_packet(raw,*,batch=False,wp5_batch=False,c2_held=False,segment_context=None,stream_c2=False,lane_local=False,lane_local_operations=None):
    """Decode the existing finite LF0 leaf format without JAX or a trusted
    producer template. Empty containers are recovered only at known edges."""
    from .fullstate import decode_leaf_packet
    need(type(batch) is bool and type(wp5_batch) is bool and (not wp5_batch or batch)
         and type(raw) is bytes and 0<len(raw)<=(268435456 if wp5_batch else WP2_PACKET_CAPS[int(batch)]),
         'WP2 packet cap')
    need(segment_context is None or (c2_held and wp5_batch),'WP5 C2 segment context scope')
    need(type(stream_c2) is bool and (not stream_c2 or (c2_held and wp5_batch)),
         'WP5 C2 stream scope')
    streamed=None
    if segment_context is None:
        _,leaves=decode_leaf_packet(np,_WP5PacketView(raw) if wp5_batch else raw)
        need(not any(k.startswith("['c2_segment_index']") for k in leaves),'WP5 C2 segment context required')
    elif stream_c2:leaves,streamed=wp5_c2_segment_leaves(raw,segment_context,stream=True)
    else:leaves=wp5_c2_segment_leaves(raw,segment_context)
    def tree_from_leaves(leaves):
        result={}
        for path,value in leaves.items():
            keys=_wp2_path(path)
            dst=result
            for key in keys[:-1]:
                dst=dst.setdefault(key,{})
                need(type(dst) is dict,'WP2 packet path collision')
            need(keys[-1] not in dst,'WP2 packet duplicate')
            dst[keys[-1]]=value
        return result
    root=tree_from_leaves(leaves)
    need(type(lane_local) is bool and ('lane_local' in root)==lane_local and
         (not lane_local or (c2_held and wp5_batch)),
         'WP5 lane-local packet decoder scope')
    need(lane_local_operations is None or (lane_local and type(lane_local_operations) is dict),
         'WP5 lane-local journal binding scope')
    for key in ('mode','stage','forwards','integrations'):
        x=root.get(key)
        need(isinstance(x,np.ndarray) and x.shape==() and x.dtype==np.int32,'WP2 packet counter')
    prefix=root.get('prefix',{})
    need(type(prefix) is dict and set(prefix)==set(range(len(prefix))) and len(prefix)<=10,
         'WP2 packet prefix sequence')
    root['prefix']=tuple(prefix[i] for i in range(len(prefix)))
    for key in ('failed','endpoint'):
        root.setdefault(key,{})
        need(type(root[key]) is dict,'WP2 packet container')
    need(type(c2_held) is bool and (('c2_attempts' in root) or streamed is not None)==c2_held,
         'WP5 C2 packet scope')
    if c2_held:
        # Normalize the authenticated accepted anchor once; no group retains
        # a rejected observation from another substep.
        for row in root['prefix']:
            if 'physics' in row:row['physics'].setdefault('contact',{})
            row['solver'].setdefault('metadata',{})
        if root['endpoint']:
            root['endpoint'].setdefault('contact',{})
            root['endpoint']['solver'].setdefault('metadata',{})
        prefix_rows=root['prefix']
        def restore_group(j,g,remaining):
            attempts=g.get('attempts',{})
            need(set(g)=={'point','attempts'} and type(attempts) is dict and
                 set(attempts)==set(range(len(attempts))) and 1<=len(attempts)<=5,
                 'WP5 C2 packet attempt sequence')
            rows=[]
            for i in range(len(attempts)):
                a=attempts[i];a.setdefault('gate',{});a.setdefault('observation',{})
                fields={'source','gate','observation','input_warmstart','lane_ids'}
                need(set(a) in (fields,fields|{'geometry'}) and
                     ('geometry' not in a or type(a['geometry']) is dict and bool(a['geometry'])) and
                     isinstance(a['lane_ids'],np.ndarray) and a['lane_ids'].dtype==np.int32 and
                     a['lane_ids'].ndim==1 and 1<=len(a['lane_ids'])<=WP5_SHARD and
                     isinstance(a['input_warmstart'],np.ndarray) and a['input_warmstart'].dtype==np.float64 and
                     a['input_warmstart'].shape[-1:]==(35,) and isinstance(a['source'],np.ndarray) and
                     a['source'].shape==() and a['source'].dtype==np.int32 and int(a['source']) in (0,1)
                     and type(a['gate']) is dict and type(a['observation']) is dict,
                     'WP5 C2 packet attempt inventory')
                if int(a['source'])==1:
                    need(j<len(prefix_rows) and i==len(attempts)-1 and not a['observation'],
                         'WP5 C2 packet accepted source')
                rows.append(a)
            for a in rows:
                obs=a['observation']
                if 'wire' in obs:
                    need(batch and int(a['source'])==0 and j<len(prefix_rows),
                         'WP5 C2 compact anchor scope')
                    obs.setdefault('delta',{})
                    a['observation']=wp5_c2_expand_observation(obs,
                        wp5_c2_accepted_observation(prefix_rows[j]),remaining=remaining)
                elif obs:
                    obs.setdefault('contact',{})
                    obs['solver'].setdefault('metadata',{})
            return dict(point=g['point'],attempts=tuple(rows))
        if streamed is None:
            groups=root['c2_attempts']
            need(type(groups) is dict and set(groups)==set(range(len(groups))) and 1<=len(groups)<=10,
                 'WP5 C2 packet group sequence')
            remaining=[268435456]
            root['c2_attempts']=tuple(restore_group(j,groups[j],remaining) for j in range(len(groups)))
        else:
            # Each logical segment is <=64 MiB; bound additional changed-leaf
            # allocation independently to the same 64 MiB, never to 512 MiB.
            from .lf1_r4_candidate import wp5_contract
            import time,resource
            cap=wp5_contract(c2_held=True)['segment_group_cap']
            stats=dict(groups_loaded=0,group_load_ns=0,max_changed_dense_bytes=0,
                       reader_process_peak_rss_bytes=0,group_allocation_cap_bytes=cap)
            def load(j):
                began=time.monotonic_ns();remaining=[cap]
                group=tree_from_leaves(streamed[j])
                need(set(group)=={'c2_attempts'} and set(group['c2_attempts'])=={j},
                     'WP5 C2 streamed group identity')
                result=restore_group(j,group['c2_attempts'][j],remaining)
                stats['groups_loaded']+=1
                stats['group_load_ns']+=time.monotonic_ns()-began
                stats['max_changed_dense_bytes']=max(stats['max_changed_dense_bytes'],cap-remaining[0])
                # Linux ru_maxrss is process lifetime high-water, not an
                # incremental group allocation or a GPU memory measurement.
                stats['reader_process_peak_rss_bytes']=max(stats['reader_process_peak_rss_bytes'],
                    int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024)
                return result
            root['c2_attempts']=_WP5C2Groups(len(streamed),load,stats)
    if lane_local and int(root['stage'])==0:
        # Independent wire/journal chronology only. This does not establish
        # numerical, physical or learning acceptance. Local attempt IDs are
        # relative to the active pre-state; durable events use original IDs.
        ops=lane_local_operations
        need(type(ops) is dict and ops.get('scope')=='WP5_C2_LANE_LOCAL_M1'
             and ops.get('operation_sequence_complete') is True and ops.get('pending') is None,
             'WP5 lane-local completed journal required')
        life=root['lane_local']
        need(type(life) is dict and set(life)=={'accepted_substeps','terminal_at','step_active','step_integrated'},
             'WP5 lane-local wire inventory')
        n,t,active,integrated=(life[k] for k in
            ('accepted_substeps','terminal_at','step_active','step_integrated'))
        width=ops.get('lanes');groups=root['c2_attempts'];steps=len(groups)
        need(type(width) is int and 1<=width<=WP5_SHARD and 1<=steps<=10
             and n.dtype==t.dtype==np.int32 and n.shape==t.shape==(width,)
             and active.dtype==integrated.dtype==np.bool_ and active.shape==integrated.shape==(steps,width)
             and np.all((t>=-1)&(t<10)) and np.array_equal(n,np.where(t<0,10,t)),
             'WP5 lane-local wire duration schema')
        clock=np.arange(steps)[:,None]
        need(np.array_equal(active,(t[None,:]<0)|(clock<=t[None,:]))
             and np.array_equal(integrated,clock<n[None,:]) and active.any(axis=1).all()
             and np.array_equal(integrated.sum(axis=0),n),
             'WP5 lane-local wire duration chronology')
        # Validate root and journal inventory without loading a streamed group.
        # Actual group operands are verified by the same lazy load used for replay.
        eulers=[];row_index=0
        per_step=ops.get('forwards_per_step');open_step=ops.get('open_step_forwards')
        forward_ids=ops.get('forward_lane_ids')
        need(type(per_step) is list and type(open_step) is int and type(forward_ids) is list,
             'WP5 lane-local packet/journal chronology mismatch')
        counts=per_step+([open_step] if open_step else [])
        need(len(counts)==steps and all(type(k) is int and 1<=k<=5 for k in counts),
             'WP5 lane-local packet/journal chronology mismatch')
        for j in range(steps):
            keep=np.flatnonzero(integrated[j])
            if len(keep):
                need(row_index<len(root['prefix']) and j<len(per_step) and
                     root['prefix'][row_index]['physics']['trace']['ctrl'].shape==(len(keep),29),
                     'WP5 lane-local wire Euler width')
                eulers.append(keep.tolist());row_index+=1
            else:
                need(j==steps-1 and j==len(per_step) and open_step>0,
                     'WP5 lane-local empty Euler must close final step')
        def check_group(j,group):
            ids=np.flatnonzero(active[j]);keep=np.flatnonzero(integrated[j])
            attempts=group['attempts'];previous=None;actual=[]
            need(len(attempts)==counts[j],'WP5 lane-local packet/journal chronology mismatch')
            for k,a in enumerate(attempts):
                local=a['lane_ids']
                need(np.all((local>=0)&(local<len(ids))) and local.tolist()==sorted(set(local.tolist()))
                     and (local.tolist()==list(range(len(ids))) if k==0 else set(local.tolist())<=previous)
                     and a['input_warmstart'].shape==(len(ids),35),
                     'WP5 lane-local wire attempt lane identity')
                previous=set(local.tolist());actual.append(ids[local].tolist())
                accepted=bool(len(keep)==len(ids) and k==len(attempts)-1)
                need(int(a['source'])==int(accepted) and (accepted or bool(a['observation'])),
                     'WP5 lane-local wire attempt source')
            offset=sum(counts[:j])
            need(actual==forward_ids[offset:offset+counts[j]],
                 'WP5 lane-local packet/journal chronology mismatch')
            return group
        all_ids=list(range(width))
        need(int(root['mode'])==1 and not root['failed'] and bool(root['endpoint'])
             and root['endpoint']['trace']['ctrl'].shape==(width,29)
             and row_index==len(root['prefix'])==int(root['integrations'])==ops.get('host_integrations')
             and sum(counts)+1==len(forward_ids)==int(root['forwards'])==ops.get('host_forwards')
             and forward_ids[-1]==all_ids and all(type(ids) is list for ids in forward_ids)
             and ops.get('accepted_substeps')==n.tolist() and ops.get('terminal_at')==t.tolist()
             and ops.get('euler_lane_ids')==eulers and ops.get('forward_lane_ids')==forward_ids
             and ops.get('forwards_per_step')==per_step and ops.get('open_step_forwards')==open_step
             and ops.get('endpoint_lane_ids')==all_ids
             and ops.get('active_lane_ids')==np.flatnonzero(t<0).tolist()
             and ops.get('lane_integrations')==int(n.sum())
             and ops.get('lane_forwards')==sum(map(len,forward_ids)),
             'WP5 lane-local packet/journal chronology mismatch')
        if isinstance(groups,_WP5C2Groups):
            root['c2_attempts']=_WP5C2Groups(len(groups),lambda j:check_group(j,groups[j]),groups.stats)
        else:
            for j,group in enumerate(groups):check_group(j,group)
    elif lane_local:
        need(lane_local_operations is None,'WP5 lane-local STOP cannot bind completed journal')
    return root


_wp5_live=ContextVar('wp5_live_edges',default=None)
_wp5_workers=ContextVar('wp5_cpu_readers',default=None)


def _wp5_attach(buffer,ready=None):
    # Spawned workers share exactly one bounded, parent-owned batch.
    _wp5_workers.set(memoryview(buffer).cast('B').toreadonly())
    # A blocking initializer forces the complete pool to start before any task.
    if ready is not None:ready.wait()


def _wp5_frame_schema(p,contact,q,v,trace,*,end):
    def schema(x):
        if type(x) is dict:return {k:schema(value) for k,value in x.items()}
        return x.shape,x.dtype
    # Only substeps have Euler input/output. Their typed carry is checked separately.
    if not end:
        trace={k:v for k,v in trace.items() if k not in ('pre_qpos','pre_qvel','post_qpos','post_qvel')}
    return tuple(map(schema,(p,contact,q,v,trace)))


def _wp5_shared_select(x,i,buffer):
    if type(x) is dict:return {k:_wp5_shared_select(v,i,buffer) for k,v in x.items()}
    if type(x) is tuple:return tuple(_wp5_shared_select(v,i,buffer) for v in x)
    if type(x) is list:
        offset,shape,dtype=x
        x=np.ndarray(shape,dtype,buffer=buffer,offset=offset)
    return np.asarray(x[i])


def _wp5_shared_prepare(x,width,buffer,offset):
    if type(x) is dict:return {k:_wp5_shared_prepare(v,width,buffer,offset) for k,v in x.items()}
    if type(x) is tuple:return tuple(_wp5_shared_prepare(v,width,buffer,offset) for v in x)
    need(isinstance(x,np.ndarray) and x.ndim>0 and x.shape[0]==width,'WP5 complete batch lane axis')
    if buffer is None:return x
    end=offset[0]+x.nbytes
    need(end<=len(buffer) and x.flags.c_contiguous,'WP5 shared batch bound')
    if x.nbytes:buffer[offset[0]:end]=memoryview(x).cast('B')
    desc=[offset[0],x.shape,x.dtype.str]
    offset[0]=end
    return desc


def _wp5_read_rejected_solvers(indices,record,search_rule):
    buffer=_wp5_workers.get()
    reports=[]
    for k in indices:
        o=_wp5_shared_select(record,k,buffer)
        reports.append(read_wp2_solve(o['solver'],o['mass'],o['trace'],research_cap=12,
            research_wide=True,vectorized=True,search_rule=search_rule))
    return reports


def wp5_c2_rejected_solvers(obs,ids,search_rule,*,pooled=True):
    """Replay all rejected solves in order, sharing the existing bounded pool."""
    need(type(pooled) is bool and search_rule==WP5_R5_SEARCH_RULE,'WP5 C2 rejected reader scope')
    width=len(obs['mass'])
    need(ids and ids==sorted(set(ids)) and all(0<=k<width for k in ids),'WP5 C2 rejected reader IDs')
    record={k:obs[k] for k in ('solver','mass','trace')}
    group=_wp5_workers.get()
    if not pooled or group is None or len(ids)<4:
        return [read_wp2_solve(o['solver'],o['mass'],o['trace'],research_cap=12,
            research_wide=True,vectorized=True,search_rule=search_rule)
            for k in ids for o in [_wp5_shared_select(record,k,None)]]
    pool,buffer,workers,_=group
    selected=_wp5_shared_select(record,ids,None)
    desc=_wp5_shared_prepare(selected,len(ids),buffer,[0])
    stride=(len(ids)+workers-1)//workers
    jobs=[pool.submit(_wp5_read_rejected_solvers,tuple(range(i,min(i+stride,len(ids)))),desc,search_rule)
          for i in range(0,len(ids),stride)]
    from concurrent.futures import wait
    wait(jobs)
    reports=[report for job in jobs for report in job.result()]
    need(len(reports)==len(ids),'WP5 C2 pooled rejected solver coverage')
    return reports


def _wp5_read_lanes(indices,record,start,model,limits,metadata,tick,target,requested,search_rule=None,*,c2_held=False,timed=False):
    """Select ordered lanes locally. Only descriptors cross the process pipe."""
    if timed:
        from time import monotonic_ns,process_time_ns
        began,cpu=monotonic_ns(),process_time_ns()
    buffer=_wp5_workers.get()
    need(indices and tuple(indices)==tuple(range(indices[0],indices[-1]+1)),'WP5 contiguous lanes')
    need(type(c2_held) is bool and (not c2_held or search_rule==WP5_R5_SEARCH_RULE),
         'WP5 C2 pooled replay scope')
    need(target.shape==(len(requested),10,29) if c2_held else target.shape==(len(requested),29),
         'WP5 pooled target shape')
    sl=slice(indices[0],indices[-1]+1)
    def select(x,i):return _wp5_shared_select(x,i,buffer)
    # Map shared offsets once per worker, then take read-only lane views.
    prefix=select(record['prefix'],sl)
    endpoint=select(record['endpoint'],sl)
    physical=[[] for _ in indices]
    if buffer is not None:
        # Keep adaptive solver decisions ordered. Validate budgets over
        # [forward,lane,attempt] before replay and bind each lane below.
        histories=[item['solver']['history'] for item in (*prefix,endpoint)]
        attempts=np.stack([h['attempts'] for h in histories])
        counts=np.stack([h['history']['count'] for h in histories])
        need(attempts.shape==(11,len(indices)) and counts.shape==attempts.shape+(12,)
             and attempts.dtype==counts.dtype==np.int32 and np.all((attempts>=0)&(attempts<=12))
             and np.all((counts>=0)&(counts<=6))
             and not np.any((np.arange(12)>=attempts[...,None]) & (counts!=0)),
             'WP5 multi-lane adaptive history')
        trials=counts.sum(axis=2)
        frame_schema=None
        for item in (*prefix,None):
            end=item is None
            p=endpoint if end else item['physics']
            t=p['trace']
            q,v=(p['qpos'],p['qvel']) if end else (t['pre_qpos'],t['pre_qvel'])
            schema=_wp5_frame_schema(p['physical'],p['contact'],q,v,t,end=end)
            if frame_schema is None:frame_schema=schema
            need(frame_schema==schema,'WP5 physical frame inventory or dtype')
            if not end:
                check=read_one_step_viability(model,requested[sl],t['ctrl'],q[:,7:],v[:,6:],
                    t['qacc'][:,6:],None,research_carry='M1',research_batch=True,
                    post=dict(wide_q=p['wide_post_qpos'][:,7:],wide_v=p['wide_post_qvel'][:,6:],
                              carry_q=t['post_qpos'][:,7:],carry_v=t['post_qvel'][:,6:]))
                need(check['conditional_step_accepted'],'WP5 independent multi-lane viability')
            samples=read_wp2_physical(p['physical'],p['contact'],q,v,t,model,limits,metadata['layout'])
            need(len(samples)==len(indices),'WP5 physical lane inventory')
            for dest,sample in zip(physical,samples):dest.append(sample)
    results=[]
    for j,i in enumerate(indices):
        lane=dict(record,prefix=select(prefix,j),endpoint=select(endpoint,j))
        result=read_wp2_control(lane,None,i,tick,{k:np.asarray(v[i]) for k,v in start.items()},
            model,limits,metadata,research_carry='M1',research_cap=12,horizon=10,
            candidate_target=target[i],full_control=True,dynamic_requested=requested[i],
            adaptive=search_rule is None,wp5_batch_lane=True,search_rule=search_rule,
            **(dict(c2_held=True) if c2_held else {}))
        if buffer is not None:
            solves=result['solver_reports']
            need(len(solves)==11 and all(solve['measurement_valid'] and
                 solve['attempts']==len(solve['searches'])==attempts[f,j] and
                 solve['positive_trials']==trials[f,j] for f,solve in enumerate(solves)),
                 'WP5 multi-lane adaptive binding')
            samples=physical[j]
            need(len(samples)==11 and not result['physical_reconstruction_evaluated'],
                 'WP5 independent physical group coverage')
            result.update(physical_reports=samples,physical_reconstruction_evaluated=True,
                physical_reconstruction_samples=len(samples),physical_range_reference_precision='TYPED_R15_DEVICE_BOUNDS',
                physical_reconstruction_max=max(x['force_error_max'] for x in samples))
        results.append(result)
    if timed:return results,dict(start_ns=began,end_ns=monotonic_ns(),cpu_ns=process_time_ns()-cpu)
    return results


@contextmanager
def wp5_reader_group(*,live=False,timing=None):
    """One bounded group per audit. Charge pool startup once, not per edge."""
    import multiprocessing as mp,os,time
    from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
    from .lf1_r4_candidate import wp5_contract,wp5_reader_environment
    need(type(live) is bool and _wp5_workers.get() is None and
         (timing is None or type(timing) is dict and not timing),'WP5 nested reader group or timing')
    contract=wp5_contract()
    cap=contract['reader_workers']
    need(contract['evidence_writers']==contract['max_pending_packets']==1,'WP5 writer bound')
    ctx=mp.get_context('spawn')
    wp5_reader_environment(os.environ)
    start=time.monotonic_ns()
    buffer=ctx.RawArray('B',contract['shared_reader_bytes'])
    ready=ctx.Barrier(cap,timeout=60)
    with ProcessPoolExecutor(max_workers=cap,mp_context=ctx,initializer=_wp5_attach,initargs=(buffer,ready)) as pool, \
            ThreadPoolExecutor(max_workers=contract['evidence_writers'],thread_name_prefix='wp5-evidence') as writer:
        # Lazy spawn otherwise charges worker startup to the first edge.
        jobs=[pool.submit(os.getpid) for _ in range(cap)]
        for job in jobs:job.result(timeout=60)
        if timing is not None:timing.update(startup_ns=time.monotonic_ns()-start,workers=cap)
        token=_wp5_workers.set((pool,memoryview(buffer).cast('B'),cap,writer))
        # Private to this synchronous audit. No serialized PASS input or
        # reuse by the independent post-transaction reader.
        ledger=dict(pending=None,writing=None,writer=writer,edges={},cap=contract['control_batches']) if live else None
        scope=_wp5_live.set(ledger)
        try:
            yield pool
            need(ledger is None or (ledger['writing'] is None and ledger['pending'] is None),
                 'WP5 unfinished live edge')
        finally:
            _wp5_live.reset(scope)
            _wp5_workers.reset(token)
            if ledger is not None and ledger['writing'] is not None:
                # Failure before reconciliation must still retain the attempted packet.
                _,sink,_,future=ledger.pop('writing')
                sink.failed=True
                future.result()
        closing=time.monotonic_ns()
    if timing is not None:timing['shutdown_ns']=time.monotonic_ns()-closing


def reconcile_wp2_packet(raw,operations,inputs,limits,metadata,control_index,*,horizon=10,candidate_target=None,full_control=False,wp4_dynamic=None,adaptive=False,wp5_batch=False,decoded_out=None,search_rule=None,c2_held=False,segment_context=None,geometry_reference=None,interior_projection=False,coupled_projection=False,timing=None,closing_gap_steps=None,point_joint_braking=False,joint_reserve=0.,first_braking_target=None,multi_joint_braking=False,classify_partial_stop=False,lane_local_initial_target=None):
    """Independent packet/journal replay on archived or explicit dynamic starts.
    Dynamic per-packet acceptance is conditional on supplied inputs; the
    ordered prefix reader binds qpos/qvel continuity, not fullstate or learning.
    Diagnostic acceptance is separate from global science and authorization."""
    if timing is not None:
        from time import monotonic_ns
        need(type(timing) is dict and not timing and wp5_batch and adaptive and not c2_held,
             'WP5 retained reconciliation timing scope')
        began=monotonic_ns()
    dynamic=wp4_dynamic is not None
    lane_local=lane_local_initial_target is not None
    need(not lane_local or (c2_held and wp5_batch and dynamic and full_control and
         geometry_reference is not None and not classify_partial_stop and
         (not point_joint_braking or (coupled_projection and closing_gap_steps==11)) and
         (first_braking_target is None or point_joint_braking)),
         'WP5 held lane-local reconciliation scope')
    need(geometry_reference is None or (c2_held and callable(geometry_reference)),
         'WP5 C2 independent geometry scope')
    need(type(c2_held) is bool and (not c2_held or
         (wp5_batch and dynamic and full_control and search_rule==WP5_R5_SEARCH_RULE)),
         'WP5 C2 independent batch scope')
    need(search_rule is None or (search_rule==WP5_R5_SEARCH_RULE and wp5_batch and
         dynamic and adaptive is False),'WP5 R5 independent batch scope')
    need(type(wp5_batch) is bool and (not wp5_batch or (dynamic and (adaptive or search_rule is not None))), 'WP5 independent batch scope')
    need(type(adaptive) is bool and (not adaptive or dynamic),'WP4 adaptive reconcile scope')
    need(not dynamic or (full_control and type(wp4_dynamic) is dict and
         set(wp4_dynamic)=={'start','action','requested','proposal'} and candidate_target is None and
         operations.get('scope')==('WP5_C2_LANE_LOCAL_M1' if lane_local else 'WP5_C2_HELD_M1' if c2_held else
             ('WP5_FRESH_BATCH_M1' if wp5_batch else 'WP4_DYNAMIC_M1'))),'WP4 dynamic reconcile scope')
    need(dynamic or 'scope' not in operations,'WP2/WP3 historical journal scope')
    if dynamic:
        start=wp4_dynamic['start']
        need(type(start) is dict and set(start)=={'qpos','qvel'}|({'qacc_warmstart'} if c2_held else set()),
             'WP4 dynamic start inventory')
        target_review=read_wp4_target(np,inputs['model'],wp4_dynamic['action'],wp4_dynamic['requested'],
            start['qpos'],start['qvel'],wp4_dynamic['proposal'],limits,research_batch=wp5_batch)
        need(target_review['measurement_valid'] is True,'WP4 target replay')
        candidate_target=wp4_dynamic['proposal']['applied']
        if control_index==0 and not wp5_batch:
            for k in ('qpos','qvel'):
                need(start[k].tobytes()==inputs['candidates'][4]['.'+k].astype(np.float32).tobytes(),
                     'WP4 initial archived start identity '+k)
        dynamic_scope=dict(scope='WP5_C2_LANE_LOCAL_M1' if lane_local else 'WP5_C2_HELD_M1' if c2_held else
            ('WP5_FRESH_BATCH_M1' if wp5_batch else 'WP4_DYNAMIC_M1'),target_review=target_review,
            archive_initial_qpos_qvel_bound=control_index==0 and not wp5_batch,
            raw_start_qpos_sha256=hashlib.sha256(start['qpos'].tobytes()).hexdigest(),
            raw_start_qvel_sha256=hashlib.sha256(start['qvel'].tobytes()).hexdigest(),
            current_start_source_bound=False,learning_provenance_verified=False)
    need(type(full_control) is bool and (not full_control or (horizon==10 and (0<=control_index<(32 if wp5_batch else 2) if dynamic else control_index==0))),
         'WP3/WP4 full-control reconcile scope')
    need(type(horizon) is int and horizon in (1,10) and (candidate_target is not None)==(horizon==1 or full_control),'WP2/WP3 reconcile scope')
    one=horizon==1
    need(type(control_index) is int and 0<=control_index<(32 if wp5_batch else 2 if dynamic else 1 if full_control else 2 if one else 8),'WP2 control index')
    if timing is not None:decoding=monotonic_ns()
    need(type(classify_partial_stop) is bool and (not classify_partial_stop or
         (wp5_batch and c2_held and full_control and coupled_projection and geometry_reference is not None)),
         'WP5 partial STOP classification scope')
    record=decode_wp2_packet(raw,batch=wp5_batch or (not one and control_index%4==3),wp5_batch=wp5_batch,
        **(dict(c2_held=True,segment_context=segment_context,stream_c2=True,
                lane_local=lane_local,lane_local_operations=operations if lane_local and
                    operations.get('operation_sequence_complete') is True else None) if c2_held else {}))
    if timing is not None:timing.update(target_setup_ns=decoding-began,packet_decode_ns=monotonic_ns()-decoding)
    if decoded_out is not None:
        need(wp5_batch and type(decoded_out) is dict and not decoded_out,'WP5 decoder output')
        # Consumers bind accepted Data/learner transport only. Never cache
        # the lazy reader or rejected arrays in the live acceptance ledger.
        decoded_out.update({k:v for k,v in record.items() if k!='c2_attempts'} if c2_held else record)
    mode='M1' if wp5_batch or control_index<(1 if one else 4) else 'M2'
    lanes=(4,) if one or full_control else (4,5,7) if control_index%4==3 else ((4,5,7)[control_index%4],)
    if wp5_batch:
        lanes=tuple(range(start['qpos'].shape[0]))
        need(1<=len(lanes)<=WP5_SHARD,'WP5 batch lane count')
    need(operations['control_index']==control_index and operations['lanes']==len(lanes)
         and operations['pending'] is None and operations['host_forwards']==int(record['forwards'])
         and operations['host_integrations']==int(record['integrations']),'WP2 packet operation reconciliation')
    dtype=np.float32 if mode=='M1' else np.float64
    starts=[] if dynamic else [{k:inputs['candidates'][lane]['.'+k].astype(dtype) for k in ('qpos','qvel')} for lane in lanes]
    batch=wp5_batch or len(lanes)==3
    if not dynamic:start={k:np.stack([s[k] for s in starts]) for k in starts[0]} if batch else starts[0]
    reports=[];c2_review=None
    if c2_held:
        need(type(coupled_projection) is bool and
             (not coupled_projection or (geometry_reference is not None and not interior_projection)),
             'WP5 C2 packet coupled scope')
        need(closing_gap_steps is None or
             (coupled_projection and type(closing_gap_steps) is int and closing_gap_steps in (6,11)),
             'WP5 C2 packet closing-gap proposal scope')
        need(type(point_joint_braking) is bool and (not point_joint_braking or closing_gap_steps==11),
             'WP5 C2 packet early joint proposal scope')
        proposal_mode=dict(force_only_first=closing_gap_steps is not None,
                           recover_closing_gap=closing_gap_steps is not None,
                           closing_gap_steps=closing_gap_steps,joint_reserve=joint_reserve)
        stage=int(record['stage']);n=len(record['prefix']);groups=record['c2_attempts']
        need(int(record['mode'])==1 and stage in range(9) and
             bool(record['failed'])==(stage!=0) and bool(record['endpoint'])==(stage==0),
             'WP5 C2 packet disposition')
        if lane_local and stage:
            # Retain the original STOP, never classify incomplete physics as a terminal.
            return dict(mode=mode,lanes=list(lanes),stage=stage,accepted_control=False,
                operation_complete=False,whole_batch_stop_retained=True,
                independent_stop_cause_verified=False,reports=[],scientific_acceptance=False,
                runtime_authorized=False,**dynamic_scope)
        if stage==7 and classify_partial_stop:
            # Use the same C2 chronology for accepted and rejected solves;
            # do not infer a valid prefix from an operation counter.
            frozen=np.asarray(inputs['identity']['model_copy']['options']['tolerance'],np.float32)
            need(frozen.shape==() and np.isfinite(frozen) and frozen>0,'WP5 C2 frozen model tolerance')
            stop=read_c2_held_capture(inputs['model'],wp4_dynamic['requested'],start,record,
                operations=operations,physical_context=dict(limits=limits,metadata=metadata,
                    search_rule=search_rule,tolerance=frozen),initial_proposal=wp4_dynamic['proposal'],
                geometry_reference=geometry_reference,coupled_projection=coupled_projection,
                point_joint_braking=point_joint_braking,multi_joint_braking=multi_joint_braking,
                first_braking_target=first_braking_target,partial_stop=True,**proposal_mode)
            prefix_reports=[]
            targets=stop['applied_targets']
            for i in lanes:
                lane_record={k:record[k] for k in ('mode','stage','forwards','integrations')}
                lane_record.update(prefix=_wp5_shared_select(record['prefix'],i,None),
                    failed=_wp5_shared_select(record['failed'],i,None),endpoint={})
                prefix_reports.append(read_wp2_control(lane_record,None,i,control_index,
                    {k:np.asarray(v[i]) for k,v in start.items()},inputs['model'],limits,metadata,
                    research_carry='M1',research_cap=12,horizon=horizon,
                    candidate_target=targets[:,i],full_control=True,dynamic_requested=wp4_dynamic['requested'][i],
                    wp5_batch_lane=True,search_rule=search_rule,c2_held=True,partial_prefix=True))
            solves=stop['rejected_solver_reports'];physics=stop['rejected_physical_reports']
            healthy=all(x['measurement_valid'] and x['decision_agreement'] and
                x['frozen_gradient_comparison'] and x['frozen_returned_balance_comparison'] and
                all(y<=limits['force_abs'] for y in x['boundary_residual_max'].values()) for x in solves)
            healthy=healthy and all(x['contact_measurement_valid'] is True and
                x['range_error_max']<=limits['range_abs'] and x['force_error_max']<=limits['force_abs'] and
                x['strict_contact_screen'] is True and all(y==0 for y in x['range_excess_max'].values()) for x in physics)
            prefix_ok=all(r['prefix_independent_full_replay_verified'] for r in prefix_reports)
            all_solves=solves+[x for r in prefix_reports for x in r['solver_reports']]
            need(len(all_solves)==operations['lane_forwards'] and
                 sum(x['attempts'] for x in all_solves)==operations['solver_attempts'] and
                 sum(x['positive_trials'] for x in all_solves)==operations['positive_trials'],
                 'WP5 C2 partial STOP independent solve inventory')
            if isinstance(groups,_WP5C2Groups):
                need(groups.stats['groups_loaded']==len(groups),'WP5 C2 STOP streaming coverage')
            failed=stop['rejected_lanes']
            partial=dict(accepted_prefix_steps=n,elapsed_seconds=n*float(np.float32(.002)),
                joint_force_rejected_lanes=stop['joint_force_rejected_lanes'],
                geometry_rejected_lanes=stop['geometry_rejected_lanes'],
                candidate_policy_failure_lanes=failed if healthy and prefix_ok else [],
                other_lanes=[i for i in lanes if i not in failed],
                final_solve_and_instantaneous_physics_verified=bool(healthy),
                prefix_independent_full_replay_verified=bool(prefix_ok),
                rejected_euler_integrated=False,learning_rows_admitted=0,lane_local_runtime_authorized=False)
            return dict(mode=mode,lanes=list(lanes),stage=stage,accepted_control=False,
                operation_complete=False,whole_batch_stop_retained=True,independent_stop_cause_verified=bool(healthy and prefix_ok),
                stop_operation_counts_verified=True,reports=[],scientific_acceptance=False,
                partial_stop_disposition=partial,
                correction_lane_forwards=operations['lane_forwards']-len(lanes)*(n+1),
                **(dict(c2_streaming=dict(groups.stats)) if isinstance(groups,_WP5C2Groups) else {}),
                runtime_authorized=False,**dynamic_scope)
        # Actual operation count binding is separate from successful control
        # acceptance. Preserve STOP packets with the final raw failure.
        if stage:
            endpoint_stop=stage in (3,6)
            ni=n+int(stage in (2,5,8))
            need(len(groups)==(10 if endpoint_stop else n+1) and
                 int(record['integrations'])==ni and
                 (n==10 if endpoint_stop else n<10),
                 'WP5 C2 STOP chronology')
            # A failed final solve can lack a finite observation; its history
            # is available in the original unsigned failure payload.
            observed=[];ids_by_forward=[];step_forwards=[];geometry_checks=0;last_geometry_risk=[]
            from .lf1_r4_candidate import wp5_c2_geometry_viability
            for j in range(len(groups)):
                g=groups[j];step_forwards.append(len(g['attempts']))
                for i,a in enumerate(g['attempts']):
                    accepted=int(a['source'])==1
                    need(accepted==(j<n and i==len(g['attempts'])-1),
                         'WP5 C2 STOP accepted source')
                    if accepted:h=record['prefix'][j]['solver']['history']
                    elif a['observation']:h=a['observation']['solver']['history']
                    else:
                        need(j==n and i==len(g['attempts'])-1 and stage in (1,4),
                             'WP5 C2 missing STOP solve history')
                        h=dict(attempts=record['failed']["['solver']['history']['attempts']|<i4"],
                            history=dict(count=record['failed']["['solver']['history']['history']['count']|<i4"]))
                    if geometry_reference is not None and a['gate']:
                        need('geometry' in a,'WP5 C2 STOP geometry witness missing')
                        ob=wp5_c2_accepted_observation(record['prefix'][j]) if accepted else a['observation']
                        if point_joint_braking and i==0:
                            p=g['point']
                            expected=(p['applied'] if first_braking_target is None else first_braking_target) if j==0 else read_wp5_c2_braking_point(
                                inputs['model'],ob['qpos'][...,7:],ob['qvel'][...,6:],p,
                                wp5_c2_accepted_observation(record['prefix'][j-1]),multi_joint=multi_joint_braking)
                            need(expected.tobytes()==ob['trace']['ctrl'].tobytes(),
                                 'WP5 C2 STOP first solved target')
                        if coupled_projection:
                            got=read_wp5_c2_coupled_geometry(inputs['model'],geometry_reference,ob,a['gate'],**proposal_mode)
                        else:
                            got=wp5_c2_geometry_viability(np,inputs['model'],geometry_reference,
                                ob['qpos'],ob['qvel'],ob['trace']['qacc'],ob['mass'],ob['trace']['ctrl'],a['gate'])
                        want=a['geometry']
                        need(set(got)==set(want) and all(got[k].shape==want[k].shape and
                             got[k].dtype==want[k].dtype and got[k].tobytes()==want[k].tobytes() for k in got),
                             'WP5 C2 STOP independent geometry proposal identity')
                        geometry_checks+=1;last_geometry_risk=np.flatnonzero(~got['lane_feasible']).tolist()
                        del ob,got,want
                    ids=a['lane_ids'].tolist()
                    need(ids==sorted(set(ids)) and all(0<=k<len(lanes) for k in ids),'WP5 C2 STOP lane IDs')
                    ids_by_forward.append(ids)
                    observed.append(dict(attempts=int(np.sum(h['attempts'][ids])),positive_trials=int(np.sum(h['history']['count'][ids]))))
                del g,a,h
            need(int(record['forwards'])==sum(step_forwards)+int(endpoint_stop),'WP5 C2 STOP forward count')
            if isinstance(groups,_WP5C2Groups):
                need(groups.stats['groups_loaded']==len(groups),'WP5 C2 STOP streaming coverage')
            if endpoint_stop:
                ids_by_forward.append(list(lanes))
                h=record['failed'];observed.append(dict(
                    attempts=int(np.sum(h["['solver']['history']['attempts']|<i4"])),
                    positive_trials=int(np.sum(h["['solver']['history']['history']['count']|<i4"]))))
            need(observed==operations['forward_counts'] and ids_by_forward==operations['forward_lane_ids'] and
                 sum(map(len,ids_by_forward))==operations['lane_forwards'] and
                 sum(x['attempts'] for x in observed)==operations['solver_attempts'] and
                 sum(x['positive_trials'] for x in observed)==operations['positive_trials'] and
                 operations['forwards_per_step']==step_forwards[:ni] and
                 operations['open_step_forwards']==(1 if endpoint_stop else 0 if ni>n else step_forwards[-1]),
                 'WP5 C2 STOP journal count binding')
            return dict(mode=mode,lanes=list(lanes),stage=stage,accepted_control=False,
                operation_complete=False,whole_batch_stop_retained=True,independent_stop_cause_verified=False,
                stop_operation_counts_verified=True,reports=[],scientific_acceptance=False,
                correction_lane_forwards=operations['lane_forwards']-len(lanes)*(len(step_forwards)+int(endpoint_stop)),
                **({'geometry_attempts_verified':geometry_checks,'last_geometry_risk_lanes':last_geometry_risk}
                   if geometry_reference is not None else {}),
                **(dict(c2_streaming=dict(groups.stats)) if isinstance(groups,_WP5C2Groups) else {}),
                runtime_authorized=False,**dynamic_scope)
        frozen=np.asarray(inputs['identity']['model_copy']['options']['tolerance'],np.float32)
        need(frozen.shape==() and np.isfinite(frozen) and frozen>0,'WP5 C2 frozen model tolerance')
        replay_start=start
        if lane_local:
            need(isinstance(lane_local_initial_target,np.ndarray) and
                 lane_local_initial_target.shape==(len(lanes),29) and
                 lane_local_initial_target.dtype==np.float32 and np.isfinite(lane_local_initial_target).all(),
                 'WP5 lane-local initial target schema')
            replay_start=dict(start,ctrl=lane_local_initial_target)
        c2_review=read_c2_held_capture(inputs['model'],wp4_dynamic['requested'],replay_start,record,
            operations=operations,physical_context=dict(limits=limits,metadata=metadata,
                search_rule=search_rule,tolerance=frozen),initial_proposal=wp4_dynamic['proposal'],
                interior_projection=interior_projection,coupled_projection=coupled_projection,
                point_joint_braking=point_joint_braking,multi_joint_braking=multi_joint_braking,
                first_braking_target=first_braking_target,lane_local=lane_local,
                **proposal_mode,
                    **({'geometry_reference':geometry_reference} if geometry_reference is not None else {}))
        if isinstance(groups,_WP5C2Groups):
            need(c2_review['streaming']['groups_loaded']==len(groups) and (lane_local or len(groups)==10),
                 'WP5 C2 streaming full-control coverage')
        # Only the accepted ten integrations and endpoint enter the shared
        # reader pool. The rejected solves above retain their separate replay.
        candidate_target=np.moveaxis(c2_review['applied_targets'],0,1)
        if lane_local:
            need(c2_review['independent_solver_replay_verified'] is True and
                 c2_review['independent_physical_replay_verified'] is True,
                 'WP5 lane-local independent replay required')
            reports=c2_review['lane_reports']
    if wp5_batch and not lane_local:
        # Every numeric lane leaf is selected explicitly. Counters are host
        # call counts, not lane counts. STOP is retained as a whole batch;
        # never replay only the first lane or assert its causal attribution.
        stage=int(record['stage']);n=len(record['prefix'])
        if not c2_held:
            need(int(record['mode'])==1,'WP5 batch M1 mode')
            if stage!=0:
                need(any(k.startswith("['data'].") for k in record['failed']) and
                     any(k.startswith("['solver']") for k in record['failed']),
                     'WP5 STOP full failure payload required')
            expected={0:(11,10,10),1:(n+1,n,n),2:(n+1,n+1,n),
                      3:(11,10,10),4:(n+1,n,n),5:(n+1,n+1,n),
                      6:(11,10,10),7:(n+1,n,n),8:(n+1,n+1,n)}
            need(stage in expected and (int(record['forwards']),int(record['integrations']),n)==expected[stage]
                 and (stage not in (1,2,4,5,7,8) or n<10)
                 and bool(record['failed'])==(stage!=0) and bool(record['endpoint'])==(stage==0),
                 'WP5 batch packet chronology')
        group=_wp5_workers.get()
        if timing is not None:
            need(group is not None and stage==0,'WP5 retained pooled timing scope')
            preparing=monotonic_ns()
        offset=[0]
        def prepare(x):
            return _wp5_shared_prepare(x,len(lanes),None if group is None or stage!=0 else group[1],offset)
        # Strip C2-specific attempt groups from the accepted lane packet;
        # each is already replayed above, and the common reader has an exact
        # six-field inventory. No duplicate dense copy of rejected solves.
        lane_base={k:record[k] for k in ('mode','stage','forwards','integrations')} if c2_held else record
        batch_record=dict(lane_base,prefix=prepare(record['prefix']),endpoint=prepare(record['endpoint']),
                          failed=prepare(record['failed']))
        if stage==0:
            args=(batch_record,start,inputs['model'],limits,metadata,control_index,
                  candidate_target,wp4_dynamic['requested'],search_rule)
            options=dict(c2_held=True) if c2_held else {}
            if group is None:reports=_wp5_read_lanes(lanes,*args,**options)
            else:
                pool,_,workers,_=group
                width=(len(lanes)+workers-1)//workers
                if timing is not None:
                    submitted=monotonic_ns()
                    timing['share_ns']=submitted-preparing
                    options['timed']=True
                jobs=[pool.submit(_wp5_read_lanes,lanes[i:i+width],*args,**options)
                      for i in range(0,len(lanes),width)]
                if timing is not None:waiting=monotonic_ns()
                # Drain even on a failed lane before any buffer reuse.
                from concurrent.futures import wait
                wait(jobs)
                if timing is not None:
                    draining=monotonic_ns()
                    measures=[]
                    for job in jobs:
                        lanes_report,measure=job.result()
                        reports.extend(lanes_report);measures.append(measure)
                    first=min(x['start_ns'] for x in measures)
                    last=max(x['end_ns'] for x in measures)
                    timing.update(submit_ns=waiting-submitted,wait_ns=draining-waiting,
                        drain_ns=monotonic_ns()-draining,first_worker_delay_ns=first-submitted,
                        worker_span_ns=last-first,worker_cpu_ns=sum(x['cpu_ns'] for x in measures),
                        max_worker_wall_ns=max(x['end_ns']-x['start_ns'] for x in measures),jobs=len(measures))
                else:
                    for job in jobs:reports.extend(job.result())
        elif stage==7 and search_rule is not None:
            # Reuse scalar independent STOP arithmetic on every lane, not
            # just the first. Shared batch STOP remains noncommittable even
            # for lanes whose individual candidate was viable.
            def select(x,i):
                if type(x) is dict:return {k:select(v,i) for k,v in x.items()}
                if type(x) is tuple:return tuple(select(v,i) for v in x)
                need(isinstance(x,np.ndarray) and x.shape[:1]==(len(lanes),),'WP5 STOP lane axis')
                return np.asarray(x[i])
            for i,lane in enumerate(lanes):
                lane_record=dict(record,prefix=select(record['prefix'],i),
                    failed=select(record['failed'],i))
                reports.append(read_wp2_control(lane_record,None,lane,control_index,
                    select(start,i),inputs['model'],limits,metadata,research_carry='M1',
                    research_cap=12,horizon=horizon,candidate_target=candidate_target[i],
                    full_control=True,dynamic_requested=wp4_dynamic['requested'][i],
                    wp5_batch_lane=True,search_rule=search_rule))
    for i,lane in enumerate(() if wp5_batch else lanes if int(record['stage'])==0 else lanes[:1]):
        if dynamic:
            reports.append(read_wp2_control(record,None,lane,control_index,start,inputs['model'],limits,metadata,
                research_carry='M1',research_cap=12,horizon=horizon,candidate_target=candidate_target,
                full_control=True,dynamic_requested=wp4_dynamic['requested'],adaptive=adaptive))
        else:
            rows=[row for row in inputs['selected_rows'] if (row['lane'],row['index'])==(lane,0)]
            need(len(rows)==1,'WP2 archived row inventory')
            reports.append(read_wp2_control(record,rows[0],lane,0,start,inputs['model'],limits,metadata,
                          research_carry=mode,research_cap=12,research_lane=i if batch else None,horizon=horizon,candidate_target=candidate_target,full_control=full_control))
    # The tolerance is an immutable device model option, not a parameter
    # that a packet is allowed to choose to satisfy its own gradient gate.
    frozen=np.asarray(inputs['identity']['model_copy']['options']['tolerance'],np.float32)
    need(frozen.shape==() and np.isfinite(frozen) and frozen>0,'WP2 frozen model solver tolerance')
    def tolerance(x):
        need(isinstance(x,np.ndarray) and x.dtype==np.float32 and
             x.shape==((len(lanes),) if batch else ()) and np.all(x==frozen),
             'WP2 packet frozen solver tolerance')
    # Check each forward against its durable END; totals alone can hide
    # swapped solve receipts. Failed packets carry the last solver bits.
    if c2_held:
        # read_c2_held_capture already authenticated each forward's
        # tolerance, per-END counts and lane IDs in the sole streamed pass.
        need(c2_review['held_operation_counts_verified'] is True,'WP5 C2 streamed accounting')
        counts=operations['forward_counts']
    else:
        counts=[];frames=[(item,None) for item in record['prefix']]
        for item,ids in frames:
            tolerance(item['solver']['exit']['tolerance'])
            h=item['solver']['history']
            a,b=h['attempts'],h['history']['count']
            counts.append(dict(attempts=int(np.sum(a if ids is None else a[ids])),positive_trials=int(np.sum(b if ids is None else b[ids]))))
        if int(record['stage'])==0:
            tolerance(record['endpoint']['solver']['exit']['tolerance'])
            h=record['endpoint']['solver']['history']
            counts.append(dict(attempts=int(np.sum(h['attempts'])),positive_trials=int(np.sum(h['history']['count']))))
        else:
            failed=record['failed']
            tol=failed["['solver']['exit']['tolerance']|<f4"]
            need(tol.dtype==np.uint32,'WP2 failed tolerance bits')
            tolerance(tol.view(np.float32))
            x=failed["['solver']['history']['attempts']|<i4"]
            y=failed["['solver']['history']['history']['count']|<i4"]
            need(x.dtype==y.dtype==np.int32,'WP2 failed operation count dtype')
            counts.append(dict(attempts=int(np.sum(x)),positive_trials=int(np.sum(y))))
        need(counts==operations['forward_counts'],'WP2 per-forward operation count identity')
    if wp5_batch:
        need(sum(x['attempts'] for x in counts)==operations['solver_attempts'] and
             sum(x['positive_trials'] for x in counts)==operations['positive_trials'] and
             all(0<=x['attempts']<=12*len(lanes) and 0<=x['positive_trials']<=6*x['attempts']
                 for x in counts),'WP5 batch solver accounting')
    if int(record['stage'])!=0:
        result=dict(mode=mode,lanes=list(lanes),accepted_control=False,operation_complete=False,
                    stage=int(record['stage']),reports=reports,scientific_acceptance=False,
                    runtime_authorized=False)
        if dynamic:result.update(dynamic_scope)
        if wp5_batch:
            result.update(whole_batch_stop_retained=True,independent_stop_cause_verified=False)
            if int(record['stage'])==7 and search_rule is not None:
                checked=[r.get('failed_viability_detail') for r in reports]
                complete=len(checked)==len(lanes) and all(type(x) is list for x in checked)
                if complete:
                    complete=all(r.get('failed_target_identity') is True and
                        r.get('prefix_raw_carry_lineage_verified') is True and
                        r.get('independent_physical_stop_replayed') is bool(x)
                        for r,x in zip(reports,checked))
                result.update(viability_lane_details=checked,
                    independent_stop_cause_verified=bool(complete and any(checked)),
                    viable_lanes=sum(x==[] for x in checked),
                    violated_lanes=sum(bool(x) for x in checked),
                    unknown_lanes=sum(x is None for x in checked))
        return result
    need(operations['operation_sequence_complete'] is True,'WP2 complete operation sequence')
    solves=[s for report in reports for s in report['solver_reports']]
    if c2_held:solves.extend(c2_review['rejected_solver_reports'])
    need(len(solves)==(operations['lane_forwards'] if c2_held else (horizon+1)*len(lanes)) and
         all(s.get('measurement_valid') is True for s in solves),
         'WP2 valid solve inventory')
    need(sum(s['attempts'] for s in solves)==operations['solver_attempts']
         and sum(s['positive_trials'] for s in solves)==operations['positive_trials'],
         'WP2 packet solver operation counts')
    accepted=True
    for i,report in enumerate(reports):
        accepted=accepted and all(report[k] is True for k in ('measurement_valid','decision_agreement',
            'frozen_gradient_comparison','frozen_returned_balance_comparison','physical_reconstruction_evaluated'))
        if full_control:
            accepted=accepted and all(report[k] is True for k in ('raw_carry_lineage_verified',
                'canonical_forward_relation_verified','canonical_endpoint_relation_verified'))
        else:
            accepted=accepted and report['forward_state_identity'] is True and report['endpoint_state_identity'] is True
        count=c2_review['accepted_substeps'][i] if lane_local else horizon
        accepted=accepted and report['physical_reconstruction_samples']==count+1 and report['post_euler_joint_excess_max']==0
        accepted=accepted and all(report[k]<=limits['euler_abs'] for k in ('velocity_rounding_residual_max',
            'translational_joint_rounding_residual_max','quaternion_rounding_residual_max'))
        # Proposed reuse of the existing quaternion norm bound for every
        # integration (not a new tolerance or a relaxation of reset gates).
        accepted=accepted and report['quaternion_norm_error_max']<=limits['reset_quat_error']
        if full_control and report['endpoint_normalized']:
            accepted=accepted and report['endpoint_view_difference']['qvel']==0 and report['canonical_endpoint_relation_verified'] is True
        else:
            accepted=accepted and all(v==0 for v in report['endpoint_view_difference'].values())
        accepted=accepted and all(p['contact_measurement_valid'] is True and p['range_error_max']<=limits['range_abs'] and p['force_error_max']<=limits['force_abs']
            and p['strict_contact_screen'] is True and all(v==0 for v in p['range_excess_max'].values()) for p in report['physical_reports'])
        accepted=accepted and all(all(v<=limits['force_abs'] for v in s['boundary_residual_max'].values())
                                  for s in report['solver_reports'])
    if c2_held:
        accepted=accepted and all(s['measurement_valid'] and s['decision_agreement'] and
             s['frozen_gradient_comparison'] and s['frozen_returned_balance_comparison'] and
             all(v<=limits['force_abs'] for v in s['boundary_residual_max'].values())
             for s in c2_review['rejected_solver_reports'])
        accepted=accepted and all(p['contact_measurement_valid'] is True and
             p['range_error_max']<=limits['range_abs'] and p['force_error_max']<=limits['force_abs'] and
             p['strict_contact_screen'] is True and all(v==0 for v in p['range_excess_max'].values())
             for p in c2_review['rejected_physical_reports'])
    # These are proposed diagnostic acceptance comparisons, not a global
    # physical or scientific certificate. Cross-mode/same-mode matched
    # comparisons and historical static evidence are separate gates.
    result=dict(mode=mode,lanes=list(lanes),accepted_control=bool(accepted),operation_complete=True,
                stage=0,reports=reports,scientific_acceptance=False,runtime_authorized=False)
    if dynamic:result.update(dynamic_scope)
    if c2_held:
        result.update(c2_held=True,correction_forwards=c2_review['correction_forwards'],
                      correction_lane_forwards=c2_review['correction_lane_forwards'],
                      correction_target_changes_by_lane=c2_review['correction_target_changes_by_lane'],
                      all_attempts_replayed=bool(accepted),native_authority=False)
        if lane_local:
            result.update(accepted_substeps=c2_review['accepted_substeps'],terminal_at=c2_review['terminal_at'],
                          lane_integrations=c2_review['lane_integrations'])
        if 'streaming' in c2_review:result['c2_streaming']=c2_review['streaming']
        if geometry_reference is not None:
            need(c2_review.get('geometry_replayed') is True,'WP5 C2 geometry replay coverage')
            result['geometry_replayed']=True
    return result


def read_wp2_prefix(out,plan_sha256,validate,*,limits=None,horizon=10,full_control=False,wp4=False):
    """Read eight ordered control reservations; retain unknown completion.
    The caller binds exact archive/model references in validate(index,raw,ops)."""
    from pathlib import Path
    import json
    from .lf1_r3_archive import regular
    from .lf1_p1_chain import read_packet
    from .lf1_p0 import digest
    out=Path(out)
    need(out.is_dir() and not out.is_symlink() and digest(plan_sha256),'WP2 prefix scope')
    need(type(horizon) is int and horizon in (1,10),'WP2/WP3 prefix horizon')
    need(type(full_control) is bool and (not full_control or horizon==10),'WP3 full-control reader scope')
    need(type(wp4) is bool and (not wp4 or full_control),'WP4 ordered physical prefix scope')
    previous_end=None;dynamic_links=0
    one=horizon==1
    names={p.name for p in out.iterdir()}
    completed=[];pending=None;scalar_packets={};matched=[];totals={k:0 for k in ('host_forwards','host_integrations','lane_forwards',
                                                   'lane_integrations','solver_attempts','positive_trials')}
    def canonical(obj):
        return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    def read_small(path):
        with regular(path) as (f,st):
            need(0<st.st_size<=4096,'WP2 prefix manifest cap')
            raw=f.read(4097);need(len(raw)==st.st_size,'WP2 prefix manifest length')
        obj=json.loads(raw);need(canonical(obj)==raw,'WP2 prefix manifest canonical')
        return obj
    for i in range(2 if wp4 else 1 if full_control else 2 if one else 8):
        name='%02d'%i
        if name not in names:break
        names.remove(name);slot=out/name
        need(slot.is_dir() and not slot.is_symlink(),'WP2 control directory')
        inventory={p.name for p in slot.iterdir()}
        need(inventory<= {'operations','packet.leaf','receipt.json','decision.json'},'WP2 control file inventory')
        if 'operations' not in inventory:
            need(not inventory,'WP2 control missing operations')
            pending=dict(index=i,reason='RESERVED_NO_OPERATIONS',completion_known=False);break
        ops=read_wp2_operations(slot/'operations',plan_sha256,i,horizon=horizon,full_control=full_control,wp4=wp4)
        for k in totals:totals[k]+=ops[k]
        if 'receipt.json' not in inventory:
            need('decision.json' not in inventory,'WP2 decision without receipt')
            pending=dict(index=i,reason='NO_PACKET_RECEIPT',operations=ops,completion_known=False);break
        need('packet.leaf' in inventory,'WP2 receipt without packet')
        receipt=read_small(slot/'receipt.json')
        raw=read_packet(slot/'packet.leaf',receipt,WP2_PACKET_CAPS[int(not full_control and not one and i%4==3)])
        report=validate(i,raw,ops)
        if wp4:
            need(report.get('scope')=='WP4_DYNAMIC_M1' and
                 report.get('archive_initial_qpos_qvel_bound') is (i==0),'WP4 dynamic prefix report scope')
            start=tuple(report['raw_start_'+k+'_sha256'] for k in ('qpos','qvel'))
            need(all(digest(x) for x in start),'WP4 dynamic start digests')
            if i:
                need(previous_end==start,'WP4 raw terminal to next input continuity')
            if report['accepted_control'] is True:
                need(len(report['reports'])==1,'WP4 scalar physical report inventory')
                previous_end=tuple(report['reports'][0]['raw_terminal_'+k+'_sha256'] for k in ('qpos','qvel'))
                need(all(digest(x) for x in previous_end),'WP4 dynamic terminal digests')
        need(not full_control or report['accepted_control'] is not True or ops['operation_sequence_complete'] is True,
             'WP3 full-control incomplete operation acceptance')
        expected=dict(plan_sha256=plan_sha256,index=i,packet=receipt,
                      report_sha256=hashlib.sha256(canonical(report)).hexdigest(),
                      accepted=report['accepted_control'] is True)
        if 'decision.json' not in inventory:
            pending=dict(index=i,reason='NO_DECISION',operations=ops,completion_known=False);break
        need(read_small(slot/'decision.json')==expected,'WP2 independent decision digest')
        completed.append(dict(index=i,accepted=expected['accepted'],packet=receipt))
        if wp4 and i:dynamic_links+=1
        if not expected['accepted']:break
        if limits is not None and one:
            packet=decode_wp2_packet(raw)
            if i==0:scalar_packets[0]=packet
            else:
                first=scalar_packets[0]
                delta={'qpos':0.,'qvel':0.,'force':0.};contact_equal=True
                for s,y in ((first['prefix'][0]['physics'],packet['prefix'][0]['physics']),
                            (first['endpoint'],packet['endpoint'])):
                    for k in ('qpos','qvel'):
                        x,z=s['contact'][k],y['contact'][k]
                        need(x.shape==z.shape,'WP3 matched state shape')
                        delta[k]=max(delta[k],float(np.max(np.abs(x.astype(np.float64)-z.astype(np.float64)))))
                    for k in ('efc_force','qfrc_constraint','actuator_force','qfrc_actuator'):
                        x,z=s['trace'][k],y['trace'][k]
                        need(x.shape==z.shape,'WP3 matched force shape')
                        delta['force']=max(delta['force'],float(np.max(np.abs(x.astype(np.float64)-z.astype(np.float64)))))
                    for k in ('geom','active','contact_state','valid','efc_address','dim','efc_type'):
                        x,z=s['contact'][k],y['contact'][k]
                        contact_equal=contact_equal and x.shape==z.shape and np.array_equal(x,z)
                ok=contact_equal and delta['qpos']<=limits['euler_abs'] and delta['qvel']<=limits['euler_abs'] and delta['force']<=limits['force_abs']
                matched.append(dict(modes=['M1','M2'],lane=4,differences=delta,contact_identity=contact_equal,pass_comparison=ok))
        if limits is not None and not one and not full_control:
            packet=decode_wp2_packet(raw,batch=i%4==3)
            if i%4!=3:scalar_packets[i%4]=packet
            else:
                need(set(scalar_packets)=={0,1,2},'WP2 matched scalar inventory')
                for lane,scalar in scalar_packets.items():
                    delta={'qpos':0.,'qvel':0.,'force':0.};contact_equal=True
                    def compare(s,b):
                        nonlocal contact_equal
                        for k in ('qpos','qvel'):
                            x=s['contact'][k];y=b['contact'][k][lane]
                            need(x.shape==y.shape and x.dtype==y.dtype,'WP2 matched state schema')
                            delta[k]=max(delta[k],float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64)))))
                        for k in ('efc_force','qfrc_constraint','actuator_force','qfrc_actuator'):
                            x=s['trace'][k];y=b['trace'][k][lane]
                            need(x.shape==y.shape and x.dtype==y.dtype,'WP2 matched force schema')
                            delta['force']=max(delta['force'],float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64)))))
                        for k in ('geom','active','contact_state','valid','efc_address','dim','efc_type'):
                            x=s['contact'][k];y=b['contact'][k][lane]
                            contact_equal=contact_equal and x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
                    for s,batch_row in zip(scalar['prefix'],packet['prefix']):
                        compare(s['physics'],batch_row['physics'])
                    compare(scalar['endpoint'],packet['endpoint'])
                    ok=contact_equal and delta['qpos']<=limits['euler_abs'] and delta['qvel']<=limits['euler_abs'] and delta['force']<=limits['force_abs']
                    matched.append(dict(mode='M1' if i==3 else 'M2',lane=(4,5,7)[lane],
                                       differences=delta,contact_identity=contact_equal,pass_comparison=ok))
                scalar_packets.clear()
                if not all(row['pass_comparison'] for row in matched):break
    need(not names,'WP2 prefix noncontiguous or unexpected reservation')
    caps=dict(host_forwards=88,host_integrations=80,lane_forwards=132,lane_integrations=120,
              solver_attempts=1584,positive_trials=9504)
    if one:caps=dict(host_forwards=4,host_integrations=2,lane_forwards=4,lane_integrations=2,
                     solver_attempts=48,positive_trials=288)
    if full_control:caps=dict(host_forwards=11,host_integrations=10,lane_forwards=11,lane_integrations=10,
                             solver_attempts=132,positive_trials=792)
    if wp4:caps={k:2*v for k,v in caps.items()}
    need(all(0<=totals[k]<=v for k,v in caps.items()),'WP2 global operation caps')
    result=dict(completed=completed,pending=pending,counts=totals,
                matched_inventory_complete=not full_control and len(completed)==(2 if one else 8) and all(x['accepted'] for x in completed),
                matched_comparisons=matched,matched_parity_verified=not full_control and len(matched)==(1 if one else 6) and all(x['pass_comparison'] for x in matched),
                retry_allowed=False,scientific_acceptance=False,runtime_authorized=False)
    if wp4:
        result.update(scope='WP4_DYNAMIC_M1',qpos_qvel_continuity_verified=dynamic_links==1,
            two_control_physical_prefix_complete=pending is None and len(completed)==2 and
                all(x['accepted'] for x in completed) and dynamic_links==1,
            fullstate_continuity_verified=False,learning_provenance_verified=False)
    elif full_control:
        result['full_control_complete']=pending is None and len(completed)==1 and completed[0]['accepted'] is True
    return result


def read_wp2_operations(out,plan_sha256,control_index,*,horizon=10,full_control=False,wp4=False,
                        wp5_lanes=None,wp5_reset=False,c2_held=False,scan_held=False,lane_local=False):
    """Independent durable operation prefix reader; does not call the producer.

    Unknown completion of a pending BEGIN is intentionally not estimated.
    Control/packet reconciliation and outer one-use admission remain separate.
    """
    import json,re
    from pathlib import Path
    from .lf1_r3_archive import regular
    from .lf1_p0 import digest
    out=Path(out)
    wp5=wp5_lanes is not None
    need(type(wp5_reset) is bool and (not wp5_reset or wp5),'WP5 journal reader reset scope')
    need(type(horizon) is int and horizon in ((0,) if wp5_reset else (1,10)),'WP2/WP3 operation reader horizon')
    need(type(full_control) is bool and (not full_control or horizon==10),'WP3 full-control operation reader scope')
    need(type(wp4) is bool and (not wp4 or full_control),'WP4 operation reader scope')
    if wp5:
        need(not wp4 and type(wp5_lanes) is int and 1<=wp5_lanes<=WP5_SHARD and
             ((wp5_reset and not full_control) or
              (not wp5_reset and full_control)),'WP5 held journal reader scope')
    cap=(48 if wp5_reset else 32) if wp5 else (2 if wp4 else 1 if full_control else 2 if horizon==1 else 8)
    need(out.is_dir() and not out.is_symlink() and digest(plan_sha256) and
         type(control_index) is int and 0<=control_index<cap,'WP2 operation reader scope')
    lanes=wp5_lanes if wp5 else (3 if not full_control and horizon==10 and control_index in (3,7) else 1)
    names={x.name for x in out.iterdir()};pending=None
    need(type(scan_held) is bool and (not scan_held or c2_held),'WP5 scan journal reader mode')
    scan_names={n for n in names if re.fullmatch(r'scan_(?:0[0-9]|10)\.(?:begin|end|post)',n)} if scan_held else set()
    need(not scan_held or scan_names,'WP5 scan journal evidence missing')
    names-=scan_names
    need(type(c2_held) is bool and (not c2_held or
         (wp5 and full_control and not wp5_reset and ('events.jsonl' in names or scan_names))) and
         (not scan_names or c2_held),'WP5 held C2 journal reader scope')
    need(type(lane_local) is bool and (not lane_local or c2_held),'WP5 lane-local journal reader scope')
    sequence_cap=(7*horizon+1 if lane_local else 6*horizon+1) if c2_held else 2*horizon+1
    compact={}
    if wp5 and 'events.jsonl' in names:
        need(names=={'events.jsonl'},'WP5 mixed operation formats')
        with regular(out/'events.jsonl') as (f,st):
            need(0<st.st_size<=2*sequence_cap*4096,'WP5 journal byte cap')
            payload=f.read(st.st_size+1)
        rows=payload.split(b'\n')
        need(len(payload)==st.st_size and rows.pop()==b'' and len(rows)<=2*sequence_cap
             and all(0<len(x)<4096 for x in rows),'WP5 partial or excess journal row')
        compact={'%02d.%s'%(i//2,('begin','end')[i%2]):x for i,x in enumerate(rows)}
        names=set(compact)
    nf=ni=attempts=trials=step_attempts=0;forward_counts=[];forwards_per_step=[]
    forward_lane_ids=[];all_ids=list(range(lanes));previous_ids=all_ids;ids=all_ids
    completed=[]
    if lane_local:
        active=set(all_ids);accepted_substeps=[0]*lanes;terminal_at=[-1]*lanes
        step_terminal=False;endpoint_done=False;endpoint_lane_ids=[];euler_lane_ids=[]
    for seq in range(sequence_cap):
        kind=None if c2_held else ('forward' if seq%2==0 else 'euler')
        for phase in ('BEGIN','END'):
            name='%02d.%s'%(seq,phase.lower())
            if name not in names:
                if phase=='END':
                    pending=dict(sequence=seq,kind=kind,lanes=len(ids) if c2_held else lanes)
                    if c2_held:pending['lane_ids']=ids
                break
            if compact:raw=compact[name]
            else:
                with regular(out/name) as (f,st):
                    need(0<st.st_size<=4096,'WP2 operation event cap')
                    raw=f.read(4097)
                    need(len(raw)==st.st_size,'WP2 operation event length')
            row=json.loads(raw)
            need(type(row) is dict and json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()==raw,
                 'WP2 operation canonical event')
            detail=row.get('detail')
            if c2_held:
                if phase=='BEGIN':
                    kind=row.get('kind');ids=row.get('lane_ids')
                    need(type(ids) is list and bool(ids) and all(type(x) is int and 0<=x<lanes for x in ids)
                         and ids==sorted(set(ids)),'WP5 C2 independent lane IDs')
                    if not lane_local:
                        need(ids==all_ids if kind=='euler' or step_attempts==0 else set(ids)<=set(previous_ids),
                             'WP5 C2 independent lane order')
                if lane_local:
                    selected=set(ids)
                    if kind=='forward':
                        allowed=(ni<horizon and bool(active) and not step_terminal and step_attempts<5
                                 and (selected==active if step_attempts==0 else selected<=set(previous_ids)))
                    elif kind=='terminal':
                        allowed=(ni<horizon and step_attempts>0 and not step_terminal and
                                 selected<=active and selected<=set(previous_ids))
                    elif kind=='euler':
                        allowed=ni<horizon and step_attempts>0 and selected==active
                    else:
                        allowed=kind=='endpoint' and (ni==horizon or not active) and ids==all_ids
                    need(allowed and not endpoint_done,'WP5 independent lane-local operation order')
                else:
                    allowed=(kind=='forward' and step_attempts<(5 if ni<horizon else 1)) or (
                        kind=='euler' and ni<horizon and step_attempts>0)
                    need(allowed,'WP5 C2 independent operation order')
                index=nf if kind in ('forward','endpoint') else ni
            else:index=seq//2
            expected=dict(plan_sha256=plan_sha256,control_index=control_index,sequence=seq,
                 phase=phase,kind=kind,index=index,lanes=len(ids) if c2_held else lanes,detail=detail)
            if c2_held:expected['lane_ids']=ids
            if wp4:expected['scope']='WP4_DYNAMIC_M1'
            if wp5:expected['scope']='WP5_C2_LANE_LOCAL_M1' if lane_local else ('WP5_C2_HELD_M1' if c2_held else ('WP5_CANONICAL_RESET_M1' if wp5_reset else 'WP5_FRESH_BATCH_M1'))
            need(row==expected and (not wp5 or raw==json.dumps(expected,sort_keys=True,separators=(',',':')).encode()),'WP2 operation event identity')
            if phase=='BEGIN' or kind in ('euler','terminal'):
                need(detail=={},'WP2 operation empty detail')
            else:
                need(type(detail) is dict and set(detail)=={'attempts','positive_trials'} and
                     all(type(v) is int for v in detail.values()) and
                     0<=detail['attempts']<=12*(len(ids) if c2_held else lanes) and
                     0<=detail['positive_trials']<=6*detail['attempts'],'WP2 operation count range')
                attempts+=detail['attempts'];trials+=detail['positive_trials'];forward_counts.append(detail)
            if phase=='END':
                if scan_names:completed.append((ni,kind,tuple(ids),detail))
                if kind in ('forward','endpoint'):
                    nf+=1
                    if kind=='endpoint':
                        endpoint_done=True;endpoint_lane_ids=ids
                    else:step_attempts+=1
                    if c2_held:forward_lane_ids.append(ids);previous_ids=ids
                elif kind=='terminal':
                    for i in ids:terminal_at[i]=ni
                    active.difference_update(ids);step_terminal=True
                else:
                    if c2_held:forwards_per_step.append(step_attempts)
                    if lane_local:
                        for i in ids:accepted_substeps[i]+=1
                        euler_lane_ids.append(ids);step_terminal=False
                    ni+=1;step_attempts=0
            names.remove(name)
        else:continue
        break
    need(not names,'WP2 operation noncontiguous or extra events')
    scan_segments=[]
    if scan_names:
        from .lf1_r4_diagnostic_binding import canon
        from .lf1_p1_transaction import _stop_log_bytes
        def open_scan(name):
            raw=_stop_log_bytes(out/name)
            need(0<len(raw)<=4096,'WP5 scan event bytes')
            row=json.loads(raw)
            need(type(row) is dict and canon(row)==raw,'WP5 canonical scan event')
            return row
        cursor=0
        starts=sorted(int(name[5:7]) for name in scan_names if name.endswith('.begin'))
        need(starts and starts[0]==0 and
             all(int(name[5:7]) in starts for name in scan_names),'WP5 scan initial reservation')
        for ordinal,step in enumerate(starts):
            stamp='scan_%02d'%step
            begin=open_scan(stamp+'.begin')
            seq=begin.get('sequence')
            base=dict(plan_sha256=plan_sha256,control_index=control_index,step=step,sequence=seq,lanes=lanes)
            need(type(seq) is int and cursor<=seq<=len(completed) and
                 begin==dict(base,input_sha256=begin.get('input_sha256')) and digest(begin['input_sha256']) and
                 (seq==0 if step==0 else completed[seq-1][:2]==(step-1,'euler')),
                 'WP5 scan reservation lineage')
            if stamp+'.end' not in scan_names:
                need(step==starts[-1] and seq==len(completed) and pending is None,
                     'WP5 scan incomplete reservation order')
                pending=dict(sequence=seq,kind='scan',lanes=lanes,start=step)
                break
            end=open_scan(stamp+'.end');rows=end.get('rows');lane_codes=end.get('lane_codes')
            post=end.get('post')
            need(end==dict(base,rows=rows,lane_codes=lane_codes,**({'post':post} if post is not None else {}))
                 and (post is not None)==(stamp+'.post' in scan_names)
                 and type(rows) is list and len(rows)==horizon+1 and
                 type(lane_codes) is list and len(lane_codes)==len(rows),
                 'WP5 scan return identity')
            cursor=seq;stopped=False;block=None
            for tick,row in enumerate(rows):
                need(type(row) is list and len(row)==5 and all(type(x) is int for x in row),
                     'WP5 scan counter row')
                codes=lane_codes[tick]
                need(type(codes) is list and len(codes)==lanes and all(type(c) is int and 0<=c<=8 for c in codes) and
                     row[4]==min((c for c in codes if c),default=0),'WP5 scan lane disposition priority')
                if tick<step or stopped:
                    need(row==[0]*5,'WP5 scan dispatched outside suffix')
                    continue
                f,e,a,t,code=row
                if tick==horizon:
                    need(f==lanes and e==0 and set(codes)<={0,3,6},'WP5 scan endpoint accounting')
                else:
                    need((f,e) in ((lanes,lanes),(lanes,0),(0,0)) and
                         (set(codes)<={0,2,5,8} if e else
                          code!=0 and set(codes)<=({0,1,4,7} if f else {0,7})),
                         'WP5 scan substep accounting')
                need(0<=a<=12*f and 0<=t<=6*a,'WP5 scan attempt accounting')
                if f:
                    expected=(tick,'endpoint' if lane_local and tick==horizon else 'forward',tuple(all_ids),dict(attempts=a,positive_trials=t))
                    need(cursor<len(completed) and completed[cursor]==expected,'WP5 scan forward origin')
                    cursor+=1
                if e:
                    need(cursor<len(completed) and completed[cursor]==(tick,'euler',tuple(all_ids),{}),
                         'WP5 scan Euler origin')
                    cursor+=1
                if code:stopped=True;block=(tick,code)
            if post is not None:
                from .lf1_p1_chain import read_packet
                need(type(post) is dict and set(post)=={'tick','flags','receipt'}
                     and type(post['tick']) is int and block in ((post['tick'],2),(post['tick'],5),(post['tick'],8))
                     and type(post['flags']) is list and len(post['flags'])==lanes
                     and all(type(flag) is int and 0<=flag<=3 and bool(flag)==(code==8)
                             for flag,code in zip(post['flags'],lane_codes[post['tick']]))
                     and type(post['receipt']) is dict and post['receipt'].get('bytes')==
                         lanes*(4*(36+35+29+36+35)+8*(35+36+35)),
                     'WP5 scan post-Euler attribution schema')
                read_packet(out/(stamp+'.post'),post['receipt'],128<<10,verify_only=True)
            if ordinal+1<len(starts):
                need(block is not None and (block[1]==7 or (block[1]==8 and post is not None))
                     and starts[ordinal+1]==block[0]+1,
                     'WP5 scan resume origin')
            scan_segments.append(dict(start=step,blocking=block,input_sha256=begin['input_sha256'],
                                      rows=rows,lane_codes=lane_codes,**({'post':post} if post is not None else {})))
    forward_cap=5*horizon+1 if c2_held else horizon+1
    need(nf<=forward_cap and ni<=horizon and attempts<=12*forward_cap*lanes and trials<=72*forward_cap*lanes,'WP2 operation budget')
    complete=(pending is None and ni==horizon and step_attempts==1) if c2_held else (nf==horizon+1 and ni==horizon)
    if lane_local:
        complete=pending is None and endpoint_done and (ni==horizon or not active)
        need(all(n==ni if t<0 else n==t for n,t in zip(accepted_substeps,terminal_at)),
             'WP5 independent elapsed integration accounting')
        if complete:
            need(all(t>=0 or n==horizon for n,t in zip(accepted_substeps,terminal_at)),
                 'WP5 lane-local completed duration')
    result=dict(control_index=control_index,lanes=lanes,host_forwards=nf,host_integrations=ni,
        lane_forwards=sum(map(len,forward_lane_ids)) if c2_held else lanes*nf,lane_integrations=sum(accepted_substeps) if lane_local else lanes*ni,solver_attempts=attempts,positive_trials=trials,
        forward_counts=forward_counts,pending=pending,actual_completion_known=pending is None,operation_sequence_complete=complete,
        runtime_authorized=False,scientific_acceptance=False,retry_allowed=False)
    if wp4:result['scope']='WP4_DYNAMIC_M1'
    if wp5:result['scope']='WP5_C2_LANE_LOCAL_M1' if lane_local else ('WP5_C2_HELD_M1' if c2_held else ('WP5_CANONICAL_RESET_M1' if wp5_reset else 'WP5_FRESH_BATCH_M1'))
    if lane_local:
        # Charge only actual extra forwards, not missing integrations of
        # closed lanes. Each evaluated substep has one active-set baseline;
        # the full endpoint is a distinct baseline, never a correction.
        offset=baseline=0
        for k in forwards_per_step+([step_attempts] if step_attempts else []):
            need(k>0 and offset+k<=len(forward_lane_ids),'WP5 lane-local baseline journal')
            baseline+=len(forward_lane_ids[offset]);offset+=k
        need(offset+int(endpoint_done)==len(forward_lane_ids),'WP5 lane-local forward inventory')
        baseline+=len(endpoint_lane_ids)
        correction=result['lane_forwards']-baseline
        need(0<=correction<=40*lanes,'WP5 lane-local correction accounting')
        result.update(accepted_substeps=accepted_substeps,terminal_at=terminal_at,
            active_lane_ids=sorted(active),euler_lane_ids=euler_lane_ids,endpoint_lane_ids=endpoint_lane_ids,
            correction_lane_forwards=correction)
    if c2_held:result.update(forwards_per_step=forwards_per_step,open_step_forwards=step_attempts,forward_lane_ids=forward_lane_ids)
    if scan_names:result['scan_segments']=scan_segments
    return result


WP3_CANON_PASS_SHA='8fe1d227f3d3afd77f77493e3c424d2b5b8df859ab3de544a7cfd8f9263f3632'
WP3_CANON_PASS_GRANT='0e401076dd1854fc8a0e1ea7e79fe1d334c0a3881170c47c974d0afd33192333'


def read_wp3_pass_archive(raw,*,retained_root,inputs,limits,metadata):
    """Bind the consumed actual PASS to WP4; reuse exact WP3 reconciliation.

    Returns (decoded physical record, independent control report, receipt).
    No action sample, observation, reward, optimizer or new runtime authority
    is inferred from these physical bytes.
    """
    import io,json,zipfile
    from pathlib import Path
    from .lf1_p1_chain import directory,read_packet
    sha=lambda b:hashlib.sha256(b).hexdigest()
    canon=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    need(type(raw) is bytes and len(raw)==320373 and sha(raw)==WP3_CANON_PASS_SHA,'WP4 consumed PASS archive identity')
    slot='lf1_wp3_m1_canonical_once_'+WP3_CANON_PASS_GRANT+'/'
    outer='wp3_m1_canonical_native_aVUSP4Ud/'
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[i.filename for i in z.infolist() if not i.is_dir()]
        need(len(set(z.namelist()))==len(z.namelist()) and len(names)==59 and z.testzip() is None
             and {n for n in names if not n.startswith(slot)}=={outer+'receipt.txt',outer+'terminal.log'},
             'WP4 consumed PASS inventory')
        payload={n[len(slot):]:z.read(n) for n in names if n.startswith(slot)}
        need(len(payload)==57,'WP4 consumed reservation count')
        need(sha(z.read(outer+'terminal.log'))=='23e02be6c4464d1ab30a25188ff89ff94fb1c6e2a391b7337c540479d880c3dd',
             'WP4 terminal log identity')
    base=directory(Path(retained_root)/slot.rstrip('/'))
    actual=set()
    for f in base.rglob('*'):
        need(not f.is_symlink(),'WP4 consumed reservation symlink')
        if f.is_file():actual.add(f.relative_to(base).as_posix())
        else:need(f.is_dir(),'WP4 consumed reservation type')
    need(actual==set(payload),'WP4 consumed retained inventory')
    for k,v in payload.items():
        need(read_packet(base/k,dict(bytes=len(v),sha256=sha(v)),4194304)==v,'WP4 retained bytes '+k)
    def parse(k):
        x=json.loads(payload[k]);need(canon(x)==payload[k],'WP4 canonical '+k);return x
    end=parse('exit.json');claim=parse('claim.json');worker=parse('worker_once.json');auth=end['auth']
    need(auth==claim['auth']==worker['auth'] and auth['grant_sha256']==WP3_CANON_PASS_GRANT
         and auth['head']=='ef7d5e5e7022c2e0fb0b49154697ab4b2fd0ec02'
         and auth['seal_commit']=='2a33e3ed6f47ef7ae4eba8d5ffe0d48932eae0c3'
         and auth['seal_sha256']=='f64727e7504b111a7fc3e7f7fb540a5886f995d78dd50be7fe7823db8f78abfc'
         and auth['plan_sha256']=='6c1d7e4743be6bb5228e39648579c29de14f8318dbd1e5981a25f830ba4a6844'
         and auth['scope']=='M1_FULL_CONTROL_CANONICAL_QUATERNION_RECONSTRUCTION'
         and auth['production_authorized'] is False and end['full_control_diagnostic_complete'] is True
         and end['error'] is None and end['retry_allowed'] is False and end['scientific_acceptance'] is False
         and end['production_authorized'] is False,'WP4 consumed PASS authority')
    child=parse('monitor/child_result.json');dispatch=parse('monitor/dispatch.json')
    need(child==end['child'] and child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0
         and child['group_quiescent'] is True and child['error'] is None and child['cleanup_error'] is None
         and dispatch['supervisor_pid']==claim['pid'] and worker['pid']!=claim['pid']
         and worker['dispatch_sha256']==sha(payload['monitor/dispatch.json'])==end['monitor']['dispatch_sha256']
         and sha(payload['monitor/child_result.json'])==end['monitor']['child_sha256'],'WP4 consumed monitor')
    for k,v in child['artifacts'].items():
        b=payload['monitor/'+k];need(v==dict(bytes=len(b),sha256=sha(b)),'WP4 monitor artifact')
    need(sha(payload['binding.json'])=='0518619bde99a16696387ef7bd85d0032266ef20531f764b1fb4def8a8874a02',
         'WP4 consumed model binding')
    packet=payload['controls/00/packet.leaf'];identity=dict(bytes=1725510,
        sha256='e753fe36bca01ba8ca90853ab8027ce770e75df653e7c1f1fe62b8c692ef79cd')
    need(parse('controls/00/receipt.json')==identity and len(packet)==identity['bytes']
         and sha(packet)==identity['sha256'],'WP4 actual packet identity')
    target=np.frombuffer(bytes.fromhex(WP3_TARGET_HEX),np.float32).copy()
    reports=[]
    def validate(index,b,ops):
        need(index==0 and b==packet,'WP4 consumed control identity')
        report=reconcile_wp2_packet(b,ops,inputs,limits,metadata,index,
            candidate_target=target,full_control=True)
        reports.append(report);return report
    review=read_wp2_prefix(base/'controls',auth['plan_sha256'],validate,limits=limits,full_control=True)
    need(review==end['review']==parse('candidate.json') and review['full_control_complete'] is True
         and review['counts']==dict(host_forwards=11,lane_forwards=11,host_integrations=10,lane_integrations=10,
             solver_attempts=48,positive_trials=98)
         and len(reports)==1 and reports[0]['accepted_control'] is True,'WP4 independently replayed PASS')
    record=decode_wp2_packet(packet);r=reports[0]['reports'][0]
    need(r['endpoint_normalized'] is True and r['normalized_substeps']==[4]
         and r['raw_terminal_qpos_sha256']=='ab3dfc93193b07ad0d758527f0d499ab0fd33423592053eb5743b4dc4afa0107'
         and r['terminal_qpos_sha256']=='83080308fc0a1c07795f971718689a7bf884e901dbd892443db03a148660e9c2'
         and r['raw_terminal_qvel_sha256']==r['terminal_qvel_sha256']=='cd4b2e335d6631aa26e7fcc8b8e2f7388324a4d445a98af3397904cad30eeb71',
         'WP4 actual terminal identities')
    receipt=dict(archive_sha256=WP3_CANON_PASS_SHA,prior_grant_sha256=WP3_CANON_PASS_GRANT,
        retained_files=57,packet=identity,full_control_diagnostic_complete=True,counts=review['counts'],
        raw_qpos_sha256=r['raw_terminal_qpos_sha256'],evaluated_qpos_sha256=r['terminal_qpos_sha256'],
        terminal_qvel_sha256=r['terminal_qvel_sha256'],endpoint_normalized=True,
        policy_sample_available=False,observation_reward_available=False,
        actual_collector_verified=False,production_authorized=False,runtime_authorized=False,scientific_acceptance=False)
    return record,reports[0],receipt


def read_full_control_transition(record,control_review,sampled,terminal,transition,*,canonical=False,model=None,limits=None,density=None):
    """Held single-control PPO transport audit. No Actor, reward evaluation,
    RNG, reset or learner update. Caller supplies independently reconciled
    full-control and real terminal evidence; this does not prove provenance.
    Reject incomplete physical controls instead of inventing PPO transitions.
    """
    need(type(canonical) is bool and (canonical==(model is not None)==(limits is not None)==(density is not None)),
         'WP4 explicit canonical transport scope')
    need(int(record['mode'])==1 and int(record['stage'])==0 and int(record['forwards'])==11 and
         int(record['integrations'])==10 and len(record['prefix'])==10 and
         control_review['mode']=='M1' and control_review['accepted_control'] is True and
         control_review['operation_complete'] is True and control_review['lanes']==[4] and
         len(control_review['reports'])==1 and control_review['reports'][0]['full_control_prefix_replayed']==10,
         'WP3 PPO complete accepted control')
    def same(a,b):
        if type(a) is dict:
            return type(b) is dict and set(a)==set(b) and all(same(a[k],b[k]) for k in a)
        return (isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and a.dtype==b.dtype and
                a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and a.tobytes()==b.tobytes())
    need(set(sampled)=={'observation','action','policy_extras','requested_target'} and
         set(terminal)=={'observation','reward','done','timeout','qpos','qvel'}|({'raw_qpos','raw_qvel'} if canonical else set()) and
         set(transition)=={'observation','action','reward','discount','next_observation','extras'},
         'WP3 PPO evidence inventory')
    def arr(x,shape,dtype):
        need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype==dtype and np.isfinite(x).all(),
             'WP3 PPO typed array');return x
    act=arr(sampled['action'],(29,),np.float32);need(np.all(np.abs(act)<=1),'WP3 PPO action domain')
    extras=sampled['policy_extras']
    need(set(extras)=={'raw_action','log_prob'},'WP3 PPO policy extras')
    arr(extras['raw_action'],(29,),np.float32);arr(extras['log_prob'],(),np.float32)
    requested=arr(sampled['requested_target'],(29,),np.float32)
    e=record['endpoint'];u=arr(e['trace']['ctrl'],(29,),np.float32)
    digest=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
    report=control_review['reports'][0]
    # WP4 owns actual collector semantics. Do not silently substitute the
    # evaluated endpoint for the raw Euler carry in a held PPO transition.
    need(canonical or not report.get('endpoint_normalized',False),'WP3 PPO raw/evaluated terminal requires WP4 binding')
    if canonical:
        need(report['raw_carry_lineage_verified'] is True and report['canonical_forward_relation_verified'] is True
             and report['canonical_endpoint_relation_verified'] is True,'WP4 canonical dynamics lineage')
        last=record['prefix'][-1]['physics']['trace']
        rawq=arr(last['post_qpos'],(36,),np.float32);rawv=arr(last['post_qvel'],(35,),np.float32)
        eq=arr(e['qpos'],(36,),np.float32);ev=arr(e['qvel'],(35,),np.float32)
        need(same(rawq,terminal['raw_qpos']) and same(rawv,terminal['raw_qvel']) and same(rawv,ev)
             and digest(rawq)==report['raw_terminal_qpos_sha256'] and digest(rawv)==report['raw_terminal_qvel_sha256']
             and report['endpoint_normalized'] is (not same(rawq,eq))
             and (same(rawq,eq) or read_wp3_normalized_carry(rawq,eq)), 'WP4 raw/evaluated terminal binding')
        need(limits['reset_quat_error']==1e-5 and all(abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=limits['reset_quat_error']
             for x in (rawq,eq)),'WP4 terminal quaternion norm')
    need(report['requested_target_sha256']==digest(requested) and report['applied_target_sha256']==digest(u)
         and report['terminal_qpos_sha256']==digest(e['qpos']) and report['terminal_qvel_sha256']==digest(e['qvel']),
         'WP3 PPO independent control binding')
    need(all(same(x['physics']['trace']['ctrl'],u) for x in record['prefix']),'WP3 PPO fixed evaluated target')
    need(same(terminal['qpos'],e['qpos']) and same(terminal['qvel'],e['qvel']),'WP3 PPO terminal physical identity')
    for obs in (sampled['observation'],terminal['observation']):
        need(type(obs) is dict and set(obs)=={'state','privileged_state'},'WP3 PPO observation inventory')
        arr(obs['state'],(103,),np.float32);arr(obs['privileged_state'],(216,),np.float32)
    done=bool(arr(terminal['done'],(),np.bool_));timeout=bool(arr(terminal['timeout'],(),np.bool_))
    need(not(done and timeout),'WP3 PPO closure')
    reward=arr(terminal['reward'],(),np.float32)
    ex=transition['extras']
    need(set(ex)=={'policy_extras','state_extras'} and set(ex['state_extras'])=={'truncation','lf0_target'}|({'lf0_applied_target'} if canonical else set()),
         'WP3 PPO held extras inventory')
    need(same(sampled['observation'],transition['observation']) and same(act,transition['action']) and
         same(extras,ex['policy_extras']) and same(requested,ex['state_extras']['lf0_target']) and
         same(terminal['observation'],transition['next_observation']) and same(reward,transition['reward']) and
         same(np.asarray(not(done or timeout),np.float32),transition['discount']) and
         same(np.asarray(timeout,np.float32),ex['state_extras']['truncation']),
         'WP3 PPO immutable policy/terminal transport')
    result=dict(transport_valid=True,physical_control_complete=True,policy_sample_preserved=True,
        behavior_density_recomputed=False,reward_recomputed=False,actual_collector_verified=False,
        production_authorized=False,scientific_acceptance=False,runtime_authorized=False)
    if canonical:
        from .lf1_r4_candidate import density_reference
        need(same(ex['state_extras']['lf0_applied_target'],u),'WP4 immutable applied target')
        need(limits['action_abs']==1e-6 and limits['logprob_abs']==1e-4,'WP4 frozen learning limits')
        need(set(density)=={'behavior_logits','target_logits','target_log_prob'},'WP4 density inventory')
        raw=extras['raw_action'];behavior=arr(density['behavior_logits'],(58,),np.float32)
        target_logits=arr(density['target_logits'],(58,),np.float32)
        target_lp=arr(density['target_log_prob'],(),np.float32)
        action_error=float(np.max(np.abs(np.tanh(raw.astype(np.float64))-act.astype(np.float64))))
        lp0=float(density_reference(np,raw,behavior));lp1=float(density_reference(np,raw,target_logits))
        error0=abs(lp0-float(extras['log_prob']));error1=abs(lp1-float(target_lp))
        need(action_error<=limits['action_abs'] and max(error0,error1)<=limits['logprob_abs'],
             'WP4 NormalTanh action/density consistency')
        need(model.get('compiled_schema_pass') is True and len(model['rows'])==29 and len(model['neutral'])==36,
             'WP4 requested target model')
        # Independent scalar residual map from the sampled Tanh action, never
        # invert a clipped or projected actuator target into a policy action.
        ref=[]
        for i,row in enumerate(model['rows']):
            center=np.float32(model['neutral'][7+i]);lo,hi=map(np.float32,row['control_range'])
            z=act[i];weight=abs(z)
            edge=min(hi,center+np.float32(.5)) if z>=0 else max(lo,center-np.float32(.5))
            need(lo<=center<=hi and lo<hi,'WP4 requested target bounds')
            ref.append((np.float32(1)-weight)*center+weight*edge)
        request_error=float(np.max(np.abs(np.asarray(ref,np.float64)-requested.astype(np.float64))))
        need(request_error<=limits['action_abs'],'WP4 requested target from policy action')
        with np.errstate(over='ignore',under='ignore'):
            ratio=float(np.exp(lp1-lp0))
        need(np.isfinite(ratio) and ratio>0,'WP4 independent ratio finite')
        result.update(raw_evaluated_terminal_bound=True,endpoint_normalized=report['endpoint_normalized'],
            behavior_density_recomputed=True,target_density_recomputed=True,action_error=action_error,
            behavior_logprob_error=error0,target_logprob_error=error1,requested_target_error=request_error,
            reference_importance_ratio=ratio,ratio_from_same_raw_action=True,
            actor_logits_origin_verified=False,actual_ppo_loss_verified=False,gae_recomputed=False)
    return result


def read_wp4_target(np,model,action,requested,qpos,qvel,proposal,limits,*,research_batch=False):
    """Independent requested-target and point-interval replay, no producer call."""
    from .lf1_p1 import exact_limits
    from .qualification_reader import replay_target
    from .lf1_r4_candidate import read_projection
    exact_limits(limits)
    need(type(research_batch) is bool and isinstance(action,np.ndarray),'WP5 target scope')
    if research_batch:
        need(action.ndim==2 and 1<=len(action)<=WP5_SHARD,'WP5 target batch shape')
    prefix=(len(action),) if research_batch else ()
    for x,shape in ((action,(29,)),(requested,(29,)),(qpos,(36,)),(qvel,(35,))):
        need(isinstance(x,np.ndarray) and x.shape==prefix+shape and x.dtype==np.float32
             and np.isfinite(x).all(),'WP4 independent target schema')
    error=(max(replay_target(np,a,u,model,limits) for a,u in zip(action,requested))
           if research_batch else replay_target(np,action,requested,model,limits))
    q=qpos[...,7:];v=qvel[...,6:]
    report=read_projection(np,model,requested,q,v,q,q,proposal,archived_target=True)
    return dict(report,requested_target_error=error,point_interval_only=True,
                future_feasibility_certified=False)


def read_wp4_initial(raw,inputs,*,lane=4):
    """Exact N4 full learner/environment evidence, not an actual restore.

    Retain all 393 leaves. Select only the environment lane; parameters,
    optimizer, normalizer and collector/SGD keys must not be sliced.
    """
    from .fullstate import decode_leaf_packet
    from .lf1_r4_lineage import inventory,extract_lane,INITIAL_SHA
    def same(a,b):
        return (isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and a.dtype==b.dtype
                and a.shape==b.shape and a.tobytes()==b.tobytes())
    from .lf1_r4_r15_raw_research import f32_json
    need(type(lane) is int and lane==4,'WP4 initial lane scope')
    candidates=inventory(raw,decode_leaf_packet)
    header,arrays=decode_leaf_packet(np,raw)
    prefix="['environment']"
    environment={k[len(prefix):]:v for k,v in arrays.items() if k.startswith(prefix+'[')}
    env=extract_lane(environment,lane)
    need(len(environment)>122 and all(v.shape[0]==16 for v in environment.values()),
         'WP4 full environment coverage')
    for k,v in candidates[lane].items():
        key="['state'].data"+k
        need(key in env and same(env[key],v) and same(v,inputs['candidates'][lane][k]),
             'WP4 exact initial Data leaf '+k)
    row=[x for x in inputs['selected_rows'] if (x['lane'],x['index'])==(lane,0)]
    need(len(row)==1,'WP4 initial observation row')
    for k,n in (('state',103),('privileged_state',216)):
        a=env["['state'].obs['"+k+"']"]
        need(same(a,f32_json(np,row[0]['observation'][k],(n,))),'WP4 initial observation '+k)
    for k in ("['reset_keys']","['state'].info['rng']"):
        a=env[k];need(a.shape==(2,) and a.dtype==np.uint32,'WP4 environment RNG '+k)
    for k in ('collector_key','sgd_key'):
        a=arrays["['"+k+"']"];need(a.shape==(2,) and a.dtype==np.uint32,'WP4 learner RNG '+k)
    for k in ('env_steps','optimizer_updates','rollouts'):
        a=arrays["['"+k+"']"];need(a.shape==() and a.dtype.kind in 'iu' and int(a)==0,
                                    'WP4 initial zero counter '+k)
    a=env["['episodes']"];need(a.shape==() and a.dtype==np.int32 and int(a)==0,'WP4 episode origin')
    for k in ('params','optimizer','normalizer'):
        need(any(x.startswith("['"+k+"']") for x in arrays),'WP4 learner inventory '+k)
    digest=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
    receipt=dict(initial_sha256=INITIAL_SHA,structure_sha256=header['structure_sha256'],
        total_leaves=len(arrays),environment_leaves=len(env),lane=lane,Data_leaves=122,
        lane_environment_sha256={k:digest(v) for k,v in sorted(env.items())},
        unsliced_learner_sha256={k:digest(v) for k,v in sorted(arrays.items()) if not k.startswith(prefix+'[')},
        archived_observation_bound=True,archived_rng_bound=True,actual_restore_verified=False,
        actual_policy_rng_verified=False,runtime_authorized=False)
    return env,receipt


def read_wp4_sampling(jax,np,network,root_key,data,rows,limits,*,activity=None,replay=True):
    """Replay exact pinned sampling from the recorded logits and key chain.

    Independent FP64 density is separate from the same-library RNG replay.
    This is not independent PRNG arithmetic or proof of persisted provenance.
    """
    from .lf1_p1 import exact_limits
    def same(a,b):
        return (isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and a.dtype==b.dtype
                and a.shape==b.shape and a.tobytes()==b.tobytes())
    from .lf1_r4_candidate import density_reference
    exact_limits(limits)
    need(type(rows) is list and len(rows)==2 and np.asarray(root_key).shape==(2,)
         and np.asarray(root_key).dtype==np.uint32,'WP4 sampling inventory')
    need(type(replay) is bool,'WP4 sampling replay scope')
    _,key=jax.random.split(root_key)
    dist=network.parametric_action_distribution
    max_error=0.
    for t,row in enumerate(rows):
        need(type(row) is dict and set(row)=={'obs','key','logits','action','extras'}
             and set(row['extras'])=={'raw_action','log_prob'},'WP4 sampling row')
        key,draw=jax.random.split(key)
        need(same(np.asarray(draw),row['key']),'WP4 sample key lineage')
        for k,n in (('state',103),('privileged_state',216)):
            obs=row['obs'][k]
            need(obs.shape==(1,n) and obs.dtype==np.float32 and
                 same(obs,np.asarray(data.observation[k])[:,t]),'WP4 sample observation '+k)
        logits=row['logits'];raw=row['extras']['raw_action'];lp=row['extras']['log_prob']
        for x,shape in ((logits,(1,58)),(raw,(1,29)),(lp,(1,)),(row['action'],(1,29))):
            need(isinstance(x,np.ndarray) and x.dtype==np.float32 and x.shape==shape
                 and np.isfinite(x).all(),'WP4 sampling typed array')
        need(same(raw,np.asarray(data.extras['policy_extras']['raw_action'])[:,t])
             and same(lp,np.asarray(data.extras['policy_extras']['log_prob'])[:,t])
             and same(row['action'],np.asarray(data.action)[:,t]),'WP4 sample transport')
        if replay:
            if activity is not None:activity('rng_replay',t,'begin')
            actual=dist.sample_no_postprocessing(jax.device_put(logits),draw)
            jax.block_until_ready(actual)
            if activity is not None:activity('rng_replay',t,'end')
            need(same(np.asarray(actual),raw),'WP4 pinned RNG sample replay')
            need(same(np.asarray(dist.postprocess(actual)),row['action']),'WP4 sampled action replay')
        else:
            # Historical R3 already replayed these draws. Reconcile exact key
            # lineage and independent tanh/density without a new draw.
            need(np.max(np.abs(np.tanh(raw.astype(np.float64))-row['action']))
                 <=limits['action_abs'],'WP4 retained sampled action')
        err=float(np.max(np.abs(density_reference(np,raw,logits)-lp)))
        need(err<=limits['logprob_abs'],'WP4 sampled density replay')
        max_error=max(max_error,err)
    return dict(samples=2,rng_replay_draws=2 if replay else 0,pinned_rng_replay=replay,
        independent_prng_arithmetic_verified=False,behavior_density_max_error=max_error,
        actor_logits_origin_independently_verified=False,physical_provenance_verified=False,
        runtime_authorized=False)


def read_wp5_c2_fresh_actor(np,weights,pre,transition,limits):
    """Independent frozen Actor and density replay on a persisted fresh tick."""
    from .lf1_p1 import exact_limits
    from .lf1_r3_research import actor_candidate
    from .lf1_r4_candidate import density_reference
    exact_limits(limits)
    # The fresh witness stores only Actor and normalizer; adapt its leaf names
    # to the existing independent Actor reference used by R3.
    prefix="['policy']"
    params={}
    for k,x in weights.items():
        need(k.startswith((prefix,"['normalizer'].")) and x.dtype==np.float32 and np.isfinite(x).all(),
             'WP5 C2 frozen Actor leaf')
        name="['params'].policy"+k[len(prefix):] if k.startswith(prefix) else k
        params[name]=x
    for key,width in (('state',103),('privileged_state',216)):
        a=transition[".observation["+repr(key)+"]"]
        b=pre["['state'].obs["+repr(key)+"]"]
        need(a.shape==b.shape==(WP5_SHARD,width) and a.dtype==b.dtype==np.float32 and
             np.isfinite(a).all() and a.tobytes()==b.tobytes(),'WP5 C2 fresh Actor observation lineage')
    obs=transition[".observation['state']"]
    extras=".extras['policy_extras']"
    raw=transition[extras+"['raw_action']"]
    lp=transition[extras+"['log_prob']"]
    action=transition['.action']
    for x,shape in ((raw,(WP5_SHARD,29)),(action,(WP5_SHARD,29)),(lp,(WP5_SHARD,))):
        need(x.shape==shape and x.dtype==np.float32 and np.isfinite(x).all(),
             'WP5 C2 fresh Actor sample schema')
    logits=actor_candidate(np,params,obs,round_layers=True)
    action_error=float(np.max(np.abs(np.tanh(raw.astype(np.float64))-action)))
    logprob_error=float(np.max(np.abs(density_reference(np,raw,logits)-lp)))
    need(np.all(np.abs(action)<=1) and action_error<=limits['action_abs'] and
         logprob_error<=limits['logprob_abs'],'WP5 C2 independent fresh Actor action/density')
    return dict(rows=WP5_SHARD,action_max_error=action_error,logprob_max_error=logprob_error,
                independent_rng_verified=False,critic_gae_backward_verified=False)


def read_wp4_learner_boundary(np,evidence,obs,raw,scaled,reward,done,limits,*,research_batch=False,accepted_substeps=None):
    """Independent exact FP32 rounding and existing reward sum comparison.

    No producer helper call, no new observation error tolerance. Proves
    delivery from supplied wide values, NOT their physical or RNG origin.
    """
    from .lf1_p1 import exact_limits
    from .native_binding import BINARY_RAW_REWARDS
    from .qualification_reader import replay_reward_terms
    exact_limits(limits)
    need(type(research_batch) is bool,'WP5 independent learner boundary scope')
    prefix=np.asarray(reward).shape if research_batch else ()
    if research_batch:
        from .lf1_p0 import LANES
        need(len(prefix)==1 and 1<=prefix[0]<=LANES,'WP5 independent learner batch shape')
    need(type(limits['reward_abs']) is float and limits['reward_abs']==1e-5,
         'WP4 frozen reward tolerance')
    need(type(evidence) is dict and set(evidence)=={'observation','raw','scaled','reward','done'}
         and set(obs)==set(evidence['observation'])=={'state','privileged_state'}
         and set(raw)==set(scaled)==set(evidence['raw'])==set(evidence['scaled'])
         and bool(raw),'WP4 independent learner boundary inventory')
    def check(x,y,shape,allow_bool=False):
        a,b=np.asarray(x),np.asarray(y)
        need(a.shape==b.shape==shape and b.dtype==np.float32 and
             (a.dtype in (np.float32,np.float64) or (allow_bool and a.dtype==np.bool_))
             and np.isfinite(a).all() and np.isfinite(b).all(),'WP4 finite learner rounding schema')
        with np.errstate(over='ignore',invalid='ignore'):
            expected=a.astype(np.float32)
        need(np.isfinite(expected).all() and b.tobytes()==expected.tobytes(),
             'WP4 exact learner rounding identity')
        return float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64))))
    obs_error={k:check(evidence['observation'][k],obs[k],prefix+(n,))
               for k,n in (('state',103),('privileged_state',216))}
    raw_error={k:check(evidence['raw'][k],raw[k],prefix,k in BINARY_RAW_REWARDS) for k in raw}
    scaled_error={k:check(evidence['scaled'][k],scaled[k],prefix) for k in scaled}
    reward_error=check(evidence['reward'],reward,prefix)
    check(evidence['done'],done,prefix,True)
    need(all(np.all((z==0)|(z==1)) for z in
             (np.asarray(evidence['done']),np.asarray(done))),'WP4 binary termination delivery')
    if accepted_substeps is not None:
        n=np.asarray(accepted_substeps)
        need(n.shape==prefix and n.dtype==np.int32 and np.all((n>=0)&(n<=10))
             and 'termination' in raw and
             np.all((n==10)|((np.asarray(done)==1)&(np.asarray(raw['termination'])==1))),
             'LF1 partial terminal reward/elapsed identity')
    names=tuple(sorted(scaled))
    wide_terms={k:np.asarray(evidence['scaled'][k]) for k in names}
    delivered_terms={k:np.asarray(scaled[k]) for k in names}
    wide_reward,delivered_reward=np.asarray(evidence['reward']),np.asarray(reward)
    wide_max=delivered_max=0.
    for ix in np.ndindex(prefix):
        duration=None if accepted_substeps is None else int(n[ix])
        report=replay_reward_terms({k:float(wide_terms[k][ix]) for k in names},
                                   float(wide_reward[ix]),names,tolerance=limits['reward_abs'],accepted_substeps=duration)
        delivered=replay_reward_terms({k:float(delivered_terms[k][ix]) for k in names},
                                       float(delivered_reward[ix]),names,tolerance=limits['reward_abs'],accepted_substeps=duration)
        need(report['comparison_pass'] is True and delivered['comparison_pass'] is True
             and reward_error<=limits['reward_abs'],'WP4 frozen reward transport comparison')
        wide_max=max(wide_max,report['error']);delivered_max=max(delivered_max,delivered['error'])
    if research_batch:
        report=dict(rows=prefix[0],max_error=wide_max,comparison_pass=True,numerical_approved=False)
        delivered=dict(rows=prefix[0],max_error=delivered_max,comparison_pass=True,numerical_approved=False)
    return dict(exact_rounding=True,observation_rounding_max=obs_error,
                raw_reward_rounding_max=raw_error,scaled_reward_rounding_max=scaled_error,
                total_reward_rounding_error=reward_error,wide_reward_sum=report,
                delivered_reward_sum=delivered,physical_provenance_verified=False,
                runtime_authorized=False,scientific_acceptance=False)


def read_wp5_physical_edge(jax,out,tick,receipts,operations,inputs,limits,metadata,*,journal_plan_sha256=None,preaccept=False,completed_rollout=False,reset_start=None,search_rule=None,c2_held=False,geometry_reference=None,interior_projection=False,coupled_projection=False,scan_held=False,pilot_held=False,lane_local=False,consumed_pilot=None,learner_operands=None,restored_sha256=None,continuation_held=False):
    """Independent persisted all-lane physical edge; no native dispatch.

    With a plan digest, reconstruct operations from the reserved sibling
    journal, never a caller summary. The report-only path remains held
    for fixtures and cannot establish durable journal origin.
    Preaccept checks the persisted input/packet/journal before any terminal
    observation or successor. Full lifecycle review remains separate.
    For STOP preserve the whole batch without inventing a causal replay.
    """
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_packet,read_wp5_packet
    from .lf1_r4_candidate import SCHEMA
    from .lf1_r4_diagnostic_binding import canon
    need(search_rule is None or search_rule==WP5_R5_SEARCH_RULE,'WP5 R5 physical edge rule')
    need(geometry_reference is None or (c2_held and callable(geometry_reference)),
         'WP5 C2 physical geometry reference scope')
    need(type(coupled_projection) is bool and
         (not coupled_projection or (c2_held and geometry_reference is not None and not interior_projection)),
         'WP5 C2 physical coupled scope')
    need(type(c2_held) is bool and (not c2_held or search_rule==WP5_R5_SEARCH_RULE),
         'WP5 C2 physical edge scope')
    need(type(pilot_held) is bool and (not pilot_held or c2_held),'WP5 pilot physical edge scope')
    need(type(continuation_held) is bool and (not continuation_held or
         (not pilot_held and c2_held and lane_local)),
         'WP5 continuation physical reader scope')
    need(type(lane_local) is bool and (not lane_local or
         (c2_held and journal_plan_sha256 is not None and geometry_reference is not None and
          (jax.default_backend()=='cpu' and _wp5_live.get() is None or pilot_held or continuation_held))),
         'WP5 lane-local physical edge claim required')
    closing_gap_steps=None
    point_joint_braking=False
    multi_joint_braking=False
    joint_reserve=0.
    viability_terminal_model=None
    terminal_rule=None
    if consumed_pilot is not None:
        from .lf1_r4_candidate import WP5_PILOT_SCOPE,wp5_contract
        from .lf1_p1_transaction import _stop_log_bytes
        from .native_qualification import exact_json
        shard=Path(out); slot=shard.parent
        raw=_stop_log_bytes(slot/'plan.json')
        claim=exact_json(_stop_log_bytes(slot/'claim.json'))['auth']
        need(pilot_held and lane_local and completed_rollout and not preaccept and
             jax.default_backend()=='cpu' and _wp5_live.get() is None and
             slot.parent==Path(wp5_contract(pilot_native=True)['storage']) and
             shard.resolve()==shard and shard.name in {'shard_%03d'%i for i in range(4)} and
             slot.name=='lf1_wp5_once_'+journal_plan_sha256 and
             raw==canon(consumed_pilot) and hashlib.sha256(raw).hexdigest()==journal_plan_sha256 and
             claim['scope']==WP5_PILOT_SCOPE and claim['plan_sha256']==journal_plan_sha256 and
             claim['head']==consumed_pilot['source'] and (slot/'stop.json').is_file() and
             consumed_pilot['contract']==wp5_contract(pilot_native=True),
             'WP5 consumed pilot read-only scope')
    if (pilot_held or continuation_held) and (consumed_pilot is not None or jax.default_backend()!='cpu'):
        from .lf1_r4_candidate import wp5_c2_physical_live,WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE
        if consumed_pilot is None:
            context=wp5_c2_physical_live(out=out,plan_sha256=journal_plan_sha256)
            plan=context['claim']['plan']
        else:plan=consumed_pilot
        need(scan_held and journal_plan_sha256 is not None and
             plan['schema']==(WP5_CONTINUATION_SCOPE if continuation_held else WP5_PILOT_SCOPE) and coupled_projection and
             plan['closing_gap_proposal_steps']==11 and
             lane_local==(plan.get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1'),
             'WP5 pilot physical reader claim')
        closing_gap_steps=plan['closing_gap_proposal_steps']
        need(plan['point_joint_braking'] in ('PREVIOUS_SOLVE_STOPPING_DISTANCE_V1',
             'PREVIOUS_SOLVE_STOPPING_DISTANCE_MULTI_V2'),'WP5 pilot physical reader early joint proposal claim')
        multi_joint_braking=plan['point_joint_braking']=='PREVIOUS_SOLVE_STOPPING_DISTANCE_MULTI_V2'
        point_joint_braking=True
        joint_reserve=plan['joint_hull_proposal_reserve_rad']
        need(plan['previous_control_joint_braking'] is True and joint_reserve==0.,
             'WP5 pilot physical reader previous control braking scope')
        terminal_rule=plan.get('viability_terminal_rule')
        need(terminal_rule in (None,'ACCEPTED_BOUNDARY_OUTWARD_20MS_V1',
                              'ACCEPTED_BOUNDARY_OUTWARD_20MS_V2',
                              'ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3'),'WP5 pilot terminal rule')
        if terminal_rule is not None:viability_terminal_model=inputs['model']
    need(type(tick) is int and 0<=tick<32,'WP5 physical edge tick')
    need(type(completed_rollout) is bool and (not completed_rollout or
         (not preaccept and journal_plan_sha256 is not None and 'transition_31.leaf' in receipts)),
         'WP5 complete rollout scope')
    need(type(preaccept) is bool and (not preaccept or journal_plan_sha256 is not None),
         'WP5 preaccept requires durable journal')
    out=Path(out)
    from .lf1_p0 import digest as valid_digest
    from .lf1_p1_chain import read_restored_carry
    restored=restored_sha256 is not None
    need(not restored or (valid_digest(restored_sha256) and continuation_held and not pilot_held and
         c2_held and lane_local and journal_plan_sha256 is not None),
         'WP5 continuation physical restored origin scope')
    initial_phase='initial_restore_post' if restored else 'initial_reset_post'
    if restored and tick==0:
        read_restored_carry(out,receipts,restored_sha256)
    need(learner_operands is None or (type(learner_operands) is dict and not learner_operands and
         completed_rollout and not preaccept),'WP5 learner operand reuse scope')
    ledger=_wp5_live.get()
    key=(out.resolve(),tick)
    if ledger is not None:
        need(journal_plan_sha256 is not None and operations is None and
             (reset_start is None)==(preaccept or completed_rollout),'WP5 live journal binding')
        need((ledger['pending'] is None)==(preaccept or completed_rollout),
             'WP5 unpaired live physical edge')
        need((key in ledger['edges'])==completed_rollout,'WP5 duplicate or missing physical edge')
    # A digest of the exact stored packet binds its validated logical bytes.
    # Reopen it on each use. Never accept a caller's review or a changed sidecar.
    def raw(phase,index=tick,*,stored=False):
        name=phase+'_%02d.leaf'%index
        receipt=receipts[name]
        sidecar=canon(receipt)
        side_receipt=dict(bytes=len(sidecar),sha256=hashlib.sha256(sidecar).hexdigest())
        need(read_packet(out/(name+'.receipt'),side_receipt,4096)==sidecar,
             'WP5 physical receipt identity')
        if stored:
            if c2_held and phase=='physical_packet':
                # The root commits the exact segment receipts. Recheck all
                # stored bytes on every cached-acceptance identity barrier.
                wp5_c2_segment_leaves(read_wp5_packet(out/name,receipt,268435456),
                    (out,index,receipts),verify_only=True)
                return None
            return read_packet(out/name,receipt,268435456,verify_only=True)
        return read_wp5_packet(out/name,receipt,268435456)
    def read(phase):return decode_leaf_packet(np,raw(phase))[1]
    def section(leaves,prefix):return {k[len(prefix):]:v for k,v in leaves.items() if k.startswith(prefix)}
    def same(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    def equal(a,b):return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if ledger is not None:
        prior=(initial_phase,-1) if tick==0 else ('post',tick-1)
        source=[prior,('pre',tick),('physical_pre',tick),('physical_packet',tick)]
        if point_joint_braking and tick:
            source.extend((('terminal',tick-1),('physical_packet',tick-1)))
        delivery=[(k,tick) for k in ('physical_post','terminal','transition','post')]
        def identity(names):
            return [receipts[phase+'_%02d.leaf'%index] for phase,index in names]
        def binding(ops):
            return hashlib.sha256(canon([journal_plan_sha256,tick,ops,identity(source),
                inputs['model'],inputs['identity']['model_copy']['options']['tolerance'],
                limits,metadata['layout']]+([search_rule] if search_rule is not None else [])+
                (['WP5_C2_LANE_LOCAL_M1'] if lane_local else ['WP5_C2_HELD_M1'] if c2_held else [])+
                (['LF0_SELF_GAPS_ONE_STEP_AND_LINEAR_10MS_V1'] if geometry_reference is not None else [])+
                (['C2_COUPLED_CONTACT_TANGENT'] if coupled_projection else [])+
                ([closing_gap_steps,plan['point_joint_braking'],joint_reserve,
                  plan['previous_control_joint_braking']] if point_joint_braking else []))).digest()
        if completed_rollout:
            digest,count=ledger['edges'][key]
            need(count<2,'WP5 excess live edge review')
            journal=read_wp2_operations(out/('control_%02d.operations'%tick),journal_plan_sha256,
                tick,full_control=True,wp5_lanes=WP5_SHARD,c2_held=c2_held,scan_held=scan_held,lane_local=lane_local)
            need((binding(journal),canon(identity(delivery)))==digest,'WP5 finalized physical identity')
            decoded={}
            for phase,index in source+delivery:
                if learner_operands is not None and index==tick and phase in ('pre','transition'):
                    # Authenticate and decode once instead of a hash-only read
                    # followed by a second independent read in verify_tick.
                    decoded[phase]=decode_leaf_packet(np,_WP5PacketView(raw(phase,index)))[1]
                else:raw(phase,index,stored=True)
            # Reconstruct all resets from the root on both pre-SGD reads.
            result=dict(physical_review=dict(accepted_control=True,independent_replay_reused=True),
                full_Data_transport_verified=True,learning_transport_verified=True,
                independent_all_Data_arithmetic_verified=False,journal_origin_verified=True,
                runtime_authorized=False,scientific_acceptance=False)
            if tick==31:
                result['reset_lineage']=read_wp5_reset_lineage(jax,np,out,receipts,tick,
                    journal_plan_sha256,inputs,limits,metadata,search_rule=search_rule,pilot_held=pilot_held,
                    restored_sha256=restored_sha256)
            ledger['edges'][key]=(digest,count+1)
            if learner_operands is not None:learner_operands.update(decoded)
            return result
    # A completed cold rollout has no writer in flight. Reuse the one
    # bounded I/O thread to authenticate and expand THIS packet while the
    # independent reader checks pre-carry, target and operation journal.
    # No future edge, producer result, live cache or second reader pool.
    group=_wp5_workers.get()
    cold_read=(group[3].submit(raw,'physical_packet')
               if ledger is None and completed_rollout and group is not None else None)
    try:
        pre=read('physical_pre');initial=section(pre,"['state']")
        before=raw('pre')
        carry=decode_leaf_packet(np,_WP5PacketView(before))[1]
        incoming=section(carry,"['state'].data")
        # Fresh source has no archived lane. Bind the actual first reset or
        # immediately preceding successor as a separate persisted edge.
        need(before== (raw(initial_phase,-1) if tick==0 else raw('post',tick-1)),
             'WP5 incoming environment continuity')
        need(len(initial)==122 and equal(initial,incoming),'WP5 full Data pre-control binding')
        fields=('requested','applied','lower','upper','correction','neutral_conflict',
                'initial_outside','outward_risk','reach_within_joint','force_rounding_bound')
        proposal={k:pre["['proposal']['"+k+"']"] for k in fields}
        need(len(pre)==122+2+len(fields),'WP5 physical pre inventory')
        proposal.update(schema=SCHEMA,reachability_certified=False,runtime_authorized=False)
        start_fields=('qpos','qvel','qacc_warmstart') if c2_held else ('qpos','qvel')
        dynamic=dict(start={k:initial['.'+k] for k in start_fields},
                     action=pre["['action']"],requested=pre["['requested']"],proposal=proposal)
        journal_bound=journal_plan_sha256 is not None
        if journal_bound:
            need(operations is None,'WP5 durable journal cannot accept caller summary')
            operations=read_wp2_operations(out/('control_%02d.operations'%tick),journal_plan_sha256,tick,
                full_control=True,wp5_lanes=initial['.qpos'].shape[0],c2_held=c2_held,scan_held=scan_held,
                lane_local=lane_local)
        else:need(type(operations) is dict,'WP5 fixture operation report required')
        need(reset_start is None or (journal_bound and not preaccept and not completed_rollout),
             'WP5 incremental live reset scope')
        packet={}
        if ledger is not None and not preaccept:
            pending,signature,packet=ledger['pending']
            need(pending==key and signature==binding(operations),'WP5 preaccepted physical identity')
            raw('physical_packet',stored=True)
            review=dict(accepted_control=True,independent_replay_reused=True)
            if lane_local:
                review.update(accepted_substeps=operations['accepted_substeps'],terminal_at=operations['terminal_at'])
        else:
            first_braking_target=None
            if point_joint_braking and tick:
                q,v=(dynamic['start'][k][...,i:]
                     for k,i in (('qpos',7),('qvel',6)))
                rows=inputs['model']['rows']
                bounds=np.asarray([r['joint_range'] for r in rows],np.float32).astype(np.float64)
                distance=np.where(v<0,q-bounds[:,0],bounds[:,1]-q)
                threatened=np.any((v!=0)&(distance<abs(v.astype(np.float64))*(3./256.)),axis=1)
                if threatened.any():
                    need(ledger is None or (out.resolve(),tick-1) in ledger['edges'],
                         'WP5 previous braking requires finalized predecessor')
                    prior,eligible=read_wp5_previous_braking_anchor(out,tick,receipts,dynamic['start'],threatened,
                        lane_local=lane_local,journal_plan_sha256=journal_plan_sha256 if lane_local else None)
                    if eligible.any():
                        first_braking_target=read_wp5_c2_braking_point(inputs['model'],q,v,proposal,
                            prior,allowed=eligible,multi_joint=multi_joint_braking)
            writing=ledger.get('writing') if ledger is not None else None
            if writing is None:
                payload=cold_read.result() if cold_read is not None else raw('physical_packet')
            else:
                owner,sink,payload,future=writing
                need(preaccept and key==owner and sink.receipts is receipts,'WP5 pending writer identity')
            try:
                review=reconcile_wp2_packet(payload,operations,inputs,limits,metadata,tick,
                    full_control=True,wp4_dynamic=dynamic,adaptive=search_rule is None,wp5_batch=True,
                    decoded_out=None if preaccept and ledger is None and not lane_local and
                        terminal_rule!='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3' else packet,search_rule=search_rule,
                    **(dict(c2_held=True,segment_context=(out,tick,receipts)) if c2_held else {}),
                    interior_projection=interior_projection,coupled_projection=coupled_projection,
                    closing_gap_steps=closing_gap_steps,
                    point_joint_braking=point_joint_braking,multi_joint_braking=multi_joint_braking,
                    joint_reserve=joint_reserve,
                    first_braking_target=first_braking_target,
                    classify_partial_stop=not lane_local and terminal_rule=='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3',
                    lane_local_initial_target=initial['.ctrl'] if lane_local else None,
                    **({'geometry_reference':geometry_reference} if geometry_reference is not None else {}))
            finally:
                if writing is not None:
                    ledger['writing']=None
                    receipt=future.result()
                    need(not sink.failed and receipt==receipts['physical_packet_%02d.leaf'%tick],
                         'WP5 durable packet barrier')
                    raw('physical_packet',stored=True)
    except BaseException as exc:
        if cold_read is not None:
            # Drain even if metadata fails; preserve the first causal failure.
            try:cold_read.result()
            except BaseException as failure:
                if failure is not exc and hasattr(exc,'add_note'):
                    exc.add_note('WP5 concurrent cold read failed: '+str(failure)[:256])
        raise
    result=dict(physical_review=review,full_Data_transport_verified=False,
                learning_transport_verified=False,independent_all_Data_arithmetic_verified=False,
                journal_origin_verified=journal_bound,runtime_authorized=False,scientific_acceptance=False)
    geometry_warning=None
    if terminal_rule=='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3' and review['accepted_control']:
        # A warning is not physical acceptance. Reuse exact accepted input
        # and post-Euler poses from the final 2 ms integration. No new solve.
        width=len(initial['.qpos'])
        # The preventive full-control rule is only evaluated for actual
        # 20 ms endpoints. Partial lanes already have a true terminal.
        eligible=(np.asarray(operations['accepted_substeps'])==10 if lane_local else np.ones(width,np.bool_))
        geometry_warning=np.zeros(width,np.bool_)
        if eligible.any():
            need(len(packet['prefix'])==10,'WP5 full-duration geometry prefix')
            last=packet['prefix'][-1]['physics']
            before=np.asarray(geometry_reference(last['input_qpos']),np.float64)
            after=np.asarray(geometry_reference(last['trace']['post_qpos']),np.float64)
            clearance=float(inputs['model']['reset_geometry']['collision_pose']['clearance'])
            need(before.shape==after.shape==(int(eligible.sum()),3) and
                 np.isfinite(before).all() and np.isfinite(after).all() and
                 np.all(before>=clearance) and np.all(after>=clearance),
                 'WP5 accepted boundary geometry operands')
            geometry_warning[eligible]=np.any(after+10.*np.minimum(after-before,0.)<clearance,axis=1)
        result['boundary_geometry_warning']=geometry_warning.tolist()
    if preaccept or not review['accepted_control']:
        need(all((phase+'_%02d.leaf'%tick) not in receipts and
                 not (out/(phase+'_%02d.leaf'%tick)).exists()
                 for phase in ('physical_post','terminal','post','transition')),
             'WP5 preaccept/physical STOP cannot have a successor')
        if preaccept:result['preaccept_only']=True
        if ledger is not None and review['accepted_control'] is True:
            need(len(ledger['edges'])<ledger['cap'] and len(review['reports'])==WP5_SHARD and
                 operations['lanes']==WP5_SHARD,'WP5 live replay coverage')
            ledger['pending']=(key,binding(operations),packet)
        return result
    post=read('physical_post');raw_data=section(post,"['raw']")
    evaluated=section(post,"['evaluated']")
    t=read('terminal')
    for k in ("['reset_keys']","['episodes']"):
        need(same(carry[k],t[k]),'WP5 control changed reset lineage '+k)
    terminal=section(t,"['state'].data")
    need(len(post)==244 and set(raw_data)==set(evaluated)==set(initial)
         and all(initial[k].shape==raw_data[k].shape==evaluated[k].shape and
                 initial[k].dtype==raw_data[k].dtype==evaluated[k].dtype for k in initial)
         and equal(raw_data,terminal),'WP5 complete terminal Data transport')
    if lane_local:
        life=packet['lane_local'];n=life['accepted_substeps'];integrated=life['step_integrated']
        width=len(n);mask=np.arange(10)[None,:]<n[:,None]
        need(n.tolist()==review['accepted_substeps'] and life['terminal_at'].tolist()==review['terminal_at'],
             'WP5 independent lane-local duration binding')
        carried={k:initial['.'+k].copy() for k in ('qpos','qvel','qacc_warmstart','ctrl')}
        expected_targets=np.zeros((width,10,29),np.float32)
        for j,item in enumerate(packet['prefix']):
            ids=np.flatnonzero(integrated[j]);physics=item['physics'];trace=physics['trace']
            for k in ('qpos','qvel'):
                need(same(carried[k][ids],physics['input_'+k]),'WP5 lane-local input carry '+k)
                carried[k][ids]=trace['post_'+k]
            carried['qacc_warmstart'][ids]=trace['qacc'];carried['ctrl'][ids]=trace['ctrl']
            expected_targets[ids,j]=trace['ctrl']
        for k,z in carried.items():
            need(same(raw_data['.'+k],z),'WP5 lane-local raw terminal carry '+k)
        for k in ('qpos','qvel'):
            need(same(evaluated['.'+k],packet['endpoint'][k]),'WP5 lane-local evaluated endpoint '+k)
        for k in initial:
            need(same(raw_data[k][n==0],initial[k][n==0]),'WP5 zero-duration raw Data changed '+k)
        final_target=carried['ctrl']
    else:
        for k in ('qpos','qvel'):
            need(same(initial['.'+k],packet['prefix'][0]['physics']['input_'+k]) and
                 same(raw_data['.'+k],packet['prefix'][-1]['physics']['trace']['post_'+k]) and
                 same(evaluated['.'+k],packet['endpoint'][k]),'WP5 same-solve primary Data '+k)
        if terminal_rule in ('ACCEPTED_BOUNDARY_OUTWARD_20MS_V2','ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3'):
            need(same(raw_data['.qacc_warmstart'],packet['prefix'][-1]['physics']['trace']['qacc']),
                 'WP5 preventive terminal same-solve acceleration lineage')
        final_target=packet['prefix'][-1]['physics']['trace']['ctrl'] if c2_held else proposal['applied']
    need(same(raw_data['.ctrl'],final_target) and
         same(evaluated['.ctrl'],packet['endpoint']['trace']['ctrl']) and
         same(raw_data['.ctrl'],evaluated['.ctrl']),
         'WP5 same-solve terminal applied target')
    # Bind every endpoint trace field that is a Data leaf, not just ctrl.
    for k,v in packet['endpoint']['trace'].items():
        if '.'+k in evaluated:
            need(same(evaluated['.'+k],v),'WP5 evaluated endpoint trace '+k)
    row=read('transition');ex=".extras['state_extras']"
    need(same(row['.action'],dynamic['action']) and
         same(row[ex+"['lf0_target']"],dynamic['requested']) and
         same(row[ex+"['lf0_applied_target']"],final_target),
         'WP5 physical to PPO action/target transport')
    target_path=ex+"['lf0_wp5_target']['applied_targets']"
    initial_ctrl_path=ex+"['lf0_wp5_target']['initial_ctrl']"
    need((initial_ctrl_path in row)==lane_local and
         (not lane_local or same(row[initial_ctrl_path],initial['.ctrl'])),
         'WP5 lane-local persisted initial ctrl')
    need((target_path in row)==c2_held,'WP5 C2 persisted learner treatment')
    if c2_held:
        if not lane_local:expected_targets=np.stack([x['physics']['trace']['ctrl'] for x in packet['prefix']],axis=1)
        need(same(row[target_path],expected_targets) and (lane_local or same(expected_targets[:,-1],final_target)),
             'WP5 C2 physical to learner applied target sequence')
    for k in fields:
        need(same(row[ex+"['lf0_wp5_target']['proposal']['"+k+"']"],proposal[k]),
             'WP5 persisted projection identity '+k)
    for k in ('qpos','qvel'):
        need(same(row[ex+"['lf0_wp5_target']['start_"+k+"']"],initial['.'+k]),
             'WP5 persisted projection start '+k)
    # Bind original substep evidence before interpreting its aggregates.
    steps=wp4_dictionary(row,ex+"['lf0_substeps']")
    trace=steps['trace']
    if lane_local:
        need(same(steps['count'],n) and same(steps['terminal_at'],life['terminal_at']) and
             same(steps['accepted_mask'],mask) and
             same(steps['elapsed_seconds'],n.astype(np.float32)*np.float32(.002)),
             'WP5 lane-local learner duration transport')
        need(all(v.shape[:2]==mask.shape and np.all(v[~mask]==0) for v in trace.values()),
             'WP5 lane-local inactive trace storage')
    for j,item in enumerate(packet['prefix']):
        ids=np.flatnonzero(integrated[j]) if lane_local else slice(None)
        need(equal({k:v[ids,j] for k,v in trace.items()},item['physics']['physical']),
             'WP5 raw physical substep transport')
    for k in steps['maxima']:
        need(same(steps['maxima'][k],np.max(trace[k],axis=1)) and
             same(steps['positive_counts'][k],np.sum(trace[k]>0,axis=1,dtype=np.int32)),
             'WP5 substep summary identity')
    measured=wp4_dictionary(row,ex+"['lf0_physical']")
    need(equal(measured,packet['endpoint']['physical']),'WP5 endpoint measurement transport')
    # Reconstruct original typed learner values from the transition, not
    # the fixed-schema environment carry. Compare the actual terminal delivery.
    obs=wp4_dictionary(t,"['state'].obs")
    raw_reward=wp4_dictionary(t,"['state'].info['lf0_reward_raw']")
    metrics=wp4_dictionary(t,"['state'].metrics")
    scaled={k[7:]:v for k,v in metrics.items() if k.startswith('reward/')}
    wide=wp4_dictionary(row,ex+"['lf0_wp4_learner_boundary']")
    read_wp4_learner_boundary(np,wide,obs,raw_reward,scaled,t["['state'].reward"],
                              t["['state'].done"],limits,research_batch=True,accepted_substeps=n if lane_local else None)
    # Verify sidecars for the exact terminal, post and transition read by
    # the independent reset reader; never replace terminal by reset obs.
    reset_receipts={}
    for phase in ('terminal','post','transition'):
        # The reset reader below independently decodes this same receipt.
        # Keep the sidecar and stored-byte check without expanding it twice.
        if phase=='post':raw(phase,stored=True)
        name=phase+'_%02d.leaf'%tick
        reset_receipts[name]=receipts[name]
    reset_review=read_wp5_reset_edge(jax,np,out,tick,reset_receipts,
        viability_terminal_model=viability_terminal_model,
        viability_rule=terminal_rule or 'ACCEPTED_BOUNDARY_OUTWARD_20MS_V1',
        geometry_warning=geometry_warning,partial_terminal=(n<10) if lane_local else None)
    result.update(full_Data_transport_verified=True,learning_transport_verified=True,
                  reset_edge=reset_review)
    if journal_bound and (not completed_rollout or tick==31):
        result['reset_lineage']=read_wp5_reset_lineage(jax,np,out,receipts,tick,journal_plan_sha256,
            inputs,limits,metadata,reset_start=reset_start,search_rule=search_rule,pilot_held=pilot_held,
            restored_sha256=restored_sha256)
    if ledger is not None:
        need(reset_start is not None and result['reset_lineage']['current_group_verified'] is True
             and result['reset_lineage']['reset_count']==reset_review['closed_lanes'],
             'WP5 finalized reset group')
        ledger['edges'][key]=((signature,canon(identity(delivery))),0)
        ledger['pending']=None
    if learner_operands is not None:learner_operands.update(pre=carry,transition=row)
    return result


def read_wp5_reset_packet(out,index,receipts,plan_sha256,inputs,limits,metadata,*,post=False,search_rule=None):
    """Fresh scalar or batched reset with same-solve review before delivery.

    Reset sampling/episode-key provenance is a separate lifecycle proof.
    Reuse the solver and contact/range arithmetic, not a new reset solver.
    """
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_packet,read_wp5_packet
    from .lf1_r4_diagnostic_binding import canon
    need(search_rule is None or search_rule==WP5_R5_SEARCH_RULE,'WP5 R5 reset packet rule')
    need(type(index) is int and 0<=index<48 and type(post) is bool,'WP5 reset packet scope')
    out=Path(out)
    def raw(phase):
        name='reset_%s_%02d.leaf'%(phase,index)
        receipt=receipts[name];side=canon(receipt)
        need(read_packet(out/(name+'.receipt'),dict(bytes=len(side),
            sha256=hashlib.sha256(side).hexdigest()),4096)==side,'WP5 reset receipt identity')
        return read_wp5_packet(out/name,receipt,268435456)
    def same(a,b):
        return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    initial=decode_leaf_packet(np,raw('pre'))[1]
    need(len(initial)==122,'WP5 reset input Data inventory')
    q,v,u=(initial['.'+k] for k in ('qpos','qvel','ctrl'))
    batch=q.ndim==2
    shape=q.shape[:-1]
    lanes=len(q) if batch else 1
    need(1<=lanes<=WP5_SHARD and q.shape==shape+(36,) and v.shape==shape+(35,) and u.shape==shape+(29,)
         and (batch or not shape) and all(x.shape[:len(shape)]==shape for x in initial.values()) and
         q.dtype==v.dtype==u.dtype==np.float32 and np.all(v==0) and same(u,q[...,7:]),
         'WP5 reset input pose/twist/target')
    ops=read_wp2_operations(out/('reset_%02d.operations'%index),plan_sha256,index,
                            horizon=0,wp5_lanes=lanes,wp5_reset=True)
    record=decode_wp2_packet(raw('packet'),batch=batch,wp5_batch=batch)
    stage=int(record['stage'])
    need(int(record['mode'])==1 and stage in (0,3,6) and int(record['forwards'])==1
         and int(record['integrations'])==0 and not record['prefix'] and
         ops['operation_sequence_complete'] and ops['pending'] is None and
         bool(record['failed'])==(stage!=0) and bool(record['endpoint'])==(stage==0),
         'WP5 reset operation chronology')
    frozen=np.asarray(inputs['identity']['model_copy']['options']['tolerance'],np.float32)
    if stage==0:
        end=record['endpoint'];solver=end['solver']
        tol=solver['exit']['tolerance'];h=solver['history']
        counts=dict(attempts=int(np.sum(h['attempts'])),positive_trials=int(np.sum(h['history']['count'])))
    else:
        failed=record['failed']
        need(any(k.startswith("['data'].") for k in failed),'WP5 reset STOP Data inventory')
        tol=failed["['solver']['exit']['tolerance']|<f4"]
        need(tol.dtype==np.uint32,'WP5 reset STOP tolerance bits');tol=tol.view(np.float32)
        a=failed["['solver']['history']['attempts']|<i4"]
        n=failed["['solver']['history']['history']['count']|<i4"]
        need(a.dtype==n.dtype==np.int32,'WP5 reset STOP count dtype')
        counts=dict(attempts=int(np.sum(a)),positive_trials=int(np.sum(n)))
        if stage==6:
            flag=failed["['physical']['reset_contact_valid']||b1"]
            need(flag.shape==shape and flag.dtype==np.bool_,'WP5 reset STOP contact flag')
    need(frozen.shape==() and np.isfinite(frozen) and frozen>0 and same(tol,np.broadcast_to(frozen,shape))
         and ops['forward_counts']==[counts],'WP5 reset frozen solver/operation identity')
    def review_lane(q,v,u,end):
        need({'physical','contact','trace','mass','solver','qpos','qvel'}==set(end),
             'WP5 reset endpoint inventory')
        solver=end['solver'];h=solver['history']
        counts=dict(attempts=int(np.sum(h['attempts'])),positive_trials=int(np.sum(h['history']['count'])))
        z=end['qpos'];w=end['qvel'];t=end['trace']
        need(same(v,w) and same(u,t['ctrl']) and same(u,z[7:]) and
             all(abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=limits['reset_quat_error']
                 for x in (q,z)) and (same(q,z) or read_wp3_normalized_carry(q,z)),
             'WP5 reset evaluated pose/target identity')
        sr=read_wp2_solve(solver,end['mass'],t,research_cap=12,research_wide=True,adaptive=search_rule is None,search_rule=search_rule)
        pr=read_wp2_physical(end['physical'],end['contact'],z,w,t,inputs['model'],limits,metadata['layout'])
        rv=end['contact']['reset_valid']
        need(rv.shape==() and rv.dtype==np.bool_,'WP5 reset contact flag')
        return (all(sr[k] is True for k in ('measurement_valid','decision_agreement',
                    'frozen_gradient_comparison','frozen_returned_balance_comparison'))
                  and sr['attempts']==counts['attempts'] and sr['positive_trials']==counts['positive_trials']
                  and all(v<=limits['force_abs'] for v in sr['boundary_residual_max'].values())
                  and pr['contact_measurement_valid'] is True and pr['strict_contact_screen'] is True
                  and pr['range_error_max']<=limits['range_abs'] and pr['force_error_max']<=limits['force_abs']
                  and all(v==0 for v in pr['range_excess_max'].values()) and bool(rv))
    accepted=False
    if stage==0:
        if batch:
            def select(tree,i):
                if isinstance(tree,dict):return {k:select(x,i) for k,x in tree.items()}
                need(tree.shape[:1]==shape,'WP5 reset endpoint lane axis')
                return np.asarray(tree[i])
            rows=[]
            for i in range(lanes):
                try:rows.append(review_lane(q[i],v[i],u[i],select(end,i)))
                except ValueError as exc:
                    if search_rule is None:raise
                    raise ValueError('WP5 R5 reset %s index %d lane %d: %s'%(out.name,index,i,exc)) from exc
            accepted=all(rows)
        else:accepted=review_lane(q,v,u,end)
    name='reset_post_%02d.leaf'%index
    if not post or not accepted:
        need(name not in receipts and not (out/name).exists(),'WP5 reset before delivery/STOP')
    else:
        delivered=decode_leaf_packet(np,raw('post'))[1]
        need(set(delivered)==set(initial) and all(delivered[k].shape==initial[k].shape and
             delivered[k].dtype==initial[k].dtype for k in initial),'WP5 reset delivered Data schema')
        for k,x in [('qpos',end['qpos']),('qvel',end['qvel'])]+list(end['trace'].items()):
            if '.'+k in delivered:need(same(delivered['.'+k],x),'WP5 reset endpoint Data '+k)
    return dict(accepted_reset=bool(accepted),stage=stage,post_transport_verified=bool(post and accepted),
                journal_origin_verified=True,reset_sampling_verified=False,
                independent_all_Data_arithmetic_verified=False,runtime_authorized=False,
                scientific_acceptance=False)


def read_wp5_reset_lineage(jax,np,out,receipts,tick,plan_sha256,inputs,limits,metadata,*,initial_only=False,reset_start=None,search_rule=None,pilot_held=False,restored_sha256=None):
    """Bind actual provider keys and 122-leaf Data to initial/fresh lane order.

    Original random draws and pose projection arithmetic are not inferred
    from key equality; that requires separate actual sampling replay.
    """
    from pathlib import Path
    from .lf1_p1_chain import read_packet,read_wp5_packet
    from .fullstate import decode_leaf_packet
    from .lf1_r4_diagnostic_binding import canon
    from .qualification_reader import replay_reset_velocity,replay_reset_geometry,reset_distribution_summary
    out=Path(out)
    need(search_rule is None or search_rule==WP5_R5_SEARCH_RULE,'WP5 R5 reset lineage rule')
    need(type(pilot_held) is bool and (not pilot_held or search_rule==WP5_R5_SEARCH_RULE),
         'WP5 pilot reset lineage scope')
    if pilot_held and jax.default_backend()!='cpu':
        from .lf1_r4_candidate import wp5_c2_physical_live,WP5_PILOT_SCOPE
        context=wp5_c2_physical_live(out=out,plan_sha256=plan_sha256)
        need(context['claim']['plan']['schema']==WP5_PILOT_SCOPE,'WP5 pilot reset lineage claim')
    from .lf1_r4_candidate import wp5_contract
    rollout_width=wp5_contract(pilot_held=True)['lanes'] if pilot_held else 8192
    need(type(tick) is int and 0<=tick<32 and type(initial_only) is bool,'WP5 reset lineage scope')
    def read(phase,index):
        name=phase+'_%02d.leaf'%index
        receipt=receipts[name];side=canon(receipt)
        need(read_packet(out/(name+'.receipt'),dict(bytes=len(side),
             sha256=hashlib.sha256(side).hexdigest()),4096)==side,'WP5 reset lineage sidecar')
        return decode_leaf_packet(np,read_wp5_packet(out/name,receipt,268435456))[1]
    def same(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    keys="['reset_keys']";episodes="['episodes']";prefix="['state'].data"
    def split(key,n):
        need(key.shape==(2,) and key.dtype==np.uint32,'WP5 reset lineage key schema')
        return np.asarray(jax.random.split(jax.numpy.asarray(key),n))
    # Restored lanes have no initial reset provider operation. Their exact
    # origin is independently pinned to the parent before any new control.
    restored=restored_sha256 is not None
    if restored:
        from .lf1_p0 import digest
        from .lf1_p1_chain import read_restored_carry
        need(not pilot_held and search_rule==WP5_R5_SEARCH_RULE and digest(restored_sha256),
             'WP5 restored reset lineage scope')
        if jax.default_backend()!='cpu':
            from .lf1_r4_candidate import wp5_c2_physical_live,WP5_CONTINUATION_SCOPE
            ctx=wp5_c2_physical_live(out=out,plan_sha256=plan_sha256)
            need(ctx['claim']['plan']['schema']==WP5_CONTINUATION_SCOPE,
                 'WP5 restored reset lineage live scope')
    # Live finalization checks only the new group after initial acceptance.
    # Offline transaction replay always starts from the root key or parent.
    if reset_start is not None:
        need(not initial_only and type(reset_start) is int and
             (0 if restored else 1)<=reset_start<=tick+1,
             'WP5 incremental reset ordinal')
        lanes=None
    elif restored:
        carry=decode_leaf_packet(np,read_restored_carry(out,receipts,restored_sha256))[1]
        lanes=len(carry[keys])
        need(lanes==WP5_SHARD and carry[keys].shape==(lanes,2) and carry[keys].dtype==np.uint32
             and carry[episodes].shape==(lanes,) and carry[episodes].dtype==np.int32
             and np.all(carry[episodes]>=0),'WP5 restored carry key/episode schema')
    else:
        seed=read('initial_reset_pre',-1);carry=read('initial_reset_post',-1)
        need(set(seed)=={"['input_key']","['root']","['keys']","['reset_root']","['offset']","['width']"},'WP5 initial key inventory')
        _,kr,kk=split(seed["['input_key']"],3)
        lanes=len(carry[keys])
        need(all(seed[k].shape==() and seed[k].dtype==np.int32 for k in ("['offset']","['width']")),
             'WP5 reset shard metadata')
        offset=int(seed["['offset']"])
        width=int(seed["['width']"])
        need((width==rollout_width and lanes==WP5_SHARD and offset%lanes==0 or
              not pilot_held and width==lanes and 1<=lanes<=16 and offset==0) and 0<=offset<=width-lanes,
             'WP5 initial shard scope')
        sl=slice(offset,offset+lanes)
        need(same(kr,seed["['root']"]) and same(kk,seed["['reset_root']"])
             and same(seed["['keys']"],split(kr,width)[sl]) and same(carry[keys],split(kk,width)[sl])
             and same(carry[episodes],np.zeros(lanes,np.int32)),'WP5 initial reset RNG chain')
    ordinal=0
    sampled_joints=[];effective_joints=[];indices=[]
    def bind(key,state,lane,data,delivery):
        target={k[len(prefix):]:v[lane] for k,v in state.items() if k.startswith(prefix+'.')}
        need(len(data)==122 and set(data)==set(target) and all(same(data[k],target[k]) for k in data),
             'WP5 reset provider full Data lane lineage')
        geom_prefix="['state'].info['lf0_reset_geometry']"
        geom=wp4_dictionary({k:np.asarray(v[lane]) for k,v in state.items() if k.startswith(geom_prefix)},geom_prefix)
        replay_reset_velocity(np,geom,target['.qvel'])
        model=inputs['model']
        centers=target['.geom_xpos'];rot=target['.geom_xmat'].reshape((-1,3,3))
        need(centers.ndim==2 and centers.shape[1]==3 and len(centers)==len(rot),
             'WP5 reset actual geom schema')
        feet=[model['geom_ids'][k] for k in ('left_foot','right_foot')]
        ids=model['reset_geometry']['collision_pose']['ids']
        replay_reset_geometry(np,geom,target['.qpos'],model,limits,centers=centers[feet],
             rotations=rot[feet],self_centers=centers[ids],self_rotations=rot[ids])
        sampled_joints.append(geom['sampled_qpos'][7:]);effective_joints.append(target['.qpos'][7:])
        indices.append(geom['pose_index'])
        need(same(delivery["['key']"],key),'WP5 reset learner key lineage')
        obs=wp4_dictionary(delivery,"['observation']")
        raw=wp4_dictionary(delivery,"['raw']")
        scaled=wp4_dictionary(delivery,"['scaled']")
        reward=delivery["['reward']"];done=delivery["['done']"]
        for k,v in obs.items():
            need(same(v,state["['state'].obs["+repr(k)+"]"][lane]),'WP5 reset observation lineage')
        for k,v in raw.items():
            need(same(v,state["['state'].info['lf0_reward_raw']["+repr(k)+"]"][lane]),'WP5 reset raw reward lineage')
        for k,v in scaled.items():
            need(same(v,state["['state'].metrics["+repr('reward/'+k)+"]"][lane]),'WP5 reset scaled reward lineage')
        need(same(reward,state["['state'].reward"][lane]) and same(done,state["['state'].done"][lane]),
             'WP5 reset learner scalar lineage')
        read_wp4_learner_boundary(np,wp4_dictionary(delivery,"['wide']"),obs,raw,scaled,reward,done,limits)
    def group(index,batch_keys,state,ids):
        saved=read('reset_key',index)
        need(set(saved)=={"['key']"} and same(saved["['key']"],batch_keys),'WP5 reset provider key lineage')
        review=read_wp5_reset_packet(out,index,receipts,plan_sha256,inputs,limits,metadata,post=True,search_rule=search_rule)
        need(review['accepted_reset'] and review['post_transport_verified'],'WP5 reset provider accepted delivery')
        data=read('reset_post',index);delivery=read('reset_delivery',index)
        need(all(x.shape[:1]==(len(ids),) for x in (*data.values(),*delivery.values())),
             'WP5 batch reset lane inventory')
        for i,lane in enumerate(ids):
            bind(batch_keys[i],state,lane,{k:np.asarray(v[i]) for k,v in data.items()},
                 {k:np.asarray(v[i]) for k,v in delivery.items()})
        return index+1
    ordinal=(0 if restored else group(0,seed["['keys']"],carry,range(lanes))) if reset_start is None else reset_start
    if not initial_only:
        for t in range(0 if reset_start is None else tick,tick+1):
            terminal=read('terminal',t)
            closed=terminal["['closed']"]
            if lanes is None:lanes=len(terminal[keys])
            need(1<=lanes<=WP5_SHARD and closed.shape==(lanes,) and closed.dtype==np.bool_,'WP5 fresh reset lineage mask')
            ids=np.flatnonzero(closed)
            if len(ids):
                batch_keys=np.asarray(jax.vmap(jax.random.split)(jax.numpy.asarray(terminal[keys][ids])))[:,1]
                ordinal=group(ordinal,batch_keys,read('post',t),ids)
    # No unbound provider reset may be silently skipped or consumed twice.
    for phase in ('reset_key','reset_pre','reset_packet','reset_post','reset_delivery'):
        expected={'%s_%02d.leaf'%(phase,i) for i in range(ordinal)}
        actual={k for k in receipts if k.startswith(phase+'_')}
        need(actual==expected,'WP5 reset provider ordinal inventory '+phase)
    distribution=None if not indices else reset_distribution_summary(np,np.stack(sampled_joints),np.stack(effective_joints),
                                            np.asarray(indices),inputs['model']['neutral'][7:])
    return dict(reset_key_Data_lineage_verified=reset_start is None,current_group_verified=True,
                reset_count=len(indices),reset_batches=ordinal,
                **(dict(restored_origin_verified=reset_start is None,
                        initial_reset_count=0) if restored else {}),
                reset_geometry_replayed=True,distribution_diagnostic=distribution,
                reset_sampling_verified=False,reset_distribution_verified=False,
                runtime_authorized=False,scientific_acceptance=False)


def read_wp5_reset_edge(jax,np,out,tick,receipts,*,viability_terminal_model=None,
                        viability_rule='ACCEPTED_BOUNDARY_OUTWARD_20MS_V1',geometry_warning=None,partial_terminal=None):
    """Independent persisted terminal/transition/successor leaf transport.
    
    Distinct natural-closure lifecycle; no native solve or producer callback.
    Key continuity uses the pinned RNG primitive, not a new PRNG algorithm.
    Does not certify reset sampling, solver, fullstate static aux or authority.
    """
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_wp5_packet
    need(type(tick) is int and 0<=tick<32,'WP5 held reset tick')
    names={p+'_%02d.leaf'%tick for p in ('terminal','post','transition')}
    need(type(receipts) is dict and set(receipts)==names,'WP5 reset edge receipts')
    def read(phase):
        name=phase+'_%02d.leaf'%tick
        return decode_leaf_packet(np,read_wp5_packet(Path(out)/name,receipts[name],268435456))[1]
    pre,post,row=map(read,('terminal','post','transition'))
    mask="['closed']";keys="['reset_keys']";episodes="['episodes']";prefix="['state']"
    need(set(pre)==set(post)|{mask} and mask not in post,'WP5 reset edge inventory')
    closed=pre[mask]
    need(closed.dtype==np.bool_ and closed.ndim==1 and 1<=len(closed)<=WP5_SHARD,'WP5 reset mask')
    lanes=len(closed)
    def same(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    for k in post:
        a,z=pre[k],post[k]
        need(a.shape==z.shape and a.dtype==z.dtype and a.ndim>0 and a.shape[0]==lanes,
             'WP5 reset edge leaf schema '+k)
        need(same(a[~closed],z[~closed]),'WP5 open lane changed '+k)
    need(pre[keys].shape==(lanes,2) and pre[keys].dtype==np.uint32 and
         pre[episodes].shape==(lanes,) and pre[episodes].dtype==np.int32 and
         np.all(pre[episodes]>=0) and np.all(pre[episodes]<np.iinfo(np.int32).max),
         'WP5 reset RNG/episode schema')
    expected=pre[keys].copy()
    if np.any(closed):
        expected[closed]=np.asarray(jax.vmap(jax.random.split)(jax.numpy.asarray(pre[keys][closed])))[:,0]
    need(same(expected,post[keys]) and same(pre[episodes]+closed.astype(np.int32),post[episodes]),
         'WP5 reset RNG/episode continuity')
    done=pre[prefix+'.done'];step=pre[prefix+".info['step']"]
    need(done.shape==step.shape==(lanes,) and done.dtype==np.float32 and step.dtype==np.int32
         and np.all((done==0)|(done==1)),'WP5 terminal mask schema')
    partial_reason=prefix+".info['lf1_partial_terminal']"
    need((partial_reason in pre)==(partial_terminal is not None),'WP5 partial terminal rule scope')
    if partial_terminal is not None:
        need(isinstance(partial_terminal,np.ndarray) and partial_terminal.dtype==np.bool_ and
             partial_terminal.shape==(lanes,) and same(pre[partial_reason],partial_terminal) and
             np.all(done[partial_terminal]==1) and not np.any(post[partial_reason][closed]),
             'WP5 partial true terminal/reset identity')
    reason=prefix+".info['lf1_viability_terminal']"
    need((reason in pre)==(viability_terminal_model is not None),'WP5 terminal policy scope')
    preventive_count=0
    nominal_band=None
    v3=viability_rule=='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3'
    need(viability_rule=='ACCEPTED_BOUNDARY_OUTWARD_20MS_V1' or
         (viability_terminal_model is not None and
          (viability_rule=='ACCEPTED_BOUNDARY_OUTWARD_20MS_V2' or v3)),
         'WP5 independent terminal rule')
    geometry_reason=prefix+".info['lf1_geometry_warning']"
    need((geometry_reason in pre)==v3 and (geometry_warning is not None)==v3,
         'WP5 terminal geometry scope')
    if v3:
        need(isinstance(geometry_warning,np.ndarray) and geometry_warning.dtype==np.bool_ and
             geometry_warning.shape==(lanes,) and same(pre[geometry_reason],geometry_warning)
             and not np.any(post[geometry_reason][closed]),'WP5 independent boundary geometry identity')
    if viability_terminal_model is not None:
        q=pre[prefix+'.data.qpos'];v=pre[prefix+'.data.qvel']
        native=pre[prefix+".info['lf0_native_done']"]
        fixture=pre[prefix+".info['lf0_fixture_terminal']"]
        need(q.shape==(lanes,36) and v.shape==(lanes,35) and q.dtype==v.dtype==np.float32 and
             np.isfinite(q).all() and np.isfinite(v).all() and native.shape==fixture.shape==(lanes,) and
             native.dtype==fixture.dtype==np.bool_ and not np.any(fixture),'WP5 preventive terminal operands')
        bounds=np.asarray([r['joint_range'] for r in viability_terminal_model['rows']],np.float32).astype(np.float64)
        need(bounds.shape==(29,2) and np.isfinite(bounds).all(),'WP5 preventive terminal joint bounds')
        if v3:
            # Software nominal band lies inside immutable full XML limits.
            # This records use of existing physical headroom; it does not
            # authorize crossing the original joint or target boundaries.
            need(np.all(bounds[:,1]-bounds[:,0]>.002),'WP5 nominal operating band width')
            pos=q[:,7:].astype(np.float64)
            excess=np.maximum(np.maximum(bounds[:,0]+.001-pos,pos-(bounds[:,1]-.001)),0.)
            need(np.all(pos>=bounds[:,0]) and np.all(pos<=bounds[:,1]),'WP5 hard joint limits unchanged')
            nominal_band=dict(reserve_rad=.001,endpoint_nominal_excess_max_rad=float(excess.max()),
                endpoint_band_lanes=int(np.any(excess>0.,axis=1).sum()))
        predicted=np.zeros(lanes,np.bool_)
        acceleration=None
        if viability_rule=='ACCEPTED_BOUNDARY_OUTWARD_20MS_V2' or v3:
            acceleration=pre[prefix+'.data.qacc_warmstart']
            need(acceleration.shape==(lanes,35) and acceleration.dtype in (np.float32,np.float64) and
                 np.isfinite(acceleration).all(),'WP5 preventive terminal acceleration')
        for lane in range(lanes):
            if native[lane]:continue
            for j,(low,high) in enumerate(bounds):
                position=float(q[lane,j+7]);velocity=float(v[lane,j+6])
                distance=position-low if velocity<0 else high-position
                if acceleration is None:
                    warning=velocity!=0. and distance<abs(velocity)*.02
                else:
                    next_velocity=velocity+float(np.float32(.002))*float(acceleration[lane,j+6])
                    lower_speed=max(0.,-velocity,-next_velocity)
                    upper_speed=max(0.,velocity,next_velocity)
                    warning=((lower_speed>0. and position-low<.001+.02*lower_speed) or
                             (upper_speed>0. and high-position<.001+.02*upper_speed))
                if warning:
                    predicted[lane]=True;break
        if v3:predicted=(predicted|geometry_warning)&~native
        expected_done=native|predicted
        if partial_terminal is not None:expected_done=expected_done|partial_terminal
        need(same(pre[reason],predicted) and same(done,expected_done.astype(np.float32)),
             'WP5 independent preventive terminal identity')
        need(not np.any(post[reason][closed]),'WP5 preventive terminal reset flag')
        preventive_count=int(predicted.sum())
    timeout=(step>=1000)&(done==0)
    need(same(closed,(done!=0)|timeout),'WP5 natural closure identity')
    need(same(row['.reward'],pre[prefix+'.reward']) and
         same(row['.discount'],(~closed).astype(np.float32)),'WP5 terminal reward/discount identity')
    for k,n in (('state',103),('privileged_state',216)):
        suffix="['"+k+"']"
        obs=pre[prefix+'.obs'+suffix]
        need(obs.shape==(lanes,n) and obs.dtype==np.float32 and
             same(obs,row['.next_observation'+suffix]),'WP5 terminal observation identity '+k)
    ex=".extras['state_extras']"
    for k,v in (('lf0_closed',closed),('lf0_terminal',done!=0),('truncation',timeout.astype(np.float32)),
                ('lf0_episode',pre[episodes]),('lf0_successor_episode',post[episodes])):
        need(same(row[ex+"['"+k+"']"],v),'WP5 reset transition identity '+k)
    # Reset states have zero reward/done and zero physical velocity; the
    # actual support/geometry/solver reconstruction remains a separate gate.
    for k in ('.done','.reward',".info['step']",'.data.qvel'):
        need(np.all(post[prefix+k][closed]==0),'WP5 reset zero boundary '+k)
    q=post[prefix+'.data.qpos'];v=post[prefix+'.data.qvel'];u=post[prefix+'.data.ctrl']
    need(q.shape==(lanes,36) and v.shape==(lanes,35) and u.shape==(lanes,29) and
         q.dtype==v.dtype==u.dtype==np.float32 and same(q[closed,7:],u[closed]),
         'WP5 reset M1 primary target identity')
    return dict(terminal_transition_verified=True,open_lane_leaf_identity=True,
                reset_rng_episode_continuity=True,closed_lanes=int(closed.sum()),
                **({'preventive_terminal_count':preventive_count} if viability_terminal_model is not None else {}),
                **({'nominal_operating_band':nominal_band,
                    'geometry_warning_count':int(geometry_warning.sum())} if v3 else {}),
                canonical_reset_physics_verified=False,all_Data_arithmetic_verified=False,
                runtime_authorized=False,scientific_acceptance=False)


def read_wp4_carry(out,manifest_receipt,*,initial_raw=None,inputs=None):
    """Independent persisted transport replay; no collector, JAX or physics call.

    Full environment bytes are compared at every control boundary. This is
    transport identity only: the archive, physical solve, RNG and numerical
    origin require their own readers before any runtime admission.
    """
    import json
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_packet
    from .lf1_r4_diagnostic_binding import canon
    out=Path(out)
    need(out.is_dir() and not out.is_symlink(),'WP4 collection directory')
    raw=read_packet(out/'manifest.json',manifest_receipt,65536)
    manifest=json.loads(raw)
    names={'learner_before.leaf','learner_after.leaf','transition.leaf','successor.leaf'}
    names|={'%s_%02d.leaf'%(phase,t) for phase in ('pre','post','transition','sample') for t in range(2)}
    need(type(manifest) is dict and set(manifest)=={'schema','artifacts'} and
         manifest['schema']=='LF1_WP4_COLLECTION_1' and canon(manifest)==raw and
         set(manifest['artifacts'])==names and {x.name for x in out.iterdir()}==names|{'manifest.json'},
         'WP4 collection manifest inventory')
    def packet(name):
        limit=16777216 if name in ('learner_before.leaf','learner_after.leaf','transition.leaf') else 4194304
        return read_packet(out/name,manifest['artifacts'][name],limit)
    def same(a,b):
        return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    need(packet('learner_before.leaf')==packet('learner_after.leaf'),'WP4 persisted frozen learner')
    need(packet('post_00.leaf')==packet('pre_01.leaf') and
         packet('post_01.leaf')==packet('successor.leaf'),'WP4 full environment byte continuity')
    _,data=decode_leaf_packet(np,packet('transition.leaf'))
    archived=False
    need((initial_raw is None)==(inputs is None),'WP4 archive scope')
    if initial_raw is not None:
        env,_=read_wp4_initial(initial_raw,inputs)
        _,initial=decode_leaf_packet(np,packet('pre_00.leaf'))
        need(set(initial)==set(env),'WP4 initial full environment inventory')
        # Independent exact promotion reference, limited to the qualified M1
        # derived/contact storage paths. All remaining leaves stay unchanged.
        wide=('act_dot','actuator_force','actuator_moment','actuator_velocity',
              'cacc','cdof','cdof_dot','cfrc_ext','cfrc_int','cinert','contact.dist',
              'contact.frame','contact.pos','crb','cvel','efc_D','efc_J','efc_aref',
              'efc_frictionloss','efc_pos','qLD','qM','qacc_smooth','qfrc_actuator',
              'qfrc_bias','qfrc_gravcomp','qfrc_passive','qfrc_smooth','xanchor','xaxis',
              'qacc','qacc_warmstart','efc_force','qfrc_constraint','sensordata')
        prefix="['state'].data."
        promotions={prefix+k:(np.float32,np.float64) for k in wide}
        promotions.update({prefix+'contact.'+k:(np.int32,np.int64) for k in ('geom','geom1','geom2')})
        need(set(promotions)<=set(env),'WP4 archived M1 promotion inventory')
        for k,v in env.items():
            if k in promotions:
                src,dst=promotions[k]
                need(v.dtype==src,'WP4 archived promotion source '+k)
                v=v.astype(dst)
            need(same(initial[k],v[None,...]),'WP4 archive to first carry '+k)
        _,all_initial=decode_leaf_packet(np,initial_raw)
        _,learner=decode_leaf_packet(np,packet('learner_before.leaf'))
        expected={k:v for k,v in all_initial.items() if not k.startswith("['environment'][")}
        need(set(expected)==set(learner) and all(same(v,learner[k]) for k,v in expected.items()),
             'WP4 archived frozen learner full inventory')
        archived=True
    for t in range(2):
        _,pre=decode_leaf_packet(np,packet('pre_%02d.leaf'%t))
        _,post=decode_leaf_packet(np,packet('post_%02d.leaf'%t))
        _,row=decode_leaf_packet(np,packet('transition_%02d.leaf'%t))
        _,sample=decode_leaf_packet(np,packet('sample_%02d.leaf'%t))
        need(set(row)==set(data),'WP4 transition leaf inventory')
        for k,v in row.items():
            x=data[k]
            need(x.shape[:2]==(1,2) and same(x[:,t],v),'WP4 exact stacked transition '+k)
        for k,n in (('state',103),('privileged_state',216)):
            suffix="['"+k+"']"
            a=pre["['state'].obs"+suffix];b=post["['state'].obs"+suffix]
            need(a.shape==b.shape==(1,n) and a.dtype==b.dtype==np.float32 and
                 same(a,row['.observation'+suffix]) and same(b,row['.next_observation'+suffix]) and
                 same(a,sample["['obs']"+suffix]),'WP4 environment observation transport '+k)
        for k in ("['reset_keys']","['episodes']"):
            need(same(pre[k],post[k]),'WP4 no-reset carry '+k)
        for k,n in (('qpos',36),('qvel',35),('ctrl',29)):
            for m in (pre,post):
                x=m["['state'].data."+k]
                need(x.shape==(1,n) and x.dtype==np.float32,'WP4 M1 carry schema '+k)
        need(same(post["['state'].data.ctrl"],row[".extras['state_extras']['lf0_applied_target']"]) and
             same(sample["['action']"],row['.action']) and
             same(post["['state'].reward"],row['.reward']),
             'WP4 applied target/action/reward transport')
        for k in ('raw_action','log_prob'):
            need(same(sample["['extras']['"+k+"']"],row[".extras['policy_extras']['"+k+"']"]),
                 'WP4 sampling transport '+k)
        need(np.all(post["['state'].done"]==0) and np.all(row['.discount']==1),
             'WP4 natural closure is outside probe')
    return dict(environment_byte_chain_verified=True,transition_transport_verified=True,
                frozen_learner_bytes_verified=True,controls=2,physical_origin_verified=False,
                archived_initial_source_verified=archived,gradient_origin_verified=False,
                runtime_authorized=False,production_authorized=False,scientific_acceptance=False)


def read_wp4_dynamic_packet(out,i,raw,ops,inputs,limits,metadata,*,adaptive=False,wp5_probe=False,probe_dir=None,profile=False):
    """Read exact target payload and delegate to canonical physical replay."""
    import json
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_packet
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_diagnostic_binding import canon
    from .lf1_r4_candidate import SCHEMA
    need(type(profile) is bool and (not profile or wp5_probe),'WP5 retained phase profile scope')
    need(type(i) is int and i in (0,1),'WP4 target index')
    targets=Path(out)/'targets'
    record=_stop_log_bytes(targets/('%02d.json'%i));receipt=json.loads(record)
    need(canon(receipt)==record,'WP4 target receipt canonical')
    _,leaves=decode_leaf_packet(np,read_packet(targets/('%02d.leaf'%i),receipt,65536))
    dynamic={'action':leaves.pop("['action']"),'requested':leaves.pop("['requested']"),
        'start':{k:leaves.pop("['start']['"+k+"']") for k in ('qpos','qvel')},'proposal':{}}
    fields=('requested','applied','lower','upper','correction','neutral_conflict','initial_outside',
        'outward_risk','reach_within_joint','force_rounding_bound')
    dynamic['proposal']={k:leaves.pop("['proposal']['"+k+"']") for k in fields}
    need(not leaves,'WP4 target packet inventory')
    dynamic['proposal'].update(schema=SCHEMA,reachability_certified=False,runtime_authorized=False)
    reference=reconcile_wp2_packet(raw,ops,inputs,limits,metadata,i,full_control=True,wp4_dynamic=dynamic,adaptive=adaptive)
    if not wp5_probe:return reference
    # Repeat only retained bytes. These rows are never training or new physics.
    import jax,time
    from .fullstate import leaf_packet
    from .lf1_p1_chain import PACKET_CAP
    need(adaptive and reference['accepted_control'] and _wp5_workers.get() is not None,
         'WP5 retained CPU probe scope')
    n=WP5_SHARD
    def batch(x):
        return np.broadcast_to(x,(n,)+x.shape) if isinstance(x,np.ndarray) else x
    row=decode_wp2_packet(raw)
    for k in ('prefix','endpoint'):row[k]=jax.tree_util.tree_map(batch,row[k])
    packed_start=time.monotonic_ns()
    packet=leaf_packet(jax,np,row,PACKET_CAP)
    pack_ns=time.monotonic_ns()-packed_start
    witness=jax.tree_util.tree_map(batch,dynamic)
    counts=[{k:v*n for k,v in r.items()} for r in ops['forward_counts']]
    replay_ops=dict(ops,scope='WP5_FRESH_BATCH_M1',lanes=n,forward_counts=counts,
                    solver_attempts=n*ops['solver_attempts'],positive_trials=n*ops['positive_trials'],
                    lane_forwards=n*11,lane_integrations=n*10)
    import tempfile,os
    from .lf1_p1_chain import encode_wp5_packet,write_packet,read_wp5_packet
    from .lf1_r4_candidate import wp5_contract
    # Exercise the real codec, fsync and immutable re-reads. Only this
    # synthetic repeated packet is temporary. Retained inputs stay read-only.
    with tempfile.TemporaryDirectory(dir=probe_dir) as tmp:
        path=Path(tmp)/'batch.leaf'
        device=path.parent.stat().st_dev
        sidecar=path.with_name(path.name+'.receipt')
        def persist():
            began=time.monotonic_ns();cpu=time.thread_time_ns()
            stored=encode_wp5_packet(packet,PACKET_CAP)
            encoded=time.monotonic_ns()
            receipt=write_packet(path,stored,PACKET_CAP)
            wrote=time.monotonic_ns()
            need(read_wp5_packet(path,receipt,PACKET_CAP,expected=packet) is packet,
                 'WP5 monitored durable write')
            rebound=time.monotonic_ns()
            side=write_packet(sidecar,canon(receipt),4096)
            ended=time.monotonic_ns()
            return receipt,side,ended,dict(writer_queue_ns=began-start,codec_ns=encoded-began,
                durable_write_ns=wrote-encoded,readback_ns=rebound-wrote,sidecar_ns=ended-rebound,
                writer_thread_cpu_ns=time.thread_time_ns()-cpu)
        def reconcile(payload,*,timing=None):
            return reconcile_wp2_packet(payload,replay_ops,inputs,limits,metadata,i,
                full_control=True,wp4_dynamic=witness,adaptive=True,wp5_batch=True,timing=timing)
        start=time.monotonic_ns()
        future=_wp5_workers.get()[3].submit(persist)
        try:
            reader_cpu=time.thread_time_ns()
            review=reconcile(packet)
            finished=time.monotonic_ns()
            reader_cpu=time.thread_time_ns()-reader_cpu
        finally:
            receipt,side,written,phase_timings=future.result()
        joined=time.monotonic_ns()
        need(read_packet(sidecar,side,4096)==canon(receipt),'WP5 monitored durable identity')
        read_packet(path,receipt,PACKET_CAP,verify_only=True)
        rebound=time.monotonic_ns()
        for _ in range(wp5_contract()['stored_identity_passes']):
            read_packet(path,receipt,PACKET_CAP,verify_only=True)
        checked=time.monotonic_ns()
        # Reopen and repeat every calculation, without live certificates.
        # The OS page cache and the worker pool may still be warm.
        wire_timing={} if profile else None
        math_timing={} if profile else None
        reopened=read_wp5_packet(path,receipt,PACKET_CAP,timing=wire_timing)
        after_read=time.monotonic_ns() if profile else None
        post=reconcile(reopened,timing=math_timing)
        ended=time.monotonic_ns()
    expected=canon(reference['reports'][0])
    failures=[]
    for phase,result in (('review',review),('post',post)):
        reports=result['reports']
        if not (result['accepted_control'] and len(reports)==n and
                all(canon(item)==expected for item in reports)):
            failures.append(phase)
            if probe_dir is not None:
                # STOP evidence, not an acceptance input. Deduplicate only
                # exact canonical bytes and preserve ordered lane membership.
                groups={}
                for lane,item in enumerate(reports):
                    raw_report=canon(item);key=hashlib.sha256(raw_report).hexdigest()
                    entry=groups.setdefault(key,dict(lanes=[],report=item))
                    need(canon(entry['report'])==raw_report,'WP5 report digest collision')
                    entry['lanes'].append(lane)
                failure=canon(dict(control=i,phase=phase,expected_lanes=n,
                    accepted_control=result['accepted_control'],scalar=reference['reports'][0],
                    groups=groups,runtime_authorized=False,scientific_acceptance=False))
                name='wp5_probe_%02d_%s_mismatch.json'%(i,phase)
                receipt=write_packet(Path(probe_dir)/name,failure,16777216)
                print('WP5_RETAINED_MISMATCH '+canon(dict(name=name,receipt=receipt)).decode(),flush=True)
    need(not failures,'WP5 retained parallel/scalar physical replay mismatch: '+str(failures))
    return dict(control=i,lanes=n,packet_bytes=len(packet),elapsed_ns=finished-start,
                stored_bytes=receipt['bytes'],write_readback_ns=written-start,
                parallel_ns=joined-start,read_ns=rebound-joined,
                pack_ns=pack_ns,post_replay_ns=ended-checked,post_scalar_identity=True,
                recheck_ns=checked-rebound,device='%d:%d'%(os.major(device),os.minor(device)),
                phase_timings=dict(phase_timings,reader_parent_thread_cpu_ns=reader_cpu),
                retained_sha256=hashlib.sha256(raw).hexdigest(),scalar_identity=True,
                **(dict(post_phases=dict(packet_total_ns=after_read-checked,
                      reconcile_total_ns=ended-after_read,**wire_timing,**math_timing),
                      stored_sha256=receipt['sha256'],logical_sha256=hashlib.sha256(packet).hexdigest()) if profile else {}))


def read_wp4_physical_prefix(out,plan_sha256,inputs,limits,metadata,*,collection_out=None,collection_receipt=None,adaptive=False):
    """Standalone ordered physical and full Data transport reader.

    No solver/forward, Actor, backward or producer callback. Data transport is
    distinguished from independent derivation of all cached Data leaves.
    """
    import json
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_packet
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_diagnostic_binding import canon
    out=Path(out)
    need(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==
         {'controls','targets','data'},'WP4 physical evidence inventory')
    for d in ('controls','targets','data'):
        need((out/d).is_dir() and not (out/d).is_symlink(),'WP4 physical evidence directory '+d)
    need((collection_out is None)==(collection_receipt is None),'WP4 physical collection scope')
    validate=lambda i,raw,ops:read_wp4_dynamic_packet(out,i,raw,ops,inputs,limits,metadata,adaptive=adaptive)
    report=read_wp2_prefix(out/'controls',plan_sha256,validate,limits=limits,full_control=True,wp4=True)
    result=dict(report,collection_Data_transport_verified=False,fullstate_continuity_verified=False,
                independent_all_Data_arithmetic_verified=False)
    if not report['two_control_physical_prefix_complete']:
        return result
    need({p.name for p in (out/'targets').iterdir()}==
         {'%02d.%s'%(i,s) for i in range(2) for s in ('json','leaf')} and
         {p.name for p in (out/'data').iterdir()}=={'00','01'},'WP4 complete physical artifact inventory')
    def decoded(path,name,cap):
        raw=_stop_log_bytes(path/(name+'.json'));receipt=json.loads(raw)
        need(canon(receipt)==raw,'WP4 Data receipt canonical')
        return decode_leaf_packet(np,read_packet(path/(name+'.leaf'),receipt,cap))[1]
    def same(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    def section(leaves,prefix):
        return {k[len(prefix):]:v for k,v in leaves.items() if k.startswith(prefix)}
    collection=None
    if collection_out is not None:
        collection_out=Path(collection_out)
        carry=read_wp4_carry(collection_out,collection_receipt)
        need(carry['environment_byte_chain_verified'],'WP4 physical collection carry')
        raw=read_packet(collection_out/'manifest.json',collection_receipt,65536)
        collection=json.loads(raw)['artifacts']
        def collected(name):
            return decode_leaf_packet(np,read_packet(collection_out/name,collection[name],4194304))[1]
    previous=None
    for i in range(2):
        d=out/'data'/('%02d'%i)
        need(d.is_dir() and not d.is_symlink() and {p.name for p in d.iterdir()}==
             {'initial.leaf','initial.json','terminal.leaf','terminal.json'},'WP4 complete Data inventory')
        initial=decoded(d,'initial',4194304);terminal=decoded(d,'terminal',4194304)
        raw=section(terminal,"['raw']");evaluated=section(terminal,"['evaluated']")
        need(len(initial)==len(raw)==len(evaluated)==122 and set(initial)==set(raw)==set(evaluated) and
             len(terminal)==244,'WP4 full Data leaf schema')
        need(all(initial[k].dtype==raw[k].dtype==evaluated[k].dtype and
             initial[k].shape==raw[k].shape==evaluated[k].shape for k in initial),'WP4 fixed Data schema')
        if previous is not None:
            need(all(same(previous[k],initial[k]) for k in initial),'WP4 raw Data carry across controls')
        previous=raw
        slot=out/'controls'/('%02d'%i)
        receipt=json.loads(_stop_log_bytes(slot/'receipt.json'))
        packet=decode_wp2_packet(read_packet(slot/'packet.leaf',receipt,WP2_PACKET_CAPS[0]))
        for k in ('qpos','qvel'):
            need(same(initial['.'+k],packet['prefix'][0]['physics']['input_'+k]) and
                 same(raw['.'+k],packet['prefix'][-1]['physics']['trace']['post_'+k]) and
                 same(evaluated['.'+k],packet['endpoint'][k]),'WP4 Data/physical packet identity '+k)
        need(same(raw['.ctrl'],packet['endpoint']['trace']['ctrl']) and
             same(evaluated['.ctrl'],raw['.ctrl']),'WP4 terminal applied target identity')
        if collection is not None:
            pre=section(collected('pre_%02d.leaf'%i),"['state'].data")
            post=section(collected('post_%02d.leaf'%i),"['state'].data")
            need(set(pre)==set(post)==set(initial) and all(same(pre[k],initial[k][None,...]) and
                 same(post[k],raw[k][None,...]) for k in initial),'WP4 physical/collector full Data bytes')
            target=decoded(out/'targets','%02d'%i,65536)
            sample=collected('sample_%02d.leaf'%i);row=collected('transition_%02d.leaf'%i)
            need(same(sample["['action']"][0],target["['action']"]) and
                 same(row[".extras['state_extras']['lf0_target']"][0],target["['requested']"]) and
                 same(row[".extras['state_extras']['lf0_applied_target']"][0],target["['proposal']['applied']"]),
                 'WP4 sampled/requested/applied physical learning binding')
    result.update(full_Data_continuity_verified=True,fullstate_continuity_verified=collection is not None,
                  collection_Data_transport_verified=collection is not None)
    return result


def read_wp4_backward(out,manifest_receipt,collection_out,collection_receipt,*,retained_input=None):
    """Read completed backward transport without a gradient or optimizer call.

    Checks exact persisted input/collection and parameter/gradient inventory.
    Retained mode reads only a pinned pre-backward input, never a completion.
    Does not establish correctness of the derivative itself.
    """
    import json
    from pathlib import Path
    from .fullstate import decode_leaf_packet
    from .lf1_p1_chain import read_packet
    from .lf1_p1_transaction import _stop_log_bytes,gradient_norm_evidence
    from .lf1_r4_diagnostic_binding import canon
    out,collection_out=Path(out),Path(collection_out)
    need(out.is_dir() and not out.is_symlink() and collection_out.is_dir() and
         not collection_out.is_symlink(),'WP4 backward directory')
    pending=retained_input is not None
    if pending:
        need(manifest_receipt is None and {x.name for x in out.iterdir()}=={'input.leaf'},
             'WP4 retained pre-backward inventory')
    else:
        raw=read_packet(out/'manifest.json',manifest_receipt,65536)
        m=json.loads(raw);names={'input.leaf','gae.leaf','output.leaf'}
        need(type(m) is dict and canon(m)==raw and m==dict(schema='LF1_WP4_BACKWARD_1',
             artifacts=m.get('artifacts'),collection=collection_receipt,backward_attempts=1,
             optimizer_updates=0,independent_gradient_origin_verified=False) and
             set(m['artifacts'])==names and {x.name for x in out.iterdir()}==
             names|{'manifest.json','backward.begin','backward.end'},'WP4 backward manifest inventory')
        need(_stop_log_bytes(out/'backward.begin')==canon(dict(attempt=0,input=m['artifacts']['input.leaf']))
             and _stop_log_bytes(out/'backward.end')==canon(dict(attempt=0,completed=True)),
             'WP4 backward operation receipt')
    def decode(root,name,receipt,cap):
        return decode_leaf_packet(np,read_packet(root/name,receipt,cap))[1]
    c_raw=read_packet(collection_out/'manifest.json',collection_receipt,65536)
    c=json.loads(c_raw)
    need(canon(c)==c_raw and c['schema']=='LF1_WP4_COLLECTION_1','WP4 backward collection identity')
    collection=c['artifacts']
    a=decode(out,'input.leaf',retained_input if pending else m['artifacts']['input.leaf'],16777216)
    def section(leaves,prefix):
        return {k[len(prefix):]:v for k,v in leaves.items() if k.startswith(prefix)}
    def same(x,y):
        return set(x)==set(y) and all(v.dtype==y[k].dtype and v.shape==y[k].shape and
                 v.tobytes()==y[k].tobytes() for k,v in x.items())
    for name,prefix,cap in [('transition.leaf',"['data']",16777216),
         ('learner_before.leaf',"['learner']",16777216),
         ('sample_00.leaf',"['sampling'][0]",4194304),
         ('sample_01.leaf',"['sampling'][1]",4194304)]:
        expected=decode(collection_out,name,collection[name],cap)
        need(same(section(a,prefix),expected),'WP4 retained backward input '+name)
    if pending:
        prefixes=("[\'data\']","[\'learner\']","[\'sampling\'][0]","[\'sampling\'][1]")
        key=a["['key']"]
        need(key.dtype==np.uint32 and key.shape==(2,) and
             all(k=="['key']" or any(k.startswith(p) for p in prefixes) for k in a),
             'WP4 retained input key/inventory')
        need(read_packet(collection_out/'learner_before.leaf',collection['learner_before.leaf'],16777216)==
             read_packet(collection_out/'learner_after.leaf',collection['learner_after.leaf'],16777216),
             'WP4 retained frozen learner')
        return dict(input_leaves=len(a),section_counts=[len(section(a,p)) for p in prefixes],
                    collection_inputs_verified=True,frozen_learner_verified=True,
                    backward_attempts=0,optimizer_updates=0,independent_gradient_origin_verified=False,
                    runtime_authorized=False,production_authorized=False,scientific_acceptance=False)
    z=decode(out,'output.leaf',m['artifacts']['output.leaf'],16777216)
    gae=decode(out,'gae.leaf',m['artifacts']['gae.leaf'],16777216)
    need(bool(gae),'WP4 persisted GAE inventory')
    need(same(section(a,"['learner']"),section(z,"['learner']")),'WP4 retained learner immutable')
    params=section(a,"['learner']['params']")
    grad=section(z,"['gradient']")
    need(bool(params) and set(params)==set(grad) and all(v.dtype==grad[k].dtype==np.float32
         and v.shape==grad[k].shape for k,v in params.items()),'WP4 persisted gradient schema')
    return dict(backward_attempts=1,optimizer_updates=0,collection_inputs_verified=True,
                frozen_learner_verified=True,gradient_schema_verified=True,
                gradient_norm=gradient_norm_evidence(np,list(grad.values())),
                independent_gradient_origin_verified=False,runtime_authorized=False,
                production_authorized=False,scientific_acceptance=False)


def wp4_gradient_reference(np,a,actual=None,*,detached=None,critic_out=None,scale_aware_ratio=False):
    """Independent FP64 derivative of the frozen detached PPO surrogate.

    Historical WP4 retains its exact 1x2 GAE path. WP5 uses replay-checked
    detached targets, not a derivative through GAE. The reference is a
    diagnostic, with no new numerical gate or authorization.
    """
    P="['learner']['params']";N="['learner']['normalizer']";D="['data']"
    E=D+".extras['policy_extras']"
    need(type(scale_aware_ratio) is bool and (not scale_aware_ratio or detached is not None),
         'WP5 scale-aware gradient reference scope')
    shape=(1,2) if detached is None else a[E+"['log_prob']"].shape
    need(len(shape)==2 and 1<=shape[0]<=1024 and 1<=shape[1]<=32,'WP5 reference shape')
    count=shape[0]*shape[1]
    if critic_out is not None:
        need(detached is not None and isinstance(critic_out,np.ndarray) and critic_out.shape==shape
             and critic_out.dtype==np.float64 and critic_out.flags.c_contiguous
             and critic_out.flags.writeable,'WP5 fused critic output buffer')
    def checked(k,shape):
        x=a[k]
        need(x.shape==shape and x.dtype==np.float32 and np.isfinite(x).all(),
             'WP4 gradient reference schema '+k)
        return x.astype(np.float64)
    weights={};layers={};observations={}
    for branch,q,sizes in (('policy','state',(103,512,256,64,58)),
                            ('value','privileged_state',(216,256,256,256,256,1))):
        m=checked(N+".mean['"+q+"']",(sizes[0],));s=checked(N+".std['"+q+"']",(sizes[0],))
        need(np.all(s>0),'WP4 gradient reference normalizer')
        x=checked(D+".observation['"+q+"']",shape+(sizes[0],)).reshape(count,sizes[0])
        observations[branch]=(x-m)/s
        layers[branch]=[]
        for i,(n,k) in enumerate(zip(sizes,sizes[1:])):
            prefix=P+'.'+branch+"['params']['hidden_"+str(i)+"']"
            wk=prefix+"['kernel']";bk=prefix+"['bias']"
            weights[wk]=checked(wk,(n,k));weights[bk]=checked(bk,(k,))
            layers[branch].append((wk,bk,i<len(sizes)-2))
        if branch=='value' and detached is None:
            last=(checked(D+".next_observation['privileged_state']",(1,2,216))[0,-1:]-m)/s
    need(set(weights)=={k for k in a if k.startswith(P)},'WP4 gradient reference parameter inventory')
    def sigmoid(x):return np.exp(-np.logaddexp(0.,-x))
    def forward(branch,x):
        cache=[]
        for wk,bk,active in layers[branch]:
            z=x@weights[wk]+weights[bk];cache.append((wk,bk,x,z,active))
            x=z*sigmoid(z) if active else z
        return x,cache
    def reverse(cache,g):
        out={}
        for wk,bk,x,z,active in reversed(cache):
            if active:
                s=sigmoid(z);g=g*s*(1+z*(1-s))
            out[wk]=x.T@g;out[bk]=g.sum(axis=0);g=g@weights[wk].T
        return out
    def density(logits,raw,old):
        mu,s=np.split(logits,2,axis=-1)
        sigma=np.logaddexp(0.,s)+.001;diff=raw-mu
        logp=(-.5*(diff/sigma)**2-.5*np.log(2*np.pi)-np.log(sigma)
              -2*(np.log(2)-raw-np.logaddexp(0.,-2*raw))).sum(axis=-1)
        ratio=np.exp(logp-old)
        need(np.isfinite(ratio).all(),'WP4 gradient reference nonfinite ratio')
        jac=np.concatenate((diff/sigma**2,(diff**2/sigma**3-1/sigma)*sigmoid(s)),axis=-1)
        return logp,ratio,jac
    raw=checked(E+"['raw_action']",shape+(29,)).reshape(count,29)
    old=checked(E+"['log_prob']",shape).reshape(count)
    if detached is None:
        reward=.1*checked(D+'.reward',(1,2))[0]
        discount=checked(D+'.discount',(1,2));tr=checked(D+".extras['state_extras']['truncation']",(1,2))
        need(np.all(discount==1) and np.all(tr==0),'WP4 gradient reference no-reset scope')
        val,vc=forward('value',observations['value']);val=val[:,0]
        boot=float(forward('value',last)[0][0,0]);delta=reward+.98*np.r_[val[1:],boot]-val
        vs=val+np.array([delta[0]+.98*.95*delta[1],delta[1]])
        adv=reward+.98*np.r_[vs[1:],boot]-val;adv=(adv-adv.mean())/(adv.std()+1e-8)
        logits,pc=forward('policy',observations['policy']);logp,ratio,jac=density(logits,raw,old)
        need(not np.any((ratio==.8)|(ratio==1.2)),'WP4 gradient reference clipping kink/nonfinite')
        active=((adv>=0)&(ratio<1.2))|((adv<0)&(ratio>.8))
        grad=reverse(pc,(-adv*ratio*active/2)[:,None]*jac)
        grad.update(reverse(vc,((val-vs)*.25)[:,None]))
        policy=-float(np.minimum(ratio*adv,np.clip(ratio,.8,1.2)*adv).mean())
        value=.25*float(np.mean((val-vs)**2))
        logerr=float(np.max(np.abs(logp-old)));extra={}
    else:
        from .lf1_p1_transaction import wp5_ratio_error
        need(type(detached) is dict and set(detached)=={'vs','raw_advantages','advantages','ratio','target_logp'},'WP5 detached inventory')
        for v in detached.values():
            need(v.shape==shape[::-1] and v.dtype==np.float32 and np.isfinite(v).all(),'WP5 detached shape/dtype')
        vs=detached['vs'].T.reshape(count).astype(np.float64)
        adv=detached['raw_advantages'].T.reshape(count).astype(np.float64)
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        observed_adv=detached['advantages'].T.reshape(count).astype(np.float64)
        observed_ratio=detached['ratio'].T.reshape(count)
        observed_logp=detached['target_logp'].T.reshape(count).astype(np.float64)
        need(np.all(observed_ratio>=0),'WP5 detached ratio domain')
        grad={k:np.zeros_like(v) for k,v in weights.items()}
        policy=value=logerr=0.;ties=mismatch=relevant_ties=0
        ratio_errors={}
        for begin in range(0,count,4096):
            sl=slice(begin,min(begin+4096,count));ad=adv[sl]
            logits,pc=forward('policy',observations['policy'][sl])
            val,vc=forward('value',observations['value'][sl]);val=val[:,0]
            if critic_out is not None:critic_out.reshape(-1)[sl]=val
            logp,ratio,jac=density(logits,raw[sl],old[sl])
            active=((ad>=0)&(ratio<1.2))|((ad<0)&(ratio>.8))
            ar=observed_ratio[sl];aa=observed_adv[sl]
            actual_active=((aa>=0)&(ar<np.float32(1.2)))|((aa<0)&(ar>np.float32(.8)))
            ties+=int(np.count_nonzero((ratio==.8)|(ratio==1.2)|(ar==np.float32(.8))|(ar==np.float32(1.2))))
            relevant_ties+=int(np.count_nonzero(
                ((ad>0)&(ratio==1.2))|((ad<0)&(ratio==.8))|
                ((aa>0)&(ar==np.float32(1.2)))|((aa<0)&(ar==np.float32(.8)))))
            mismatch+=int(np.count_nonzero((active!=actual_active)&((ad!=0)|(aa!=0))))
            part=reverse(pc,(-ad*ratio*active/count)[:,None]*jac)
            part.update(reverse(vc,((val-vs[sl])*(.5/count))[:,None]))
            for k,v in part.items():grad[k]+=v
            policy-=float(np.sum(np.minimum(ratio*ad,np.clip(ratio,.8,1.2)*ad)))/count
            value+=.25*float(np.sum((val-vs[sl])**2))/count
            logerr=max(logerr,float(np.max(np.abs(logp-observed_logp[sl]))))
            for name,error in wp5_ratio_error(np,ar,ratio,scale_aware_ratio=scale_aware_ratio).items():
                ratio_errors[name]=max(ratio_errors.get(name,0.),error)
        extra=dict(reference_scope='WP5_CONDITIONAL_ON_REPLAY_CHECKED_DETACHED_TARGETS',rows=count,
                   clip_tie_rows=ties,clip_relevant_tie_rows=relevant_ties,clip_branch_mismatch_rows=mismatch,
                   advantage_normalization_max_error=float(np.max(np.abs(adv-observed_adv))),**ratio_errors)
    need(set(grad)==set(weights) and all(g.shape==weights[k].shape and np.isfinite(g).all()
         for k,g in grad.items()),'WP4 gradient reference finite inventory')
    report=dict(gradient_leaves=len(grad),gradient_elements=sum(g.size for g in grad.values()),
        gradient_norms={b:float(np.sqrt(sum(np.sum(g*g) for k,g in grad.items() if '.'+b+"['" in k)))
                        for b in ('policy','value')},policy_loss=policy,value_loss=value,
        logprob_max_error=logerr,independent_gradient_origin_verified=False,numerical_gate=None,**extra)
    if actual is not None:
        prefix="['gradient']"
        observed={P+k[len(prefix):]:v for k,v in actual.items() if k.startswith(prefix)}
        need(set(observed)==set(grad),'WP4 actual gradient reference inventory')
        rows={}
        for k,ref in sorted(grad.items()):
            x=observed[k]
            need(x.dtype==np.float32 and x.shape==ref.shape and np.isfinite(x).all(),
                 'WP4 actual gradient comparison schema '+k)
            x=x.astype(np.float64);d=x-ref
            rn=float(np.linalg.norm(ref.ravel()));xn=float(np.linalg.norm(x.ravel()))
            en=float(np.linalg.norm(d.ravel()))
            rows[k]=dict(elements=ref.size,reference_l2=rn,actual_l2=xn,error_l2=en,
                max_abs_error=float(np.max(np.abs(d))),relative_l2=None if rn==0 else en/rn,
                cosine=None if rn==0 or xn==0 else float(np.dot(x.ravel(),ref.ravel())/(rn*xn)))
        report['comparison']=dict(leaves=rows,actual_gradient_elements=sum(x.size for x in observed.values()),
            max_abs_error=max(v['max_abs_error'] for v in rows.values()),
            error_l2=float(np.sqrt(sum(v['error_l2']**2 for v in rows.values()))),
            comparison_complete=True,acceptance_gate=None)
    return report,grad


def read_wp4_learning(np,data,weights,gae,witness,metrics,limits):
    """Independent forward learning replay for a supplied 1x2 WP4 transition.

    The caller must bind persisted typed inputs and frozen weights. This
    reader does not establish native physical, RNG, reward or gradient origin.
    No extra numeric tolerance or new acceptance status.
    """
    from .lf1_p1 import exact_limits,replay_gae
    from .lf1_p1_ppo_witness import replay_minibatch
    from .lf1_p1_transaction import bind_loss_inputs,loss_reference
    exact_limits(limits)
    policy=data.extras['policy_extras'];extra=data.extras['state_extras']
    need(set(policy)=={'raw_action','log_prob'},'WP4 policy extras')
    behavior=dict(obs=np.asarray(data.observation['state']),raw=np.asarray(policy['raw_action']),
                  delivered=np.asarray(policy['log_prob']),action=np.asarray(data.action))
    bind_loss_inputs(np,data,behavior,gae,lanes=1,unroll=2)
    for k in ('state','privileged_state'):
        a,b=np.asarray(data.observation[k])[:,1],np.asarray(data.next_observation[k])[:,0]
        need(a.dtype==b.dtype==np.float32 and a.shape==b.shape
             and a.tobytes()==b.tobytes(),'WP4 next observation continuity '+k)
    need(np.all(np.asarray(data.discount)==1) and np.all(np.asarray(extra['truncation'])==0),
         'WP4 natural closure/reset is outside the held probe')
    def at(tree,t):
        return {k:at(v,t) for k,v in tree.items()} if type(tree) is dict else np.asarray(tree)[0,t]
    boundary=[]
    for t in range(2):
        boundary.append(read_wp4_learner_boundary(np,at(extra['lf0_wp4_learner_boundary'],t),
            at(data.next_observation,t),at(extra['lf0_wp4_raw_reward'],t),
            {k[7:]:v for k,v in at(extra['lf0_reward_scaled_terms'],t).items()},
            np.asarray(data.reward)[0,t],np.asarray(extra['lf0_terminal'],dtype=np.float32)[0,t],limits))
    for k in ('lf0_target','lf0_applied_target'):
        x=np.asarray(extra[k])
        need(x.shape==(1,2,29) and x.dtype==np.float32 and np.isfinite(x).all(),
             'WP4 distinct target inventory '+k)
    sub=extra['lf0_substeps']
    applied=np.asarray(extra['lf0_applied_target'])
    ctrl=np.asarray(sub['trace']['ctrl'])
    endctrl=np.asarray(extra['lf0_physical']['ctrl'])
    expected=np.broadcast_to(applied[:,:,None,:],(1,2,10,29))
    need(ctrl.dtype==endctrl.dtype==np.float32 and ctrl.shape==expected.shape
         and endctrl.shape==applied.shape and ctrl.tobytes()==expected.tobytes()
         and endctrl.tobytes()==applied.tobytes(),'WP4 actual applied target transport')
    need(np.max(np.abs(np.tanh(behavior['raw'].astype(np.float64))-behavior['action']))
         <=limits['action_abs'],'WP4 raw policy action identity')
    gref=replay_gae(np,weights,gae,1,2,limits)
    need(gref['pass_gate'],'WP4 independent GAE')
    replay=replay_minibatch(np,witness,weights,behavior,gae,np.array([0],np.int32),limits,unroll=2)
    need(replay['existing_numerical_limits_pass'],'WP4 independent loss inputs')
    need(np.max(np.abs(witness['target_logp'].astype(np.float64)-witness['behavior_logp']))
         <=limits['logprob_abs'],'WP4 frozen behavior/target density')
    return dict(gae_reference=gref,loss_replay=replay,loss_reference=loss_reference(np,witness,metrics),
        learner_boundary=boundary,forward_existing_limits_pass=True,physical_provenance_verified=False,
        actual_policy_rng_verified=False,reward_recomputed=False,gradient_origin_verified=False,
        production_authorized=False,runtime_authorized=False,scientific_acceptance=False)


def read_wp3_normalized_carry(raw,evaluated):
    """Independent finite FP32 normalization replay, scalar G1 M1 only.

    Raw carry and solved qpos remain distinct. Enumerate rounded four-term
    square reductions (sequential/pairwise plus correctly rounded sum) and
    division/rounded reciprocal multiplication. No allclose or sign waiver.
    A result outside this finite arithmetic family fails closed.
    """
    from itertools import permutations
    need(all(isinstance(x,np.ndarray) and x.dtype==np.float32 and x.shape==(36,)
             and np.isfinite(x).all() for x in (raw,evaluated)),'WP3 normalization schema')
    if raw[:3].tobytes()!=evaluated[:3].tobytes() or raw[7:].tobytes()!=evaluated[7:].tobytes():
        return False
    q=raw[3:7];z=evaluated[3:7]
    # Reuse the already frozen LF0 reset_quat_error=1e-5 bound for
    # both representations; never normalize an out-of-domain carry.
    if any(abs(float(np.linalg.norm(x.astype(np.float64)))-1.)>1e-5 for x in (q,z)):
        return False
    # Reject zero, subnormal nonzero coordinates and overflow. Actual G1
    # unit-quaternion range, not a change to its frozen norm/physical limits.
    if not np.any(q) or np.any((q!=0)&(np.abs(q)<np.sqrt(np.finfo(np.float32).tiny))) or np.max(np.abs(q))>2:
        return False
    squares=q*q
    sums={np.float32(np.sum(q.astype(np.float64)**2))}
    for i,j,k,l in permutations(range(4)):
        sums.add(np.float32(((squares[i]+squares[j])+squares[k])+squares[l]))
        sums.add(np.float32((squares[i]+squares[j])+(squares[k]+squares[l])))
    for value in sums:
        if not np.isfinite(value) or value<=0:continue
        norm=np.sqrt(value)
        if (q/norm).tobytes()==z.tobytes() or (q*np.float32(1./norm)).tobytes()==z.tobytes():
            return True
    return False


def read_wp2_control(record,row,lane,tick,expected_start,model,limits,metadata,*,research_carry=None,research_cap=3,research_lane=None,horizon=10,candidate_target=None,full_control=False,dynamic_requested=None,adaptive=False,wp5_batch_lane=False,search_rule=None,c2_held=False,partial_prefix=False,lane_local=False,initial_target=None):
    """Read existing R3 capture schema with WP2 solve receipts, not R3 admission."""
    from .lf1_r4_serial_measurement import serial_measurement
    from .lf1_r4_solver_witness import STEPS
    need(type(horizon) is int and horizon in (1,STEPS),'WP2/WP3 reader horizon')
    one=horizon==1
    need(type(full_control) is bool and (not full_control or
         (horizon==STEPS and research_carry=='M1')),'WP3 full-control reader scope')
    viability=one or full_control
    dynamic=dynamic_requested is not None
    need(type(c2_held) is bool and (not c2_held or
         (wp5_batch_lane and dynamic and full_control and search_rule==WP5_R5_SEARCH_RULE)),
         'WP5 C2 lane reader scope')
    need(type(partial_prefix) is bool and (not partial_prefix or (c2_held and int(record['stage'])==7)),
         'WP5 partial prefix reader scope')
    need(type(lane_local) is bool and (not lane_local or
         (c2_held and not partial_prefix and int(record['stage'])==0 and
          isinstance(initial_target,np.ndarray) and initial_target.shape==(29,) and
          initial_target.dtype==np.float32 and np.isfinite(initial_target).all())) and
         (lane_local or initial_target is None),'WP5 lane-local physical reader scope')
    need(search_rule is None or (search_rule==WP5_R5_SEARCH_RULE and wp5_batch_lane and
         dynamic and research_cap==12 and adaptive is False),'WP5 R5 held control reader scope')
    need(type(wp5_batch_lane) is bool and (not wp5_batch_lane or
         (dynamic and (adaptive or search_rule is not None) and type(lane) is int and 0<=lane<WP5_SHARD)),
         'WP5 lane replay scope')
    need(type(adaptive) is bool and (not adaptive or (dynamic and research_cap==12)),'WP4 adaptive control reader scope')
    need(not dynamic or (full_control and row is None and type(tick) is int and 0<=tick<(32 if wp5_batch_lane else 2)),
         'WP4 dynamic physical reader scope')
    need((candidate_target is not None)==viability and (not viability or (research_lane is None and (lane==4 or wp5_batch_lane) and (dynamic or tick==0)
         and model is not None and limits is not None and research_carry in ('M1','M2'))),'WP3 reader scope')
    if viability:
        from .lf1_r4_r15_raw_research import f32_json
        requested=dynamic_requested if dynamic else f32_json(np,row['extras']['lf0_target'],(29,))
        need(isinstance(requested,np.ndarray) and requested.shape==(29,) and
             requested.dtype==np.float32 and np.isfinite(requested).all(),'WP4/WP3 requested target')
        need(isinstance(candidate_target,np.ndarray) and candidate_target.shape==((len(record['prefix']) if partial_prefix or lane_local else 10,29) if c2_held else (29,))
             and candidate_target.dtype==np.float32 and np.isfinite(candidate_target).all(),'WP3 reader target')
    if research_carry is not None:
        need(research_carry in ('M1','M2'),'WP2 carry reader mode')
        need(type(record) is dict and set(record)=={'mode','stage','forwards','integrations','prefix','failed','endpoint'},'WP2 carry inventory')
        def integer(k):
            a=record[k];need(isinstance(a,np.ndarray) and a.shape==() and a.dtype==np.int32,'WP2 carry counter')
            return a.item()
        mode,stage,nf,ni=(integer(k) for k in ('mode','stage','forwards','integrations'))
        need(mode==(1 if research_carry=='M1' else 2),'WP2 carry mode identity')
        prefix=record['prefix'];n=len(prefix)
        need(type(prefix) is tuple and 0<=n<=horizon,'WP2 prefix')
        need(type(record['failed']) is dict and type(record['endpoint']) is dict,'WP2 carry payload')
        expected={0:(horizon+1,horizon,horizon),1:(n+1,n,n),2:(n+1,n+1,n),3:(horizon+1,horizon,horizon),
                  4:(n+1,n,n),5:(n+1,n+1,n),6:(horizon+1,horizon,horizon)}
        if viability:expected.update({7:(n+1,n,n),8:(n+1,n+1,n)})
        if partial_prefix:
            need(stage==7 and ni==n<10 and n+1<=nf<=5*(n+1),'WP5 C2 partial lane chronology')
        elif lane_local:
            need(stage==0 and ni==n<=10 and n+1<=nf<=5*min(n+1,10)+1,
                 'WP5 C2 lane-local completed chronology')
        elif c2_held:
            need(stage==0 and 11<=nf<=51 and ni==n==10,'WP5 C2 complete lane chronology')
        else:
            need(stage in expected and (nf,ni,n)==expected[stage] and (stage not in (1,2,4,5,7,8) or n<horizon),'WP2 carry chronology')
        need(bool(record['failed'])==(stage!=0) and bool(record['endpoint'])==(stage==0),'WP2 carry disposition')
        failure_report=None
        if stage!=0 and not partial_prefix:
            # Evidence can contain NaN/Inf. Decode the unsigned IEEE payload
            # without relaxing the ordinary finite typed snapshot contract.
            nonfinite=0
            paths=set();physical_raw={};data_raw={};viability_raw={};solver_raw={}
            for key,bits in record['failed'].items():
                need(type(key) is str and '|' in key,'WP2 failure path')
                # NumPy byte-order-neutral dtype.str starts with '|', e.g. '|b1'.
                # Split at the path separator, not at the dtype's byte-order marker.
                path,_,typestr=key.partition('|')
                need(path.startswith(("['solver']", "['data']", "['physical']", "['viability']")) and path not in paths,'WP2 failure identity')
                paths.add(path)
                try:dt=np.dtype(typestr)
                except (TypeError,ValueError) as exc:raise ValueError('WP2 failure dtype') from exc
                need(dt.str==typestr and dt.kind in 'biuf' and isinstance(bits,np.ndarray),'WP2 failure dtype')
                expected=np.dtype('u'+str(dt.itemsize)) if dt.kind=='f' else dt
                need(bits.dtype==expected,'WP2 failure payload')
                if dt.kind=='f':nonfinite+=int(np.count_nonzero(~np.isfinite(bits.view(dt))))
                if path.startswith("['physical']"):
                    physical_raw[path]=bits.view(dt) if dt.kind=='f' else bits
                if path.startswith("['data']"):
                    data_raw[path]=bits.view(dt) if dt.kind=='f' else bits
                if path.startswith("['viability']"):
                    viability_raw[path]=bits.view(dt) if dt.kind=='f' else bits
                if viability and path.startswith("['solver']"):
                    node=ast.parse('root'+path,mode='eval').body
                    keys=[]
                    while isinstance(node,ast.Subscript):
                        need(isinstance(node.slice,ast.Constant) and type(node.slice.value) is str,'WP3 failed solver path')
                        keys.append(node.slice.value);node=node.value
                    keys.reverse()
                    need(isinstance(node,ast.Name) and node.id=='root' and keys[0]=='solver' and len(keys)>=3,
                         'WP3 failed solver path')
                    dst=solver_raw
                    for k in keys[1:-1]:
                        dst=dst.setdefault(k,{})
                        need(type(dst) is dict,'WP3 failed solver path collision')
                    need(keys[-1] not in dst,'WP3 failed solver duplicate')
                    dst[keys[-1]]=bits.view(dt) if dt.kind=='f' else bits
            need(bool(viability_raw)==(viability and stage==8),'WP3 failed post evidence')
            need(any(p.startswith("['solver']") for p in paths) and
                 any(p.startswith("['data']") for p in paths),'WP2 failure inventory')
            need(bool(physical_raw)==(stage in (4,6)),'WP2 physical failure inventory')
            if physical_raw:
                # Independent reader owns its range field inventory. Do not
                # import the producer's screen or reproduce its pass flag.
                required=('ctrl_excess','joint_excess','requested_force_excess','applied_force_excess',
                          'joint_applied_excess','transmission_force_excess','non_foot_floor_contacts','foot_foot_contact')
                need(all("['physical']['"+k+"']" in physical_raw for k in required),'WP2 missing physical STOP fields')
                values=[physical_raw["['physical']['"+k+"']"] for k in required]
                validity=physical_raw.get("['physical']['contact_witness_valid']")
                need(validity is None or validity.dtype==np.bool_,'WP2 STOP contact validity dtype')
                invalid_contact=validity is not None and not bool(np.all(validity))
                need(invalid_contact or any(not np.isfinite(x).all() or np.any(x!=0) for x in values),
                     'WP2 physical STOP without reported violation')
            else:invalid_contact=False
            replayed=None;viability_detail=None
            if stage in (4,5,6) and model is not None:
                need(limits is not None and len(model['rows'])==29,'WP2 physical STOP reference')
                if stage==5:
                    q=data_raw.get("['data'].qpos")
                    need(isinstance(q,np.ndarray) and q.ndim in (1,2) and q.shape[-1]==36
                         and q.dtype in (np.float32,np.float64),'WP2 post-Euler STOP qpos')
                    bounds=np.asarray([r['joint_range'] for r in model['rows']],np.float32).astype(np.float64)
                    v=q[...,7:].astype(np.float64)
                    replayed=bool(not np.isfinite(v).all() or np.any(v<bounds[:,0]) or np.any(v>bounds[:,1]))
                else:
                    families=(('ctrl','control_range'),('qpos','joint_range'),
                        ('requested_force','actuator_force_range'),('actuator_force','actuator_force_range'),
                        ('joint_applied_force','joint_force_range'),('transmission_force','joint_force_range'))
                    fields={k[len("['physical']['"):-2]:v for k,v in physical_raw.items()
                            if k.startswith("['physical']['") and k.endswith("']")}
                    q=fields.get('qpos')
                    need(isinstance(q,np.ndarray) and q.ndim in (1,2) and q.shape[-1]==29,'WP2 STOP physical shape')
                    scalar=q.ndim==1;lanes=1 if scalar else q.shape[0]
                    need(1<=lanes<=16,'WP2 STOP physical lanes')
                    replayed=False
                    for i in range(lanes):
                        sample={k:(v if scalar else v[i]) for k,v in fields.items()}
                        for key,bound in families:
                            x=sample[key].astype(np.float64)
                            bounds=np.asarray([r[bound] for r in model['rows']],np.float32).astype(np.float64)
                            mask=np.array([r['actuator_force_limited'] for r in model['rows']],np.bool_) if bound=='actuator_force_range' else np.ones(29,np.bool_)
                            need(x.shape==(29,),'WP2 STOP range vector')
                            replayed|=bool(not np.isfinite(x).all() or np.any(mask&((x<bounds[:,0])|(x>bounds[:,1]))))
                        g=sample['contact_geom'];dist=sample['contact_dist'];margin=sample['contact_margin']
                        need(g.shape==(14,2) and g.dtype.kind in 'iu' and dist.shape==margin.shape==(14,),
                             'WP2 STOP contact schema')
                        ids=model['geom_ids']
                        feet={tuple(sorted((ids['floor'],ids[k]))) for k in ('left_foot','right_foot')}
                        for pair,d,m in zip(g,dist,margin):
                            if d<m:
                                need(np.all(pair>=0) and np.all(pair<model['geom_count']),'WP2 STOP active geom')
                                replayed|=tuple(sorted(map(int,pair))) not in feet
                # Invalid contact measurement is a distinct adverse outcome;
                # this branch does not independently prove its causal origin.
                need(replayed or invalid_contact,'WP2 independent physical STOP not reproduced')
            if viability and stage in (7,8):
                try:
                    # Failure after a valid prefix must use the last accepted
                    # carry, not the archived initial position/velocity.
                    start=expected_start if n==0 else {k:prefix[-1]['physics']['trace']['post_'+k]
                                                        for k in ('qpos','qvel')}
                    q=start['qpos'][7:];v=start['qvel'][6:]
                    acc=data_raw["['data'].qacc"][6:]
                    u=data_raw["['data'].ctrl"]
                    need(u.tobytes()==candidate_target.tobytes(),'WP3 failed target identity')
                    post=None if stage==7 else {k:viability_raw["['viability']['"+k+"']"]
                        for k in ('wide_q','wide_v','carry_q','carry_v')}
                    if stage==7:
                        qeval=data_raw["['data'].qpos"]
                        need((qeval.tobytes()==start['qpos'].tobytes() or (full_control and
                             read_wp3_normalized_carry(start['qpos'],qeval))) and
                             data_raw["['data'].qvel"].tobytes()==start['qvel'].tobytes(),'WP3 failed start identity')
                    else:
                        need(post['wide_q'].tobytes()==data_raw["['data'].qpos"][7:].tobytes() and
                             post['wide_v'].tobytes()==data_raw["['data'].qvel"][6:].tobytes(),'WP3 failed wide post identity')
                    detailed=stage==7 and wp5_batch_lane and search_rule is not None
                    check=read_one_step_viability(model,requested,u,q,v,acc,None,research_carry=research_carry,post=post,
                                                  detail=detailed)
                    replayed=not check['applied_in_conditional_interval'] if stage==7 else not check['conditional_step_accepted']
                    if detailed:viability_detail=check['violations']
                except (ValueError,FloatingPointError,OverflowError):
                    # A reader failure is not a reproduced physical violation.
                    replayed=None
            result=dict(measurement_valid=False,operation_complete=False,accepted_control=False,
                independent_physical_stop_replayed=replayed,contact_measurement_invalid=invalid_contact,
                physical_screen_stop=stage in (4,5,6,7,8),physical_safety_qualified=False,
                stage=stage,completed_forwards=nf,completed_integrations=ni,
                failure_leaf_count=len(paths),failure_nonfinite_count=nonfinite,
                scientific_acceptance=False,runtime_authorized=False)
            if wp5_batch_lane and stage==7 and search_rule is not None:
                result['failed_viability_detail']=viability_detail
            if viability:
                # Preserve separate numerical evidence even on a physical STOP.
                # Reader failure is explicit and never counted as convergence.
                result.update(failed_target_identity=data_raw["['data'].ctrl"].tobytes()==candidate_target.tobytes(),
                              failed_solve_review=None,failed_solve_reader_error=None)
                try:
                    trace={k:data_raw["['data']."+k] for k in ('qacc','qacc_smooth','qfrc_smooth',
                         'efc_force','qfrc_constraint','efc_J','efc_aref')}
                    result['failed_solve_review']=read_wp2_solve(solver_raw,data_raw["['data'].qM"],trace,
                         research_cap=research_cap,research_wide=True,adaptive=adaptive,vectorized=wp5_batch_lane,search_rule=search_rule)
                except (ValueError,KeyError,TypeError,FloatingPointError,OverflowError) as exc:
                    result['failed_solve_reader_error']=type(exc).__name__+': '+str(exc)[:512]
            if not full_control:return result
            failure_report=result
        if research_lane is not None:
            # One explicit lane of a complete all-lane host control receipt.
            # Shared counters are batch-call counts, never per-lane dispatch.
            q=expected_start['qpos']
            need(isinstance(q,np.ndarray) and q.ndim==2 and q.shape[1]==36 and
                 1<=q.shape[0]<=16 and type(research_lane) is int and
                 0<=research_lane<q.shape[0],'WP2 lane scope')
            batch=q.shape[0]
            def select(x):
                if type(x) is dict:return {k:select(v) for k,v in x.items()}
                need(isinstance(x,np.ndarray) and x.ndim>0 and x.shape[0]==batch,'WP2 batched receipt leaf')
                return np.asarray(x[research_lane])
            prefix=tuple(select(item) for item in prefix)
            expected_start=select(expected_start)
            record={**record,'endpoint':select(record['endpoint'])}
        
        dtype=np.float32 if mode==1 else np.float64
        def arr(x,shape,dt):
            need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype==dt and np.isfinite(x).all(),'WP2 carry schema')
            return x
        def same(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
        prev={k:arr(expected_start[k],(36 if k=='qpos' else 35,),dtype) for k in ('qpos','qvel')}
        reports=[];residual=[];position_residual=[];quat_norm_error=[];quat_residual=[]
        normalized_substeps=[]
        if full_control:
            need(limits is not None and limits['reset_quat_error']==1e-5,'WP3 canonical frozen quaternion bound')
        need((model is None)==(limits is None),'WP2 physical reference scope')
        physical_reports=[];post_joint_excess=[]
        if model is not None:
            from .lf1_r4_r15_raw_research import f32_json
            need(type(metadata) is dict and 'layout' in metadata and
                 (dynamic or (type(row) is dict and (row['lane'],row['index'])==(lane,tick))),'WP2 physical reference scope')
            archived_target=None if dynamic else f32_json(np,row['extras']['lf0_target'],(29,))
            joint_bounds=np.asarray([r['joint_range'] for r in model['rows']],np.float32).astype(np.float64)
        # Only spawned readers reconstruct the physical group across lanes.
        # This partial lane report stays unaccepted until the worker joins it.
        grouped=wp5_batch_lane and isinstance(_wp5_workers.get(),memoryview) and stage==0 and not lane_local
        frame_schema=None
        def check_physical(p,contact,q,v,t):
            nonlocal frame_schema
            if model is None or grouped:return
            if wp5_batch_lane and stage==0:
                schema=_wp5_frame_schema(p,contact,q,v,t,end=len(physical_reports)==(n if lane_local else 10))
                if frame_schema is None:frame_schema=schema
                need(frame_schema==schema,'WP5 physical frame inventory or dtype')
            physical_reports.append(read_wp2_physical(p,contact,q,v,t,model,limits,metadata['layout']))
        dt=float(np.float32(.002));target=initial_target if lane_local else None
        for item in prefix:
            need(type(item) is dict and set(item)=={'physics','solver'},'WP2 carry row')
            p=item['physics'];t=p['trace']
            for k,dim in (('qpos',36),('qvel',35)):
                need(same(arr(p['input_'+k],(dim,),dtype),prev[k]),'WP2 carry lineage')
                evaluated=arr(t['pre_'+k],(dim,),dtype)
                if full_control and k=='qpos':
                    need(all(abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=limits['reset_quat_error']
                        for x in (prev[k],evaluated)),'WP3 raw/evaluated quaternion norm')
                if not same(evaluated,prev[k]):
                    need(full_control and k=='qpos' and limits is not None and limits['reset_quat_error']==1e-5 and
                         read_wp3_normalized_carry(prev[k],evaluated),'WP2 forward state identity '+k)
                    normalized_substeps.append(len(reports))
                prev[k]=arr(t['post_'+k],(dim,),dtype)
            ctrl=arr(t['ctrl'],(29,),np.float32)
            if c2_held:
                target=ctrl
                need(same(candidate_target[len(reports)],ctrl),'WP5 C2 per-substep target identity')
            else:
                if target is None:target=ctrl
                need(same(target,ctrl),'WP2 constant target')
                if model is not None:
                    need(same(candidate_target if viability else archived_target,ctrl),'WP2/WP3 target identity')
            if model is not None:
                qwide=arr(p['wide_post_qpos'],(36,),np.float64)
                need(same(qwide.astype(dtype),prev['qpos']),'WP2 wide-to-carry identity')
                if full_control:
                    need(all(abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=limits['reset_quat_error']
                        for x in (qwide,prev['qpos'])),'WP3 wide/carry quaternion norm')
                if viability:vwide=arr(p['wide_post_qvel'],(35,),np.float64)
                if viability and not grouped:
                    check=read_one_step_viability(model,requested,ctrl,t['pre_qpos'][7:],t['pre_qvel'][6:],
                        t['qacc'][6:],None,research_carry=research_carry,
                        post=dict(wide_q=qwide[7:],wide_v=vwide[6:],carry_q=prev['qpos'][7:],carry_v=prev['qvel'][6:]))
                    need(check['conditional_step_accepted'],'WP3 independent same-solve viability')
                for qpost in (qwide[7:],prev['qpos'][7:].astype(np.float64)):
                    post_joint_excess.append(float(np.maximum(np.maximum(joint_bounds[:,0]-qpost,qpost-joint_bounds[:,1]),0.).max()))
            mass=p['mass'];need(same(mass,p['raw_mass']),'WP2 raw/full dense mass')
            rep=read_wp2_solve(item['solver'],mass,t,research_cap=research_cap,research_wide=True,adaptive=adaptive,vectorized=wp5_batch_lane,search_rule=search_rule)
            reports.append(rep)
            check_physical(p['physical'],p['contact'],t['pre_qpos'],t['pre_qvel'],t)
            a=arr(t['qacc'],(35,),np.float64)
            v=t['pre_qvel'].astype(np.float64)+dt*a
            q=t['pre_qpos'].astype(np.float64)
            expected_q=np.concatenate((q[:3]+dt*v[:3],q[7:]+dt*v[6:]))
            observed_q=np.concatenate((prev['qpos'][:3],prev['qpos'][7:]))
            residual.append(float(np.max(np.abs(prev['qvel'].astype(np.float64)-v.astype(dtype).astype(np.float64)))))
            position_residual.append(float(np.max(np.abs(observed_q.astype(np.float64)-expected_q.astype(dtype).astype(np.float64)))))
            # Independent quaternion exponential, scalar-first Hamilton product.
            # R15 topology: one free joint then 29 hinge joints. No sign waiver.
            omega=v[3:6];theta=dt*float(np.linalg.norm(omega))
            half=theta/2
            rotation=np.concatenate(([np.cos(half)],.5*dt*np.sinc(half/np.pi)*omega))
            scalar=q[3];vector=q[4:7]
            quat=np.concatenate(([scalar*rotation[0]-float(vector@rotation[1:])],
                scalar*rotation[1:]+rotation[0]*vector+np.cross(vector,rotation[1:])))
            norm=float(np.linalg.norm(quat));need(np.isfinite(norm) and norm>0,'WP2 quaternion reference')
            expected_quat=(quat/norm).astype(dtype)
            actual_quat=prev['qpos'][3:7].astype(np.float64)
            quat_residual.append(float(np.max(np.abs(actual_quat-expected_quat.astype(np.float64)))))
            quat_norm_error.append(abs(float(np.linalg.norm(actual_quat))-1.))
        if partial_prefix:
            # The enclosing C2 STOP replay authenticates the rejected solve.
            # Reuse the exact accepted-row Euler/solver/physical path above,
            # with no endpoint or fabricated integration.
            accepted=(len(reports)==len(physical_reports)==n and
                all(r['measurement_valid'] and r['decision_agreement'] and
                    r['frozen_gradient_comparison'] and r['frozen_returned_balance_comparison'] and
                    all(v<=limits['force_abs'] for v in r['boundary_residual_max'].values()) for r in reports) and
                all(p['contact_measurement_valid'] is True and p['range_error_max']<=limits['range_abs'] and
                    p['force_error_max']<=limits['force_abs'] and p['strict_contact_screen'] is True and
                    all(v==0 for v in p['range_excess_max'].values()) for p in physical_reports) and
                max(post_joint_excess,default=0.)==0 and
                max(residual+position_residual+quat_residual,default=0.)<=limits['euler_abs'] and
                max(quat_norm_error,default=0.)<=limits['reset_quat_error'])
            return dict(prefix_independent_full_replay_verified=bool(accepted),
                full_control_prefix_replayed=n,solver_reports=reports,physical_reports=physical_reports,
                transition_committable=False,runtime_authorized=False,scientific_acceptance=False)
        if failure_report is not None:
            # Complete prefix replays do not make a failed control committable.
            # A STOP never produces an observation/reward transition.
            failure_report.update(full_control_prefix_replayed=n,
                prefix_solver_reports=reports,prefix_physical_reports=physical_reports,
                prefix_forward_state_identity=not normalized_substeps,
                prefix_normalized_substeps=normalized_substeps,
                prefix_raw_carry_lineage_verified=True,
                prefix_max_joint_excess=max(post_joint_excess) if post_joint_excess else None,
                transition_committable=False)
            return failure_report
        end=record['endpoint']
        need(type(end) is dict and set(end)=={'solver','mass','trace','qpos','qvel','physical','contact'},'WP2 endpoint inventory')
        endpoint_delta={}
        for k,dim in (('qpos',36),('qvel',35)):
            a=arr(end[k],(dim,),dtype)
            endpoint_delta[k]=float(np.max(np.abs(a.astype(np.float64)-prev[k].astype(np.float64))))
            if full_control and k=='qpos':
                need(all(abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=limits['reset_quat_error']
                    for x in (a,prev[k])),'WP3 raw/evaluated endpoint quaternion norm')
            need(same(a,prev[k]) or (full_control and k=='qpos' and limits is not None and
                 limits['reset_quat_error']==1e-5 and read_wp3_normalized_carry(prev[k],a)),
                 'WP2 endpoint state identity '+k)
        reports.append(read_wp2_solve(end['solver'],end['mass'],end['trace'],research_cap=research_cap,research_wide=True,adaptive=adaptive,vectorized=wp5_batch_lane,search_rule=search_rule))
        need(same(arr(end['trace']['ctrl'],(29,),np.float32),target),'WP2 endpoint target identity')
        check_physical(end['physical'],end['contact'],end['qpos'],end['qvel'],end['trace'])
        valid=all(x['measurement_valid'] for x in reports)
        agreement=all(x['decision_agreement'] for x in reports)
        comparison=all(x.get('frozen_gradient_comparison',False) for x in reports)
        returned_comparison=all(x.get('frozen_returned_balance_comparison',False) for x in reports)
        result=dict(measurement_valid=valid,decision_agreement=agreement,frozen_gradient_comparison=comparison,
            operation_complete=True,accepted_control=False,
            frozen_returned_balance_comparison=returned_comparison,
            solver_reports=reports,velocity_rounding_residual_max=max(residual,default=0.),
            translational_joint_rounding_residual_max=max(position_residual,default=0.),quaternion_norm_error_max=max(quat_norm_error,default=0.),
            quaternion_rounding_residual_max=max(quat_residual,default=0.),
            endpoint_view_difference=endpoint_delta,forward_state_identity=True,endpoint_state_identity=True,
            completed_forwards=nf,completed_integrations=ni,
            physical_reconstruction_evaluated=bool(physical_reports),physical_reconstruction_samples=len(physical_reports),
            physical_range_reference_precision='TYPED_R15_DEVICE_BOUNDS' if physical_reports else None,
            physical_reconstruction_max=max(x['force_error_max'] for x in physical_reports) if physical_reports else None,
            physical_reports=physical_reports,post_euler_joint_excess_max=max(post_joint_excess,default=0.) if lane_local or post_joint_excess else None,
            physical_safety_qualified=False,quaternion_reference_evaluated=True,full_quaternion_reference_verified=False,
            scientific_acceptance=False,runtime_authorized=False,production_authorized=False)
        if full_control:
            digest=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
            endpoint_exact=same(end['qpos'],prev['qpos']) and same(end['qvel'],prev['qvel'])
            result.update(full_control_prefix_replayed=n,transition_committable=False,
                forward_state_identity=not normalized_substeps,endpoint_state_identity=endpoint_exact,
                raw_carry_lineage_verified=True,canonical_forward_relation_verified=True,
                canonical_endpoint_relation_verified=True,normalized_substeps=normalized_substeps,
                endpoint_normalized=not endpoint_exact,
                requested_target_sha256=digest(requested),applied_target_sha256=digest(target),
                raw_terminal_qpos_sha256=digest(prev['qpos']),raw_terminal_qvel_sha256=digest(prev['qvel']),
                terminal_qpos_sha256=digest(end['qpos']),terminal_qvel_sha256=digest(end['qvel']))
        return result
    need(type(record) is dict and set(record)=={'physics','solver','endpoint_solver','endpoint_mass','endpoint_trace'},'WP2 control inventory')
    def at(x,i):
        if type(x) is dict:return {k:at(v,i) for k,v in x.items()}
        need(isinstance(x,np.ndarray) and x.shape[:1]==(STEPS,),'WP2 stacked solve')
        return np.asarray(x[i])
    t=record['physics']['trace']
    reports=[read_wp2_solve(at(record['solver'],i),t['mass'][i],at(t['trace'],i)) for i in range(STEPS)]
    reports.append(read_wp2_solve(record['endpoint_solver'],record['endpoint_mass'],record['endpoint_trace']))
    # Never call physical reconstruction on an invalid solve packet as though it
    # were accepted; preserve numerical failure separately from historical parity.
    if not all(x['measurement_valid'] for x in reports):
        return dict(measurement_valid=False,solver_reports=reports,scientific_acceptance=False,runtime_authorized=False)
    physical=serial_measurement(record['physics'],row,lane,tick,expected_start,model,limits,metadata)
    return dict(measurement_valid=True,decision_agreement=all(x['decision_agreement'] for x in reports),
        physical=physical,solver_reports=reports,logical_solve_records=len(reports),
        logical_attempts=sum(x['attempts'] for x in reports),logical_positive_trials=sum(x['positive_trials'] for x in reports),
        actual_dispatch_proven=False,scientific_acceptance=False,runtime_authorized=False,production_authorized=False)



def wp5_replay_projection(probes,contract,device,*,learner_probe=None,pool_timing=None,warmup_probes=None):
    """Conservative physical/learner resource screen, not full native timing.

    Historical two-row timing arithmetic is unchanged. The integrated screen uses two
    full warm pairs, charges startup/shutdown of BOTH runtime pools and adds
    BOTH complete first pairs as a conservative warm-up allowance.
    """
    import re
    reference_budget=contract['reference_budget_seconds']
    hard_deadline=contract['deadline_seconds']
    need(type(reference_budget) is int and type(hard_deadline) is int and
         0<reference_budget<hard_deadline,'WP5 reference/native resource margin')
    lifecycle=pool_timing is not None
    need((len(probes)==4 if lifecycle else len(probes)==2)
         and (warmup_probes is not None)==lifecycle
         and (contract['pre_update_physical_passes'],contract['stored_identity_passes'],
         contract['post_update_physical_passes'])==(1,3,1),'WP5 probe scope')
    overhead=0
    if lifecycle:
        need(type(pool_timing) is dict and set(pool_timing)=={'startup_ns','shutdown_ns','workers'}
             and type(pool_timing['workers']) is int and pool_timing['workers']==contract['reader_workers']
             and all(type(pool_timing[k]) is int and pool_timing[k]>0 for k in ('startup_ns','shutdown_ns'))
             and type(warmup_probes) is list and len(warmup_probes)==2
             and [r['control'] for r in probes]==[0,1,0,1]
             and [r['control'] for r in warmup_probes]==[0,1],'WP5 pool lifecycle scope')
    all_probes=(warmup_probes+probes) if lifecycle else probes
    for row in all_probes:
        need(all(type(row[k]) is int and row[k]>0 for k in
             ('elapsed_ns','parallel_ns','read_ns','write_readback_ns','recheck_ns','pack_ns','post_replay_ns','stored_bytes','packet_bytes'))
             and row['parallel_ns']>=max(row['elapsed_ns'],row['write_readback_ns'])
             and row['post_scalar_identity'] is True
             and row['stored_bytes']<=row['packet_bytes']<=contract['packet_cap']
             and re.fullmatch(r'[0-9]+:[0-9]+',row['device']),'WP5 probe bytes and timing')
    if any('phase_timings' in r for r in all_probes):
        keys=('writer_queue_ns','codec_ns','durable_write_ns','readback_ns','sidecar_ns',
              'writer_thread_cpu_ns','reader_parent_thread_cpu_ns')
        for row in all_probes:
            phase=row.get('phase_timings',{})
            need(set(phase)==set(keys) and all(type(phase[k]) is int and phase[k]>=0 for k in keys)
                 and sum(phase[k] for k in keys[:5])==row['write_readback_ns']
                 and phase['reader_parent_thread_cpu_ns']<=row['elapsed_ns'],
                 'WP5 replay phase timing identity')
    batches=contract['control_batches']
    replay=max(r['parallel_ns']+r['read_ns'] for r in probes)*batches
    storage=max(r['pack_ns']+r['recheck_ns'] for r in probes)*batches
    pre=replay*contract['pre_update_physical_passes']+storage
    post=max(r['post_replay_ns'] for r in probes)*batches
    if lifecycle:
        overhead=2*(pool_timing['startup_ns']+pool_timing['shutdown_ns']+
            sum(r[k] for r in warmup_probes for k in
                ('parallel_ns','read_ns','recheck_ns','pack_ns','post_replay_ns')))
    total=pre+post*contract['post_update_physical_passes']+overhead
    matched=all(r['device']==device for r in all_probes)
    learning=0
    if learner_probe is not None:
        need(type(learner_probe['fused_ns']) is list and len(learner_probe['fused_ns'])==2
             and all(type(x) is int and x>0 for x in learner_probe['fused_ns']),
             'WP5 full-shape learner timing')
        learning=2*contract['updates']*max(learner_probe['fused_ns'])
    return dict(replay_pass_projection_ns=replay,storage_projection_ns=storage,
                post_update_replay_projection_ns=post,full_rollout_measured=False,
                pre_update_replay_projection_ns=pre,transaction_replay_projection_ns=total,
                storage_device_matched=matched,learner_reference_projection_ns=learning,
                **(dict(reader_pool_and_warmup_projection_ns=overhead,
                        steady_state_samples=len(probes)) if lifecycle else {}),
                combined_reference_projection_ns=total+learning,
                native_overhead_measured=False,
                replay_deadline_risk=not matched or total+learning>=reference_budget*10**9)


def wp5_pilot_replay_screen(probes,pool,device,*,prior_post_max_ns,control_shape_bytes):
    """Held pilot reference on exact retained controls with explicit unmeasured terms."""
    from .lf1_r4_candidate import wp5_contract
    pilot=wp5_contract(pilot_held=True)
    legacy=wp5_contract()
    fixture_pins=('07192449b1aff02cd0e232cc65895ca4a8cfb72d133de96342083a58b6f9354f',
                  '8c02583ae5da5a496f8892b04b2eec93b43b938fe6984da230a7529c8bf5b0ce')
    need(type(probes) is list and len(probes)==6 and
         [(r['order'],r['control'],r['warm']) for r in probes]==[(i,i%2,i>=2) for i in range(6)] and
         all(r['retained_sha256']==fixture_pins[i%2] and r['device']==device and
             r['lanes']==pilot['shard_lanes'] and r['scalar_identity'] is True and
             r['post_scalar_identity'] is True for i,r in enumerate(probes)), 'WP5 pilot retained replay scope')
    need(type(pool) is dict and set(pool)=={'startup_ns','shutdown_ns','workers'} and
         pool['workers']==legacy['reader_workers'] and
         all(type(pool[k]) is int and pool[k]>0 for k in ('startup_ns','shutdown_ns')) and
         type(prior_post_max_ns) is int and prior_post_max_ns>0 and
         type(control_shape_bytes) is int and 0<control_shape_bytes<=legacy['packet_cap']*2,
         'WP5 pilot reference inputs')
    def cost(row,key):
        value=row[key]
        need(type(value) is int and value>0,'WP5 pilot measured phase')
        return value
    warm=probes[2:];controls=pilot['control_batches']
    post_samples=[cost(r,'post_replay_ns') for r in probes]
    warm_max=max(post_samples[2:])
    per_control=dict(pre_read_and_write=max(cost(r,'parallel_ns')+cost(r,'read_ns') for r in warm),
        pack_and_recheck=max(cost(r,'pack_ns')+cost(r,'recheck_ns') for r in warm),post_replay=warm_max)
    cold=sum(cost(r,k) for r in probes[:2] for k in
             ('parallel_ns','read_ns','pack_ns','recheck_ns','post_replay_ns'))
    return dict(schema='LF1_WP5_PILOT_RETAINED_REFERENCE_1',scope=pilot['scope'],
        pilot_contract=pilot,device=device,post_samples_ns=post_samples,prior_post_max_ns=prior_post_max_ns,
        post_sensitivity_prior_max_ns=controls*prior_post_max_ns,
        reference_per_shard_control_ns=per_control,reference_warmed_controls_ns=controls*sum(per_control.values()),
        reference_pool_and_cold_pairs_ns=2*(pool['startup_ns']+pool['shutdown_ns']+cold),
        per_shard_shape_bound_bytes=pilot['unroll']*control_shape_bytes,
        inherited_shard_cap_bytes=legacy['shard_bytes'],
        unmeasured=['reset_lane_and_batch','device_compile_and_control','variable_c2_attempts',
                    'fresh_storage_peak','learner_minibatch_and_optimizer'],
        measured_full_transaction=False,resource_qualified=False,runtime_authorized=False)


# Exact native STOP packets for the originating reader regression.
WP5_R5_ORACLE_STOP_SLOT='/data/nguyenbui/iarl/lf1_wp5_once_e058505b40b82b912c9e255f2039fda7c44184751d223fa8198c9ee72db6b780'
WP5_R5_ORACLE_STOP_PINS=(
    (1742938,'bfc0a0735e837dbc52a1b45c1a0b69f15968ed0d27cca9809be720ed12c40765'),
    (1769021,'6180d54bbcf1f295ba4c8e1f56832ec10310eb8b513552f311b6906c965d35ea'),
    (1759368,'decd09d0f4df98c3ae2fc8c06d4d858b56998b59db80d15331a4c8b6635343ef'),
    (1740917,'d8bb5fec915dcb35598d0e29c9c9c7dff72664991202065d3cc6bb7c380d6e3d'),
    (1779553,'73421ecfb1d7c049eed9a7ca1d1de48795a848989b56ca2dd938149a359858e0'),
    (1795273,'ac82f374e7c0778d9960b7f6f23ee252a6cca22ca51906be24d16156c7d1aae5'),
    (1765693,'baf291fd77a2799f7776f09686ac6a33e53932a7c31eb07261dcea204f205d56'),
    (1778041,'8e79901f0d7bf7dbdc6b4e6d05359cfb489664120da3cd91ab7828ba3b6c731b'),
    (1745995,'c4936d4bbc2014ace520af4777d8cc933444cdf8dd5d7ec3e644d2230037d898'),
    (1831276,'5f2a78045e25c7cc6ab9fcbe7f560719274ff3b4824392cfd1374bfad2e937c2'),
    (1742619,'168a3c6b111528876c0cd6c272f3ed1ecf631c783468d17ada5b9431d3720730'),
    (1737840,'cf043c9ca2e5e38b68aca6eea9e75b327fbc643d86ab30f3f2f5324b2e2085c7'),
    (1762116,'c8ad8f3ab0c80b3e4f1256a716dc14240eb7fa95b674b9936cca33ff1812dfe9'),
    (1788758,'5699a2df2178cd2da5ed24a6faf1f61c13109559cab41bab81727b661ef810ea'),
)


# Latest consumed native evidence; prior reader regression remains pinned.
WP5_R5_STABLE_STOP_SLOT='/data/nguyenbui/iarl/lf1_wp5_once_8f40a81c214708e952acaf46c6aa741fd855bbc8086b1ab64e707d03f5d2e61c'
WP5_R5_STABLE_STOP_PINS=(
    (1742986,'e520ca1da795c0e275321ca993f7e7b5b034cf154dcace6e51d900f1303cb450'),
    (1768944,'c8833e7268239f3c3e19bdd318e77abcb25319c3a9f7d2aa2c0dc19f1acdb6fd'),
    (1759384,'27538a589fd877fd337a3f46534265849ac879b15931711228a450013cda02eb'),
    (1740968,'fbd234399c6c2e119e25fc4dcff2a26f420ade0b4fae63bad051101fcdeb0b86'),
    (1779577,'c44bb843c34dbe237c78d11d6b5076d1296c3a3eb3d3be7f90b8c144ae6503bc'),
    (1795295,'175234505b1a72cd84b665800a62c09887a9bd4e85199aaaf146f188ed293ae4'),
    (1765699,'4e74edef7dcdac4cb3e729c8d22da14e537df38e0cbc8358c98cde034c677e0f'),
    (1777958,'bcffee52e858ebcd334b6055b21cb128d954423e3f2b076f066108d2a26f7185'),
    (1746059,'18f5b760d3fd15f3568af305447de8225666d14ea967d82858379d31ae7f396b'),
    (1831243,'9a777ce50ad54f225d4a741ef5a1fed116965a34a24054f8890fe3e05bbe206d'),
    (1742557,'d9547e1b84a42ec2ca6aa7055ce9613b7762343b08fb5b1ff841193ec03c1985'),
    (1737790,'604c1f7cab28eb4fe2facc5b90d4be109fa90bc13fe0eb428e576c5294918917'),
    (1762126,'313535286ef373fc2faa909dca43a8ab1dc00d5f72471a8c0832e053ad0ff609'),
    (1788744,'2d50343e189f5237d39db76a9e67ab6d8a1b6ca7d77d021c14c48ea986d3b55e'),
    (1775733,'98e27a5aaec016f770b624fd370b6e86cc0b7ffc1aea74c508e8bdf781800cba'),
    (1776061,'710765cc8fd2b749225d841f6768dc32b663843f3893c0e2dd1a8f0ad1d84082'),
    (1810144,'fc8395a3b2bd800e312929cf9122aac7a2dd7e8002d7cc14eef7ee8c016a62da'),
    (1784576,'a3049479adfdfd9f1549cf149b37f679f4336416eec0c99539748aabcf1e04e5'),
    (1743945,'1c5fec59f6bedaa5c364555e301445db3a39bec65d7a5797cfb745baf200cd5a'),
    (1748445,'13a80431302481836d1e7c04019ae79db3c6a7dc5de526b1b6d7f834bdb9aaf2'),
    (1811736,'677bfcaa2c15bca7113c1fe16cf8a6f76a77ec20fbceb4b7c2844bbc7f8d95a8'),
    (1752693,'170bbf73a88944cf107112ed6856eb9996eb213ad874477c47485e29d141b810'),
    (1777424,'60cc7150903c6024d97b1a67aefd0d6ba5e16c13ff586697698f36a4f93f8d9f'),
    (1783157,'05115ffda05911ce3cbd2c798a84c03f4192c03d4d6f73630eb02553d56356e7'),
    (1752014,'3d95eff6670bd4267e6a2cf5bb9921a01e66227217a1691a99a12b4eabd619f3'),
    (1753029,'3aa0e0a916c40019b368ad336379424c47ed9d1148a65ec5b3bfc2a9daecca50'),
    (1739080,'c7a59dd853e4b0f770c634c6120b811ff4582bad45949b65b4a7b9d4241f51d9'),
    (1763690,'19396976a72110998261d52bdec192e8004afe0d0d52e29da3a75275981e4978'),
    (1769886,'665eac5c3477171bda13b1c07effbdebe808c4e474a7a46ce75acae11eadb266'),
    (1767223,'0abf56f494a2d805e8f48535670318b6748e15ab7a1da10f8c64dc44860b6f11'),
    (1768904,'7531ca5729342c83e906c1b4027f2acd146e9e41d498a445e2f5e58ff5a69046'),
    (1760279,'8b1ebb866ca4be5b9f8f4c63f18b4a2fbcceafde947c5a9eb833272a0d04dd86'),
    (1775710,'434525bb4871363f15d1f94c25b5537b1bf301cf68d55410ea5eeec8544c5d77'),
    (1734094,'0d56a7aa85bb353c5b42eb345ecbc034e7b1c3070cde8ab7fcaf7256d219bc2c'),
    (1754564,'5934c7ee2d890df03691e56061df3756015a5e3e99f60dc566f088cbb43026d0'),
    (1785703,'17c1a38c031f947035bd60e251cb1321bb632391abe73af8262f178b95f1af6c'),
    (1748654,'2bcfea689ae9116aef4cae52e108fcaee9a3c0fcf9f11df04ed3225dcf5a3530'),
)


def wp5_r5_retained_reset_probe(jax,jp,limits,*,motion_inputs=None,motion_metadata=None):
    """Pinned CPU frozen-problem replay, no actual MJX forward or reset.

    Reuse the independent FP64 objective/Hessian and actual R5 line search.
    The host Newton loop is a retained reference study, not another runtime.
    """
    import time
    from pathlib import Path
    from .lf1_r4_candidate import wp2_search,WP5_R5_PRECISION_RULE
    from .lf1_p1_chain import read_packet,read_wp5_packet
    from .lf1_r4_diagnostic_binding import canon
    need(jax.__version__=='0.4.35' and jax.default_backend()=='cpu' and
         jax.config.x64_enabled,'WP5 R5 pinned CPU probe scope')
    slot=Path('/data/nguyenbui/iarl/lf1_wp5_once_1b08609fd3ea2abe70465580953dde2afb16ec3b54fbf6684ec20faeba866ddc')
    pins=(dict(bytes=2066600,sha256='32f23be6d0add55507f1c358a7a20eb55beb864faeb5842115ea6ddc837f58b8'),
          dict(bytes=2985349,sha256='88f0cfcc897598b9b3bb5436a5678f3ea5376d56c17ea31aacbbeee56c0ae6ef'))
    start=time.monotonic()
    problems=[]
    for shard,pin in enumerate(pins):
        path=slot/('shard_%03d'%shard)/'reset_packet_00.leaf'
        side=canon(pin)
        need(read_packet(Path(str(path)+'.receipt'),dict(bytes=len(side),
             sha256=hashlib.sha256(side).hexdigest()),4096)==side,'WP5 R5 retained packet receipt')
        rec=decode_wp2_packet(read_wp5_packet(path,pin,268435456),batch=True,wp5_batch=True)
        need(int(rec['stage'])==(0 if shard==0 else 3) and int(rec['forwards'])==1 and
             int(rec['integrations'])==0 and not rec['prefix'],'WP5 R5 retained reset chronology')
        if shard==0:
            end=rec['endpoint'];mass=end['mass'];trace=end['trace']
            ex=end['solver']['exit'];meta=end['solver']['metadata']
        else:
            failed=rec['failed']
            def read(name,dtype):
                dt=np.dtype(dtype)
                return failed[name+'|'+dt.str].view(dt)
            mass=read("['data'].qM",np.float64)
            trace={k:read("['data']."+k,np.float64) for k in ('qacc_smooth','qfrc_smooth','efc_J','efc_aref')}
            ex={k:read("['solver']['exit']['"+k+"']",np.float32 if k in ('tolerance','meaninertia') else np.float64)
                for k in ('efc_D','efc_frictionloss','initial_qacc','tolerance','meaninertia')}
            meta={k:read("['solver']['metadata']['"+k+"']",np.bool_ if k=='friction_enabled' else np.int32)
                  for k in ('ne','nf','cone','friction_enabled')}
        for lane in range(64):
            select=lambda x:np.asarray(x[lane])
            problem=reference_problem(select(mass),{k:select(trace[k]) for k in ('qacc_smooth','qfrc_smooth','efc_J','efc_aref')},
                {k:select(ex[k]) for k in ('efc_D','efc_frictionloss')},
                {k:select(v) for k,v in meta.items()},research_wide=True)
            tol=float(ex['tolerance'][lane]);scale=float(ex['meaninertia'][lane])*35
            need(tol==float(np.float32(1e-8)) and np.isfinite(scale) and scale>0,'WP5 R5 frozen solver limits')
            problems.append((problem,select(ex['initial_qacc']),scale,tol))
    def args(p,a,e):
        g=e['gradient'];direction=np.linalg.solve(e['hessian'],-g)
        return (p['m'],p['j'],p['aref'],p['fs'],p['d'],p['fl'],p['bilateral'],p['fr'],a,g,direction)
    p,a,_,_=problems[0]
    fn=jax.jit(lambda *xs:wp2_search(jax,jp,*xs,research_wide=True,search_rule=WP5_R5_SEARCH_RULE))
    example=args(p,a,reference_eval(p,a))
    before=time.monotonic();compiled=fn.lower(*map(jp.asarray,example)).compile()
    compile_seconds=time.monotonic()-before
    rows=[];execute_seconds=reader_seconds=0.
    for lane,(p,a,scale,tol) in enumerate(problems):
        e=reference_eval(p,a);attempts=trials=0
        while np.linalg.norm(e['gradient'])/scale>=tol and attempts<12:
            xs=args(p,a,e)
            before=time.monotonic();b,raw=compiled(*map(jp.asarray,xs))
            b,raw=jax.device_get((b,raw));b=np.asarray(b);raw={k:np.asarray(v) for k,v in raw.items()}
            execute_seconds+=time.monotonic()-before
            before=time.monotonic()
            review=read_wp2_search(p,*xs[-3:],b,raw,research_wide=True,search_rule=WP5_R5_SEARCH_RULE)
            reader_seconds+=time.monotonic()-before
            need(int(raw['status'])==1 and review['measurement_valid'] and review['decision_agreement'],
                 'WP5 R5 retained search STOP lane '+str(lane))
            attempts+=1;trials+=int(raw['count']);a=b;e=reference_eval(p,a)
        grad=float(np.linalg.norm(e['gradient'])/scale);res=float(np.max(np.abs(e['gradient'])))
        need(grad<tol and res<=limits['force_abs'],'WP5 R5 retained convergence STOP lane '+str(lane))
        rows.append(dict(lane=lane,attempts=attempts,positive_trials=trials,
                         scaled_gradient=grad,reference_force_residual=res))
    # Exercise the original native reader on all retained forward packets.
    # No native reset, integration, policy draw or optimizer step.
    native_start=time.monotonic()
    native_pins=[dict(bytes=n,sha256=h) for n,h in WP5_R5_ORACLE_STOP_PINS]
    native=dict(packet_pins=native_pins,lanes=0,attempts=0,positive_trials=0,
                max_scaled_gradient=0.,max_returned_balance=0.,max_boundary_residual=0.)
    def retained_end(slot,pins):
        for shard,pin in enumerate(pins):
            path=Path(slot)/('shard_%03d'%shard)/'reset_packet_00.leaf'
            side=canon(pin)
            need(read_packet(Path(str(path)+'.receipt'),dict(bytes=len(side),
                 sha256=hashlib.sha256(side).hexdigest()),4096)==side,'WP5 R5 native retained packet receipt')
            rec=decode_wp2_packet(read_wp5_packet(path,pin,268435456),batch=True,wp5_batch=True)
            need(int(rec['stage'])==0 and int(rec['mode'])==1 and int(rec['forwards'])==1 and
                 int(rec['integrations'])==0 and not rec['prefix'] and not rec['failed'],
                 'WP5 R5 native retained reset chronology')
            end=rec['endpoint']
            need(end['mass'].shape==(64,35,35),'WP5 R5 native retained lane coverage')
            yield shard,end
    def select(tree,lane):
        if isinstance(tree,dict):return {k:select(x,lane) for k,x in tree.items()}
        need(tree.shape[:1]==(64,),'WP5 R5 native retained lane axis')
        return np.asarray(tree[lane])
    for shard,end in retained_end(WP5_R5_ORACLE_STOP_SLOT,native_pins):
        for lane in range(64):
            solver,mass,trace=(select(end[k],lane) for k in ('solver','mass','trace'))
            try:
                sr=read_wp2_solve(solver,mass,trace,research_cap=12,research_wide=True,
                                  search_rule=WP5_R5_SEARCH_RULE)
            except ValueError as exc:
                raise ValueError('WP5 R5 retained native reader STOP shard %d lane %d: %s'%(shard,lane,exc)) from exc
            need(all(sr[k] is True for k in ('measurement_valid','decision_agreement',
                 'frozen_gradient_comparison','frozen_returned_balance_comparison')) and
                 all(x<=limits['force_abs'] for x in sr['boundary_residual_max'].values()),
                 'WP5 R5 native retained solver gate shard %d lane %d'%(shard,lane))
            native['lanes']+=1;native['attempts']+=sr['attempts'];native['positive_trials']+=sr['positive_trials']
            native['max_scaled_gradient']=max(native['max_scaled_gradient'],sr['independent_scaled_gradient'])
            native['max_returned_balance']=max(native['max_returned_balance'],sr['returned_scaled_balance'])
            native['max_boundary_residual']=max(native['max_boundary_residual'],max(sr['boundary_residual_max'].values()))
    need((native['lanes'],native['attempts'],native['positive_trials'])==(896,5926,5926),
         'WP5 R5 native retained replay accounting')
    native['elapsed_seconds']=time.monotonic()-native_start
    # Recompute each captured search on the new actual vmapped producer.
    # These are frozen inputs, not a reconstructed training trajectory.
    stable_start=time.monotonic()
    stable_pins=[dict(bytes=n,sha256=h) for n,h in WP5_R5_STABLE_STOP_PINS]
    precision=dict(rule=WP5_R5_PRECISION_RULE,packet_pins=stable_pins,lanes=0,attempts=0,
        positive_trials=0,rejected_old_trials=[],corrected_cases=[],max_alpha_change=0.,
        compile_ns=0,execute_ns=0,reader_ns=0,frozen_recorded_search_inputs_only=True,
        actual_forward_calls=0,actual_integrations=0,actual_optimizer_updates=0)
    failures={(36,8,6),(36,31,8)}
    batch_fn=jax.jit(jax.vmap(lambda *xs:wp2_search(jax,jp,*xs,
        research_wide=True,search_rule=WP5_R5_SEARCH_RULE)))
    batch_compiled=None
    for shard,end in retained_end(WP5_R5_STABLE_STOP_SLOT,stable_pins):
        cases=[]
        for lane in range(64):
            solver,mass,trace=(select(end[k],lane) for k in ('solver','mass','trace'))
            p=reference_problem(mass,trace,solver['exit'],solver['metadata'],research_wide=True)
            h=solver['history']['history'];n=int(solver['history']['attempts'])
            need(0<=n<=12 and n==int(solver['exit']['solver_niter']) and
                 int(solver['history']['termination'])==1,'WP5 stable retained solve chronology')
            precision['lanes']+=1
            for it in range(n):
                location=(shard,lane,it)
                need(int(h['status'][it])==1 and int(h['count'][it])==1,
                     'WP5 stable retained historical accepted prefix')
                old=float(h['points'][it,0,0])
                xs=(p['m'],p['j'],p['aref'],p['fs'],p['d'],p['fl'],p['bilateral'],p['fr'],
                    h['start'][it],h['grad'][it],h['direction'][it])
                if location in failures:
                    original={k:np.asarray(h[k][it]) for k in ('status','count','points','representable','trials')}
                    try:read_wp2_search(p,*xs[-3:],h['result'][it],original,
                          research_wide=True,search_rule=WP5_R5_SEARCH_RULE)
                    except ValueError as exc:
                        need('alpha oracle disagreement' in str(exc),'WP5 stable negative trial cause')
                        precision['rejected_old_trials'].append(list(location))
                    else:raise ValueError('WP5 stable historical wrong root accepted '+str(location))
                cases.append((location,p,xs,old))
        for offset in range(0,len(cases),64):
            group=cases[offset:offset+64]
            padded=group+[group[-1]]*(64-len(group))
            batch=tuple(jp.asarray(np.stack(xs)) for xs in zip(*(row[2] for row in padded)))
            if batch_compiled is None:
                before=time.monotonic_ns()
                batch_compiled=batch_fn.lower(*batch).compile()
                precision['compile_ns']=time.monotonic_ns()-before
            before=time.monotonic_ns()
            results,receipts=jax.device_get(batch_compiled(*batch))
            precision['execute_ns']+=time.monotonic_ns()-before
            for i,(location,p,xs,old) in enumerate(group):
                result=np.asarray(results[i]);rr={k:np.asarray(v[i]) for k,v in receipts.items()}
                before=time.monotonic_ns()
                try:review=read_wp2_search(p,*xs[-3:],result,rr,
                        research_wide=True,search_rule=WP5_R5_SEARCH_RULE)
                except ValueError as exc:
                    raise ValueError('WP5 stable native search STOP '+str(location)+': '+str(exc)) from exc
                precision['reader_ns']+=time.monotonic_ns()-before
                need(int(rr['status'])==1 and 1<=int(rr['count'])<=6 and
                     review['measurement_valid'] and review['decision_agreement'],
                     'WP5 stable retained search decision '+str(location))
                alpha=float(rr['points'][0,0])
                precision['attempts']+=1;precision['positive_trials']+=int(rr['count'])
                precision['max_alpha_change']=max(precision['max_alpha_change'],abs(alpha-old))
                if location in failures:
                    precision['corrected_cases'].append(dict(location=list(location),old_alpha=old,
                        new_alpha=alpha,decision_agreement=True))
    need((precision['lanes'],precision['attempts'])==(2368,15660) and
         precision['rejected_old_trials']==[list(x) for x in sorted(failures)] and
         len(precision['corrected_cases'])==2,'WP5 stable native replay coverage')
    precision['elapsed_seconds']=time.monotonic()-stable_start
    result=dict(search_rule=WP5_R5_SEARCH_RULE,packet_pins=list(pins),jax_version=jax.__version__,
        rows=rows,native_retained_reader=native,stable_native_replay=precision,
        compile_seconds=compile_seconds,execute_seconds=execute_seconds,
        reader_seconds=reader_seconds,elapsed_seconds=time.monotonic()-start,
        actual_forward_calls=0,actual_integrations=0,actual_optimizer_updates=0,
        native_resource_qualified=False,runtime_authorized=False)
    need((motion_inputs is None)==(motion_metadata is None),'WP5 held motion study scope')
    if motion_inputs is not None:
        result['motion_stop_replay']=wp5_r5_motion_stop_probe(jax,motion_inputs,limits,motion_metadata)
        result['elapsed_seconds']=time.monotonic()-start
    return result


def wp5_r5_motion_stop_probe(jax,motion_inputs,limits,motion_metadata):
    """Independent retained stage-7 replay and held C1 decision study.

    Callable without re-running accepted numerical regressions.
    No device forward, new integration, or training.
    """
    import os,time
    from pathlib import Path
    from .lf1_p1_chain import read_wp5_packet
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
         'LF0_NATIVE_ROLE' not in os.environ,'WP5 retained motion CPU only')
    from .fullstate import decode_leaf_packet
    held_start=time.monotonic()
    plan='2b01850bd84a87cacc8981b0088440fb14c1f9dccd6d4675bc8379325a566bec'
    folder=Path('/data/nguyenbui/iarl/lf1_wp5_once_'+plan)/'shard_000'
    receipts={name:dict(bytes=n,sha256=d) for name,n,d in (
        ('initial_reset_post_-1.leaf',1910532,'d10e745fa75758974820cddee0ff5ff979948018022d9dd9a98387000352df2c'),
        ('pre_00.leaf',1910532,'d10e745fa75758974820cddee0ff5ff979948018022d9dd9a98387000352df2c'),
        ('physical_pre_00.leaf',1622181,'967ea5c7605322163f5ceef2ae4b6ce885a117b3188fb9fe2131baf47600281d'),
        ('physical_packet_00.leaf',2680328,'23b92f03f06d57581ed308d810ba6b8f679783c8dba79bfc2f1a60157464e917'))}
    replay_start=time.monotonic_ns()
    replay=read_wp5_physical_edge(jax,folder,0,receipts,None,motion_inputs,limits,motion_metadata,
                                 journal_plan_sha256=plan,preaccept=True,search_rule=WP5_R5_SEARCH_RULE)
    replay_ns=time.monotonic_ns()-replay_start
    r=replay['physical_review'];details=r['viability_lane_details']
    need(replay['preaccept_only'] is True and replay['journal_origin_verified'] is True and
         r['accepted_control'] is False and r['stage']==7 and r['independent_stop_cause_verified'] is True and
         (r['viable_lanes'],r['violated_lanes'],r['unknown_lanes'])==(48,16,0) and
         sum(map(len,details))==17,'WP5 retained motion STOP causal regression')
    solves=[x['failed_solve_review'] for x in r['reports']]
    need(all(s and s['measurement_valid'] and s['decision_agreement'] and
             s['frozen_gradient_comparison'] and s['frozen_returned_balance_comparison'] for s in solves) and
         sum(s['attempts'] for s in solves)==sum(s['positive_trials'] for s in solves)==374,
         'WP5 retained motion STOP solver separation')
    rec=decode_wp2_packet(read_wp5_packet(folder/'physical_packet_00.leaf',
        receipts['physical_packet_00.leaf'],268435456),batch=True,wp5_batch=True)
    need(int(rec['stage'])==7 and int(rec['forwards'])==1 and int(rec['integrations'])==0 and
         not rec['prefix'],'WP5 retained first control scope')
    _,pre=decode_leaf_packet(np,read_wp5_packet(folder/'physical_pre_00.leaf',
        receipts['physical_pre_00.leaf'],268435456))
    req=pre["['requested']"];failed=rec['failed']
    def field(path,dtype):
        dt=np.dtype(dtype);return failed[path+'|'+dt.str].view(dt)
    trace={k:field("['data']."+k,np.float32 if k in
        ('ctrl','qpos','qvel','actuator_length') else np.float64)
        for k in ('ctrl','qpos','qvel','qacc','qacc_smooth','qfrc_smooth','actuator_moment',
                  'actuator_length','actuator_force','qfrc_actuator','efc_J','efc_aref')}
    mass=field("['data'].qM",np.float64)
    ex={k:field("['solver']['exit']['"+k+"']",np.float32 if k in ('tolerance','meaninertia') else np.float64)
        for k in ('efc_D','efc_frictionloss','tolerance','meaninertia')}
    meta={k:field("['solver']['metadata']['"+k+"']",np.bool_ if k=='friction_enabled' else np.int32)
        for k in ('ne','nf','cone','friction_enabled')}
    model=motion_inputs['model'];forecast=[]
    # Held C1 discrimination only. Never write these counterfactual
    # targets as actual policy actions or as fresh trajectory data.
    if model.get('actuator_gravity_compensation') is False and all(not row['actuator_force_limited'] for row in model['rows']):
        for lane in range(64):
            select=lambda x:np.asarray(x[lane])
            case={k:select(v) for k,v in trace.items()}
            args=(model,select(mass),case,{k:select(v) for k,v in ex.items()},
                  {k:select(v) for k,v in meta.items()})
            row=dict(lane=lane)
            for horizon in (1,10):
                try:
                    check=reference_target_step(*args,requested_target=select(req),horizon=horizon)
                except ValueError as exc:
                    if str(exc) not in ('R4 conditional joint hull outside','R4 empty interval','R4 FP32 interval'):raise
                    row[str(horizon)]=dict(fixed=False,reason=str(exc),proposals=None)
                else:
                    row[str(horizon)]=dict(fixed=check['fixed_point_found'],reason=check.get('forecast_stop'),
                        proposals=len(check['history']),target_adjustment=None if check['candidate_target'] is None
                        else float(np.max(np.abs(check['candidate_target'].astype(np.float64)-case['ctrl']))))
            forecast.append(row)
    return dict(plan_sha256=plan,receipts=receipts,lanes=64,viable_lanes=48,violated_lanes=16,
        violations=17,details=details,solver_attempts=374,positive_trials=374,
        original_stop_reproduced=True,retained_serial_replay_ns=replay_ns,forecasts=forecast,
        forecast_available=bool(forecast),
        forecast_unavailable_reason=None if forecast else 'REFERENCE_TRANSMISSION_SCOPE',
        one_step_fixed_lanes=sum(row['1']['fixed'] for row in forecast),
        ten_step_fixed_lanes=sum(row['10']['fixed'] for row in forecast),
        forecast_scope='FROZEN_INITIAL_STATE_NOT_ACTUAL_DYNAMICS',
        forecast_horizon=10,actual_forward_calls=0,actual_integrations=0,actual_optimizer_updates=0,
        runtime_target_bound=False,reachability_certified=False,elapsed_seconds=time.monotonic()-held_start)


def read_wp4_cpu_admission(root,out,source,tree,argv,reports,*,wp5=False,r5_reset=False,r5_fresh=False,crb_binding=False,r2_unavailable=False,fresh_seed_availability=False):
    """Independent CPU monitor/receipt reader, not a runtime seal or grant.

    Reopen both children only after process-group quiescence. The existing
    GPU monitor reader has a different sample schema; reuse the bounded
    regular-file reader and canonical packet format, not its GPU policy.
    """
    import json,math,re
    from pathlib import Path
    from .lf1_p1_transaction import _stop_log_bytes,gradient_test_inventory
    from .lf1_r4_diagnostic_binding import canon,sha
    from . import native_qualification as nq
    need(type(r5_reset) is bool and (not r5_reset or wp5),'WP5 R5 independent CPU scope')
    need(type(r5_fresh) is bool and (not r5_fresh or (wp5 and not r5_reset)),'WP5 R5 fresh independent CPU scope')
    need(type(crb_binding) is bool and (not crb_binding or (wp5 and r5_fresh and not r5_reset)),
         'WP5 CRB independent CPU scope')
    need(type(r2_unavailable) is bool and (not r2_unavailable or crb_binding),'WP5 R2 availability independent CPU scope')
    need(type(fresh_seed_availability) is bool and (not fresh_seed_availability or r2_unavailable),
         'WP5 fresh seed availability independent CPU scope')
    out=Path(out).absolute()
    need(out==out.resolve() and out.is_dir() and not out.is_relative_to(Path(root).resolve()),
         'WP4 independent CPU evidence root')
    need(set(argv)==set(reports)=={'static','abstract'},'WP4 CPU stage inventory')
    logs={};monitor={}
    for stage in ('static','abstract'):
        folder=out/stage
        need(folder.is_dir() and not folder.is_symlink() and
             {p.name for p in folder.iterdir()}=={'dispatch.json','worker.log','resource.jsonl','child_result.json'},
             'WP4 CPU monitor inventory '+stage)
        raw={k:_stop_log_bytes(folder/k) for k in ('dispatch.json','worker.log','resource.jsonl','child_result.json')}
        d=nq.exact_json(raw['dispatch.json'])
        need(type(d['supervisor_pid']) is int and d['supervisor_pid']>0 and
             raw['dispatch.json']==canon(dict(schema='LF1_HELD_CHILD_1',argv_sha256=sha(canon(argv[stage])),
                 supervisor_pid=d['supervisor_pid'],runtime_authorized=False)),'WP4 CPU dispatch identity')
        artifacts={k:dict(bytes=len(raw[k]),sha256=sha(raw[k])) for k in ('worker.log','resource.jsonl')}
        resource=raw['resource.jsonl']
        need(0<len(resource)<=16777216 and resource.endswith(b'\n') and
             0<len(raw['worker.log'])<=16777216,'WP4 CPU monitor bounds')
        elapsed=[];free=[]
        for line in resource.splitlines():
            need(0<len(line)<=65536,'WP4 CPU resource row bound')
            row=json.loads(line)
            need(type(row) is dict and set(row)=={'elapsed','sample'} and canon(row)==line,
                 'WP4 CPU resource row schema')
            t=row['elapsed'];s=row['sample']
            need(type(t) in (int,float) and math.isfinite(t) and 0<=t<3600 and
                 (not elapsed or t>elapsed[-1]) and type(s) is dict and
                 set(s)=={'free_bytes','cpu_only'} and s['cpu_only'] is True and
                 type(s['free_bytes']) is int and s['free_bytes']>=0,'WP4 CPU resource sample')
            elapsed.append(t);free.append(s['free_bytes'])
        need(len(elapsed)>=2,'WP4 CPU resource endpoints')
        expected=dict(schema='LF1_HELD_CHILD_RESULT_2',status='CHILD_EXIT_ZERO',worker_rc=0,error=None,
            samples=len(elapsed),artifacts=artifacts,group_quiescent=True,cleanup_error=None,
            committed=False,runtime_authorized=False)
        need(raw['child_result.json']==canon(expected) and canon(reports[stage])==canon(expected),
             'WP4 CPU child result/evidence reconciliation')
        logs[stage]=raw['worker.log']
        monitor[stage]=dict(dispatch_sha256=sha(raw['dispatch.json']),child_sha256=sha(raw['child_result.json']),
            supervisor_pid=d['supervisor_pid'],artifacts=artifacts,samples=len(elapsed),
            min_sampled_free_bytes=min(free),first_elapsed=elapsed[0],last_elapsed=elapsed[-1])
    need(monitor['static']['supervisor_pid']==monitor['abstract']['supervisor_pid'],
         'WP4 CPU common supervisor identity')
    def marker(stage,tag):
        rows=[x[len(tag)+1:] for x in logs[stage].decode().splitlines() if x.startswith(tag+' ')]
        need(len(rows)==1,'WP4 CPU unique marker '+tag)
        value=nq.exact_json(rows[0].encode())
        need(type(value) is dict and canon(value)==rows[0].encode(),'WP4 CPU marker canonical '+tag)
        return value
    p=marker('static','WP4_HELD_PLAN')
    final=marker('static','WP4_HELD_STATIC_RECEIPT')
    seed=marker('static','LF0_HISTORICAL_SEED_RECEIPT')
    count=gradient_test_inventory(Path(root),logs['static'])
    lines=logs['static'].decode().splitlines()
    need(count>0 and sum(bool(re.fullmatch(r'Ran '+str(count)+r' tests? in [0-9.]+s',x))
         for x in lines)==1 and lines.count('OK')==1,'WP4 independent CPU test inventory')
    need(p['schema']==('LF1_WP5_R5_FRESH_CPU_PROPOSAL_1' if r5_fresh else 'LF1_WP5_R5_RESET_CPU_PROPOSAL_1' if r5_reset else 'LF1_WP5_CPU_PROPOSAL_2' if wp5 else 'LF1_WP4_HELD_PROPOSAL_2') and p['source']==source and p['tree']==tree and
         p.get('search_rule')==(WP5_R5_SEARCH_RULE if r5_reset or r5_fresh else 'DYADIC_FIRST_FIVE_PREDICTED_LAST_TRIAL_V1') and
         marker('static','LF0_STATIC_ADMISSION_PASS')==dict(source_head=source,source_tree=tree,
              contract_sha256=p['contract_sha256'],focused_count=count) and
         final==dict(p,integrated_static_regression=True,seed_receipt_sha256=sha(canon(seed))),
         'WP4 independent current host identity')
    a=marker('abstract','WP4_ABSTRACT_BOUNDARY')
    need(('r2_archive_availability' in p)==('r2_archive_availability' in a)==r2_unavailable,
         'WP5 CPU R2 availability receipt scope')
    if r2_unavailable:
        from .lf1_r4_r3_runtime_held import R2_UNAVAILABLE_DISPOSITION,prior_seed_metadata
        need(p['r2_archive_availability']==a['r2_archive_availability']==R2_UNAVAILABLE_DISPOSITION,
             'WP5 CPU R2 availability disposition')
        prior_seed_metadata(root,r2_unavailable=True)
    need(('fresh_seed_availability' in p)==('fresh_seed_availability' in a)==fresh_seed_availability,
         'WP5 CPU fresh seed availability receipt scope')
    need(('crb_binding' in p)==('crb_binding' in a)==crb_binding,'WP5 CPU CRB receipt scope')
    if crb_binding:
        from .lf1_r4_diagnostic_binding import bind_sources
        from .model_binding import spatial_force_source_witness
        bind_sources(Path(root)/'research/locomotion_foundation',crb_binding=True)
        contract_raw=nq.git(Path(root),'show',source+':'+nq.CONTRACT)
        need(sha(contract_raw)==p['contract_sha256'],'WP5 CRB frozen contract identity')
        c=nq.validate_contract(nq.exact_json(contract_raw))
        expected=spatial_force_source_witness(Path(root),c,deterministic_crb=True)['deterministic_crb']
        need(canon(p['crb_binding'])==canon(a['crb_binding'])==canon(expected),
             'WP5 independent CPU CRB projection identity')
        if fresh_seed_availability:
            from .lf1_seed_scope import FRESH_MISSING_POLICY,validate_fresh_missing_allowance
            from .numerical_proposal import TRACKED_SEED_FIELDS
            missing=seed['missing_historical_sources']
            need(type(missing) is list and missing==sorted(set(missing))
                 and p['fresh_seed_availability']==a['fresh_seed_availability']==seed['missing_historical_policy']==FRESH_MISSING_POLICY,
                 'WP5 independent fresh seed availability identity')
            validate_fresh_missing_allowance(c['seed_sources'],TRACKED_SEED_FIELDS,set(missing))
            need(seed['raw_sources_sha256']==sha(canon(c['seed_sources']))
                 and seed['raw_source_count']==3802 and seed['verified_source_count']==1262
                 and seed['selected_source_count']==6 and seed['text_seed_rows']==32
                 and seed['excluded_count']==159 and seed['excluded_sha256']==nq.SEED_REVIEW_FLOOR_SHA
                 and seed['disjoint'] is True and seed['runtime_authorized'] is False,
                 'WP5 independent fresh seed provenance')
    need(a['schema']==('LF1_WP5_R5_FRESH_ABSTRACT_1' if r5_fresh else 'LF1_WP5_R5_RESET_ABSTRACT_1' if r5_reset else 'LF1_WP5_ABSTRACT_BOUNDARY_2' if wp5 else 'LF1_WP4_ABSTRACT_BOUNDARY_3') and a['source']==source and a['tree']==tree and
         a['plan_sha256']==sha(canon(p)) and a['host_log_sha256']==sha(logs['static']),
         'WP4 independent abstract provenance')
    for k in ('actual_policy_abstract_schema','actual_m1_abstract_schema','actual_projected_environment_binding',
              'actual_collector_interface','observation_fp32','reward_fp32'):
        need(a[k] is True,'WP4 independent abstract gate '+k)
    if 'learner_packet_rule' in p:
        need(p['learner_packet_rule']=='EXACT_HOST_INT_COUNTER_AND_TYPED_ARRAY_V1' and
             a.get('actual_learner_packet_roundtrip') is True,'WP4 independent actual learner packet roundtrip')
    if 'retained_learning' in p:
        from .lf1_r4_candidate import WP4_R3_SLOT,WP4_RETAINED_SCOPE
        retained=p['retained_learning'];old=Path.home()/WP4_R3_SLOT
        need(retained['scope']==WP4_RETAINED_SCOPE and retained['runtime_authorized'] is False and
             retained['collection']==dict(bytes=1373,sha256='eb2f4ba8f34066cf80e1d0ae8c951810d01b5263c54842cf0413c561c7445716') and
             retained['input']==dict(bytes=5721087,sha256='6c7ec72239770ce572c8a4a99d0c1409f03fe1793e504cb7ec12a7251008c7b1') and
             p['proposed_caps']==dict(controls=0,forwards=0,integrations=0,solver_attempts=0,
                 positive_trials=0,policy_draws=0,rng_replay_draws=0,backward_attempts=0 if wp5 else 1,resets=0,
                 optimizer_updates=0,committed_training_transitions=0),
             'WP4 independent retained scope/identity')
        actual=read_wp4_backward(old/'backward',None,old/'collection',retained['collection'],
                                 retained_input=retained['input'])
        need(actual==retained['transport'] and actual['input_leaves']==376 and
             actual['section_counts']==[294,67,7,7] and
             a.get('actual_retained_input_roundtrip') is True and
             a.get('actual_retained_gradient_abstract') is True and
             retained.get('historical_physical_verified') is True and
             retained.get('historical_physical_plan_sha256')=='68daebc9649cdb3894b9a4684a0f4e73c736d53cdc29047011f07ac5203c2df4' and
             a.get('actual_retained_input_sha256')==retained['input']['sha256'],
             'WP4 independent retained input roundtrip')
        need(retained['gradient_reference']==dict(rule='DETACHED_PPO_FP64_ANALYTICAL_V1',
             gradient_leaves=18,gradient_elements=457979,independent_gradient_origin_verified=False,
             numerical_gate=None),'WP4 independent retained reference scope')
    for k in ('actual_collector_execution','rounding_values_qualified','actual_reward_qualified',
              'dynamic_provider_authorized','final_static_admission','runtime_authorized',
              'production_authorized','scientific_acceptance'):
        need(a[k] is False,'WP4 independent abstract scope '+k)
    for k in ('reset','actual_forward_calls','actual_integrations','actual_policy_draws','backward_attempts','optimizer_updates'):
        need(type(a[k]) is int and a[k]==0,'WP4 independent zero operation '+k)
    need(type(a['model_constructions']) is int and a['model_constructions']==1 and
         a['observation_schema']=={'state':dict(shape=[103],dtype='float32'),
                                   'privileged_state':dict(shape=[216],dtype='float32')},
         'WP4 independent learner schema')
    for k in ('final_static_admission','numerical_approved','runtime_authorized','production_authorized','scientific_acceptance'):
        need(p[k] is False,'WP4 independent held plan '+k)
    if r5_reset or r5_fresh:
        from .lf1_r4_candidate import wp5_r5_reset_contract
        contract=wp5_r5_reset_contract()
        need(canon(p['reset_contract'])==canon(contract) and (p['lanes'],p['unroll'])==(8192,32 if r5_fresh else 0)
             and p['mode']=='M1' and p['solver_cap']==12 and p['retired_markers_bound'] is True,
             'WP5 R5 reset-only plan')
        trace=a['r5_reset'];probe=a['r5_retained_probe'];storage=a['r5_storage']
        need(trace['search_rule']==probe['search_rule']==WP5_R5_SEARCH_RULE and
             trace['shard_lanes']==64 and trace['data_leaves']==122 and
             nq.is_sha(trace['data_schema_sha256'],64) and probe['jax_version']=='0.4.35',
             'WP5 R5 exact CPU ABI')
        for k in ('scheduler_fp32_parity','prepare_lowered','forward_lowered','finish_lowered'):
            need(trace[k] is True,'WP5 R5 CPU lowering '+k)
        for report in (trace,probe):
            for k in ('actual_forward_calls','actual_integrations','actual_optimizer_updates'):
                need(type(report[k]) is int and report[k]==0,'WP5 R5 CPU zero '+k)
            need(report['runtime_authorized'] is False,'WP5 R5 CPU authority')
        need(trace['actual_reset_calls']==0 and trace['resource_qualified'] is False and
             trace['scientific_acceptance'] is False and probe['native_resource_qualified'] is False,
             'WP5 R5 held CPU scope')
        need(probe['packet_pins']==[
            dict(bytes=2066600,sha256='32f23be6d0add55507f1c358a7a20eb55beb864faeb5842115ea6ddc837f58b8'),
            dict(bytes=2985349,sha256='88f0cfcc897598b9b3bb5436a5678f3ea5376d56c17ea31aacbbeee56c0ae6ef')],
            'WP5 R5 retained packet pins')
        rows=probe['rows'];tol=float(np.float32(1e-8))
        need(type(rows) is list and len(rows)==128,'WP5 R5 retained lane coverage')
        for i,row in enumerate(rows):
            need(row['lane']==i and type(row['attempts']) is int and 0<=row['attempts']<=12
                 and type(row['positive_trials']) is int and row['attempts']<=row['positive_trials']<=6*row['attempts']
                 and 0<=row['scaled_gradient']<tol and
                 0<=row['reference_force_residual']<=p['frozen_limits']['force_abs'],
                 'WP5 R5 retained lane result')
        native=probe['native_retained_reader']
        need(native['packet_pins']==[dict(bytes=n,sha256=h) for n,h in WP5_R5_ORACLE_STOP_PINS]
             and all(type(native[k]) is int for k in ('lanes','attempts','positive_trials'))
             and (native['lanes'],native['attempts'],native['positive_trials'])==(896,5926,5926)
             and 0<=native['max_scaled_gradient']<tol and 0<=native['max_returned_balance']<tol
             and 0<=native['max_boundary_residual']<=p['frozen_limits']['force_abs'],
             'WP5 R5 native retained numerical replay')
        precision=probe['stable_native_replay']
        from .lf1_r4_candidate import WP5_R5_PRECISION_RULE
        expected_failures=[[36,8,6],[36,31,8]]
        need(precision['rule']==WP5_R5_PRECISION_RULE==contract['alpha_precision_rule'] and
             precision['packet_pins']==[dict(bytes=n,sha256=h) for n,h in WP5_R5_STABLE_STOP_PINS] and
             all(type(precision[k]) is int for k in ('lanes','attempts','positive_trials')) and
             (precision['lanes'],precision['attempts'])==(2368,15660) and
             precision['attempts']<=precision['positive_trials']<=6*precision['attempts'] and
             precision['rejected_old_trials']==expected_failures and
             precision['frozen_recorded_search_inputs_only'] is True and
             all(precision[k]==0 and type(precision[k]) is int for k in
                 ('actual_forward_calls','actual_integrations','actual_optimizer_updates')) and
             type(precision['max_alpha_change']) in (int,float) and
             0<=precision['max_alpha_change']<=1.,'WP5 stable retained producer replay')
        corrected=precision['corrected_cases']
        need(type(corrected) is list and [row['location'] for row in corrected]==expected_failures and
             all(row['decision_agreement'] is True and 0<row['old_alpha']<=1 and
                 0<row['new_alpha']<=1 and abs(row['new_alpha']-row['old_alpha'])>0 for row in corrected) and
             all(type(precision[k]) is int and precision[k]>0 for k in
                 ('compile_ns','execute_ns','reader_ns')) and
             sum(precision[k] for k in ('compile_ns','execute_ns','reader_ns'))<=precision['elapsed_seconds']*1e9,
             'WP5 stable corrected producer evidence')
        for v in (trace['forward_lower_seconds'],native['elapsed_seconds'],precision['elapsed_seconds'],*(probe[k] for k in
                  ('compile_seconds','execute_seconds','reader_seconds','elapsed_seconds'))):
            need(type(v) in (int,float) and math.isfinite(v) and 0<=v<3600,'WP5 R5 CPU measured timing')
        need(storage['path']==contract['storage'] and
             storage['attempt_bytes']==contract['attempt_bytes'] and storage['reserve_bytes']==contract['reserve_bytes']
             and type(storage['free_bytes']) is int and storage['free_bytes']>=storage['attempt_bytes']+storage['reserve_bytes']
             and storage['runtime_authorized'] is storage['resource_qualified'] is False,
             'WP5 R5 storage snapshot')
        r5_review=dict(schema='LF1_WP5_R5_RESET_CPU_REVIEW_1',source=source,tree=tree,
            plan_sha256=sha(canon(p)),host_test_count=count,abstract_sha256=sha(canon(a)),
            monitor=monitor,retained_lanes=len(rows),retained_attempts=sum(x['attempts'] for x in rows),
            retained_positive_trials=sum(x['positive_trials'] for x in rows),lane100=rows[100],
            native_retained_reader=native,stable_native_replay=precision,
            cpu_boundaries_verified=True,resource_qualified=False,final_static_admission=False,
            runtime_authorized=False,production_authorized=False,scientific_acceptance=False)
        if r5_reset:return r5_review
        motion=probe['motion_stop_replay']
        need((motion['lanes'],motion['viable_lanes'],motion['violated_lanes'],motion['violations'],
              motion['solver_attempts'],motion['positive_trials'])==(64,48,16,17,374,374) and
             motion['original_stop_reproduced'] is True and
             len(motion['details'])==64 and sum(map(len,motion['details']))==17 and
             all(motion[k] is False for k in ('runtime_target_bound','reachability_certified')) and
             all(motion[k]==0 for k in ('actual_forward_calls','actual_integrations','actual_optimizer_updates')) and
             motion['forecast_scope']=='FROZEN_INITIAL_STATE_NOT_ACTUAL_DYNAMICS' and
             motion['forecast_horizon']==10 and
             [x['lane'] for x in motion['forecasts']] in ([],list(range(64))) and
             motion['forecast_available'] is bool(motion['forecasts']) and
             motion['one_step_fixed_lanes']==sum(x['1']['fixed'] for x in motion['forecasts']) and
             motion['ten_step_fixed_lanes']==sum(x['10']['fixed'] for x in motion['forecasts']) and
             motion['receipts']['physical_packet_00.leaf']==dict(bytes=2680328,
                 sha256='23b92f03f06d57581ed308d810ba6b8f679783c8dba79bfc2f1a60157464e917') and
             motion['receipts']['physical_pre_00.leaf']==dict(bytes=1622181,
                 sha256='967ea5c7605322163f5ceef2ae4b6ce885a117b3188fb9fe2131baf47600281d'),
             'WP5 held motion replay receipt')
        r5_review['motion_stop_replay']=motion
    if wp5:
        from .lf1_r4_candidate import wp5_contract
        contract=wp5_contract()
        need(canon(p['wp5_contract'])==canon(contract) and (p['lanes'],p['unroll'])==(8192,32)
             and p['mode']=='M1' and p['solver_cap']==12 and p['retired_markers_bound'] is True
             and 'retained_learning' in p and 'learner_packet_rule' in p and
             set(p['wp5_projection_sha256'])=={'binding','joystick'} and
             all(nq.is_sha(x,64) for x in p['wp5_projection_sha256'].values()),'WP5 CPU proposal')
        storage=a['wp5_storage']
        need(storage['path']==contract['storage'] and
             storage['attempt_bytes']==contract['attempt_bytes'] and storage['reserve_bytes']==contract['reserve_bytes']
             and type(storage['free_bytes']) is int and storage['free_bytes']>=storage['attempt_bytes']+storage['reserve_bytes']
             and storage['runtime_authorized'] is storage['resource_qualified'] is False
             and re.fullmatch(r'[0-9]+:[0-9]+',storage['device']),'WP5 monitored storage snapshot')
        probes=a['wp5_replay']
        retained_hashes=('07192449b1aff02cd0e232cc65895ca4a8cfb72d133de96342083a58b6f9354f',
                         '8c02583ae5da5a496f8892b04b2eec93b43b938fe6984da230a7529c8bf5b0ce')
        need(type(probes) is list and len(probes)==6,'WP5 replay coverage')
        for j,row in enumerate(probes):
            i=j%2
            need(row['control']==i and row['lanes']==WP5_SHARD and row['scalar_identity'] is True
                 and row['retained_sha256']==retained_hashes[i] and type(row['elapsed_ns']) is int
                 and 0<row['elapsed_ns']<=contract['cpu_child_seconds']*10**9
                 and 0<row['packet_bytes']<=a['wp5']['physical_packet_bound'],'WP5 replay probe')
            if p.get('c2_scan_resume_witness') is True:
                phases=row['post_phases']
                need(all(type(x) is int and x>=0 for x in phases.values()) and
                     phases['jobs']==contract['reader_workers'] and
                     phases['packet_total_ns']+phases['reconcile_total_ns']==row['post_replay_ns'] and
                     sum(phases[k] for k in ('stored_read_ns','stored_digest_ns','decompress_ns','logical_digest_ns'))<=phases['packet_total_ns'] and
                     sum(phases[k] for k in ('target_setup_ns','packet_decode_ns','share_ns','submit_ns','wait_ns','drain_ns'))<=phases['reconcile_total_ns'],
                     'WP5 retained post-replay phase identity')
        learner_probe=a['wp5']['learner_probe']
        need(learner_probe['rule']=='WP5_DISTINCT_SYNTHETIC_FINAL_BIAS_V1' and
             learner_probe['rows']==learner_probe['distinct_observation_rows']==32768 and
             learner_probe['gradient_elements']==457979 and learner_probe['gradient_leaves']==18 and
             type(learner_probe['legacy_ns']) is int and learner_probe['legacy_ns']>0 and
             type(learner_probe['max_gradient_abs_error']) in (int,float) and
             0<=learner_probe['max_gradient_abs_error']<=contract['learner_acceptance']['gradient_abs'] and
             learner_probe['forward_parity'] is learner_probe['gradient_proposal_pass'] is True and
             learner_probe['adam_proposal_pass'] is learner_probe['loss_proposal_pass'] is True and
             learner_probe['native_backward_calls']==learner_probe['native_optimizer_updates']==0 and
             learner_probe['resource_qualified'] is learner_probe['runtime_authorized'] is False,
             'WP5 independent learner probe scope')
        pool_timing=a['wp5_pool_timing']
        projection=wp5_replay_projection(probes[2:],contract,storage['device'],learner_probe=learner_probe,
                                         pool_timing=pool_timing,warmup_probes=probes[:2])
        if r5_fresh:
            # Full measured independent search-reader cost, added to the
            # historical R4 proxy, not an assumed zero precision overhead.
            # Cap-count proxy assumes 16 workers for dynamic controls and
            # charges serial initial resets. Native GPU cost and terminal
            # reset scheduling are unmeasured; absolute deadline unchanged.
            workers=contract['reader_workers'];attempts=precision['attempts']
            serial_initial=contract['lanes']*contract['solver_cap']
            units=2*contract['max_solver_attempts']+2*serial_initial*(workers-1)
            den=attempts*workers
            extra=(precision['reader_ns']*units+den-1)//den
            projection['precision_reference_projection_ns']=extra
            projection['precision_reference_scope']='RETAINED_FULL_SEARCH_READER_CAP_COUNT_PARALLEL_PROXY'
            projection['combined_reference_projection_ns']+=extra
            projection['replay_deadline_risk']=(projection['replay_deadline_risk'] or
                projection['combined_reference_projection_ns']>=contract['reference_budget_seconds']*10**9)
        need(sum(r[k] for r in probes for k in ('parallel_ns','read_ns','recheck_ns','pack_ns','post_replay_ns'))
             +pool_timing['startup_ns']+pool_timing['shutdown_ns']
             +learner_probe['legacy_ns']+sum(learner_probe['fused_ns'])
             <=monitor['abstract']['last_elapsed']*10**9,'WP5 probes exceed monitored stage')
        trace=a['wp5']
        if r5_fresh and 'c2_correction_contract' in p:
            need(canon(p['c2_correction_contract'])==canon(wp5_contract(c2_held=True)),
                 'WP5 C2 held resource proposal identity')
            c2=trace['c2_selective_lowering']
            need(c2['rule']=='EXACT_LANE_GATHER_SCATTER_V1' and c2['data_leaves']==122 and
                 [r['width'] for r in c2['widths']]==list(range(1,WP5_SHARD+1)) and
                 all(type(r['lower_ns']) is int and r['lower_ns']>0 for r in c2['widths']) and
                 sum(r['lower_ns'] for r in c2['widths'])<=monitor['abstract']['last_elapsed']*10**9 and
                 c2['actual_forward_calls']==c2['actual_integrations']==c2['actual_optimizer_updates']==0 and
                 c2['resource_qualified'] is c2['runtime_authorized'] is False,
                 'WP5 C2 independent actual lowering coverage')
            if 'c2_device_scan_contract' in p:
                from .lf1_r4_candidate import WP5_M1_SCAN_CONTRACT
                scan=c2['device_scan']
                contract_scan=p['c2_device_scan_contract']
                need(contract_scan==WP5_M1_SCAN_CONTRACT and
                     set(scan)==set(contract_scan)|{'lower_ns','actual_integrations','actual_forward_calls',
                         'physical_pass','runtime_authorized','resource_qualified'} and
                     all(scan[k]==v for k,v in contract_scan.items()) and type(scan['lower_ns']) is int and
                     0<scan['lower_ns']<=monitor['abstract']['last_elapsed']*10**9 and
                     all(type(scan[k]) is int and scan[k]==0 for k in ('actual_integrations','actual_forward_calls')) and
                     all(scan[k] is False for k in ('physical_pass','runtime_authorized','resource_qualified')),
                     'WP5 M1 guarded scan held lowering')
            if p.get('c2_scan_resume_witness') is True:
                resume=c2['device_scan_resume']
                need(type(resume.get('witness_output_bytes')) is int and resume['witness_output_bytes']>0 and
                     resume==dict(suffix_start_dtype='int32',witness_output_bytes=resume['witness_output_bytes'],
                                  scan_dispatches=0,physical_pass=False,runtime_authorized=False),
                     'WP5 M1 scan resume witness lowering')
            actual=c2['retained_actual_probe']
            ids=actual['selected_lane_ids'];failed=actual['failed_lane_ids']
            need(actual['schema']=='WP5_C2_RETAINED_CPU_FORWARD_1' and
                 actual['input_receipt']==motion['receipts']['physical_pre_00.leaf'] and
                 type(ids) is list and ids==sorted(set(ids)) and bool(ids) and
                 all(type(k) is int and 0<=k<WP5_SHARD for k in ids) and
                 ids==(failed if failed else [0]) and
                 actual['actual_host_forwards']==3 and actual['actual_lane_forwards']==2*WP5_SHARD+len(ids) and
                 actual['actual_integrations']==actual['actual_policy_draws']==actual['actual_optimizer_updates']==0 and
                 actual['resource_qualified'] is actual['runtime_authorized'] is False,
                 'WP5 C2 actual retained forward accounting')
            from .lf1_p1_chain import read_packet
            from .fullstate import decode_leaf_packet
            raw=read_packet(out/'model'/'c2_retained_forward.leaf',actual['packet'],contract['packet_cap'])
            _,flat=decode_leaf_packet(np,raw)
            need(np.array_equal(flat["['lane_ids']"],np.asarray(ids,np.int32)) and
                 np.array_equal(flat["['failed_ids']"],np.asarray(failed,np.int32)),
                 'WP5 C2 actual retained lane identity')
            base=wp4_dictionary(flat,"['baseline']")
            merged=wp4_dictionary(flat,"['merged']")
            compare=wp4_dictionary(flat,"['comparison']")
            if crb_binding:
                need('pilot_learning' in trace and 'pilot_contract' in trace and 'native_fk_screen' in actual,
                     'WP5 CRB CPU decision evidence required')
            if 'pilot_learning' in trace or 'pilot_contract' in trace:
                pilot=wp5_contract(pilot_held=True)
                need(canon(trace['pilot_contract'])==canon(pilot) and
                     canon(trace['pilot_learning'])==canon(dict(trace['learning'],
                         policy_shape=[256,29],rollout_shape=[256,32],minibatch_shape=[32,32])),
                     'WP5 held scratch pilot learner ABI')
                projection['pilot_learner_abi_256_32_held']=True
                projection['pilot_resource_qualified']=False
            if 'native_fk_screen' in actual:
                fk=actual['native_fk_screen']
                need(set(fk)=={'schema','rows','timings','poses','additional_forwards',
                               'actual_integrations','device_runtime_qualified'} and
                     fk['schema']=='LF1_ACTUAL_RETAINED_CPU_FK_SCREEN_1' and
                     fk['poses']==6*WP5_SHARD and fk['additional_forwards']==fk['actual_integrations']==0
                     and fk['device_runtime_qualified'] is False,'WP5 retained FK scope')
                stored=wp4_dictionary(flat,"['native_fk_screen']")
                need(set(stored)=={'baseline','comparison'},'WP5 retained FK source inventory')
                # Frozen C2 geometry clearance and canonical 2 ms timestep.
                # No undefined runtime inputs in this offline receipt reader.
                clearance=1e-6
                need(p['sim_dt']==.002,'WP5 retained FK frozen timestep')
                dt=float(np.float32(p['sim_dt']))
                fields=('current_gap','wide_gap','carry_gap','forecast_gap')
                checks=[]
                for name,ob in (('baseline',base),('comparison',compare)):
                    v=stored[name]
                    need(set(v)=={'poses','cpu','device'} and
                         set(v['poses'])=={'current','wide','rounded'},'WP5 retained FK packet schema')
                    current=ob['data']['.qpos'].astype(np.float64)
                    wide=current.copy()
                    wide[:,7:]+=dt*(ob['data']['.qvel'][:,6:].astype(np.float64)+dt*ob['trace']['qacc'][:,6:])
                    rounded=wide.astype(np.float32).astype(np.float64)
                    for key,want in (('current',current),('wide',wide),('rounded',rounded)):
                        got=v['poses'][key]
                        need(got.dtype==want.dtype and got.shape==want.shape==(WP5_SHARD,36) and
                             got.tobytes()==want.tobytes(),'WP5 retained FK exact pose lineage')
                    for kind in ('cpu','device'):
                        x=v[kind]
                        need(set(x)==set(fields)|{'lane_feasible'} and
                             all(x[k].dtype==np.float64 and x[k].shape==(WP5_SHARD,3)
                                 and np.isfinite(x[k]).all() for k in fields),
                             'WP5 retained FK gap schema')
                        g1=np.minimum(x['wide_gap'],x['carry_gap'])
                        forecast=g1+4*np.minimum(g1-x['current_gap'],0.)
                        need(np.array_equal(forecast,x['forecast_gap']) and
                             x['lane_feasible'].dtype==np.bool_ and
                             np.array_equal(x['lane_feasible'],np.all(
                                 np.minimum(np.minimum(x['current_gap'],g1),forecast)>=clearance,axis=1)),
                             'WP5 retained FK independent screen arithmetic')
                    cpu,device=v['cpu'],v['device']
                    checks.append(dict(source=name,
                        max_gap_error_m={k:float(np.max(np.abs(cpu[k]-device[k]))) for k in fields},
                        pair_disposition_match=all(np.array_equal(cpu[k]>=clearance,device[k]>=clearance) for k in fields),
                        lane_disposition_match=bool(np.array_equal(cpu['lane_feasible'],device['lane_feasible']))))
                need(canon(checks)==canon(fk['rows']) and
                     [x['source'] for x in fk['timings']]==['baseline','comparison'] and
                     all(set(x)=={'source','cpu_ns','compile_ns','execute_ns'} and
                         all(type(x[k]) is int and x[k]>0 for k in ('cpu_ns','execute_ns')) and
                         type(x['compile_ns']) is int and x['compile_ns']>=0 for x in fk['timings']) and
                     fk['timings'][0]['compile_ns']>0 and fk['timings'][1]['compile_ns']==0 and
                     sum(sum(x[k] for k in ('cpu_ns','compile_ns','execute_ns')) for x in fk['timings'])
                         <=monitor['abstract']['last_elapsed']*10**9,'WP5 retained FK independent report')
                projection['c2_retained_cpu_fk_disposition_match']=all(
                    x['pair_disposition_match'] and x['lane_disposition_match'] for x in checks)
                projection['c2_retained_cpu_fk_runtime_qualified']=False
            else:
                # Historical CPU receipts predate this additive witness.
                need(not any(k.startswith("['native_fk_screen']") for k in flat),
                     'WP5 unreported retained FK packet')
            def exact_selected(a,b,indices):
                if type(a) is dict:
                    return type(b) is dict and set(a)==set(b) and all(exact_selected(a[k],b[k],indices) for k in a)
                return a.dtype==b.dtype and a.shape==b.shape and a[indices].tobytes()==b[indices].tobytes()
            # Independently reconstruct the actual compact rejected observation
            # from the persisted same-step accepted anchor. Compare all lanes
            # and all leaves against the persisted dense baseline.
            def retained_observation(ob):
                return dict({k:ob[k] for k in ('solver','mass','trace','physical','contact')},
                    qpos=ob['data']['.qpos'],qvel=ob['data']['.qvel'],raw_mass=ob['data']['.qM'])
            dense=retained_observation(base)
            anchor=retained_observation(merged)
            wire=wp4_dictionary(flat,"['compact_baseline']")
            wire.setdefault('delta',{})
            expanded=wp5_c2_expand_observation(wire,anchor,remaining=[contract['packet_cap']])
            def payload_size(tree):
                return sum(payload_size(v) for v in tree.values()) if type(tree) is dict else tree.nbytes
            need(exact_selected(expanded,dense,list(range(WP5_SHARD))) and
                 actual['dense_payload_bytes']==payload_size(dense) and
                 actual['compact_payload_bytes']==payload_size(wire) and
                 type(actual['compact_encode_ns']) is int and actual['compact_encode_ns']>0,
                 'WP5 C2 actual compact dense parity')
            pool_probe=a['wp5_c2_rejected_reader']
            need(set(pool_probe)=={'lane_ids','serial_ns','pooled_ns','serial_sha256','pooled_sha256',
                                   'parallel_used','resource_qualified','runtime_authorized'} and
                 pool_probe['lane_ids']==ids and pool_probe['parallel_used'] is (len(ids)>=4) and
                 pool_probe['resource_qualified'] is pool_probe['runtime_authorized'] is False and
                 all(type(pool_probe[k]) is int and pool_probe[k]>0 for k in ('serial_ns','pooled_ns')) and
                 pool_probe['serial_sha256']==pool_probe['pooled_sha256'],
                 'WP5 C2 pooled retained reader accounting')
            serial_replayed=wp5_c2_rejected_solvers(base,ids,WP5_R5_SEARCH_RULE,pooled=False)
            need(len(serial_replayed)==len(ids) and sha(canon(serial_replayed))==pool_probe['serial_sha256'],
                 'WP5 C2 pooled retained independent solver parity')
            projection.update(c2_compact_actual_parity=True,c2_compact_dense_payload_bytes=payload_size(dense),
                c2_compact_payload_bytes=payload_size(wire),c2_compact_encode_ns=actual['compact_encode_ns'],
                c2_pooled_rejected_reader=pool_probe)
            inactive=[i for i in range(WP5_SHARD) if i not in ids]
            need(len(base['data'])==len(merged['data'])==len(compare['data'])==122 and
                 (exact_selected(merged['data'],compare['data'],ids) and
                  exact_selected(merged['solver'],compare['solver'],ids)) is actual['exact_selected_parity'] and
                 (exact_selected(merged['data'],base['data'],inactive) and
                  exact_selected(merged['solver'],base['solver'],inactive)) is actual['exact_inactive_preserved'],
                 'WP5 C2 actual retained parity evidence')
            # Rebind the actual input, targets and warmstart from the original
            # read-only retained source. The raw probe is not its own input authority.
            from .lf1_p1_chain import read_wp5_packet
            retained_plan=motion['plan_sha256']
            need(retained_plan=='2b01850bd84a87cacc8981b0088440fb14c1f9dccd6d4675bc8379325a566bec',
                 'WP5 C2 retained plan identity')
            pre_path=Path('/data/nguyenbui/iarl/lf1_wp5_once_'+retained_plan)/'shard_000'/'physical_pre_00.leaf'
            _,original=decode_leaf_packet(np,read_wp5_packet(pre_path,actual['input_receipt'],contract['packet_cap']))
            def same(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
            warm=original["['state'].qacc_warmstart"]
            u=original["['proposal']['applied']"];z=flat["['corrected_target']"]
            need(same(flat["['input_warmstart']"],warm) and same(flat["['initial_target']"],u) and
                 z.shape==u.shape and z.dtype==u.dtype and same(z[inactive],u[inactive]) and
                 same(base['data']['.ctrl'],u) and same(merged['data']['.ctrl'],z) and same(compare['data']['.ctrl'],z) and
                 all(same(item['solver']['exit']['warm_input'],warm) for item in (base,merged,compare)) and
                 actual['correction_exercised'] is bool(failed and len(ids)<WP5_SHARD and not same(z,u)),
                 'WP5 C2 actual same-prestate target/warmstart binding')
            rows=actual['rows']
            need([(r['source'],r['lane']) for r in rows]==
                 [('baseline',k) for k in range(WP5_SHARD)]+[('merged',k) for k in ids]+
                 [('comparison',k) for k in range(WP5_SHARD)] and
                 all(type(r['attempts']) is int and 0<=r['attempts']<=12 and
                     type(r['positive_trials']) is int and r['attempts']<=r['positive_trials']<=6*r['attempts'] and
                     type(r['numerical']) is type(r['instantaneous_physical']) is bool for r in rows),
                 'WP5 C2 actual independent reader lane inventory')
            observations={'baseline':base,'merged':merged,'comparison':compare}
            for r in rows:
                h=observations[r['source']]['solver']['history'];k=r['lane']
                need(r['attempts']==int(h['attempts'][k]) and
                     r['positive_trials']==int(np.sum(h['history']['count'][k])),
                     'WP5 C2 actual per-lane operation counts')
            need(len(rows)==actual['actual_lane_forwards'] and
                 actual['actual_solver_attempts']==sum(r['attempts'] for r in rows) and
                 actual['actual_positive_trials']==sum(r['positive_trials'] for r in rows),
                 'WP5 C2 actual aggregate solver accounting')
            groups=actual['reader_timings']
            need([(r['source'],r['lanes']) for r in groups]==
                 [('baseline',WP5_SHARD),('merged',len(ids)),('comparison',WP5_SHARD)] and
                 all(type(r['elapsed_ns']) is int and r['elapsed_ns']>0 for r in groups) and
                 sum(r['elapsed_ns'] for r in groups)<=actual['independent_reader_ns'],
                 'WP5 C2 measured reader group timing')
            need(type(actual['timings']) is list and len(actual['timings'])==3 and
                 all(set(x)=={'compile_ns','execute_ns'} and type(x['compile_ns']) is int and
                     type(x['execute_ns']) is int and x['execute_ns']>0 for x in actual['timings']) and
                 all(x['compile_ns']>0 for x in actual['timings'][:2]) and actual['timings'][2]['compile_ns']==0 and
                 all(type(actual[k]) is int and actual[k]>0 for k in ('durable_io_ns','independent_reader_ns')) and
                 sum(sum(x.values()) for x in actual['timings'])+actual['durable_io_ns']+actual['independent_reader_ns']+
                     actual['compact_encode_ns']+pool_probe['serial_ns']+pool_probe['pooled_ns']
                     <=monitor['abstract']['last_elapsed']*10**9,'WP5 C2 actual monitored timing')
            # A failed parity or physical comparison is never an admission.
            # A successful first-retry probe still does not measure a full C2 control/rollout.
            projection['c2_first_retry_pass']=actual['correction_exercised'] and actual['exact_selected_parity'] and actual['exact_inactive_preserved'] and all(
                r['numerical'] and r['instantaneous_physical'] for r in rows)
            projection['c2_actual_probe_lane_forwards']=actual['actual_lane_forwards']
            plan_c2=p['c2_correction_contract']
            need(all(type(c2[k]) is int and c2[k]>0 for k in ('dense_packet_bound_bytes','baseline_packet_bound_bytes',
                     'rejected_frame_bound_bytes','attempt_metadata_bound_bytes','point_projection_bound_bytes','packet_cap_bytes')) and
                 c2['baseline_packet_bound_bytes']==trace['physical_packet_bound'] and c2['packet_cap_bytes']==contract['packet_cap'] and
                 c2['dense_packet_bound_bytes']==c2['baseline_packet_bound_bytes']+41*c2['rejected_frame_bound_bytes']+
                    50*c2['attempt_metadata_bound_bytes']+10*c2['point_projection_bound_bytes']+4096 and
                 c2['packet_bound_within_cap'] is (c2['dense_packet_bound_bytes']<=contract['packet_cap']),
                 'WP5 C2 dense packet bound identity')
            # Shape-bound feasibility of segmented transport only. This
            # neither measures full-control memory nor approves the runtime.
            root_bound=c2['baseline_packet_bound_bytes']+4096
            group_bound=5*(c2['rejected_frame_bound_bytes']+c2['attempt_metadata_bound_bytes'])+c2['point_projection_bound_bytes']+4096
            segmented_bound=c2['dense_packet_bound_bytes']+11*4096
            need(root_bound<=contract['packet_cap'] and group_bound<=plan_c2['segment_group_cap'] and
                 segmented_bound<=plan_c2['segmented_control_cap'],'WP5 C2 segmented shape bound')
            projection.update(c2_segmented_root_shape_bound_bytes=root_bound,
                c2_segmented_group_shape_bound_bytes=group_bound,
                c2_segmented_control_shape_bound_bytes=segmented_bound,
                c2_segmented_shape_bound_within_caps=True)
            replay_ns=motion['retained_serial_replay_ns']
            need(type(replay_ns) is int and 0<replay_ns<=motion['elapsed_seconds']*10**9,
                 'WP5 C2 measured retained serial reference proxy')
            # This is a cost sensitivity, not a certified rate for C2.
            # Charge the complete historical serial replay for each 64
            # correction lanes, twice for preaccept and cold replay.
            retained_per_lane=(replay_ns+63)//64
            actual_per_lane=max((r['elapsed_ns']+r['lanes']-1)//r['lanes'] for r in groups)
            per_lane=max(retained_per_lane,actual_per_lane)
            margin=max(0,contract['reference_budget_seconds']*10**9-projection['combined_reference_projection_ns'])
            r5_review['c2_selective_lowering']=c2
            projection.update(c2_resource_qualified=False,c2_reference_scope='MEASURED_RETAINED_FIRST_RETRY_READER_SENSITIVITY_NOT_FULL_CONTROL',
                c2_retained_serial_replay_ns=replay_ns,c2_measured_reader_ns_per_lane=actual_per_lane,
                c2_reference_proxy_ns_per_lane=per_lane,
                c2_proxy_max_extra_lane_forwards=min(plan_c2['max_extra_lane_forwards'],margin//(2*per_lane)),
                c2_worst_case_extra_reference_proxy_ns=2*per_lane*plan_c2['max_extra_lane_forwards'],
                c2_dense_wire_worst_case_bytes=c2['dense_packet_bound_bytes']*contract['control_batches']+plan_c2['journal_bytes'])
        need(trace['fresh_reset_sizes']==[1,32,64] and
             trace['data_schema_sha256']=='59c282488cf461ae8511466e24cc9e14725c742d23661c63c459cf3b3ef653a5'
             and trace['trace_fields']==22 and trace['data_leaves']==122 and trace['shard_lanes']==contract['shard_lanes']
             and trace['shards']*trace['shard_lanes']==8192 and trace['carry_array_bytes']>0
             and 0<trace['physical_complete_fixture_bytes']<=trace['physical_packet_bound']<=contract['packet_cap']
             and trace['reset_wide_leaves']==trace['terminal_wide_leaves']==52
             and trace['complete_control_packet_bytes']==trace['physical_complete_fixture_bytes']*4096
             and trace['complete_control_packet_bytes']+contract['journal_bytes']<contract['physical_bytes']
             and contract['physical_bytes']==128*contract['shard_bytes']
             and contract['attempt_bytes']==contract['physical_bytes']+contract['auxiliary_bytes']
             and contract['attempt_bytes']>contract['reserve_bytes']>0,'WP5 CPU trace sizing')
        for k in ('collector_constructed','physics_schema','reset_terminal_schema','vectorized_delivery_schema',
                  'scheduler_fp32_parity','terminal_lowering'):
            need(trace[k] is True,'WP5 abstract gate '+k)
        need(trace['reset_lowering_sizes']==[1,32,64],'WP5 actual CPU reset lowering coverage')
        for k in ('actual_reset_calls','actual_forward_calls','actual_integrations','actual_optimizer_updates'):
            need(type(trace[k]) is int and trace[k]==0,'WP5 CPU zero '+k)
        for k in ('actual_reset_distribution_verified','resource_qualified','runtime_authorized','scientific_acceptance'):
            need(trace[k] is False,'WP5 CPU held scope '+k)
        need(canon(trace['learning'])==canon(dict(policy_shape=[8192,29],rollout_shape=[8192,32],minibatch_shape=[1024,32],
            optimizer_updates=40,normalizer_schema=True,gae_schema=True,gradient_schema=True,adam_schema=True,
            numerical_backward_calls=0,numerical_optimizer_updates=0,actual_rollout_bound=False,
            resource_qualified=False,production_admission=False,runtime_authorized=False,scientific_acceptance=False)),
            'WP5 learner abstract ABI')
    return dict(schema='LF1_WP5_R5_FRESH_CPU_REVIEW_1' if r5_fresh else 'LF1_WP5_CPU_INDEPENDENT_REVIEW_2' if wp5 else 'LF1_WP4_CPU_INDEPENDENT_REVIEW_1',source=source,tree=tree,
        **(dict(r5_reset_review=r5_review,reference_capacity_scope='HISTORICAL_R4_PACKET_PROXY_NOT_R5_NATIVE') if r5_fresh else {}),
        **(dict(projection,
                storage_snapshot=storage,retained_probe=probes,learner_probe=learner_probe,
                reader_pool_timing=pool_timing) if wp5 else {}),
        plan_sha256=sha(canon(p)),host_test_count=count,abstract_sha256=sha(canon(a)),
        monitor=monitor,cpu_boundaries_verified=True,resource_qualified=False,
        final_static_admission=False,runtime_authorized=False,production_authorized=False,
        scientific_acceptance=False)



def wp4_artifact_total(out,cap):
    """Bound aggregate evidence, including monitor/model/journal, not just leaves."""
    import stat
    from pathlib import Path
    out=Path(out)
    need(type(cap) is int and cap>=0 and out.is_dir() and not out.is_symlink(),
         'WP4 aggregate evidence scope')
    total=0
    for path in out.rglob('*'):
        st=path.lstat()
        need(stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode),'WP4 evidence type')
        if stat.S_ISREG(st.st_mode):
            total+=st.st_size
            need(total<=cap,'WP4 aggregate artifact cap')
    return total


def wp5_c2_compiled_compare(np,reference,candidate,ids):
    """Exact per-lane comparison of decoded full forward packets, no tolerance."""
    need(set(reference)==set(candidate) and bool(reference),'WP5 C2 compiled leaf inventory')
    bad=set();fields=[]
    for name in sorted(reference):
        a,b=reference[name],candidate[name]
        need(a.ndim>0 and a.shape[0]==64 and b.shape==(len(ids),)+a.shape[1:] and
             a.dtype==b.dtype,'WP5 C2 compiled lane schema '+name)
        x=a[ids]
        different=[i for i in range(len(ids)) if x[i].tobytes()!=b[i].tobytes()]
        if different:
            lanes=[ids[i] for i in different];bad.update(lanes)
            # Byte mismatch is the disposition even for signed zero.
            delta=np.abs(x[different].astype(np.float64)-b[different].astype(np.float64))
            fields.append(dict(path=name,lanes=lanes,dtype=a.dtype.str,
                max_abs=float(np.max(delta)) if delta.size else 0.))
    return dict(exact=not fields,mismatched_lanes=sorted(bad),fields=fields,
                compared_lanes=len(ids),compared_leaves=len(reference))


def wp5_c2_cross_width_equivalence(np,reference,candidate,ids):
    """LF1 scan admission only; exact provenance/discrete state, bounded continuous outputs.

    Bounds are diagnostic comparisons, not solver, Euler or physical tolerances.
    Unknown fields remain exact. Per-lane L2 and component bounds both apply.
    """
    exact=wp5_c2_compiled_compare(np,reference,candidate,ids)
    rules={}
    def add(prefix,names,atol,rtol,l2):
        for name in names.split():
            rules[prefix+name]=(atol,rtol,l2)
    add("['data'].","qpos xpos xquat xipos xanchor geom_xpos site_xpos subtree_com",1e-6,0.,1e-5)
    add("['data'].","xmat ximat xaxis geom_xmat site_xmat",2e-6,0.,1e-5)
    add("['data'].","contact.dist efc_pos",2e-7,0.,1e-5)
    add("['data'].","contact.pos",1e-6,0.,1e-5)
    add("['data'].","contact.frame",3e-6,0.,1e-5)
    add("['data'].","cdof cinert crb qM qLD cvel cdof_dot efc_J",5e-6,1e-5,1e-5)
    add("['data'].","qacc qacc_smooth qacc_warmstart cacc",2e-4,1e-4,1e-5)
    add("['data'].","qfrc_bias qfrc_smooth qfrc_constraint cfrc_int cfrc_ext efc_force sensordata",5e-5,1e-4,1e-4)
    add("['data'].","efc_D efc_aref",3e-4,3e-4,1e-4)
    def exit_rules(names,atol,rtol,l2):
        for name in names.split():rules["['exit']['"+name+"']"]=(atol,rtol,l2)
    exit_rules("qacc initial_qacc Jaref Ma",2e-4,1e-4,1e-5)
    exit_rules("qfrc_constraint efc_force",5e-5,1e-4,1e-4)
    exit_rules("efc_D",3e-4,3e-4,1e-4)
    exit_rules("cost initial_cost prev_cost smooth_cost warm_cost",1e-6,1e-3,1e-3)
    exit_rules("grad",1e-10,0.,1e-10)
    exit_rules("scaled_improvement",1e-7,1e-3,1e-3)
    exit_rules("initial_grad",3e-3,3e-3,1e-3)
    for name in ("direction","grad","points","post_Jaref","post_Ma","post_grad",
                 "result","scaled_gradient","start","trials"):
        rules["['history']['history']['"+name+"']"]=(3e-3,3e-3,1e-3)
    failures=[];accepted=[]
    for row in exact['fields']:
        k=row['path'];x=reference[k][ids];y=candidate[k]
        rule=rules.get(k)
        if rule is None or x.dtype.kind!='f':
            failures.append(dict(path=k,reason='exact_required',lanes=row['lanes']));continue
        if k=="['data'].qpos":
            need(x.ndim==2 and x.shape[1]==36,'WP5 cross-width qpos schema')
            if (x[:,:3].tobytes()!=y[:,:3].tobytes() or x[:,7:].tobytes()!=y[:,7:].tobytes() or
                not all(np.all(np.abs(np.linalg.norm(v[:,3:7].astype(np.float64),axis=1)-1.)<=1e-5) for v in (x,y))):
                failures.append(dict(path=k,reason='nonquaternion_transport',lanes=row['lanes']));continue
        x=x.astype(np.float64);y=y.astype(np.float64)
        atol,rtol,l2=rule
        delta=np.abs(x-y);scale=np.maximum(np.abs(x),np.abs(y))
        bound=atol+rtol*scale
        ratio=np.divide(delta,bound,out=np.zeros_like(delta),where=bound>0)
        norm=lambda v:np.linalg.norm(v.reshape(len(ids),-1),axis=1)
        rel=norm(delta)/np.maximum(1.,np.maximum(norm(x),norm(y)))
        ok=(np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(ratio).all()
            and np.isfinite(rel).all() and np.all(delta<=bound) and np.all(rel<=l2))
        report=dict(path=k,lanes=row['lanes'],max_abs=row['max_abs'],atol=atol,rtol=rtol,l2_limit=l2,
                    max_component_budget_ratio=float(np.max(ratio)),max_scaled_l2=float(np.max(rel)))
        (accepted if ok else failures).append(report)
    # No numerical equivalence admission if the actual solver did not converge.
    for label,v in (('reference',{k:x[ids] for k,x in reference.items()}),('candidate',candidate)):
        flag=v["['exit']['gradient_stop']"];grad=v["['exit']['scaled_gradient']"]
        tol=v["['exit']['tolerance']"];term=v["['history']['termination']"]
        cap=v["['exit']['iteration_cap']"]
        if not (flag.dtype==np.bool_ and cap.dtype==np.bool_ and np.all(flag) and not np.any(cap)
                and np.all(term==1) and np.isfinite(grad).all() and np.isfinite(tol).all()
                and np.all(tol>0) and np.all(grad<tol)):
            failures.append(dict(path=label,reason='strict_solver_convergence'))
    return dict(equivalent=not failures,accepted_differences=accepted,failures=failures)


def wp5_c2_crb_reference(np,cinert,crb,parents,ids):
    """Independent host FP64 replay, one child addition at a time."""
    n=len(parents);width=len(ids)
    need(n==31 and parents[0]==0 and all(type(p) is int and 0<=p<i
         for i,p in enumerate(parents) if i) and
         cinert.shape==crb.shape==(width,n,10) and cinert.dtype==crb.dtype==np.float64 and
         np.isfinite(cinert).all() and np.isfinite(crb).all(),'WP5 C2 ordered CRB replay schema')
    ref=cinert.copy()
    # Separate NumPy implementation, no producer helper or MJX import.
    for child in range(n-1,0,-1):
        ref[:,parents[child],:]=ref[:,parents[child],:]+ref[:,child,:]
    ref[:,0,:]=0.
    unequal=ref.view(np.uint64)!=crb.view(np.uint64)
    return dict(exact=not bool(np.any(unequal)),body_values=int(ref.size),
        mismatched_lanes=[ids[int(i)] for i in np.flatnonzero(np.any(unequal,axis=(1,2)))],
        mismatched_bodies=np.flatnonzero(np.any(unequal,axis=(0,2))).tolist(),
        max_abs=float(np.max(np.abs(ref-crb))))


def wp5_c2_dense_reference(np,leaves,ids):
    """Independent FP64 backward-error check of actual mass/solve outputs.

    This roundoff-scale check is additional, never a replacement for byte
    parity or the frozen R5/physical acceptance tolerances. Full constrained
    force residual is measured separately; its acceptance remains R5's.
    """
    n=35;width=len(ids)
    def field(name,shape):
        a=leaves["['data']."+name]
        need(a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all(),
             'WP5 C2 dense reference schema '+name)
        return a
    m=field('qM',(width,n,n));u=field('qLD',(width,n,n))
    f=field('qfrc_smooth',(width,n));x=field('qacc_smooth',(width,n))
    cf=field('qfrc_constraint',(width,n));acc=field('qacc',(width,n))
    positive=np.all(np.diagonal(u,axis1=-2,axis2=-1)>0,axis=-1)
    symmetric=np.all(m==np.swapaxes(m,-1,-2),axis=(1,2))
    upper=np.all(np.tril(u,-1)==0.,axis=(1,2))
    spd=np.ones(width,dtype=bool)
    for i in range(width):
        try:np.linalg.cholesky(m[i])
        except np.linalg.LinAlgError:spd[i]=False
    def vecnorm(a):return np.max(np.abs(a),axis=-1)
    def matnorm(a):return np.max(np.sum(np.abs(a),axis=-1),axis=-1)
    nm=matnorm(m)
    factor=np.swapaxes(u,-1,-2)@u-m
    smooth=(m@x[...,None])[...,0]-f
    total=(m@acc[...,None])[...,0]-f-cf
    tiny=np.finfo(np.float64).tiny
    d=np.maximum(nm*vecnorm(x)+vecnorm(f),tiny)
    e=np.maximum(nm*vecnorm(acc)+vecnorm(f+cf),tiny)
    fr=matnorm(factor)/np.maximum(nm,tiny)
    sr=vecnorm(smooth)/d
    tr=vecnorm(total)/e
    # Conservative dimension-scaled machine-roundoff bound; no input
    # tolerance, residual clipping, or production solver threshold change.
    limit=64*n*np.finfo(np.float64).eps
    good=positive&symmetric&upper&spd&np.isfinite(fr)&np.isfinite(sr)&np.isfinite(tr)&(fr<=limit)&(sr<=limit)
    need(all(np.isfinite(a).all() for a in (factor,smooth,total,fr,sr,tr,d,e,nm)),
         'WP5 C2 dense reference finite residual')
    return dict(passed=bool(np.all(good)),lane_count=width,
        failed_lanes=[ids[int(i)] for i in np.flatnonzero(~good)],
        minimum_pivot=float(np.min(np.diagonal(u,axis1=-2,axis2=-1))),
        factor_abs_max=float(np.max(np.abs(factor))),factor_relative_max=float(np.max(fr)),
        smooth_abs_max=float(np.max(np.abs(smooth))),smooth_relative_max=float(np.max(sr)),
        constrained_abs_max=float(np.max(np.abs(total))),constrained_relative_max=float(np.max(tr)),
        roundoff_bound=float(limit))


def wp5_c2_newton_reference(np,leaves,ids):
    """Independent reconstruction from authenticated iteration-start leaves.

    No producer Gram/factor/solve helper or device dispatch. Verify all
    attempted directions, not unused zero-filled history or only lane59.
    """
    w=len(ids)
    def field(prefix,name,shape,dtype):
        a=leaves[prefix+name]
        need(a.shape==shape and a.dtype==dtype and np.isfinite(a).all(),
             'WP5 Newton reference schema '+name)
        return a
    data=lambda k,shape:field("['data'].",k,shape,np.float64)
    hist=lambda k,shape,dtype:field("['history']['history']", "['"+k+"']",shape,dtype)
    meta=lambda k,dtype:field("['metadata']", "['"+k+"']",(w,),dtype)
    mass=data('qM',(w,35,35));jac=data('efc_J',(w,96,35))
    coeff=data('efc_D',(w,96));fl=data('efc_frictionloss',(w,96))
    aref=data('efc_aref',(w,96))
    start=hist('start',(w,12,35),np.float64);grad=hist('grad',(w,12,35),np.float64)
    direction=hist('direction',(w,12,35),np.float64)
    status=hist('status',(w,12),np.int32)
    attempts=field("['history']", "['attempts']",(w,),np.int32)
    ne=meta('ne',np.int32);nf=meta('nf',np.int32);cone=meta('cone',np.int32)
    friction=meta('friction_enabled',np.bool_)
    need(np.all(coeff>=0) and np.all(fl>=0) and np.all(cone==0) and
         np.all(ne>=0) and np.all(nf>=0) and np.all(ne+nf<=96) and
         np.all((attempts>=0)&(attempts<=12)) and
         np.array_equal(status!=0,np.arange(12)[None,:]<attempts[:,None]),
         'WP5 Newton reference history scope')
    limit=64*(96+35)*np.finfo(np.float64).eps
    bad=set();maxabs=maxrel=0.;minpivot=None;maxslope=None;count=0
    for i in range(w):
        j=jac[i];d=coeff[i];f=fl[i]
        for k in range(int(attempts[i])):
            x=j@start[i,k]-aref[i]
            active=x<0;active[:int(ne[i]+nf[i])]=True
            if friction[i]:
                rf=f/(d+(d==0)*1e-15)
                active&=~((f>0)&((x<=-rf)|(x>=rf)))
            h=mass[i]+(j.T*d*active)@j
            g,p=grad[i,k],direction[i,k]
            residual=h@p+g
            den=np.linalg.norm(h,np.inf)*np.linalg.norm(p,np.inf)+np.linalg.norm(g,np.inf)
            rel=float(np.linalg.norm(residual,np.inf)/max(den,np.finfo(np.float64).tiny))
            ab=float(np.linalg.norm(residual,np.inf));slope=float(g@p)
            need(np.isfinite(h).all() and np.isfinite([den,rel,ab,slope]).all(),
                 'WP5 Newton reference nonfinite')
            try:
                pivot=float(np.min(np.diag(np.linalg.cholesky(h))))
                minpivot=pivot if minpivot is None else min(minpivot,pivot)
            except np.linalg.LinAlgError:
                bad.add(ids[i])
            if rel>limit or not slope<0:bad.add(ids[i])
            maxabs=max(maxabs,ab);maxrel=max(maxrel,rel)
            maxslope=slope if maxslope is None else max(maxslope,slope)
            count+=1
    return dict(passed=not bad,lane_count=w,directions=count,failed_lanes=sorted(bad),
                direction_abs_max=maxabs,direction_relative_max=maxrel,
                minimum_hessian_pivot=minpivot,maximum_direction_slope=maxslope,
                roundoff_bound=float(limit))


def read_wp5_c2_compiled_repro(slot,plan,digest):
    """Cold exact reader of the physical-only compilation diagnostic.
    BEGIN without durable END remains unknown completion. Historical controls
    are never re-executed or accepted by this reader.
    """
    import json
    from pathlib import Path
    from .lf1_p1_chain import read_packet,read_wp5_packet
    from .lf1_p1_transaction import _stop_log_bytes
    from .fullstate import decode_leaf_packet
    from .lf1_r4_diagnostic_binding import canon
    slot=Path(slot);out=slot/'compiled_repro'
    widths=plan['compiled_repro_widths'];order=plan['compiled_repro_lane_order']
    cap=plan['compiled_repro_packet_cap']
    need(widths==[64,16,8,4,2,1] and len(order)==16 and len(set(order))==16 and
         all(type(x) is int and 0<=x<64 for x in order) and cap==32<<20,
         'WP5 C2 compiled diagnostic contract')
    if not out.exists():
        return dict(complete=False,exact=False,completed_lane_forwards=0,pending=[],
                    pending_reserved_lane_forwards=0,solver_attempts=0,positive_trials=0,rows=[])
    need(out.is_dir() and out.resolve()==out,'WP5 C2 compiled diagnostic path')
    def load(name):
        raw=_stop_log_bytes(out/name);v=json.loads(raw)
        need(raw==canon(v),'WP5 C2 compiled canonical receipt')
        return v
    rows=[];pending=[];total=attempts=trials=reserved=0
    crb_parents=plan.get('crb_parents');crb_checks=[]
    dense_rule=plan.get('dense_factor_reference');dense_checks=[]
    newton_rule=plan.get('newton_direction_reference');newton_checks=[]
    need(newton_rule is None or newton_rule=='FP64_NEWTON_DIRECTION_BACKWARD_ERROR_V1','WP5 Newton reference scope')
    need(dense_rule is None or dense_rule=='FP64_DENSE_BACKWARD_ERROR_V1','WP5 C2 dense reference scope')
    rule=plan.get('cross_width_rule')
    need(rule is None or (rule=='LF1_CROSS_WIDTH_EQUIVALENCE_V1' and
         plan.get('schema')=='LF1_WP5_C2_SCAN_RETAINED_PHYSICAL_ONCE'),
         'WP5 cross-width admission rule scope')
    equivalent_ok=True
    base_input=base_result=None;full_header=None;repeat_ok=True;cross_ok=True
    closed_prefix=False
    # Inputs are compared against the exact immutable retained prestate
    # (only ctrl is replaced by the stored proposal target).
    from .lf1_r4_candidate import WP5_C2_SCAN_PHYSICAL_SCOPE
    if plan.get('schema')==WP5_C2_SCAN_PHYSICAL_SCOPE:
        old=Path(plan['retained_source']);pin=plan['retained_source_pin']
    else:
        old=Path(plan['prior_stop_slot'])/'shard_000'/'physical_pre_00.leaf'
        pin=dict(bytes=1622181,sha256='967ea5c7605322163f5ceef2ae4b6ce885a117b3188fb9fe2131baf47600281d')
    _,prior=decode_leaf_packet(np,read_wp5_packet(old,pin,268435456))
    wanted={k:v for k,v in prior.items() if k.startswith("['state']")}
    wanted["['state'].ctrl"]=prior["['proposal']['applied']"]
    expected_names=set()
    for width in widths:
        ids=list(range(64)) if width==64 else sorted(order[:width])
        input_name='input_%02d.leaf'%width
        first=None;first_header=None;input_receipt=None;completed=0
        for rep in range(2):
            stem='w%02d_r%d'%(width,rep)
            begin=stem+'.begin.json';end=stem+'.end.json';output=stem+'.leaf'
            if not (out/begin).exists():
                need(not (out/end).exists() and not (out/output).exists(),'WP5 C2 orphan diagnostic output')
                closed_prefix=True;continue
            need(not closed_prefix,'WP5 C2 diagnostic dispatch after incomplete prefix')
            expected_names.update((begin,input_name))
            br=load(begin)
            need(set(br)=={'plan_sha256','width','repeat','lane_ids','input'} and
                 br['plan_sha256']==digest and br['width']==width and br['repeat']==rep and
                 br['lane_ids']==ids,'WP5 C2 diagnostic BEGIN identity')
            if input_receipt is None:
                input_receipt=br['input']
                _,actual=decode_leaf_packet(np,read_packet(out/input_name,input_receipt,cap))
                check=wp5_c2_compiled_compare(np,wanted,actual,ids)
                need(check['exact'],'WP5 C2 compiled diagnostic input drift')
                if width==64:base_input=actual
                else:need(base_input is not None and wp5_c2_compiled_compare(np,base_input,actual,ids)['exact'],
                          'WP5 C2 compiled cross-width input mismatch')
            else:need(input_receipt==br['input'],'WP5 C2 repeat input identity')
            if not (out/end).exists():
                if (out/output).exists():expected_names.add(output)
                pending.append(stem);reserved+=width;closed_prefix=True;continue
            expected_names.update((end,output))
            er=load(end)
            need(set(er)=={'begin','output','profile','attempts','positive_trials'} and er['begin']==br,
                 'WP5 C2 diagnostic END identity')
            h,a=decode_leaf_packet(np,read_packet(out/output,er['output'],cap))
            if crb_parents is not None:
                check=wp5_c2_crb_reference(np,a["['data'].cinert"],a["['data'].crb"],crb_parents,ids)
                crb_checks.append(dict(width=width,repeat=rep,**check))
            if dense_rule is not None:
                check=wp5_c2_dense_reference(np,a,ids)
                dense_checks.append(dict(width=width,repeat=rep,**check))
            if newton_rule is not None:
                check=wp5_c2_newton_reference(np,a,ids)
                newton_checks.append(dict(width=width,repeat=rep,**check))
            p=er['profile']
            need(set(p)=={'width','cache_hit','lower_ns','compile_ns','execute_ns'} and
                 p['width']==width and p['cache_hit'] is (rep==1) and
                 all(type(p[k]) is int and p[k]>=0 for k in ('lower_ns','compile_ns','execute_ns')) and
                 p['execute_ns']>0 and (p['lower_ns']==p['compile_ns']==0 if rep else
                 p['lower_ns']>0 and p['compile_ns']>0),'WP5 C2 compiled diagnostic executable timing')
            # Actual canonical solver counts are in the output, not only log.
            na=int(np.sum(a["['history']['attempts']"]))
            nt=int(np.sum(a["['history']['history']['count']"]))
            need(er['attempts']==na and er['positive_trials']==nt and
                 0<=na<=12*width and 0<=nt<=6*na,'WP5 C2 compiled diagnostic solver accounting')
            total+=width;attempts+=na;trials+=nt;completed+=1
            if rep==0:first=a;first_header=h
            else:
                need(first is not None and first_header['structure_sha256']==h['structure_sha256'],
                     'WP5 C2 compiled repeat order')
                # For same-width reference, compare directly with every lane.
                diffs=[]
                need(set(first)==set(a),'WP5 C2 repeat leaf inventory')
                for k in sorted(first):
                    x,y=first[k],a[k]
                    need(x.shape==y.shape and x.dtype==y.dtype and x.shape[0]==width,
                         'WP5 C2 repeat leaf schema')
                    bad=[ids[i] for i in range(width) if x[i].tobytes()!=y[i].tobytes()]
                    if bad:
                        delta=np.abs(x.astype(np.float64)-y.astype(np.float64))
                        diffs.append(dict(path=k,lanes=bad,max_abs=float(np.max(delta)) if delta.size else 0.))
                repeat_ok=repeat_ok and not diffs
                if width==64:base_result=first;full_header=first_header
                cross=None
                # Do not assert cross-width parity before both executions
                # of this width and the full-width reference are identical.
                if repeat_ok and width!=64:
                    need(base_result is not None and full_header['structure_sha256']==h['structure_sha256'],
                         'WP5 C2 compiled cross-width reference identity')
                    cross=wp5_c2_compiled_compare(np,base_result,first,ids)
                    cross_ok=cross_ok and cross['exact']
                    if rule is not None:
                        cross['numerical_equivalence']=wp5_c2_cross_width_equivalence(np,base_result,first,ids)
                        equivalent_ok=equivalent_ok and cross['numerical_equivalence']['equivalent']
                rows.append(dict(width=width,lane_ids=ids,repeat_exact=not diffs,
                    repeat_fields=diffs,cross_width=cross,first_profile=None,repeat_profile=p))
            del a
        if completed==2:rows[-1]['first_profile']=load('w%02d_r0.end.json'%width)['profile']
        del first
    names={p.name for p in out.iterdir()}
    # A power loss between input and BEGIN can leave an orphan input; it
    # is preserved as incomplete, never mistaken for a successful probe.
    orphan=sorted(names-expected_names)
    complete=(len(rows)==len(widths) and not pending and not orphan)
    need(total+reserved<=plan['max_repro_lane_forwards'] and
         attempts+12*reserved<=plan['max_repro_solver_attempts'] and
         trials+72*reserved<=plan['max_repro_positive_trials'],'WP5 C2 compiled diagnostic budget')
    crb_ok=crb_parents is None or (complete and len(crb_checks)==12 and all(x['exact'] for x in crb_checks))
    dense_ok=dense_rule is None or (complete and len(dense_checks)==12 and all(x['passed'] for x in dense_checks))
    newton_ok=newton_rule is None or (complete and len(newton_checks)==12 and all(x['passed'] for x in newton_checks) and sum(x['directions'] for x in newton_checks)==attempts and attempts>0)
    return dict(complete=complete,exact=complete and repeat_ok and cross_ok and crb_ok and dense_ok and newton_ok,
        **(dict(cross_width_rule=rule,cross_width_equivalent=complete and repeat_ok and equivalent_ok,
                admission_pass=complete and repeat_ok and equivalent_ok and crb_ok and dense_ok and newton_ok)
           if rule is not None else {}),
        **(dict(newton_direction_pass=newton_ok,newton_direction_checks=newton_checks) if newton_rule is not None else {}),
        **(dict(dense_factor_pass=dense_ok,dense_factor_checks=dense_checks) if dense_rule is not None else {}),
        **(dict(ordered_crb_exact=crb_ok,ordered_crb_checks=crb_checks) if crb_parents is not None else {}),
        same_executable_exact=complete and repeat_ok,
        cross_width_exact=complete and repeat_ok and cross_ok,
        completed_lane_forwards=total,solver_attempts=attempts,positive_trials=trials,
        pending=pending,pending_reserved_lane_forwards=reserved,orphan=orphan,rows=rows,diagnostic_integrations=0,
        retained_training_rows=0)


def read_wp5_scan_retained(root,slot,plan,plan_sha256,limits,metadata):
    """Cold independent readback of the one-control native Scan–C2 diagnostic."""
    from pathlib import Path
    from .model_binding import compile_flat_model
    from .lf1_r4_candidate import SCHEMA,WP5_C2_SCAN_PHYSICAL_SCOPE,wp5_cpu_geometry
    from .lf1_r4_diagnostic_binding import _historical_inputs,canon,sha
    from .lf1_p1_chain import read_wp5_packet
    from .lf1_p1_transaction import _stop_log_bytes
    from .native_qualification import exact_json
    from .fullstate import decode_leaf_packet
    slot=Path(slot); shard=slot/'shard_000'; cap=plan['packet_cap']
    need(plan['schema']==WP5_C2_SCAN_PHYSICAL_SCOPE and plan['fresh_batches']==0 and
         sha(canon(plan))==plan_sha256 and slot.name=='lf1_wp5_once_'+plan_sha256,
         'WP5 scan independent plan identity')
    ops=read_wp2_operations(shard/'control_00.operations',plan_sha256,0,
         full_control=True,wp5_lanes=WP5_SHARD,c2_held=True,scan_held=True)
    point_blocks=[s for s in ops['scan_segments'] if s['blocking'] is not None and
        s['rows'][s['blocking'][0]]==[0,0,0,0,7]]
    need(not point_blocks or plan.get('scan_point_rule')=='HOST_POINT_RECHECK_V1',
         'WP5 scan cold point fallback authority')
    receipts={p.name.removesuffix('.receipt'):exact_json(_stop_log_bytes(p))
              for p in shard.iterdir() if p.name.endswith('.leaf.receipt')}
    def packet(name):return read_wp5_packet(shard/name,receipts[name],cap)
    pre=packet('physical_pre_00.leaf')
    need(sha(pre)==plan['retained_logical_sha256'],'WP5 scan cold source/record identity')
    _,leaves=decode_leaf_packet(np,pre)
    fields=('qpos','qvel','qacc_warmstart')
    start={k:leaves["['state']."+k] for k in fields}
    proposal={k[len("['proposal']['"):-2]:v for k,v in leaves.items() if k.startswith("['proposal']['")}
    dynamic=dict(start=start,action=leaves["['action']"],requested=leaves["['requested']"],
                 proposal=dict(proposal,schema=SCHEMA,reachability_certified=False,runtime_authorized=False))
    inputs=_historical_inputs(Path(root),plan['r15_archive'],crb_binding=True)
    # Historical evidence is repository-relative; XML/mesh assets are not.
    # Inventory explicitly requires that no native package is imported yet.
    from .source_projection import prepare_native_source
    prepared=prepare_native_source()
    import mujoco
    geometry=wp5_cpu_geometry(mujoco,np,compile_flat_model(mujoco,prepared['asset_root']),
                              inputs['model']['reset_geometry']['collision_pose'])
    review=reconcile_wp2_packet(packet('physical_packet_00.leaf'),ops,inputs,limits,metadata,0,
        full_control=True,wp4_dynamic=dynamic,wp5_batch=True,search_rule=plan['search_rule'],
        c2_held=True,segment_context=(shard,0,receipts),geometry_reference=geometry,coupled_projection=True)
    return dict(physical_review=review,operations=ops,root_receipt=receipts['physical_packet_00.leaf'],
                review_sha256=sha(canon({k:v for k,v in review.items() if k!='c2_streaming'})),
                retained_training_rows=0,resource_qualified=False,
                runtime_authorized=False)


def read_wp5_stop(slot,plan_sha256,*,c2_held=False,scan_held=False,pilot_native=False):
    """Cold post-exit accounting even if the worker never wrote a STOP file.

    Count durable END events only. A torn journal or missing operation
    inventory cannot release any budget. No solver acceptance is inferred.
    """
    import json,os,re,stat
    from pathlib import Path
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_candidate import wp5_contract
    from .lf1_r4_diagnostic_binding import canon,sha
    from .lf1_p0 import digest
    slot=Path(slot)
    need(digest(plan_sha256) and slot.name=='lf1_wp5_once_'+plan_sha256 and
         slot.resolve()==slot and slot.is_dir(),'WP5 STOP namespace')
    need(type(c2_held) is bool,'WP5 STOP correction scope')
    plan=wp5_contract()
    correction=wp5_contract(c2_held=True) if c2_held else None
    expected_shards=128;lane_local=False;recovery=None
    if pilot_native:
        from .lf1_r4_candidate import WP5_PILOT_SCOPE
        from .native_qualification import exact_json
        physical=exact_json(_stop_log_bytes(slot/'plan.json'))
        claim=exact_json(_stop_log_bytes(slot/'claim.json'))
        scale_aware_ratio=(physical['schema']=='LF1_WP5_CONTINUE_PRE_SGD_ONCE' and
                           'ratio_rel' in physical['contract']['learner_acceptance'])
        plan=wp5_contract(pilot_native=True,scale_aware_ratio=scale_aware_ratio)
        need(c2_held and scan_held and physical['schema'] in (WP5_PILOT_SCOPE,'LF1_WP5_CONTINUE_PRE_SGD_ONCE') and
             physical['contract']==plan and sha(canon(physical))==plan_sha256 and
             claim['auth']['scope']==WP5_PILOT_SCOPE and claim['auth']['plan_sha256']==plan_sha256,
             'WP5 pilot STOP identity')
        if physical['schema']=='LF1_WP5_CONTINUE_PRE_SGD_ONCE':
            recovery=physical
            need(claim['auth']['original_plan_sha256']==recovery['original_plan_sha256'] and
                 recovery['recovered_training_rows']==plan['controls'] and
                 all(recovery[k]==0 for k in ('new_collection_controls','new_reset_lanes','new_policy_draws',
                                              'new_lane_forwards','new_lane_integrations')),
                 'WP5 recovery STOP lineage')
        lane_local=recovery is not None or physical.get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1'
        need('lane_local_rule' not in physical or lane_local,'WP5 pilot STOP lane-local rule')
        expected_shards=0 if recovery is not None else plan['lanes']//plan['shard_lanes']
        correction=dict(correction,worst_case_lane_forwards=plan['max_lane_forwards'],
            worst_case_solver_attempts=plan['max_solver_attempts'],
            worst_case_positive_trials=plan['max_positive_trials'],
            max_extra_lane_forwards=plan['max_extra_lane_forwards'])
    elif scan_held:
        from .lf1_r4_candidate import WP5_C2_SCAN_PHYSICAL_SCOPE
        from .native_qualification import exact_json
        claim=exact_json(_stop_log_bytes(slot/'claim.json'))
        physical=claim['plan']
        need(c2_held and sha(canon(physical))==plan_sha256 and
             physical['schema']==claim['approval']==WP5_C2_SCAN_PHYSICAL_SCOPE and
             physical['retained_batches']==1 and physical['fresh_batches']==0 and
             physical['shard_lanes']==WP5_SHARD and
             all(physical[k]==0 for k in ('optimizer_updates','backward_attempts','max_reset_lanes',
                                         'max_reset_batches','retained_training_rows','committed_training_transitions')) and
             all(physical[k] is False for k in ('runtime_authorized','training_authorized','production_authorized','retry_allowed')),
             'WP5 scan STOP exact physical claim')
        expected_shards=1
        plan=dict(plan,updates=0,controls=WP5_SHARD,lane_integrations=physical['max_lane_integrations'],
            shard_bytes=physical['shard_bytes'],attempt_bytes=physical['attempt_bytes'],
            auxiliary_bytes=physical['attempt_bytes']-physical['shard_bytes'],reserve_bytes=physical['reserve_bytes'],
            packet_cap=physical['packet_cap'])
        correction=dict(correction,worst_case_lane_forwards=physical['max_lane_forwards'],
            worst_case_solver_attempts=physical['max_solver_attempts'],
            worst_case_positive_trials=physical['max_positive_trials'],
            max_extra_lane_forwards=physical['correction_cap'])
    device=slot.stat().st_dev
    counts=dict.fromkeys(('lane_forwards','lane_integrations','solver_attempts','positive_trials'),0)
    completed_corrections=pending_corrections=0
    completed_controls=partial_terminals=0
    allocated=serialized=auxiliary=auxiliary_serialized=files=directories=journals=0
    shard_serialized={}
    issues=[];pending=[];shards={};missing_pairs=0
    def fail(exc):raise exc
    for root,dirs,names in os.walk(slot,onerror=fail,followlinks=False):
        path=Path(root)
        rel=path.relative_to(slot)
        part=rel.parts[0] if rel.parts else ''
        shard=part.startswith('shard_')
        if shard:
            need(re.fullmatch(r'shard_[0-9]{3}',part) and int(part[6:])<expected_shards and
                 len(rel.parts)<=2,'WP5 STOP shard path')
        for obj in [path]+[path/name for name in names]:
            st=obj.lstat()
            need(st.st_dev==device and (stat.S_ISDIR(st.st_mode) or
                 (stat.S_ISREG(st.st_mode) and st.st_nlink==1)),'WP5 STOP file identity')
            amount=st.st_blocks*512
            allocated+=amount
            if shard:shards[part]=shards.get(part,0)+amount
            else:auxiliary+=amount
            if stat.S_ISDIR(st.st_mode):directories+=1
            else:
                serialized+=st.st_size;files+=1
                if shard:shard_serialized[part]=shard_serialized.get(part,0)+st.st_size
                else:auxiliary_serialized+=st.st_size
        need(all(not (path/d).is_symlink() for d in dirs),'WP5 STOP linked directory')
        if not shard:continue
        if len(rel.parts)==1:
            items=set(names)
            for name in names:
                if name.endswith('.leaf') and name+'.receipt' not in items:missing_pairs+=1
                elif name.endswith('.receipt') and name[:-8] not in items:missing_pairs+=1
                segment=re.fullmatch(r'c2_group_([0-9]{2})_([0-9]{2})\.leaf',name)
                if segment and (not c2_held or 'physical_packet_%s.leaf'%segment[1] not in items):
                    issues.append(str(rel/name))
            if c2_held:
                from .lf1_p1_chain import read_wp5_packet
                # Cold STOP: even a completed root cannot make missing or
                # altered group evidence disappear from the issue inventory.
                for name in sorted(items):
                    match=re.fullmatch(r'physical_packet_([0-9]{2})\.leaf',name)
                    if match is None:continue
                    tick=int(match[1]);stem='c2_group_%02d_'%tick
                    try:
                        receipts={}
                        for leaf in [name]+sorted(x for x in items if x.startswith(stem) and x.endswith('.leaf')):
                            side=path/(leaf+'.receipt')
                            need(0<side.stat().st_size<=4096,'WP5 C2 STOP sidecar cap')
                            raw=_stop_log_bytes(side);rr=json.loads(raw)
                            need(raw==canon(rr),'WP5 C2 STOP canonical receipt')
                            receipts[leaf]=rr
                        wp5_c2_segment_leaves(read_wp5_packet(path/name,receipts[name],plan['packet_cap']),
                            (path,tick,receipts),verify_only=True)
                    except (ValueError,KeyError,TypeError,OSError,OverflowError,RecursionError):
                        issues.append(str(rel/name))
            for name in items:
                match=re.fullmatch(r'(physical|reset)_pre_([0-9]{2})\.leaf',name)
                if match:
                    op='reset' if match[1]=='reset' else 'control'
                    if op+'_'+match[2]+'.operations' not in dirs:issues.append(str(rel/name))
            continue
        match=re.fullmatch(r'(control|reset)_([0-9]{2})\.operations',path.name)
        need(match is not None and not dirs,'WP5 STOP journal namespace')
        reset=match[1]=='reset';index=int(match[2])
        need(not scan_held or pilot_native or (not reset and index==0),'WP5 scan STOP exact journal scope')
        try:
            if 'events.jsonl' in names:
                raw=_stop_log_bytes(path/'events.jsonl')
                need(0<len(raw)<=(2 if reset else 142 if lane_local else 122 if c2_held else 42)*4096,'WP5 STOP journal size')
                first=json.loads(raw.split(b'\n',1)[0])
            else:
                need(scan_held and c2_held and not reset and 'scan_00.begin' in names,'WP5 STOP compact journal')
                first=json.loads(_stop_log_bytes(path/'scan_00.begin'))
            lanes=first['lanes']
            need((reset and index<=32 or not reset and index<32) and
                 (reset and index>0 or lanes==WP5_SHARD),'WP5 STOP batch width')
            ops=read_wp2_operations(path,plan_sha256,index,horizon=0 if reset else 10,
                 full_control=not reset,wp5_lanes=lanes,wp5_reset=reset,
                 **(dict(c2_held=True,scan_held=scan_held,lane_local=lane_local) if c2_held and not reset else {}))
            journals+=1
            for k in counts:counts[k]+=ops[k]
            if c2_held and not reset:
                first_forwards=len(ops['forwards_per_step'])+int(ops['open_step_forwards']>0)
                completed_corrections+=(ops['correction_lane_forwards'] if lane_local else
                                        ops['lane_forwards']-lanes*first_forwards)
                if lane_local and ops['operation_sequence_complete']:
                    completed_controls+=lanes
                    partial_terminals+=sum(n<10 for n in ops['accepted_substeps'])
                if ops['pending'] is not None and ops['pending']['kind']=='forward' and ops['open_step_forwards']>0:
                    pending_corrections+=ops['pending']['lanes']
            if ops['pending'] is not None:pending.append(dict(path=str(rel),**ops['pending']))
            phase='reset' if reset else 'physical'
            for suffix in ('pre','packet'):
                leaf=path.parent/('%s_%s_%02d.leaf'%(phase,suffix,index))
                if not leaf.is_file():issues.append(str(leaf.relative_to(slot)))
        except (ValueError,KeyError,TypeError,OSError,OverflowError,RecursionError):
            issues.append(str(rel))
    # Read only a canonical, hash-linked training prefix. An interrupted
    # backward or Adam call never counts as a completed optimizer update.
    from .lf1_p1_transaction import decode_operations
    from .lf1_p0 import PILOT_JOURNALS,replay
    training=None
    if scan_held and not pilot_native and any((slot/n).exists() for n in ('journal.jsonl','optimizer_00','rollout_00')):
        issues.append('training artifact outside retained physical scope')
    elif (slot/'journal.jsonl').exists():
        try:
            events=decode_operations(_stop_log_bytes(slot/'journal.jsonl'))
            need(events and len(events)<=4+2*plan['updates'],'WP5 STOP one-rollout journal')
            header=events[0]['event']['value']
            need(header['block']==1 and header['contract']==plan_sha256 and
                 pilot_native==(header.get('schema') in PILOT_JOURNALS) and
                 (recovery is not None)==(header.get('schema')==PILOT_JOURNALS[1]),'WP5 STOP plan drift')
            if recovery is not None:
                need(header['lineage']==recovery['original_plan_sha256'] and
                     header['initial']==recovery['original_boundary']['sha256'],'WP5 recovery STOP header')
            status=replay(header,events)
            need(status['charged_control_cap']<=plan['controls'] and
                 status['attempted_updates']<=plan['updates'],'WP5 STOP one-rollout caps')
            training=status
            if status['completed_collection_controls']:
                if (completed_controls!=plan['controls'] if lane_local else
                        counts['lane_integrations']!=plan['lane_integrations']):
                    issues.append('physical/collection mismatch')
        except (ValueError,KeyError,TypeError,OSError,OverflowError,RecursionError):
            issues.append('journal.jsonl')
    elif (slot/'optimizer_00').exists() or (slot/'rollout_00').exists():
        issues.append('journal.jsonl')
    marker=slot/'wp5_stop.json'
    identity=None
    if marker.exists():
        raw=_stop_log_bytes(marker)
        message=json.loads(raw)
        need(len(raw)<=4096 and raw==canon(message) and message['plan_sha256']==plan_sha256 and
             message['schema']=='LF1_WP5_STOP_1' and all(message[k] is False for k in
             ('committed','runtime_authorized','retry_allowed')),'WP5 STOP receipt')
        identity=sha(raw)
    ceilings=dict(lane_forwards=correction['worst_case_lane_forwards'] if c2_held else plan['max_lane_forwards'],
                  lane_integrations=plan['lane_integrations'],
                  solver_attempts=correction['worst_case_solver_attempts'] if c2_held else plan['max_solver_attempts'],
                  positive_trials=correction['worst_case_positive_trials'] if c2_held else plan['max_positive_trials'])
    v=os.statvfs(slot)
    return dict(schema='LF1_WP5_STOP_REVIEW_1',plan_sha256=plan_sha256,marker_sha256=identity,
        recorded_complete_counts=counts,charged_caps=ceilings,journals=journals,
        **(dict(c2_completed_correction_lane_forwards=completed_corrections,
                c2_pending_correction_lane_forwards=pending_corrections,
                c2_full_correction_cap=correction['max_extra_lane_forwards']) if c2_held else {}),
        **(dict(lane_local=True,completed_physical_controls=completed_controls,
                partial_terminal_count=partial_terminals) if lane_local else {}),
        **(dict(recovered_physical_accounting=recovery['physical_accounting'],
                recovered_training_rows=recovery['recovered_training_rows']) if recovery is not None else {}),
        training_prefix=training,charged_optimizer_cap=plan['updates'],committed_optimizer_updates=0,
        missing_shards=expected_shards-len(shards),incomplete_pairs=missing_pairs,
        pending=pending,issues=sorted(issues),allocated_bytes=allocated,serialized_bytes=serialized,
        auxiliary_bytes=auxiliary,auxiliary_serialized_bytes=auxiliary_serialized,files=files,directories=directories,
        within_limits=all(counts[k]<=ceilings[k] for k in counts) and
            (not c2_held or 0<=completed_corrections+pending_corrections<=correction['max_extra_lane_forwards']) and
            max(shards.values(),default=0)<=plan['shard_bytes'] and
            max(shard_serialized.values(),default=0)<=plan['shard_bytes'] and
            max(auxiliary,auxiliary_serialized)<=plan['auxiliary_bytes']
            and max(allocated,serialized)<=plan['attempt_bytes'] and v.f_bavail*v.f_frsize>=plan['reserve_bytes'],
        actual_completion_known=False,resource_qualified=False,scientific_acceptance=False,
        runtime_authorized=False,retry_allowed=False,committed=False)


def wp5_reference_recovery(raw,mass,trace):
    """Selective *offline* recovery of a verified exhausted same-solve.

    Reuse the independent frozen convex problem and existing Newton reference.
    Candidate acceleration is not a native warmstart, new physical state,
    accepted solution or dispatch authority. No other lane is evaluated.
    """
    from .lf1_r4_diagnostic_binding import sha
    c=raw['history'];ex=raw['exit'];h=c['history']
    need(int(c['termination'])==2 and int(c['status'])==1 and int(c['attempts'])==12 and
         np.all(h['status']==1),'WP5 reference recovery exhaustion only')
    tol=float(ex['tolerance'])
    scale=float(np.float32(ex['meaninertia'].item())*np.float32(35))
    need(np.isfinite([tol,scale]).all() and tol>0 and scale>0 and
         float(ex['scaled_gradient'])>=tol,'WP5 recovery frozen scale')
    p=reference_problem(mass,trace,ex,raw['metadata'],research_wide=True)
    history=[]
    for k in range(12):
        pre=reference_eval(p,h['start'][k]);post=reference_eval(p,h['result'][k])
        g,di=h['grad'][k],h['direction'][k]
        residual=pre['hessian']@di+g
        den=np.linalg.norm(pre['hessian'],np.inf)*np.linalg.norm(di,np.inf)+np.linalg.norm(g,np.inf)
        count=int(h['count'][k])
        need(1<=count<=6,'WP5 recovery recorded line search')
        history.append(dict(attempt=k+1,scaled_gradient_before=float(np.linalg.norm(pre['gradient']))/scale,
            scaled_gradient_after=float(np.linalg.norm(post['gradient']))/scale,
            active_changes=int(np.count_nonzero(pre['active']!=post['active'])),
            newton_relative_residual=float(np.linalg.norm(residual,np.inf)/max(den,np.finfo(np.float64).tiny)),
            directional_slope=float(g@di),accepted_alpha=float(h['points'][k,count-1,0]),
            objective_delta=reference_objective_delta(p,h['start'][k],h['result'][k])))
    candidates=[]
    for label,start in (('LAST_FAILED_ACCELERATION',trace['qacc']),('ORIGINAL_INITIAL_ACCELERATION',ex['initial_qacc'])):
        ref=solve_reference(p,start,step_cap=24,trial_cap=24,trace_metrics=True,factored_delta=True)
        a=ref['acceleration'];e=ref['evaluation']
        actual=reference_eval(p,a,returned=dict(efc_force=e['force'],qfrc_constraint=e['constraint_force']))
        grad=float(np.linalg.norm(actual['gradient']))/scale
        balance=float(np.linalg.norm(actual['boundary']['returned_balance']))/scale
        candidates.append(dict(start=label,accepted_steps=ref['accepted_steps'],
            stop_reason=ref['stop_reason'],scaled_gradient=grad,scaled_returned_balance=balance,
            frozen_gradient_screen=grad<tol,frozen_balance_screen=balance<tol,
            acceleration_sha256=sha(a.tobytes()),acceleration=a.tolist(),
            objective_delta_from_failed=reference_objective_delta(p,trace['qacc'],a),
            line_search_points=ref['line_search_points'],trajectory=ref['trajectory']))
    return dict(schema='LF1_SELECTIVE_REFERENCE_RECOVERY_1',tolerance=tol,scale=scale,
        native_history=history,candidates=candidates,
        native_recovery_verified=False,meaninertia_model_identity_verified=False,
        reference_only=True,new_forward_calls=0,new_integrations=0,optimizer_updates=0,
        runtime_authorized=False,scientific_acceptance=False)


def read_wp5_stage1_first_solve_stop(slot,plan_sha256,*,shard=11,recovery_probe=False):
    """Read-only attribution of a retained profile's first-solve stage-1 STOP.

    The source slot remains consumed. No JAX import, reset, forward, Euler,
    optimizer or new acceptance. Reconstruct the failing lane predicates
    from the raw unsigned failure packet and immutable pre-control operands.
    A model mean-inertia comparison is not inferred from the failed solve.
    """
    import json
    from pathlib import Path
    from .lf1_p0 import digest
    from .lf1_p1_chain import read_wp5_packet
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_diagnostic_binding import canon,sha
    from .fullstate import decode_leaf_packet
    slot=Path(slot)
    need(type(recovery_probe) is bool and digest(plan_sha256) and slot.resolve()==slot and
         slot.name=='lf1_wp5_continuation_'+plan_sha256 and
         type(shard) is int and 0<=shard<128,'WP5 stage1 retained scope')
    def read_json(path):
        raw=_stop_log_bytes(path);value=json.loads(raw)
        need(canon(value)==raw,'WP5 stage1 canonical receipt')
        return value
    plan_raw=_stop_log_bytes(slot/'plan.json');plan=json.loads(plan_raw)
    claim=read_json(slot/'claim.json')['auth'];stop=read_json(slot/'stop.json')
    marker=read_json(slot/'physical_00'/'wp5_stop.json')
    need(sha(plan_raw)==plan_sha256 and claim==stop['auth'] and
         claim['plan_sha256']==plan_sha256 and claim['head']==plan['source'] and
         claim.get('hardware_profile') is True and stop['child']['group_quiescent'] is True and
         stop['child']['status']=='STOP' and marker['current']==[shard,0] and
         marker['plan_sha256']==plan_sha256 and marker['committed'] is False,
         'WP5 stage1 consumed STOP identity')
    out=slot/'physical_00'/('shard_%03d'%shard)
    need(out.is_dir() and not out.is_symlink(),'WP5 stage1 retained shard')
    receipts={p.name[:-8]:read_json(p) for p in out.glob('*.leaf.receipt')}
    def packet(name):
        return read_wp5_packet(out/name,receipts[name],plan['contract']['packet_cap'])
    if recovery_probe:
        # Bind the two stored packet identities published by the Owner's
        # successful retained attribution. No other historical slot is admitted.
        need(plan_sha256=='23462c834b365af3876bf0e414beeddb83b3119bdb627113f048b6098f6252ba'
             and shard==11 and receipts['physical_pre_00.leaf']['sha256']=='2c7fb8acb58a8696849500cb7eb40e267497476d4f5698e335bd98f3103f005e'
             and receipts['physical_packet_00.leaf']['sha256']=='8ccee60813e0b5e9e65b87be4ea33bedeed9baf372562b5051bbe766a070a47f',
             'WP5 retained recovery published operand identity')
    ops=read_wp2_operations(out/'control_00.operations',plan_sha256,0,full_control=True,
        wp5_lanes=64,c2_held=True,scan_held=True,lane_local=True)
    need(ops['pending'] is None,'WP5 stage1 incomplete journal')
    record=decode_wp2_packet(packet('physical_packet_00.leaf'),batch=True,wp5_batch=True,
        c2_held=True,segment_context=(out,0,receipts),lane_local=True)
    need(int(record['stage'])==1 and int(record['forwards'])==1 and
         int(record['integrations'])==0 and not record['prefix'],
         'WP5 stage1 first-solve-only scope')
    _,pre=decode_leaf_packet(np,_WP5PacketView(packet('physical_pre_00.leaf')))
    raw={};solver={}
    for key,bits in record['failed'].items():
        path,sep,typestr=key.partition('|');dt=np.dtype(typestr)
        need(sep=='|' and dt.str==typestr and dt.kind in 'biuf' and
             isinstance(bits,np.ndarray) and bits.dtype==(np.dtype('u'+str(dt.itemsize)) if dt.kind=='f' else dt),
             'WP5 stage1 raw failure dtype')
        value=bits.view(dt) if dt.kind=='f' else bits
        if path.startswith("['data']"):
            raw[path[len("['data']"):]]=value
        elif path.startswith("['solver']"):
            node=ast.parse('root'+path,mode='eval').body;keys=[]
            while isinstance(node,ast.Subscript):
                need(isinstance(node.slice,ast.Constant) and type(node.slice.value) is str,
                     'WP5 stage1 solver path')
                keys.append(node.slice.value);node=node.value
            keys.reverse()
            need(isinstance(node,ast.Name) and node.id=='root' and keys[0]=='solver' and len(keys)>=3,
                 'WP5 stage1 solver inventory')
            dst=solver
            for k in keys[1:-1]:dst=dst.setdefault(k,{})
            need(keys[-1] not in dst,'WP5 stage1 duplicate solver field')
            dst[keys[-1]]=value
        else:need(False,'WP5 stage1 unexpected failure field')
    solver.setdefault('metadata',{})
    old={k[len("['state']"):]:v for k,v in pre.items() if k.startswith("['state']")}
    origin='initial_restore_post_-1.leaf' if shard<4 else 'initial_reset_post_-1.leaf'
    carry_raw=packet('pre_00.leaf')
    need(carry_raw==packet(origin),'WP5 stage1 initial carry continuity')
    _,carry=decode_leaf_packet(np,_WP5PacketView(carry_raw))
    incoming={k[len("['state'].data"):]:v for k,v in carry.items()
              if k.startswith("['state'].data")}
    need(len(old)==122 and set(old)==set(incoming) and
         all(v.shape==incoming[k].shape and v.dtype==incoming[k].dtype and
             v.tobytes()==incoming[k].tobytes() for k,v in old.items()),
         'WP5 stage1 full Data initial identity')
    schema_ok=set(old)==set(raw) and all(old[k].shape==v.shape and old[k].dtype==v.dtype
                                        for k,v in raw.items())
    need(all(x.shape[:1]==(64,) for x in raw.values()),'WP5 stage1 failed Data lane axis')
    ex,h=solver['exit'],solver['history']
    need(len(record['c2_attempts'])==1 and len(record['c2_attempts'][0]['attempts'])==1,
         'WP5 stage1 first attempt inventory')
    group=record['c2_attempts'][0];attempt=group['attempts'][0]
    need(int(attempt['source'])==0 and not attempt['observation'] and not attempt['gate'] and
         np.array_equal(attempt['lane_ids'],np.arange(64,dtype=np.int32)) and
         attempt['input_warmstart'].tobytes()==old['.qacc_warmstart'].tobytes(),
         'WP5 stage1 immutable first attempt identity')
    requested=group['point']['applied']
    need(requested.tobytes()==pre["['proposal']['applied']"].tobytes(),
         'WP5 stage1 first target identity')
    binding_raw=_stop_log_bytes(slot/'binding.json')
    need(sha(binding_raw)==plan['binding_sha256'],'WP5 stage1 model binding digest')
    binding=json.loads(binding_raw)
    tolerance=binding['identity']['model_copy']['options']['tolerance']
    scans=[s for s in ops.get('scan_segments',()) if s['blocking']==(0,1)]
    need(len(scans)==1 and scans[0]['start']==0,'WP5 stage1 initial scan disposition')
    anchor=(old['.qpos'],old['.qvel'],old['.qacc_warmstart'],pre["['requested']"])
    need(scans[0]['input_sha256']==sha(b''.join(np.asarray(x).tobytes() for x in anchor)),
         'WP5 stage1 scan input identity')
    codes=scans[0]['lane_codes'][0]
    need(any(c==1 for c in codes),'WP5 stage1 failed scan lanes')
    # The raw packet is retained locally, not included in the outer archive.
    # Bind the externally retained log, but do not claim an external digest
    # of the failed packet where no such digest was published.
    log=_stop_log_bytes(slot/'monitor'/'worker.log')
    need(stop['child']['artifacts']['worker.log']==dict(bytes=len(log),sha256=sha(log)),
         'WP5 stage1 monitored log identity')
    rows=[]
    def pick(tree,i):
        if isinstance(tree,dict):return {k:pick(v,i) for k,v in tree.items()}
        need(isinstance(tree,np.ndarray) and tree.shape[:1]==(64,),'WP5 stage1 solver lane axis')
        return np.asarray(tree[i])
    for i in range(64):
        a,z=old['.qpos'][i],raw['.qpos'][i]
        finite_q=all(np.isfinite(x).all() and abs(float(np.linalg.norm(x[3:7].astype(np.float64)))-1.)<=1e-5
                     for x in (a,z))
        flags=dict(qpos_identity=finite_q and (a.tobytes()==z.tobytes() or read_wp3_normalized_carry(a,z)),
            qvel_identity=old['.qvel'][i].tobytes()==raw['.qvel'][i].tobytes(),
            model_tolerance=bool(ex['tolerance'][i]==tolerance),
            termination=bool(h['termination'][i]==1),status=bool(h['status'][i] in (0,1)),
            gradient_stop=bool(ex['gradient_stop'][i]),
            gradient_finite=bool(np.isfinite(ex['scaled_gradient'][i])),
            gradient_below_tolerance=bool(ex['scaled_gradient'][i]<ex['tolerance'][i]),
            finite_data=all(np.isfinite(v[i]).all() for v in raw.values()),
            warmstart_identity=np.array_equal(raw['.qacc'][i],raw['.qacc_warmstart'][i]),
            control_identity=np.array_equal(raw['.ctrl'][i],requested[i]))
        failures=[k for k,v in flags.items() if not v]
        if codes[i]==1 or failures:
            def number(x):return float(x) if np.isfinite(x) else None
            row=dict(shard_lane=i,logical_lane=shard*64+i,scan_code=codes[i],failed_predicates=failures,
                termination=int(h['termination'][i]),status=int(h['status'][i]),attempts=int(h['attempts'][i]),
                scaled_gradient=number(ex['scaled_gradient'][i]),tolerance=number(ex['tolerance'][i]),
                meaninertia=number(ex['meaninertia'][i]))
            try:
                trace={k:raw['.'+k][i] for k in ('qacc','qacc_smooth','qfrc_smooth','efc_force',
                    'qfrc_constraint','efc_J','efc_aref')}
                result=read_wp2_solve(pick(solver,i),raw['.qM'][i],trace,research_cap=12,
                    research_wide=True,vectorized=True,search_rule=WP5_R5_SEARCH_RULE)
                row['independent_solve_review']={k:result.get(k) for k in ('measurement_valid',
                    'decision_agreement','frozen_gradient_comparison','frozen_returned_balance_comparison',
                    'independent_scaled_gradient','boundary_residual_max')}
                if recovery_probe:
                    need(i==60 and codes[i]==1 and set(failures)=={'termination','gradient_stop','gradient_below_tolerance'}
                         and result['measurement_valid'] and result['decision_agreement']
                         and result['termination']==2 and result['attempts']==12,
                         'WP5 recovery only independently verified iteration exhaustion')
                    row['recovery_probe']=wp5_reference_recovery(pick(solver,i),raw['.qM'][i],trace)
            except (ValueError,KeyError,TypeError,FloatingPointError,OverflowError) as exc:
                row['independent_reader_error']=type(exc).__name__+': '+str(exc)[:1024]
            rows.append(row)
    if recovery_probe:
        need([i for i,c in enumerate(codes) if c==1]==[60] and len(rows)==1 and
             'recovery_probe' in rows[0],'WP5 recovery exact lane and successful reference measurement')
    return dict(schema='LF1_STAGE1_FIRST_SOLVE_ATTRIBUTION_1',plan_sha256=plan_sha256,
        source=plan['source'],shard=shard,control=0,substep=0,stage=1,
        failed_scan_lanes=[i for i,c in enumerate(codes) if c==1],data_schema_ok=schema_ok,
        rows=rows,meaninertia_model_identity_verified=False,
        raw_packet_external_digest_verified=False,published_retained_receipts_verified=recovery_probe,
        physical_pre_sha256=receipts['physical_pre_00.leaf']['sha256'],
        physical_packet_sha256=receipts['physical_packet_00.leaf']['sha256'],
        new_forward_calls=0,new_integrations=0,optimizer_updates=0,
        runtime_authorized=False,retry_allowed=False)


def benchmark_wp5_retained_gates(slot,plan_sha256,*,shards=(1,2,3,4,5,6,7,8,9,10)):
    """Matched original scalar vs vector gate replay on retained control 0.

    No model execution. Timings exclude packet loading, geometry, solver,
    reset and PPO, and omit the live proof cache in both arms. The local
    packet/sidecar pair is verified; this is not a new physical admission.
    """
    import json,time
    from pathlib import Path
    from .lf1_p0 import digest
    from .lf1_p1_chain import read_wp5_packet
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_diagnostic_binding import canon,sha
    from .fullstate import decode_leaf_packet
    slot=Path(slot)
    need(digest(plan_sha256) and slot.resolve()==slot and
         slot.name=='lf1_wp5_continuation_'+plan_sha256 and type(shards) is tuple and
         len(shards)>0 and len(set(shards))==len(shards) and
         all(type(i) is int and 1<=i<=10 for i in shards),'WP5 retained benchmark scope')
    plan_raw=_stop_log_bytes(slot/'plan.json');plan=json.loads(plan_raw)
    stop=json.loads(_stop_log_bytes(slot/'stop.json'))
    marker=json.loads(_stop_log_bytes(slot/'physical_00'/'wp5_stop.json'))
    claim=json.loads(_stop_log_bytes(slot/'claim.json'))['auth']
    need(sha(plan_raw)==plan_sha256 and claim==stop['auth'] and
         claim['plan_sha256']==plan_sha256 and claim.get('hardware_profile') is True and
         stop['child']['group_quiescent'] is True and stop['child']['status']=='STOP' and
         marker['current']==[11,0] and marker['committed'] is False,
         'WP5 retained benchmark consumed profile')
    model_raw=_stop_log_bytes(slot/'binding.json')
    need(sha(model_raw)==plan['binding_sha256'],'WP5 retained benchmark model identity')
    model=json.loads(model_raw)['model']
    log=_stop_log_bytes(slot/'monitor'/'worker.log')
    need(stop['child']['artifacts']['worker.log']==dict(bytes=len(log),sha256=sha(log)),
         'WP5 retained benchmark log identity')
    stages=[]
    for line in log.splitlines():
        mark=b'WP5_C2_CONTROL_PROFILE '
        if line.startswith(mark):stages.append(json.loads(line[len(mark):]))
    results=[]
    for shard in shards:
        name='shard_%03d'%shard
        need(sum(r['shard']==name and r['control']==0 and r['stage']==0 for r in stages)==1,
             'WP5 retained benchmark completed producer control')
        out=slot/'physical_00'/name
        need(out.is_dir() and not out.is_symlink(),'WP5 retained benchmark shard')
        receipts={}
        for path in out.glob('*.leaf.receipt'):
            raw=_stop_log_bytes(path);value=json.loads(raw)
            need(canon(value)==raw,'WP5 retained benchmark canonical receipt')
            receipts[path.name[:-8]]=value
        def packet(name):
            return read_wp5_packet(out/name,receipts[name],plan['contract']['packet_cap'])
        ops=read_wp2_operations(out/'control_00.operations',plan_sha256,0,full_control=True,
            wp5_lanes=64,c2_held=True,scan_held=True,lane_local=True)
        need(ops['operation_sequence_complete'] and ops['pending'] is None,
             'WP5 retained benchmark completed journal')
        record=decode_wp2_packet(packet('physical_packet_00.leaf'),batch=True,wp5_batch=True,
            c2_held=True,segment_context=(out,0,receipts),lane_local=True,lane_local_operations=ops,
            stream_c2=True)
        need(int(record['stage'])==0,'WP5 retained benchmark completed packet')
        _,pre=decode_leaf_packet(np,_WP5PacketView(packet('physical_pre_00.leaf')))
        requested=pre["['requested']"]
        need(requested.shape==(64,29) and requested.dtype==np.float32,
             'WP5 retained benchmark request schema')
        active=record['lane_local']['step_active']
        integrated=record['lane_local']['step_integrated']
        row_index=0;count=0;joints=0;scalar_ns=vector_ns=0
        for j,group in enumerate(record['c2_attempts']):
            req=requested[active[j]]
            row=record['prefix'][row_index] if integrated[j].any() else None
            if row is not None:row_index+=1
            for attempt in group['attempts']:
                obs=wp5_c2_accepted_observation(row) if int(attempt['source'])==1 else attempt['observation']
                gate=_wp5_c2_gate_packet(attempt['gate'])
                args=(model,req,obs['trace']['ctrl'],obs['qpos'][...,7:],
                      obs['qvel'][...,6:],obs['trace']['qacc'][...,6:],gate)
                # Alternate measurement order to reduce warm-cache bias.
                pair={}
                for scalar in ((True,False) if count%2==0 else (False,True)):
                    began=time.perf_counter_ns()
                    report=read_one_step_viability(*args,research_carry='M1',research_batch=True,
                                                   _scalar_reference=scalar)
                    elapsed=time.perf_counter_ns()-began
                    pair[scalar]=report
                    if scalar:scalar_ns+=elapsed
                    else:vector_ns+=elapsed
                need(pair[True]==pair[False],'WP5 retained scalar/vector decision mismatch')
                count+=1;joints+=req.size
        need(row_index==len(record['prefix']) and count>0 and scalar_ns>0 and vector_ns>0,
             'WP5 retained benchmark nonempty inventory')
        results.append(dict(shard=shard,gate_calls=count,lane_joint_checks=joints,
            scalar_ns=scalar_ns,vector_ns=vector_ns,speedup=scalar_ns/vector_ns,
            packet_sha256=receipts['physical_packet_00.leaf']['sha256']))
    a=sum(r['scalar_ns'] for r in results);b=sum(r['vector_ns'] for r in results)
    return dict(schema='LF1_RETAINED_GATE_BENCHMARK_1',plan_sha256=plan_sha256,
        decision_parity=True,rows=results,scalar_ns=a,vector_ns=b,speedup=a/b,
        measurement_scope='GATE_ONLY_NO_LIVE_CACHE',raw_packet_external_digest_verified=False,
        production_sps_measured=False,new_forward_calls=0,new_integrations=0,
        optimizer_updates=0,runtime_authorized=False)


def wp5_retained_grouped_inputs():
    """Read-only exact input inventory for a new bounded forward diagnostic.

    Bind original monitored STOP, published packet pins from the Owner's
    retained report, and each local immutable pre-control Data. This is not
    permission to reuse old training rows or dispatch any native operation.
    """
    import json
    from pathlib import Path
    from .lf1_p1_chain import read_wp5_packet
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_diagnostic_binding import canon,sha
    from .fullstate import decode_leaf_packet
    digest='23462c834b365af3876bf0e414beeddb83b3119bdb627113f048b6098f6252ba'
    slot=Path('/data/nguyenbui/iarl')/('lf1_wp5_continuation_'+digest)
    anchors={'plan.json':digest,'claim.json':'578d7aae225eba4b2424a25b1edd48527e62cdd1d50e94257a514222726d3a0e',
        'binding.json':'0518619bde99a16696387ef7bd85d0032266ef20531f764b1fb4def8a8874a02',
        'physical_00/wp5_stop.json':'c166458691396fa6b63694e377213553df5c440f91518bf0df12fdfd54bc5d90',
        'stop.json':'388982f74ece97c798f6c3afae72f47ae3d320a008fad55897fa7b167f6e8420',
        'monitor/worker.log':'92abea24ee1e58833272c29ff67f87f91d87d30712f46337268eab5ea20864eb'}
    need(slot.resolve()==slot and slot.is_dir(),'WP5 retained grouped source')
    for name,pin in anchors.items():
        path=slot/name
        need(path.resolve()==path and sha(_stop_log_bytes(path))==pin,
             'WP5 retained grouped original anchor '+name)
    old=json.loads(_stop_log_bytes(slot/'plan.json'));cap=old['contract']['packet_cap']
    pins=('4ff535424c50b9ccac8a0e867c373e5144a6f11bee10180df680105cefb79453',
          '4c090af7f5315028fe34f87039745ac924435be00ff1c6989fda1a00d9728534',
          'eb1d4bbf133c59866fd76e7aab34c19270182270578c91e7402ce681bd4826b5',
          '2a9a4b501d6cf2ad9a494d4ec3d722b7205894ea9a036cf2224bd5f11448af27',
          'f6d52ab0940a6b6b0e609472945c64dea45f50dea63fab4911c59ef643788f50',
          '322ddc4ba295271cdaf234cf0a6510184afe0ccecd57aeba07a03f8018f9ed73',
          '491bbe5638888a0987f659105834ad71e805f333e2bf1baca5bf23709500299c',
          '6877f4ddbf0db2faa1d353891d809b5718a082d39a96156a584d061146b9f874',
          '8ccee60813e0b5e9e65b87be4ea33bedeed9baf372562b5051bbe766a070a47f')
    rows=[]
    for i,pin in zip((*range(1,9),11),pins):
        path=slot/'physical_00'/('shard_%03d'%i)
        need(path.resolve()==path and path.is_dir(),'WP5 retained grouped shard')
        def packet(name):
            raw=_stop_log_bytes(path/(name+'.receipt'));receipt=json.loads(raw)
            need(canon(receipt)==raw,'WP5 retained grouped canonical sidecar')
            return read_wp5_packet(path/name,receipt,cap),receipt
        _,receipt=packet('physical_packet_00.leaf')
        need(receipt['sha256']==pin,'WP5 retained grouped published packet pin')
        pre,pin_pre=packet('physical_pre_00.leaf')
        carry,_=packet('pre_00.leaf')
        origin='initial_restore_post_-1.leaf' if i<4 else 'initial_reset_post_-1.leaf'
        need(carry==packet(origin)[0],'WP5 retained grouped initial carry')
        _,x=decode_leaf_packet(np,_WP5PacketView(pre))
        _,y=decode_leaf_packet(np,_WP5PacketView(carry))
        state={k[len("['state']"):]:v for k,v in x.items() if k.startswith("['state']")}
        incoming={k[len("['state'].data"):]:v for k,v in y.items() if k.startswith("['state'].data")}
        need(len(state)==122 and set(state)==set(incoming) and
             all(v.shape==incoming[k].shape and v.dtype==incoming[k].dtype and
                 v.tobytes()==incoming[k].tobytes() and np.isfinite(v).all()
                 for k,v in state.items()),'WP5 retained grouped exact Data')
        target=x["['proposal']['applied']"]
        need(target.shape==(64,29) and target.dtype==np.float32 and np.isfinite(target).all(),
             'WP5 retained grouped target')
        rows.append(dict(shard=i,pre_path=str(path/'physical_pre_00.leaf'),pre_receipt=pin_pre,
            pre_logical_sha256=sha(pre),original_packet_sha256=pin))
    return dict(source_plan=digest,anchors=anchors,inputs=rows,packet_cap=cap,
                historical_training_rows=0,runtime_authorized=False)


def read_wp5_retained_grouped_profile(slot,auth,seal,child,contract,argv):
    """Cold matched width comparison and retained physical-control receipt review; no learning admission."""
    import json
    from pathlib import Path
    from . import lf1_p1_transaction as t
    from .lf1_p1_chain import manifest,read_packet,read_wp5_packet,MANIFEST_CAP
    from .lf1_r4_diagnostic_binding import canon,sha
    from .fullstate import decode_leaf_packet
    from .lf1_r4_candidate import wp5_grouped_profile_schedule
    slot=Path(slot);profile=seal['hardware_profile'];plan=seal['contract']
    digest=auth['plan_sha256'];out=slot/'grouped_probe';cap=32<<20
    need(profile['schema']=='LF1_RETAINED_GROUPED_PROFILE_1' and
         auth.get('hardware_profile') is True and auth['optimizer_updates']==0 and
         slot.resolve()==slot and slot.name=='lf1_wp5_continuation_'+digest and
         out.resolve()==out and child['group_quiescent'] is True and
         child['status']=='CHILD_EXIT_ZERO' and child['worker_rc']==0 and
         sha(canon(seal))==digest and t._stop_log_bytes(slot/'plan.json')==canon(seal) and
         json.loads(t._stop_log_bytes(slot/'claim.json'))['auth']==auth,
         'WP5 retained grouped exact claim/exit')
    need(profile['widths']==[64,128,256,512] and profile['repeats']==2 and
         profile['controls']==1 and profile['retained_control_shard']==1 and
         profile['max_control_lane_forwards']==51*64 and profile['max_control_lane_integrations']==640 and
         profile['max_grouped_lane_forwards']==4096 and profile['max_recovery_lane_forwards'] in (0,1),
         'WP5 retained grouped operation budget')
    log=t._stop_log_bytes(slot/'monitor'/'worker.log')
    need(child['artifacts']['worker.log']==dict(bytes=len(log),sha256=sha(log)),
         'WP5 grouped monitored log identity')
    marker=b'WP5_RETAINED_GROUPED_RECEIPT '
    receipts=[json.loads(x[len(marker):]) for x in log.splitlines() if x.startswith(marker)]
    need(len(receipts)==1 and receipts[0]['auth']==auth,'WP5 grouped monitored result')
    record=manifest(slot/'grouped_profile.json',receipts[0]['receipt'],MANIFEST_CAP)
    need(record['schema']=='LF1_RETAINED_GROUPED_WORKER_1' and record['auth']==auth and
         all(type(record[k]) is int and record[k]==0 for k in
             ('optimizer_updates','training_rows','new_resets')) and
         type(record['new_integrations']) is int and 0<=record['new_integrations']<=640 and
         record['production_sps_measured'] is record['training_authorized'] is False,
         'WP5 grouped worker scope')
    need(not any((slot/name).exists() for name in
         ('journal.jsonl','optimizer_00','candidate.json','checkpoints','hardware_profile.json')),
         'WP5 grouped prohibits training namespace')
    monitor=t.read_gradient_monitor(slot/'monitor',argv,contract,
        sha(t._stop_log_bytes(slot/'monitor'/'dispatch.json')),
        sha(t._stop_log_bytes(slot/'monitor'/'child_result.json')),wp5=True,pilot_plan=plan)
    resources=monitor['resources']
    need(resources['sampled_peak_mib']<=profile['total_vram_target_mib'] and
         resources['last_elapsed']<profile['deadline_seconds'] and
         max(resources['peak_allocated_bytes'],resources['peak_serialized_bytes'])<profile['storage_cap'],
         'WP5 grouped sampled resource cap')
    warnings=json.loads(t._stop_log_bytes(slot/'warnings.json'))
    need(not any('scatter inputs have incompatible types' in x['message'] for x in warnings['warnings']),
         'WP5 grouped precision warning')
    need(wp5_retained_grouped_inputs()==profile['retained_inputs'],'WP5 grouped retained source drift')
    def decode(path,receipt):
        return decode_leaf_packet(np,read_packet(path,receipt,cap))[1]
    inputs={}
    for row in profile['retained_inputs']['inputs']:
        i=row['shard'];pre=read_wp5_packet(Path(row['pre_path']),row['pre_receipt'],profile['retained_inputs']['packet_cap'])
        need(sha(pre)==row['pre_logical_sha256'],'WP5 grouped retained logical input')
        _,leaves=decode_leaf_packet(np,_WP5PacketView(pre))
        expected={k:v for k,v in leaves.items() if k.startswith("['state']")}
        expected["['state'].ctrl"]=leaves["['proposal']['applied']"]
        if i==11:expected={k:v[60:61] for k,v in expected.items()}
        actual=decode(out/'inputs'/('shard_%03d.leaf'%i),record['inputs'][str(i)])
        need(len(actual)==122 and set(actual)==set(expected) and all(
            x.shape==actual[k].shape and x.dtype==actual[k].dtype and x.tobytes()==actual[k].tobytes()
            for k,x in expected.items()),'WP5 grouped exact restored input')
        inputs[i]=actual
    need(set(record['inputs'])==set(map(str,inputs)) and set(inputs)==set((*range(1,9),11)),
         'WP5 grouped input inventory')
    rr=profile['recovery_reference']['rows'][0]
    def solver_row(leaves,i):
        raw={}
        for key,x in leaves.items():
            if key.startswith("['data']"):continue
            node=ast.parse('root'+key,mode='eval').body;keys=[]
            while isinstance(node,ast.Subscript):
                need(isinstance(node.slice,ast.Constant) and type(node.slice.value) is str,
                     'WP5 grouped solver path')
                keys.append(node.slice.value);node=node.value
            keys.reverse()
            need(isinstance(node,ast.Name) and node.id=='root' and keys and keys[0] in
                 ('exit','metadata','history'),'WP5 grouped solver inventory')
            dst=raw
            for k in keys[:-1]:dst=dst.setdefault(k,{})
            need(keys[-1] not in dst,'WP5 grouped duplicate solver leaf')
            dst[keys[-1]]=np.asarray(x[i])
        return raw
    def review_output(path,leaves,before,lanes):
        op=read_wp2_operations(path/'control_00.operations',digest,0,full_control=True,
            wp5_lanes=lanes,c2_held=True,lane_local=True)
        attempts=int(np.sum(leaves["['history']['attempts']"]))
        trials=int(np.sum(leaves["['history']['history']['count']"]))
        need(op['pending'] is None and op['host_forwards']==1 and op['lane_forwards']==lanes and
             op['host_integrations']==op['lane_integrations']==0 and
             op['solver_attempts']==attempts and op['positive_trials']==trials and
             not op['operation_sequence_complete'],'WP5 grouped forward-only journal accounting')
        data={k[len("['data']"):]:v for k,v in leaves.items() if k.startswith("['data']")}
        need(len(data)==122 and all(x.ndim>0 and x.shape[0]==lanes for x in leaves.values()) and
             set(data)=={k[len("['state']"):] for k in before} and all(
             x.shape==before["['state']"+k].shape and x.dtype==before["['state']"+k].dtype
             for k,x in data.items()),'WP5 grouped Data schema')
        for k in ('.qvel','.ctrl'):
            need(data[k].tobytes()==before["['state']"+k].tobytes(),'WP5 grouped immutable '+k)
        failed=[];errors=[];max_gradient=0.;max_balance=0.
        for i in range(lanes):
            q=before["['state'].qpos"][i];z=data['.qpos'][i]
            need(q.tobytes()==z.tobytes() or read_wp3_normalized_carry(q,z),
                 'WP5 grouped position transport')
            raw=solver_row(leaves,i);ex=raw['exit']
            need(float(ex['tolerance'])==rr['tolerance'] and float(ex['meaninertia'])==rr['meaninertia'] and
                 data['.qacc'][i].tobytes()==data['.qacc_warmstart'][i].tobytes(),
                 'WP5 grouped scale/warmstart identity')
            trace={k:data['.'+k][i] for k in ('qacc','qacc_smooth','qfrc_smooth','efc_force',
                'qfrc_constraint','efc_J','efc_aref')}
            try:
                report=read_wp2_solve(raw,data['.qM'][i],trace,research_cap=12,research_wide=True,
                                      vectorized=True,search_rule=WP5_R5_SEARCH_RULE)
            except (ValueError,KeyError,TypeError,FloatingPointError,OverflowError) as exc:
                failed.append(i);errors.append(dict(lane=i,error=type(exc).__name__+': '+str(exc)[:512]));continue
            valid=(report.get('measurement_valid') is True and report.get('decision_agreement') is True and
                   report.get('frozen_gradient_comparison') is True and
                   report.get('frozen_returned_balance_comparison') is True and
                   all(v<=contract['limits']['force_abs'] for v in report['boundary_residual_max'].values()))
            if not valid:failed.append(i)
            if 'independent_scaled_gradient' in report:max_gradient=max(max_gradient,report['independent_scaled_gradient'])
            if 'returned_scaled_balance' in report:max_balance=max(max_balance,report['returned_scaled_balance'])
        return dict(lanes=lanes,solver_attempts=attempts,positive_trials=trials,
                    strict_solver_pass=not failed,failed_lanes=failed,reader_errors=errors,
                    max_independent_gradient=max_gradient,max_independent_balance=max_balance)
    schedule=wp5_grouped_profile_schedule()
    need(type(record['groups']) is list and len(record['groups'])==len(schedule),
         'WP5 grouped exact schedule')
    warm={};baseline={};rows=[];total=0;attempts=0;trials=0
    for group,(width,rep,ids) in zip(record['groups'],schedule):
        need((group['width'],group['repeat'],tuple(group['shards']))==(width,rep,ids) and
             set(group['outputs'])==set(map(str,ids)),'WP5 grouped recorded schedule')
        p=group['timing']
        need(p['width']==p['execution_lanes']==width and p['evidence_shard_lanes']==64 and
             p['actual_g1_dispatched'] is True and p['runtime_authorized'] is False and
             p['cache_hit'] is (rep==1 or ids[0]!=1) and all(type(p[k]) is int and p[k]>=0
             for k in ('lower_ns','compile_ns','execute_ns')) and p['execute_ns']>0 and
             (p['lower_ns']==p['compile_ns']==0 if p['cache_hit'] else p['lower_ns']>0 and p['compile_ns']>0) and
             type(group['wall_ns']) is int and group['wall_ns']>=p['execute_ns'] and
             type(group['evidence_ns']) is int and group['evidence_ns']>=0,
             'WP5 grouped matched timing')
        d=out/('w%03d_r%d'%(width,rep))
        need(t._stop_log_bytes(d/('group_%03d.json'%ids[0]))==canon(group),
             'WP5 grouped durable timing/packet receipt')
        mem=group['allocator_peak_bytes_in_use']
        need(mem is None or type(mem) is int and mem>=0,'WP5 grouped allocator peak schema')
        shard_reports=[]
        for i in ids:
            path=d/('shard_%03d'%i)
            receipt=group['outputs'][str(i)]
            leaves=decode(path/'output.leaf',receipt)
            if rep==0:
                # Durable first-pass packet and operation inventory. The
                # measured repeat must match its bytes before its full solver
                # verification can also qualify the first pass.
                op=read_wp2_operations(path/'control_00.operations',digest,0,full_control=True,
                    wp5_lanes=64,c2_held=True,lane_local=True)
                na=int(np.sum(leaves["['history']['attempts']"]))
                nt=int(np.sum(leaves["['history']['history']['count']"]))
                need(op['pending'] is None and op['host_forwards']==1 and op['lane_forwards']==64 and
                     op['lane_integrations']==0 and op['solver_attempts']==na and
                     op['positive_trials']==nt,'WP5 grouped warm journal')
                warm[(width,i)]=receipt
                attempts+=na;trials+=nt
            else:
                check=review_output(path,leaves,inputs[i],64)
                attempts+=check['solver_attempts'];trials+=check['positive_trials']
                check.update(shard=i,repeat_exact=warm[(width,i)]==receipt)
                if width==64:baseline[i]=receipt
                else:
                    base_path=out/'w064_r1'/('shard_%03d'%i)/'output.leaf'
                    ref=decode(base_path,baseline[i])
                    exact=wp5_c2_compiled_compare(np,ref,leaves,list(range(64)))
                    eq=wp5_c2_cross_width_equivalence(np,ref,leaves,list(range(64)))
                    check.update(cross_width_exact=exact['exact'],cross_width_equivalent=eq['equivalent'],
                                 cross_width_failures=[x['path'] for x in eq['failures']])
                shard_reports.append(check)
            total+=64
        if rep==1:rows.append(dict(width=width,shards=list(ids),execute_ns=p['execute_ns'],
            wall_ns=group['wall_ns'],evidence_ns=group['evidence_ns'],allocator_peak_bytes_in_use=mem,reviews=shard_reports))
    need(total==4096 and attempts<=12*total and trials<=6*attempts,'WP5 grouped completed budget')
    summaries=[]
    for width in (64,128,256,512):
        subset=[x for x in rows if x['width']==width];checks=[c for x in subset for c in x['reviews']]
        need(len(checks)==8,'WP5 grouped measured lane inventory')
        elapsed=sum(x['wall_ns'] for x in subset)
        summaries.append(dict(width=width,measured_lane_forwards=512,
            execute_ns=sum(x['execute_ns'] for x in subset),wall_ns=elapsed,
            evidence_ns=sum(x['evidence_ns'] for x in subset),
            allocator_cumulative_peak_bytes=max((x['allocator_peak_bytes_in_use'] for x in subset if x['allocator_peak_bytes_in_use'] is not None),default=None),
            forward_only_sps=512e9/elapsed,
            strict_solver_pass=all(x['strict_solver_pass'] for x in checks),
            repeat_exact=all(x['repeat_exact'] for x in checks),
            cross_width_exact=all(x.get('cross_width_exact',True) for x in checks),
            cross_width_equivalent=all(x.get('cross_width_equivalent',True) for x in checks),
            shards=checks))
    # Separate single-lane warmstart experiment, not a modification to the
    # historical raw state or an accepted successor.
    recovered=None;selected=profile['recovery_candidate']
    if selected is None:
        need(record['recovery'] is None and profile['max_recovery_lane_forwards']==0 and
             not (out/'recovery').exists(),'WP5 grouped no recovery authority')
    else:
        need(profile['max_recovery_lane_forwards']==1 and record['recovery']['logical_lane']==764,
             'WP5 grouped single-lane recovery scope')
        path=out/'recovery';rec=record['recovery']
        need(t._stop_log_bytes(path/'result.json')==canon(rec),'WP5 grouped durable recovery receipt')
        before=decode(path/'input.leaf',rec['input']);expected=dict(inputs[11])
        a=np.asarray(selected['acceleration'],np.float64)
        need(a.shape==(35,) and sha(a.tobytes())==selected['acceleration_sha256'],
             'WP5 grouped independent warmstart identity')
        expected["['state'].qacc_warmstart"]=a[None,:]
        need(set(before)==set(expected) and all(x.dtype==before[k].dtype and x.shape==before[k].shape and
             x.tobytes()==before[k].tobytes() for k,x in expected.items()),
             'WP5 grouped recovery changed only warmstart')
        leaves=decode(path/'output.leaf',rec['output'])
        recovered=review_output(path,leaves,before,1)
        recovered.update(logical_lane=764,reference_start=selected['start'],
                         native_recovery_verified=recovered['strict_solver_pass'],timing=rec['timing'])
    # Verify the FK measurement independently from the measured forward data.
    from .source_projection import prepare_native_source
    from .model_binding import compile_flat_model
    from .lf1_r4_candidate import wp5_cpu_geometry
    prepared=prepare_native_source()
    import mujoco
    binding=json.loads(t._stop_log_bytes(slot/'binding.json'))
    need(sha(canon(binding))==seal['binding_sha256'],'WP5 grouped native model binding')
    geometry=wp5_cpu_geometry(mujoco,np,compile_flat_model(mujoco,prepared['asset_root']),
        binding['model']['reset_geometry']['collision_pose'])
    base=decode(out/'w064_r1'/'shard_001'/'output.leaf',baseline[1])
    current=base["['data'].qpos"].astype(np.float64);wide=current.copy()
    dt=float(np.float32(binding['model']['timestep']))
    wide[:,7:]+=dt*(base["['data'].qvel"][:,6:].astype(np.float64)+dt*base["['data'].qacc"][:,6:])
    poses=np.concatenate((current,wide,wide.astype(np.float32).astype(np.float64)),axis=0)
    geo=record['geometry']
    need(geo['exact'] is True and geo['poses']==192 and geo['shard']==1 and
         all(type(geo[k]) is int and geo[k]>0 for k in ('serial_ns','batch_ns')) and
         sha(geometry(poses).tobytes())==geo['result_sha256'],'WP5 grouped independent CPU FK identity')
    # Rebind the full-control result produced by the independent live CPU
    # replay. Do not repeat the same expensive all-lane arithmetic merely
    # to report timings; no successor or learner row was produced.
    physical=slot/'physical_00';part=physical/'shard_001';control=record['retained_control']
    phase=json.loads(t._stop_log_bytes(out/'phase_result.json',cap=1<<20))
    need(phase==dict(schema='LF1_RETAINED_GROUPED_PHASE_1',inputs=record['inputs'],groups=record['groups'],
         geometry=record['geometry'],recovery=record['recovery'],optimizer_updates=0,training_rows=0),
         'WP5 retained grouped phase receipt')
    accepted=control['accepted_control']
    need(type(accepted) is bool and physical.resolve()==physical and part.resolve()==part and
         {p.name for p in physical.iterdir()}=={'shard_001','control_execution.json','control_result.json'} and
         t._stop_log_bytes(physical/'control_result.json')==canon(control) and
         control['shard']==1 and (not accepted or (control['stage']==0 and
         control['all_attempts_replayed'] is True and control['geometry_replayed'] is True)),
         'WP5 retained full-control independent receipt')
    execution=json.loads(t._stop_log_bytes(physical/'control_execution.json'))
    need(all(control[k]==v for k,v in execution.items()),'WP5 retained control execution binding')
    receipt_paths={p.name[:-8]:json.loads(t._stop_log_bytes(p)) for p in part.glob('*.leaf.receipt')}
    for key in ('physical_pre','physical_packet'):
        name=key+'_00.leaf'
        need(receipt_paths[name]==control[key],'WP5 retained control packet receipt')
        payload=read_wp5_packet(part/name,control[key],plan['packet_cap'])
        if key=='physical_pre':
            original=next(x for x in profile['retained_inputs']['inputs'] if x['shard']==1)
            need(sha(payload)==original['pre_logical_sha256'],'WP5 retained full-control exact pre-state')
        else:
            decoded_control=decode_wp2_packet(payload,batch=True,wp5_batch=True,c2_held=True,
                segment_context=(part,0,receipt_paths),lane_local=True,stream_c2=True,
                lane_local_operations=read_wp2_operations(part/'control_00.operations',digest,0,full_control=True,
                    wp5_lanes=64,c2_held=True,scan_held=True,lane_local=True))
            need(int(decoded_control['stage'])==control['stage'],'WP5 retained control packet stage')
    ops=read_wp2_operations(part/'control_00.operations',digest,0,full_control=True,
                wp5_lanes=64,c2_held=True,scan_held=True,lane_local=True)
    need(ops['pending'] is None and ops['operation_sequence_complete']==control['operation_sequence_complete'] and
         (not accepted or ops['operation_sequence_complete'] is True) and
         ops['lane_integrations']==control['lane_integrations']==record['new_integrations'] and
         ops['lane_forwards']==control['lane_forwards']<=profile['max_control_lane_forwards'] and
         (not accepted or (ops['accepted_substeps']==control['accepted_substeps'] and ops['terminal_at']==control['terminal_at'])) and
         control['lane_integrations']<=profile['max_control_lane_integrations'] and
         all(type(control[k]) is int and control[k]>=0 for k in ('execute_ns','review_ns','evidence_ns','elapsed_ns')) and
         control['elapsed_ns']>0 and control['physical_control_sps']==(64e9/control['elapsed_ns'] if accepted else None),
         'WP5 retained full-control accounting/timing')
    need(not any(p.name.startswith(('reset_','transition_','post_','terminal_','fresh_reset_')) for p in part.iterdir()),
         'WP5 retained control prohibits learning delivery or resets')
    candidates=[x for x in summaries if x['strict_solver_pass'] and x['repeat_exact'] and x['cross_width_equivalent']]
    best=max(candidates,key=lambda x:x['forward_only_sps'])['width'] if candidates and summaries[0] in candidates else None
    return dict(schema='LF1_RETAINED_GROUPED_REVIEW_1',completed_grouped_lane_forwards=total,
        grouped_solver_attempts=attempts,grouped_positive_trials=trials,widths=summaries,geometry=geo,
        recovery=recovered,recommended_forward_width=best,resources=resources,
        native_recovery_verified=recovered is not None and recovered['native_recovery_verified'],
        production_sps_measured=False,full_control_scheduler_verified=False,
        retained_control=control,new_resets=0,new_integrations=ops['lane_integrations'],optimizer_updates=0,training_rows=0,
        training_authorized=False,retry_allowed=False)


def read_wp5_hardware_profile(slot,auth,seal,child,contract,argv):
    """Cold read of a bounded zero-update hardware screening session.

    The live physical reader already checked numerical edges. Here we bind
    the receipt, exact operation inventory, initial/final carry and resources.
    Neither a short profile nor compile memory estimates authorize training.
    """
    import json,math,os
    import numpy as np
    from pathlib import Path
    from . import lf1_p1_transaction as t
    from .lf1_p1_chain import manifest,read_wp5_packet,MANIFEST_CAP
    from .lf1_r4_diagnostic_binding import canon,sha
    from .fullstate import decode_leaf_packet
    slot=Path(slot);profile=seal['hardware_profile'];plan=seal['contract'];digest=auth['plan_sha256']
    need(auth.get('hardware_profile') is True and auth['optimizer_updates']==0 and
         slot.resolve()==slot and slot.name=='lf1_wp5_continuation_'+digest and
         child['group_quiescent'] is True and child['status']=='CHILD_EXIT_ZERO' and
         child['worker_rc']==0 and sha(canon(seal))==digest and
         t._stop_log_bytes(slot/'plan.json')==canon(seal) and
         json.loads(t._stop_log_bytes(slot/'claim.json'))['auth']==auth,
         'WP5 hardware profile claim/exit')
    log=t._stop_log_bytes(slot/'monitor'/'worker.log')
    need(child['artifacts']['worker.log']==dict(bytes=len(log),sha256=sha(log)),
         'WP5 hardware profile log identity')
    marker=b'WP5_HARDWARE_PROFILE_RECEIPT '
    rows=[json.loads(line[len(marker):]) for line in log.splitlines() if line.startswith(marker)]
    need(len(rows)==1 and rows[0]['auth']==auth,'WP5 hardware profile receipt marker')
    record=manifest(slot/'hardware_profile.json',rows[0]['receipt'],MANIFEST_CAP)
    need(record['schema']=='LF1_HARDWARE_PROFILE_RESULT_1' and record['auth']==auth and
         record['profile']==profile and
         record['optimizer_updates']==record['backward_attempts']==record['training_rows']==0 and
         record['training_authorized'] is record['production_sps_measured'] is False and
         record['backward_compile']['executed'] is record['backward_compile']['adam_executed'] is False and
         record['backward_compile']['minibatch_rows']==plan['minibatch_rows'],
         'WP5 hardware profile result')
    need(not (slot/'journal.jsonl').exists() and not (slot/'optimizer_00').exists() and
         not (slot/'candidate.json').exists() and not (slot/'checkpoints').exists(),
         'WP5 hardware profile no training namespace')
    monitor=t.read_gradient_monitor(slot/'monitor',argv,contract,
        sha(t._stop_log_bytes(slot/'monitor'/'dispatch.json')),
        sha(t._stop_log_bytes(slot/'monitor'/'child_result.json')),wp5=True,pilot_plan=plan)
    resources=monitor['resources']
    need(resources['sampled_peak_mib']<=profile['total_vram_target_mib'] and
         resources['last_elapsed']<profile['deadline_seconds'] and
         max(resources['peak_allocated_bytes'],resources['peak_serialized_bytes'])<profile['storage_cap'],
         'WP5 hardware profile sampled resource cap')
    warnings=json.loads(t._stop_log_bytes(slot/'warnings.json'))
    need(not any('scatter inputs have incompatible types' in x['message'] for x in warnings['warnings']),
         'WP5 hardware profile precision warning')
    part=slot/'physical_00';n=plan['lanes']//plan['shard_lanes'];ticks=profile['controls']
    need(ticks==2 and n==128 and {p.name for p in part.iterdir()}=={'shard_%03d'%i for i in range(n)},
         'WP5 hardware profile shard inventory')
    for key,count in (('initial_carry_sha256',n),('successor_carry_sha256',n),
                      ('transition_artifact_sha256',n*ticks)):
        need(type(record[key]) is list and len(record[key])==count and
             all(type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x) for x in record[key]),
             'WP5 hardware profile hash inventory')
    actual=0;reset_lanes=0;integrations=0;transitions=[]
    for i in range(n):
        shard=part/('shard_%03d'%i);restored=i<4
        origin='initial_restore_post_-1.leaf' if restored else 'initial_reset_post_-1.leaf'
        other='initial_reset_post_-1.leaf' if restored else 'initial_restore_post_-1.leaf'
        need(not (shard/other).exists() and not (shard/'wp5_stop.json').exists(),
             'WP5 hardware profile carry origin')
        def packet(name,expected_sha=None):
            receipt=json.loads(t._stop_log_bytes(shard/(name+'.receipt')))
            if expected_sha is not None:
                need(receipt['sha256']==expected_sha,'WP5 hardware profile transition identity')
            return read_wp5_packet(shard/name,receipt,plan['packet_cap'])
        need(sha(packet(origin))==record['initial_carry_sha256'][i] and
             sha(packet('post_01.leaf'))==record['successor_carry_sha256'][i],
             'WP5 hardware profile carry identity')
        ops={p.name for p in shard.glob('*.operations')}
        resets=sorted(x for x in ops if x.startswith('reset_'))
        need(ops=={'control_00.operations','control_01.operations'}|set(resets) and
             resets==['reset_%02d.operations'%j for j in range(len(resets))] and
             len(resets)<=ticks+int(not restored) and (restored or resets),
             'WP5 hardware profile operation inventory')
        for tick in range(ticks):
            op=read_wp2_operations(shard/('control_%02d.operations'%tick),digest,tick,
                full_control=True,wp5_lanes=64,c2_held=True,scan_held=True,lane_local=True)
            need(op['operation_sequence_complete'] and op['pending'] is None,
                 'WP5 hardware profile complete control')
            actual+=64;integrations+=op['lane_integrations']
            transitions.append(sha(packet('transition_%02d.leaf'%tick,
                                          record['transition_artifact_sha256'][i*ticks+tick])))
        for j,name in enumerate(resets):
            _,leaves=decode_leaf_packet(np,packet('reset_key_%02d.leaf'%j))
            keys=leaves["['key']"]
            need(keys.ndim==2 and keys.shape[1]==2 and keys.dtype==np.uint32 and
                 1<=len(keys)<=64 and (restored or j>0 or len(keys)==64),
                 'WP5 hardware profile reset keys')
            op=read_wp2_operations(shard/name,digest,j,horizon=0,wp5_lanes=len(keys),wp5_reset=True)
            need(op['operation_sequence_complete'] and op['pending'] is None,
                 'WP5 hardware profile complete reset')
            reset_lanes+=len(keys)
    need(actual==record['actual_physical_controls']==8192*ticks and
         7936<=reset_lanes<=7936+actual and integrations<=actual*10,'WP5 hardware profile counters')
    timing=record['ticks']
    need(len(timing)==ticks and all(x['tick']==i and x['logical_steps']==8192 and
         type(x['elapsed_seconds']) in (float,int) and math.isfinite(x['elapsed_seconds']) and
         x['elapsed_seconds']>0 for i,x in enumerate(timing)), 'WP5 hardware profile timing')
    _,_,allocated,serialized=t.WP5EvidenceCapture.allocation(slot)
    fs=os.statvfs(slot)
    need(max(allocated,serialized)+plan['stop_bytes']<=profile['storage_cap'] and
         fs.f_bavail*fs.f_frsize>=plan['reserve_bytes'],'WP5 hardware profile final storage')
    match=sha(canon(dict(source=seal['source'],parent=seal['parent_fullstate'],seed=seal['seed'],
        gpu=profile['hardware'],initial=record['initial_carry_sha256'],successor=record['successor_carry_sha256'],
        learner=record['shared_learner_sha256'],transitions=transitions)))
    return dict(profile_pass=True,resident_shards=profile['resident_shards'],
        matched_workload_sha256=match,source=seal['source'],gpu_uuid=seal['gpu_uuid'],
        total_vram_mib=12288,total_vram_target_mib=profile['total_vram_target_mib'],
        physical_kernel_lanes=64,logical_lanes=8192,actual_physical_controls=actual,
        actual_reset_lanes=reset_lanes,lane_integrations=integrations,
        warm_control_sps=8192/timing[-1]['elapsed_seconds'],
        sampled_peak_mib=resources['sampled_peak_mib'],allocated_bytes=allocated,
        backward_compile=record['backward_compile'],profile_receipt=rows[0]['receipt'],
        monitor=monitor,optimizer_updates=0,production_sps_measured=False,
        instantaneous_peak_verified=False,committed=False,training_authorized=False)


def compare_wp5_hardware_profiles(reviews):
    """Advisory only: compare already cold-reviewed exact matched workloads.

    A short two-control screen cannot establish steady production SPS, actual
    backward/Adam peak or freedom from OOM. No plan/dispatch authority.
    Prefer lower sampled memory among candidates within 5% of fastest.
    """
    import math
    from .lf1_p0 import digest
    need(type(reviews) in (tuple,list) and len(reviews)>=2,'WP5 profile comparison requires two accepted windows')
    keys=('matched_workload_sha256','source','gpu_uuid','total_vram_mib','total_vram_target_mib')
    first=reviews[0]
    need(digest(first['matched_workload_sha256']) and
         all(all(row[k]==first[k] for k in keys) for row in reviews),
         'WP5 hardware profile unmatched workload/source/GPU')
    windows=[row['resident_shards'] for row in reviews]
    need(len(set(windows))==len(windows) and all(type(x) is int and x in (0,1,2,4,8) for x in windows),
         'WP5 hardware profile duplicate or invalid window')
    candidates=[]
    for row in reviews:
        need(row['profile_pass'] is True and row['production_sps_measured'] is False and
             row['optimizer_updates']==0 and row['training_authorized'] is False and
             row['physical_kernel_lanes']==64 and row['logical_lanes']==8192 and
             type(row['warm_control_sps']) in (int,float) and math.isfinite(row['warm_control_sps']) and
             row['warm_control_sps']>0 and type(row['sampled_peak_mib']) is int and
             0<=row['sampled_peak_mib']<=row['total_vram_target_mib'],
             'WP5 profile comparison result scope')
        compile=row['backward_compile'];mem=compile['memory_analysis']
        need(compile['executed'] is compile['adam_executed'] is False and
             compile['minibatch_rows']==32768,'WP5 profile compile-only scope')
        fields=('argument_size_in_bytes','output_size_in_bytes','temp_size_in_bytes','alias_size_in_bytes')
        estimate=None
        if all(type(mem.get(k)) is int and mem[k]>=0 for k in fields):
            estimate=sum(mem[k] for k in fields[:3])-mem[fields[3]]
            need(estimate>=0,'WP5 profile compile memory accounting')
        if estimate is not None and estimate<row['total_vram_target_mib']*(1<<20):
            candidates.append(dict(resident_shards=row['resident_shards'],warm_control_sps=row['warm_control_sps'],
                sampled_peak_mib=row['sampled_peak_mib'],backward_compile_estimated_bytes=estimate))
    if not candidates:
        return dict(suggested_window=None,reason='NO_COMPLETE_MEMORY_SCREEN',
                    production_sps_measured=False,actual_backward_peak_verified=False,training_authorized=False)
    fastest=max(x['warm_control_sps'] for x in candidates)
    chosen=min((x for x in candidates if x['warm_control_sps']>=.95*fastest),
               key=lambda x:(x['sampled_peak_mib'],-x['warm_control_sps'],x['resident_shards']))
    return dict(suggested_window=chosen['resident_shards'],screen=chosen,
        compared_windows=windows,reason='MATCHED_TWO_CONTROL_SCREEN_ONLY',
        production_sps_measured=False,actual_backward_peak_verified=False,training_authorized=False)


def read_wp5_continuation_exit(slot,auth,seal,child,contract,argv):
    """Cold supervisor review of a distinct multi-rollout worker.

    All numerical and physical acceptance is already independently replayed
    inside each worker transaction. Rebind its durable receipts, checkpoint
    chain, operation journals and sampled resources; do not run physics or
    repeat numerical PPO arithmetic. A STOP never admits a partial block.
    """
    import json,re
    import numpy as np
    from pathlib import Path
    from . import lf1_p1_transaction as t
    from .lf1_p1_chain import (read_continuation_retention,manifest,read_packet,
                               read_wp5_packet,MANIFEST_CAP)
    from .lf1_p1_state import continuation_counters
    from .lf1_p0 import read_journal,replay
    from .lf1_r4_candidate import wp5_contract,WP5_CONTINUATION_SCOPE
    from .lf1_r4_diagnostic_binding import canon,sha
    from .fullstate import decode_leaf_packet
    slot=Path(slot);plan=wp5_contract(continuation=True)
    digest=auth['plan_sha256']
    need(slot.resolve()==slot and slot.name=='lf1_wp5_continuation_'+digest and
         child['group_quiescent'] is True and auth['scope']==seal['schema']==WP5_CONTINUATION_SCOPE
         and seal['contract']==plan and sha(canon(seal))==digest and
         t._stop_log_bytes(slot/'plan.json')==canon(seal),'WP5 continuation exit identity')
    claim=json.loads(t._stop_log_bytes(slot/'claim.json'))
    need(claim['auth']==auth,'WP5 continuation exit claim')
    log=t._stop_log_bytes(slot/'monitor'/'worker.log')
    need(child['artifacts']['worker.log']==dict(bytes=len(log),sha256=sha(log)),
         'WP5 continuation worker log identity')
    pins=[];candidate=None
    for line in log.splitlines():
        marker=b'LF1_CONTINUATION_REVIEWED_BOUNDARY '
        if line.startswith(marker):
            raw=line[len(marker):];row=json.loads(raw)
            need(canon(row)==raw and row['local_rollout']==len(pins)+1 and row['plan']==digest,
                 'WP5 continuation reviewed log order')
            pin=row.pop('receipt')
            saved=manifest(slot/'checkpoints'/('reviewed_%02d'%(len(pins)+1)+'.json'),pin,MANIFEST_CAP)
            need(saved==row,'WP5 continuation logged boundary mismatch')
            pins.append(pin)
        marker=b'WP5_CONTINUATION_COLD_RECEIPT '
        if line.startswith(marker):
            raw=line[len(marker):];row=json.loads(raw)
            need(candidate is None and canon(row)==raw and row['auth']==auth,
                 'WP5 continuation final worker marker')
            candidate=row['candidate']
    journal_path=slot/'journal.jsonl'
    if not journal_path.exists():
        need(not pins and child['status']!='CHILD_EXIT_ZERO','WP5 continuation missing journal')
        return dict(block_review_complete=False,reviewed_rollouts=0,actual_completion_known=False,
                    committed=False,retry_allowed=False)
    records=read_journal(journal_path);h=records[0]['event']['value'];status=replay(h,records)
    need(h['contract']==digest and h['source']==auth['head'] and h['lineage']==auth['parent_sha256']
         and h['seed_sha']==seal['seed_sha256'] and h['block']==1,
         'WP5 continuation exit journal identity')
    retention=read_continuation_retention(slot,np,h,pins) if pins else None
    if child['status']!='CHILD_EXIT_ZERO' or child['worker_rc']!=0:
        return dict(block_review_complete=False,reviewed_rollouts=len(pins),retention=retention,
            journal=status,actual_completion_known=False,committed=False,retry_allowed=False)
    need(len(pins)==plan['rollouts'] and candidate is not None and status['structural_complete']
         and status['completed_updates']==plan['block_updates'] and
         status['completed_collection_controls']==plan['block_controls'] and
         status['attempted_updates']==plan['block_updates'],
         'WP5 continuation full block journal')
    result=manifest(slot/'candidate.json',candidate,MANIFEST_CAP)
    need(result['schema']=='LF1_WP5_CONTINUATION_WORKER_RESULT_1' and result['auth']==auth
         and result['header']==h and result['reviewed_boundaries']==pins
         and result['journal_sha256']==status['journal_sha256']
         and result['counters']==continuation_counters(plan['rollouts']+1)
         and result['committed'] is result['production_authorized'] is result['scientific_acceptance'] is False,
         'WP5 continuation candidate identity')
    monitor=t.read_gradient_monitor(slot/'monitor',argv,contract,
        sha(t._stop_log_bytes(slot/'monitor'/'dispatch.json')),
        sha(t._stop_log_bytes(slot/'monitor'/'child_result.json')),wp5=True,pilot_plan=plan)
    warnings=json.loads(t._stop_log_bytes(slot/'warnings.json'))
    need(not any('scatter inputs have incompatible types' in x['message'] for x in warnings['warnings']),
         'WP5 continuation precision warning')
    # Read operation journals once after quiescence. Every completed logical
    # control has exactly one journal; partial physical durations are summed.
    counts=dict.fromkeys(('lane_forwards','lane_integrations','solver_attempts','positive_trials'),0)
    total_resets=total_controls=corrections=0
    for local in range(plan['rollouts']):
        part=slot/('physical_%02d'%local)
        need({p.name for p in part.iterdir()}=={'shard_%03d'%i for i in range(128)},
             'WP5 continuation physical shard inventory')
        current=dict.fromkeys(counts,0);reset_lanes=control_lanes=extra=0
        for i in range(128):
            shard=part/('shard_%03d'%i)
            restored=local>0 or i<4
            origin='initial_restore_post_-1.leaf' if restored else 'initial_reset_post_-1.leaf'
            other='initial_reset_post_-1.leaf' if restored else 'initial_restore_post_-1.leaf'
            need((shard/origin).is_file() and not (shard/other).exists() and
                 not (shard/'wp5_stop.json').exists(),'WP5 continuation origin inventory')
            ops=sorted(p.name for p in shard.glob('*.operations'))
            expected={'control_%02d.operations'%tick for tick in range(32)}
            resets=sorted(n for n in ops if n.startswith('reset_'))
            need(set(ops)==expected|set(resets) and
                 resets==['reset_%02d.operations'%j for j in range(len(resets))] and
                 len(resets)<=32+int(not restored),'WP5 continuation operation inventory')
            for tick in range(32):
                op=read_wp2_operations(shard/('control_%02d.operations'%tick),digest,tick,
                    full_control=True,wp5_lanes=64,c2_held=True,scan_held=True,lane_local=True)
                need(op['operation_sequence_complete'] and op['pending'] is None,
                     'WP5 continuation incomplete control journal')
                control_lanes+=64;extra+=op['correction_lane_forwards']
                for k in current:current[k]+=op[k]
            for j,name in enumerate(resets):
                key='reset_key_%02d.leaf'%j
                receipt=json.loads(t._stop_log_bytes(shard/(key+'.receipt')))
                _,leaves=decode_leaf_packet(np,read_wp5_packet(shard/key,receipt,plan['packet_cap']))
                keys=leaves["['key']"]
                need(keys.ndim==2 and keys.shape[1]==2 and keys.dtype==np.uint32 and
                     1<=len(keys)<=64 and (restored or j>0 or len(keys)==64),
                     'WP5 continuation reset batch schema')
                op=read_wp2_operations(shard/name,digest,j,horizon=0,wp5_lanes=len(keys),wp5_reset=True)
                need(op['operation_sequence_complete'] and op['pending'] is None,
                     'WP5 continuation incomplete reset journal')
                reset_lanes+=len(keys)
                for k in current:current[k]+=op[k]
            need(restored or resets,'WP5 continuation missing fresh reset')
        initial=7936 if local==0 else 0
        need(control_lanes==plan['controls'] and initial<=reset_lanes<=initial+control_lanes
             and current['lane_integrations']<=plan['lane_integrations']
             and current['lane_forwards']<=plan['max_lane_forwards']
             and current['solver_attempts']<=plan['max_solver_attempts']
             and current['positive_trials']<=plan['max_positive_trials']
             and extra<=plan['max_extra_lane_forwards'],'WP5 continuation operation cap')
        for k in counts:counts[k]+=current[k]
        total_controls+=control_lanes;total_resets+=reset_lanes;corrections+=extra
    _,_,allocated,serialized=t.WP5EvidenceCapture.allocation(slot)
    import os
    fs=os.statvfs(slot);free=fs.f_bavail*fs.f_frsize
    need(total_controls==plan['block_controls'] and
         max(allocated,serialized)+plan['stop_bytes']<=plan['attempt_bytes'] and
         free>=plan['reserve_bytes']+plan['stop_bytes'],'WP5 continuation final storage cap')
    return dict(block_review_complete=True,reviewed_rollouts=len(pins),retention=retention,
        journal=status,monitor=monitor,candidate=candidate,counters=result['counters'],
        operation_counts=counts,actual_logical_controls=total_controls,actual_reset_lanes=total_resets,
        correction_lane_forwards=corrections,allocated_bytes=allocated,serialized_bytes=serialized,
        free_bytes=free,worker_metrics=result,committed=False,runtime_authorized=False,
        scientific_acceptance=False,retry_allowed=False)


def read_wp5_exit(slot,auth,monitor,accounting):
    """Cold final-exit integrity check after the entire worker group is quiescent.

    The expensive independent arithmetic is executed from durable packets by
    read_transaction inside the monitored worker. Rebind its exact monitored
    receipt, journal, update manifests and final typed state here; do not run a
    third redundant full physical/gradient replay. This remains a held
    candidate integrity receipt, not a production or scientific acceptance.
    """
    import numpy as np
    from pathlib import Path
    from . import lf1_p1_transaction as t
    from .lf1_p1_chain import manifest,read_packet,MANIFEST_CAP
    from .lf1_p1_state import CAP,read_state
    from .lf1_p0 import PILOT_JOURNALS,read_journal,replay
    from .lf1_r4_candidate import wp5_contract,WP5_PILOT_SCOPE
    from .lf1_r4_diagnostic_binding import canon,sha
    from .native_qualification import exact_json
    pilot=auth.get('scope')==WP5_PILOT_SCOPE
    recovered='original_plan_sha256' in auth
    slot=Path(slot)
    sealed=exact_json(t._stop_log_bytes(slot/'plan.json')) if pilot else None
    scale_aware_ratio=pilot and recovered and 'ratio_rel' in sealed['contract']['learner_acceptance']
    plan=wp5_contract(pilot_native=pilot,scale_aware_ratio=scale_aware_ratio)
    need(auth.get('learner_acceptance_sha256')==sha(canon(plan['learner_acceptance']))
         and (pilot or auth.get('numerical_approved') is True) and auth.get('prospective_resource_only') is True
         and auth.get('production_authorized') is False,'WP5 final Owner numerical proposal binding')
    need(accounting['plan_sha256']==auth['plan_sha256'] and accounting['within_limits'] is True
         and accounting['marker_sha256'] is None and accounting['missing_shards']==0
         and accounting['incomplete_pairs']==0 and not accounting['pending'] and not accounting['issues']
         and (accounting.get('completed_physical_controls')==0 and accounting['recovered_training_rows']==plan['controls']
              and not any(accounting['recorded_complete_counts'].values()) if recovered else
              accounting.get('completed_physical_controls')==plan['controls']
              if accounting.get('lane_local') is True else
              accounting['recorded_complete_counts']['lane_integrations']==plan['lane_integrations']),
         'WP5 final physical accounting')
    need(monitor['resources']['sample_limits_verified'] is True,'WP5 final sampled GPU resource gate')
    log=t._stop_log_bytes(slot/'monitor'/'worker.log')
    need(sha(log)==monitor['warnings']['log_sha256'],'WP5 final monitored log identity')
    if auth.get('search_rule') is not None:
        need(auth['search_rule']==WP5_R5_SEARCH_RULE and
             log.decode().splitlines().count('WP5_R5_INITIAL_RESET_GATE_PASS lanes='+str(plan['lanes']))==1,
             'WP5 R5 final initial reset gate identity')
    prefix='WP5_COLD_REVIEW_RECEIPT '
    markers=[x[len(prefix):].encode() for x in log.decode().splitlines() if x.startswith(prefix)]
    need(len(markers)==1,'WP5 final unique monitored cold review receipt')
    receipt=exact_json(markers[0])
    need(canon(receipt)==markers[0] and set(receipt)=={'auth','candidate'}
         and receipt['auth']==auth,'WP5 final worker review authority')
    record=manifest(slot/'candidate.json',receipt['candidate'],MANIFEST_CAP)
    need(set(record)=={'header','transaction','collected','candidate','independent_review',
         'candidate_transitions','candidate_updates','committed','production_authorized','scientific_acceptance'} |
         ({'pilot_worker_metrics'} if pilot else set())
         and all(record[k] is False for k in ('committed','production_authorized','scientific_acceptance'))
         and record['candidate_transitions']==plan['controls'] and record['candidate_updates']==plan['updates'],
         'WP5 final candidate scope')
    header=record['header']
    need(header['contract']==auth['plan_sha256'] and
         header['lineage']==auth.get('original_plan_sha256',auth['plan_sha256']) and header['block']==1,
         'WP5 final candidate plan')
    if pilot:
        need((recovered or sealed.get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1')==
             (accounting.get('lane_local') is True),'WP5 final lane-local plan/accounting identity')
        need(sha(canon(sealed))==auth['plan_sha256'] and sealed['contract']==plan and
             header['source']==sealed['source']==auth['head'] and
             header['seed_sha']==sealed['seed_sha256'] and header['schema']==PILOT_JOURNALS[int(recovered)],
             'WP5 pilot final source and seed')
    rows=read_journal(slot/'journal.jsonl');status=replay(header,rows)
    need(status==accounting['training_prefix'] and status['completed_rollouts']==1
         and status['completed_collection_controls']==status['charged_control_cap']==(0 if recovered else plan['controls'])
         and (not recovered or status['recovered_training_rows']==plan['controls'])
         and status['attempted_updates']==status['completed_updates']==plan['updates']
         and status['pending']==('snapshot' if pilot else 'collect'),'WP5 final one-rollout journal')
    tx=manifest(slot/'optimizer_00'/'manifest.json',record['transaction'],MANIFEST_CAP)
    need(tx['schema']=='LF1_WP5_SHARDED_OPTIMIZER_1' and tx['rollout']==0
         and tx['before']==header['initial'] and tx['collected']==record['collected']
         and tx['candidate']==record['candidate'],'WP5 final transaction identity')
    final=read_packet(slot/'states'/'boundary_01.leaf',record['candidate'],CAP)
    read_state(np,final,record['candidate']['sha256'],1,pilot_held=pilot)
    collected=read_packet(slot/'states'/'collected_00.leaf',record['collected'],CAP)
    read_state(np,collected,record['collected']['sha256'],0,pilot_held=pilot)
    review=record['independent_review'];edge=review['state_edge']
    need(edge['typed_state_edges_verified'] is True and edge['before']==header['initial']
         and edge['collected']==record['collected']['sha256'] and edge['after']==record['candidate']['sha256']
         and review['typed_optimizer_chain_verified'] is True and review['committed'] is False,
         'WP5 final cold state identity')
    completed=[x['event'] for x in rows if x['event']['kind']=='sgd_end']
    updates=review['updates']
    need(len(completed)==len(updates)==len(tx['updates'])==plan['updates'],
         'WP5 final update inventory')
    for i,(event,report,identity) in enumerate(zip(completed,updates,tx['updates'])):
        need(event['update']==i and event['metrics']==identity['sha256']==report['manifest']
             and report['edge']['adam_count']==i+1
             and report['numerical']['existing_numerical_limits_pass'] is True,
             'WP5 final update identity')
        actual=manifest(slot/'optimizer_00'/('update_%02d'%i)/'manifest.json',identity,MANIFEST_CAP)
        need(actual['update']==i,'WP5 final retained manifest')
        gate=t.wp5_learning_gate(np,report['numerical']['gradient_reference'],
                                adam=report['adam'],loss=report['loss_reference'],pilot_held=pilot,
                                scale_aware_ratio=scale_aware_ratio)
        need(gate==report['learner_proposal'] and all(gate[k] is True for k in
             ('gradient_proposal_pass','adam_proposal_pass','loss_proposal_pass')),
             'WP5 final learner proposal')
    need(rows[-1]['event']==dict(kind='rollout_end',rollout=0,after=record['candidate']['sha256']),
         'WP5 final candidate journal edge')
    physical_pilot={}
    if pilot:
        measured=manifest(slot/'pilot_worker_metrics.json',record['pilot_worker_metrics'],MANIFEST_CAP)
        gate=exact_json(t._stop_log_bytes(slot/'pilot_pre_sgd.json'))
        metrics=review['pilot_metrics']
        exposure=accounting['recovered_physical_accounting'] if recovered else dict(
            correction_lane_forwards=accounting['c2_completed_correction_lane_forwards'],
            lane_integrations=accounting['recorded_complete_counts']['lane_integrations'],
            partial_terminal_count=accounting.get('partial_terminal_count'))
        need(gate['plan_sha256']==auth['plan_sha256'] and gate['rows']==plan['controls']
             and gate['optimizer_updates']==0 and gate['pre_sgd_manifest_sha256']==tx['pre_sgd']
             and measured['correction_lane_forwards']==exposure['correction_lane_forwards']
             and measured['resources']['within_budget'] is True
             and metrics['adam_count']==plan['updates'] and metrics['checkpoint_sha256']==record['candidate']['sha256']
             and metrics['reset_lanes']==sum(review['reset_counts'])
             and metrics['changed_parameter_elements']>0,'WP5 pilot final measured evidence')
        if accounting.get('lane_local') is True:
            need(metrics['lane_integrations']==exposure['lane_integrations'] and
                 metrics['partial_terminal_count']==exposure['partial_terminal_count'] and
                 0<=metrics['intervened_lane_substeps']<=metrics['lane_integrations']<=plan['lane_integrations'],
                 'WP5 final actual duration/learning accounting')
        physical_pilot=dict(pilot_metrics=metrics,collection_gate=gate,worker_metrics=measured)
    return dict(schema='LF1_WP5_FINAL_EXIT_REVIEW_1',candidate_receipt=receipt['candidate'],
                journal_sha256=status['journal_sha256'],transaction_sha256=record['transaction']['sha256'],
                candidate_sha256=record['candidate']['sha256'],candidate_counters_verified=True,
                monitored_cold_review_bound=True,all_learner_proposals_pass=True,
                sampled_gpu_limits_verified=True,physical_accounting_verified=True,
                actual_resource_qualified=False,numerical_approved=True,candidate_eligible=False,
                committed=False,production_authorized=False,scientific_acceptance=False,retry_allowed=False,
                **physical_pilot)


def read_wp4_stop(slot,plan_sha256,*,retained=False):
    """Read actual durable prefixes; absence or pending BEGIN is not success."""
    from pathlib import Path
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_r4_diagnostic_binding import canon
    slot=Path(slot)
    need(type(retained) is bool,'WP4 operation scope')
    order=[] if retained else [(k,i,p) for i in range(2) for k in ('policy','control') for p in ('begin','end')]
    order += [(k,i,p) for k,n in (('rng_replay',0 if retained else 2),('backward',1)) for i in range(n) for p in ('begin','end')]
    if retained:
        need(not any((slot/n).exists() or (slot/n).is_symlink() for n in ('physical','collection')),
             'WP4 retained scope prohibits new physical/collection evidence')
    activity=slot/'activity'
    seen=[];names=set()
    if activity.exists():
        need(activity.is_dir() and not activity.is_symlink(),'WP4 activity directory')
        names={x.name for x in activity.iterdir()}
        for j,(k,i,p) in enumerate(order):
            name='%02d.json'%j
            if name not in names:break
            need(_stop_log_bytes(activity/name)==canon(dict(plan_sha256=plan_sha256,kind=k,index=i,phase=p)),
                 'WP4 activity journal identity')
            seen.append((k,i,p));names.remove(name)
        need(not names,'WP4 noncontiguous activity journal')
    physical=slot/'physical'/'controls';ops=[]
    if physical.exists():
        need(physical.is_dir() and not physical.is_symlink(),'WP4 STOP physical directory')
        names={x.name for x in physical.iterdir()}
        need(names in (set(),{'00'},{'00','01'}),'WP4 STOP control inventory')
        for i in range(len(names)):
            control=physical/('%02d'%i)
            need(control.is_dir() and not control.is_symlink(),'WP4 STOP control directory')
            if (control/'operations').exists():
                ops.append(read_wp2_operations(control/'operations',plan_sha256,i,full_control=True,wp4=True))
            else:ops.append(dict(control_index=i,actual_completion_known=False))
    counts={k:sum(x.get(k,0) for x in ops) for k in
            ('host_forwards','host_integrations','solver_attempts','positive_trials')}
    need(counts['host_forwards']<=22 and counts['host_integrations']<=20 and
         counts['solver_attempts']<=264 and counts['positive_trials']<=1584,'WP4 STOP physical budget')
    if retained:
        need(not ops and not any(counts.values()),'WP4 retained zero physical operations')
    return dict(activity_complete=seen==order,activity_events=len(seen),physical_operations=ops,completed_counts=counts,
        policy_draws_completed=sum(k=='policy' and p=='end' for k,i,p in seen),
        replay_draws_completed=sum(k=='rng_replay' and p=='end' for k,i,p in seen),
        backward_completed=sum(k=='backward' and p=='end' for k,i,p in seen),
        pending_activity=list(seen[-1]) if seen and seen[-1][2]=='begin' else None,
        actual_completion_known=seen==order and len(ops)==(0 if retained else 2) and all(x['operation_sequence_complete'] for x in ops),
        reserved_caps=dict(controls=0 if retained else 2,forwards=0 if retained else 22,
            integrations=0 if retained else 20,solver_attempts=0 if retained else 264,
            positive_trials=0 if retained else 1584,policy_draws=0 if retained else 2,
            rng_replay_draws=0 if retained else 2,backward_attempts=1),
        retry_allowed=False,optimizer_updates=0,committed_training_transitions=0)


def read_wp4_retained_physical(slot,inputs,limits,metadata,collection_receipt):
    """Read consumed R3 physical and durable STOP evidence; never dispatch."""
    from pathlib import Path
    from .lf1_p1_chain import read_packet
    from .native_qualification import exact_json
    slot=Path(slot)
    plan='68daebc9649cdb3894b9a4684a0f4e73c736d53cdc29047011f07ac5203c2df4'
    stopped=exact_json(read_packet(slot/'stop.json',dict(bytes=3260,
        sha256='69e715883f26805cf171b959ab369087f2133e86bc260ca65ba2634c511291c8'),65536))
    need(stopped['auth']['plan_sha256']==plan and stopped['child']['group_quiescent'] is True and
         stopped['pre_sgd_probe_complete'] is False and stopped['retry_allowed'] is False,
         'WP4 consumed R3 STOP identity')
    account=read_wp4_stop(slot,plan)
    need(account==stopped['stop_accounting'] and account['activity_events']==12 and
         account['pending_activity'] is None and account['backward_completed']==0 and
         account['policy_draws_completed']==account['replay_draws_completed']==2 and
         account['completed_counts']==dict(host_forwards=22,host_integrations=20,solver_attempts=91,
                                          positive_trials=175) and
         len(account['physical_operations'])==2 and
         all(x['operation_sequence_complete'] for x in account['physical_operations']),
         'WP4 retained historical operation reconciliation')
    result=read_wp4_physical_prefix(slot/'physical',plan,inputs,limits,metadata,
        collection_out=slot/'collection',collection_receipt=collection_receipt,adaptive=True)
    need(result['two_control_physical_prefix_complete'] and result['collection_Data_transport_verified'],
         'WP4 retained historical physical gate')
    return result


def wp4_dictionary(flat,prefix):
    """Reconstruct only exact persisted dictionary paths, no eval of source."""
    import ast,re
    token=re.compile(r"\[('(?:[^'\\]|\\.)*')\]")
    result={}
    count=0
    for key,value in flat.items():
        if not key.startswith(prefix):continue
        path=key[len(prefix):]
        parts=[]
        while path:
            m=token.match(path)
            need(m is not None,'WP4 persisted dictionary path '+key)
            parts.append(ast.literal_eval(m.group(1)));path=path[m.end():]
        need(bool(parts),'WP4 empty dictionary path')
        d=result
        for part in parts[:-1]:
            d=d.setdefault(part,{})
            need(type(d) is dict,'WP4 dictionary collision')
        need(parts[-1] not in d,'WP4 duplicate dictionary path')
        d[parts[-1]]=value;count+=1
    need(count>0,'WP4 missing dictionary section '+prefix)
    return result

def read_wp4_runtime(root,slot,seal,auth,c,evidence):
    """Independent host-only persisted replay; no second policy draw or gradient."""
    from pathlib import Path
    from types import SimpleNamespace
    import ast,re
    from . import native_qualification as nq,lf1_r4_diagnostic_binding as b
    from .lf1_p1_transaction import _stop_log_bytes
    from .lf1_p1_chain import read_packet
    from .lf1_r4_r15_raw_research import source_reader
    from .fullstate import decode_leaf_packet
    slot=Path(slot)
    from .lf1_r4_candidate import WP4_R3_SLOT,WP4_SCOPE,WP4_RETAINED_SCOPE
    retained=auth['scope']==WP4_RETAINED_SCOPE
    need(auth['scope'] in (WP4_SCOPE,WP4_RETAINED_SCOPE) and auth['scope']==seal['scope'] and
         auth['plan_sha256']==seal['plan_sha256'],'WP4 runtime review scope')
    def doc(path):return nq.exact_json(_stop_log_bytes(path))
    def identity(path):
        raw=_stop_log_bytes(path)
        return dict(bytes=len(raw),sha256=b.sha(raw))
    inputs=b._historical_inputs(root,seal['r15_archive'])
    need(inputs['receipts']==seal['plan']['r15_input_receipts'],'WP4 runtime review archive')
    with source_reader(root,seal['r15_archive']) as get:initial_raw=get('N4_initial.leaf',7051706)
    need(b.sha(_stop_log_bytes(slot/'binding.json'))==seal['binding_sha256'],'WP4 runtime binding digest')
    restore=doc(slot/'restore.json')
    for k in ('original_template_roundtrip','lane_environment_roundtrip','M1_promotion_verified','actual_restore_verified'):
        need(restore[k] is True,'WP4 runtime restore '+k)
    candidate=doc(slot/'candidate.json')
    historical=Path.home()/WP4_R3_SLOT if retained else slot
    col=historical/'collection';back=slot/'backward'
    ci=identity(col/'manifest.json');bi=identity(back/'manifest.json')
    if retained:
        need(ci==seal['plan']['retained_learning']['collection'] and
             identity(back/'input.leaf')==seal['plan']['retained_learning']['input'],
             'WP4 runtime exact historical backward input')
    need(ci==candidate['collection'] and bi==candidate['backward'],'WP4 runtime manifest identity')
    carry=read_wp4_carry(col,ci,initial_raw=initial_raw,inputs=inputs)
    if retained:
        physical=read_wp4_retained_physical(historical,inputs,c['limits'],evidence['setup'],ci)
    else:
        physical=read_wp4_physical_prefix(slot/'physical',auth['plan_sha256'],inputs,c['limits'],evidence['setup'],
            collection_out=col,collection_receipt=ci,adaptive=seal['plan'].get('search_rule')=='DYADIC_FIRST_FIVE_PREDICTED_LAST_TRIAL_V1')
    transport=read_wp4_backward(back,bi,col,ci)
    need(carry==candidate['carry'] and physical==candidate['physical'] and transport==candidate['transport']
         and physical['two_control_physical_prefix_complete'] and physical['collection_Data_transport_verified']
         and carry['archived_initial_source_verified'],'WP4 runtime independent physical/learning transport')
    manifest=doc(back/'manifest.json')['artifacts']
    def leaves(name):return decode_leaf_packet(np,read_packet(back/name,manifest[name],16777216))[1]
    a=leaves('input.leaf');g=leaves('gae.leaf');z=leaves('output.leaf')
    # Only the observed typed dictionary paths and Transition field roots are
    # reconstructed; no eval, producer object, or JAX template needed.
    prefix="['data']"
    data=SimpleNamespace(**{k:wp4_dictionary(a,prefix+'.'+k) for k in ('observation','next_observation','extras')},
        **{k:a[prefix+'.'+k] for k in ('action','reward','discount')})
    learner="['learner']"
    weights={k[len(learner):]:v for k,v in a.items() if k.startswith(learner+"['params']") or
             k.startswith(learner+"['normalizer']")}
    metrics={k:v for k,v in z.items() if k.startswith("['metrics']")}
    forward=read_wp4_learning(np,data,weights,wp4_dictionary(g,''),wp4_dictionary(z,"['witness']"),metrics,c['limits'])
    need(forward==candidate['forward'] and forward['forward_existing_limits_pass'] is True,
         'WP4 independent persisted forward replay')
    accounting=read_wp4_stop(slot,auth['plan_sha256'],retained=retained)
    need(accounting['activity_complete'] and accounting['actual_completion_known']
         and accounting['completed_counts']['host_forwards']==(0 if retained else 22)
         and accounting['completed_counts']['host_integrations']==(0 if retained else 20)
         and accounting['policy_draws_completed']==accounting['replay_draws_completed']==(0 if retained else 2)
         and accounting['backward_completed']==1,'WP4 completed operation reconciliation')
    sampling=candidate['sampling']
    need(sampling['samples']==2 and sampling['rng_replay_draws']==(0 if retained else 2)
         and sampling['pinned_rng_replay'] is (not retained)
         and sampling['behavior_density_max_error']<=c['limits']['logprob_abs']
         and candidate['gradient_norm']==transport['gradient_norm']
         and candidate['optimizer_updates']==candidate['committed_training_transitions']==0,
         'WP4 runtime sampling/gradient receipt')
    warnings=doc(slot/'warnings.json')
    need(not any('scatter inputs have incompatible types' in x['message'] for x in warnings['warnings']),
         'WP4 persisted precision warning')
    total=wp4_artifact_total(slot,seal['resources']['artifact_bytes'])
    comparison=None
    if retained:
        comparison,_=wp4_gradient_reference(np,a,actual=z)
        need(comparison['comparison']['comparison_complete'] and
             comparison['comparison']['actual_gradient_elements']==457979,
             'WP4 retained independent gradient comparison inventory')
    result=dict(carry=carry,physical=physical,backward=transport,forward=forward,
        activity=accounting,aggregate_artifact_bytes=total,worker_rng_replay_reported=not retained,
        independent_prng_arithmetic_verified=False,independent_gradient_origin_verified=False,
        reward_recomputed=False,scientific_acceptance=False,production_authorized=False)
    if retained:result['gradient_comparison']=comparison
    return result
