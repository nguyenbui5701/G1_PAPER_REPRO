"""R3 HELD same-solve producer and independent reader, no runtime entrypoint.

Keep consumed R1/R2 runtime byte-identical. The projected forward uses the
already-bound MJX functions; no extra solve, reset, integration or endpoint carry.
Actual native equivalence, authority, resource admission and warning origin are
NOT established by this module.
"""
import ast
import hashlib
import re
import numpy as np
from . import lf1_r4_solver_exit_witness as w
from .lf1_r4_solver_witness import need, STEPS, DT
from .lf1_r4_solver_attribution import capture_pair

FORWARD_BLOB='07f33a90c8ed68bc545ba47bfb78d4bfb8db1f52'
ITERATION_LOG_SHA='2cb6074180cd73f9ed1282d4f3bfd9e73b906214e763983472444ebf5d09c9ae'
POINT_CAP=7
SOLVES_PER_CONTROL=11
PACKET_CAP=4*1024*1024
# Existing arithmetic is not changed; this is proposed evidence capacity only.


def traced_alpha(jax,jp,point,gtol,budget,zero):
    """Functional trace of exact pinned CPU-style alpha algorithm.

    Original budget 5 can evaluate up to 7 points (last bracket update).
    Return original selected alpha, actual evaluated point prefix, count.
    No extra point evaluations. Future native parity still mandatory.
    """
    need(budget==5,'R3 line-search budget')
    lax=jax.lax
    log=jp.zeros((POINT_CAP,4),dtype=zero.dtype)
    def evaluate(a,log,n):
        p=point(a)
        return p,log.at[n].set(p),n+1
    def step(p,log,n):
        a=p[0]-p[2]/jp.where(p[3]>0,p[3],jp.asarray(1e-15,dtype=p.dtype))
        return evaluate(a,log,n)
    p0,log,n=evaluate(zero,log,jp.asarray(0,jp.int32))
    p1,log,n=step(p0,log,n)
    p1=jp.where(p0[1]<p1[1],p0,p1)
    direction=jp.where(p1[2]<0,1,-1)
    def cond(st):
        a,b,n,moved,log=st
        return (n<budget)&(jp.abs(a[2])>=gtol)&(a[2]*direction<=-gtol)
    def body(st):
        a,b,n,moved,log=st
        aa,log,n=step(a,log,n)
        return aa,a,n,jp.asarray(True),log
    p1,p2,count,moved,log=lax.while_loop(cond,body,(p1,p1,n,jp.asarray(False),log))
    def bracket(args):
        a,b,n,log=args
        an,log,n=step(a,log,n);bn=a
        def update(p,pn,cs,log,n):
            changed=jp.asarray(False)
            for c in cs:
                take=((p[2]<c[2])&(c[2]<0))|((p[2]>c[2])&(c[2]>0))
                p=jp.where(take,c,p)
                changed=changed|take
            pn,log,n=lax.cond(changed,lambda z:step(*z),lambda z:(pn,z[1],z[2]),(p,log,n))
            return p,pn,changed,log,n
        def cond2(st):return (st[4]<budget)&~st[5]
        def body2(st):
            a,b,an,bn,n,done,alpha,log=st
            mid,log,n=evaluate(.5*(a[0]+b[0]),log,n);cs=(an,bn,mid)
            valid=jp.stack([jp.abs(c[2])<gtol for c in cs]);costs=jp.stack([c[1] for c in cs])
            best=jp.argmin(jp.where(valid,costs,jp.inf));converged=jp.any(valid)
            def finish(_):return a,b,an,bn,n,jp.asarray(True),jp.stack(cs)[best,0],log
            def advance(_):
                aa,aan,ca,ll,nn=update(a,an,cs,log,n)
                bb,bbn,cb,ll,nn=update(b,bn,cs,ll,nn)
                return aa,bb,aan,bbn,nn,~(ca|cb),mid[0],ll
            return lax.cond(converged,finish,advance,operand=None)
        a,b,an,bn,n,done,alpha,log=lax.while_loop(cond2,body2,(a,b,an,bn,n,jp.asarray(False),zero,log))
        best=jp.where(a[1]<=b[1],a,b)
        return jp.where(done,alpha,jp.where(best[1]<p0[1],best[0],zero)),log,n
    return lax.cond((jp.abs(p1[2])<gtol)|(count>=budget)|~moved,
                    lambda z:(z[0][0],z[3],z[2]),bracket,(p1,p2,count,log))


def replay_alpha(points,count,gtol,selected,tiny):
    """Independent host replay of branch decisions from actual evaluated points.

    Requested-alpha arithmetic differences are reported, not tolerance gates.
    Decisions, consumed prefix and selected alpha are checked exactly.
    """
    need(isinstance(points,np.ndarray) and points.dtype==np.float32 and points.shape==(POINT_CAP,4)
         and np.isfinite(points).all() and type(count) is int and 0<=count<=POINT_CAP,'R3 search packet')
    need(np.isfinite(gtol) and gtol>=0 and np.isfinite(selected),'R3 search scalar')
    need(points[count:].tobytes()==np.zeros_like(points[count:]).tobytes(),'R3 search padding')
    if tiny:
        need(count==0 and np.float32(selected).tobytes()==np.float32(0.).tobytes(),'R3 tiny search')
        return dict(evaluations=0,request_alpha_error_max=0.,branch_replay=True)
    pos=0;errors=[]
    def point(alpha):
        nonlocal pos
        need(pos<count,'R3 missing search point')
        p=points[pos];pos+=1
        errors.append(abs(float(p[0])-float(alpha)))
        return p
    def step(p):
        den=p[3] if p[3]>0 else np.float32(1e-15)
        return point(np.float32(p[0]-p[2]/den))
    p0=point(np.float32(0.))
    need(p0[0].tobytes()==np.float32(0.).tobytes(),'R3 initial search point')
    a=step(p0);a=p0 if p0[1]<a[1] else a;b=a
    direction=1 if a[2]<0 else -1;moved=False
    while pos<5 and abs(a[2])>=gtol and a[2]*direction<=-gtol:
        a,b=step(a),a;moved=True
    if abs(a[2])<gtol or pos>=5 or not moved:
        result=a[0]
    else:
        an,bn=step(a),a;done=False;result=np.float32(0.)
        def update(p,pn,cs):
            changed=False
            for c in cs:
                take=(p[2]<c[2]<0) or (p[2]>c[2]>0)
                if take:p=c;changed=True
            return p,step(p) if changed else pn,changed
        while pos<5 and not done:
            mid=point(np.float32(.5)*np.float32(a[0]+b[0]));cs=(an,bn,mid)
            valid=[i for i,c in enumerate(cs) if abs(c[2])<gtol]
            if valid:
                result=cs[min(valid,key=lambda i:cs[i][1])][0];done=True
            else:
                a,an,ca=update(a,an,cs);b,bn,cb=update(b,bn,cs)
                done=not(ca or cb);result=mid[0]
        if not done:
            best=a if a[1]<=b[1] else b
            result=best[0] if best[1]<p0[1] else np.float32(0.)
    need(pos==count and np.float32(result).tobytes()==np.float32(selected).tobytes(),'R3 selected alpha/point count')
    return dict(evaluations=count,request_alpha_error_max=max(errors),branch_replay=True)


def project_forward(raw):
    need(type(raw) is bytes and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==FORWARD_BLOB,
         'R3 forward pin')
    src=raw.decode('utf-8')
    n=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='forward']
    need(len(n)==1,'R3 forward definition')
    n=n[0];out=''.join(src.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
    for old,new in [('def forward(m: Model, d: Data) -> Data:','def forward_with_witness(m: Model, d: Data):'),
                    ('    d = d.replace(qacc=d.qacc_smooth)\n    return d',"    raise ValueError('R3 empty constraint scope')"),
                    ('  d = named_scope(solver.solve)(m, d)\n\n  return d','  return named_scope(solve_with_witness)(m, d)')]:
        need(out.count(old)==1,'R3 forward projection anchor');out=out.replace(old,new)
    compile(out,'<R3 forward>','exec')
    return out


def project_solver(raw):
    out=w.project_iteration_solve(raw)
    def rep(old,new):
        nonlocal out
        need(out.count(old)==1,'R3 solver projection anchor');out=out.replace(old,new)
    rep('ctx, alpha = _linesearch_with_alpha(m, d, ctx)','ctx, alpha, points, count, gtol, tiny, smag, ls_tol = _linesearch_with_alpha(m, d, ctx)')
    rep("'valid': history['valid'].at[index].set(True)}",
        """'valid': history['valid'].at[index].set(True),
               'points':history['points'].at[index].set(points),
               'point_count':history['point_count'].at[index].set(count),
               'gtol':history['gtol'].at[index].set(gtol),
               'tiny':history['tiny'].at[index].set(tiny),
               'smag':history['smag'].at[index].set(smag),
               'ls_tol':history['ls_tol'].at[index].set(ls_tol)}""")
    rep("return {**history, **{k: history[k].at[ctx.solver_niter].set(getattr(ctx,k)) for k in fields}}",
        """i=ctx.solver_niter
    imp=_rescale(m,ctx.prev_cost-ctx.cost)
    grad=_rescale(m,math.norm(ctx.grad))
    sentinel=(i==0)&jp.isposinf(imp)
    return {**history, **{k: history[k].at[i].set(getattr(ctx,k)) for k in fields},
            'improvement':history['improvement'].at[i].set(jp.where(sentinel,0.,imp)),
            'initial_inf':history['initial_inf'].at[i].set(sentinel),
            'scaled_gradient':history['scaled_gradient'].at[i].set(grad)}""")
    rep("'valid':jp.zeros((3,),dtype=jp.bool_)}",
        """'valid':jp.zeros((3,),dtype=jp.bool_),
             'points':jp.zeros((3,7,4),dtype=ctx.qacc.dtype),
             'point_count':jp.zeros((3,),dtype=jp.int32),
             'gtol':jp.zeros((3,),dtype=ctx.qacc.dtype),'tiny':jp.zeros((3,),dtype=jp.bool_),
             'smag':jp.zeros((3,),dtype=ctx.qacc.dtype),'ls_tol':jp.zeros((3,),dtype=ctx.qacc.dtype),
             'improvement':jp.zeros((4,),dtype=ctx.qacc.dtype),
             'initial_inf':jp.zeros((4,),dtype=jp.bool_),
             'scaled_gradient':jp.zeros((4,),dtype=ctx.qacc.dtype)}""")
    compile(out,'<R3 solver>','exec')
    return out


def project_adapter(raw):
    out=w.project_alpha_adapter(raw)
    old="""alpha=jax.lax.cond(smag<solver.mujoco.mjMINVAL,lambda _:zero,
                           lambda _:cpu_style_alpha(jax,jp,point,gtol,m.opt.ls_iterations,zero),
                           operand=None)"""
    new="""tiny=smag<solver.mujoco.mjMINVAL
        alpha,points,count=jax.lax.cond(tiny,lambda _:(zero,jp.zeros((7,4),dtype=zero.dtype),jp.asarray(0,jp.int32)),
                           lambda _:traced_alpha(jax,jp,point,gtol,m.opt.ls_iterations,zero),
                           operand=None)"""
    need(out.count(old)==1,'R3 adapter projection anchor');out=out.replace(old,new)
    old='Jaref=ctx.Jaref+jv*alpha),alpha'
    need(out.count(old)==1,'R3 adapter return anchor');out=out.replace(old,old+',points,count,gtol,tiny,smag,jp.asarray(m.opt.ls_tolerance,dtype=zero.dtype)')
    compile(out,'<R3 adapter>','exec')
    return out


def pack_exit(jp,exit):
    """Only the legitimate positive-infinity sentinel may cross as flag+zero."""
    n=exit['solver_niter'];out=dict(exit)
    for k in ('prev_cost','scaled_improvement'):
        flag=(n==0)&jp.isposinf(exit[k])
        out[k]=jp.where(flag,jp.zeros_like(exit[k]),exit[k]);out[k+'_initial_inf']=jp.asarray(flag)
    return out


def unpack_exit(raw,*,research_wide=False):
    need(type(research_wide) is bool,'exit sentinel precision mode')
    dtype=np.float64 if research_wide else np.float32
    out=dict(raw)
    n=out['solver_niter'].item()
    for k in ('prev_cost','scaled_improvement'):
        flag=out.pop(k+'_initial_inf')
        need(isinstance(flag,np.ndarray) and flag.shape==() and flag.dtype==np.bool_,'R3 sentinel flag')
        v=out[k]
        need(isinstance(v,np.ndarray) and v.shape==() and v.dtype==dtype and np.isfinite(v),'R3 sentinel value')
        need(bool(flag)==(n==0),'R3 sentinel chronology')
        if flag:
            need(v.tobytes()==dtype(0.).tobytes(),'R3 sentinel payload')
            out[k]=np.array(np.inf,dtype)
    return out


def read_solve(raw,mass,trace):
    need(set(raw)=={'exit','metadata','history'},'R3 solve inventory')
    ex=unpack_exit(raw['exit']);h=raw['history'];meta=raw['metadata']
    base={k:h[k] for k in w.ITERATION_FIELDS+('alpha','valid')}
    report=w.read_iteration_trace(base,ex,mass,trace,meta)
    n=report['iterations']
    extra={'improvement','initial_inf','scaled_gradient','points','point_count','gtol','tiny','smag','ls_tol'}
    need(set(h)==set(base)|extra,'R3 iteration inventory')
    for k,shape,dt,used in [('improvement',(4,),np.float32,n+1),('initial_inf',(4,),np.bool_,n+1),
        ('scaled_gradient',(4,),np.float32,n+1),('points',(3,7,4),np.float32,n),
        ('point_count',(3,),np.int32,n),('gtol',(3,),np.float32,n),('tiny',(3,),np.bool_,n),
        ('smag',(3,),np.float32,n),('ls_tol',(3,),np.float32,n)]:
        a=h[k]
        need(isinstance(a,np.ndarray) and a.shape==shape and a.dtype==dt and np.isfinite(a).all(),'R3 history '+k)
        need(a[used:].tobytes()==np.zeros_like(a[used:]).tobytes(),'R3 history padding '+k)
    need(np.array_equal(h['initial_inf'],[True,False,False,False]) and h['improvement'][0].tobytes()==np.float32(0.).tobytes(),
         'R3 initial improvement sentinel')
    tol=ex['tolerance'].item()
    chronology=[]
    for i in range(n+1):
        imp=float('inf') if i==0 else float(h['improvement'][i])
        g=float(h['scaled_gradient'][i]);need(g>=0,'R3 gradient metric')
        flags=(i>=3,imp<tol,g<tol)
        need(any(flags)==(i==n),'R3 unreachable solver chronology')
        scale=float(ex['meaninertia'])*35
        chronology.append(dict(index=i,flags=list(flags),
            gradient_metric_error=abs(g-float(np.linalg.norm(h['grad'][i].astype(np.float64)))/scale),
            improvement_metric_error=None if i==0 else abs(imp-(float(h['cost'][i-1])-float(h['cost'][i]))/scale)))
    need(h['scaled_gradient'][n].tobytes()==ex['scaled_gradient'].tobytes(),'R3 final gradient metric')
    if n:need(h['improvement'][n].tobytes()==ex['scaled_improvement'].tobytes(),'R3 final improvement metric')
    searches=[]
    p=w.reference_problem(mass,trace,ex,meta)
    for i in range(n):
        smag=float(h['smag'][i]);ls_tol=float(h['ls_tol'][i])
        need(smag>=0 and ls_tol>0 and bool(h['tiny'][i])==(smag<float(np.float32(1e-15))),'R3 search domain')
        sr=replay_alpha(h['points'][i],int(h['point_count'][i]),h['gtol'][i],h['alpha'][i],bool(h['tiny'][i]))
        direction=h['search'][i].astype(np.float64);acc=h['qacc'][i].astype(np.float64)
        sr.update(search_norm_error=abs(smag-float(np.linalg.norm(direction))),
                  gtol_error=abs(float(h['gtol'][i])-tol*ls_tol*smag*float(ex['meaninertia'])*35))
        comparisons=[]
        for alpha,cost,slope,curvature in h['points'][i,:sr['evaluations']]:
            ev=w.reference_eval(p,acc+float(alpha)*direction)
            comparisons.append(dict(alpha=float(alpha),actual_cost=float(cost),
                independent_source_cost=ev['source_cost'],cost_error=abs(float(cost)-ev['source_cost']),
                slope_error=abs(float(slope)-float(ev['gradient']@direction)),
                curvature_error=abs(float(curvature)-float(direction@ev['hessian']@direction))))
        sr['point_reference']=comparisons;searches.append(sr)
    return dict(iteration=report,chronology=chronology,searches=searches,
                reference=w.compare_reference(ex,mass,trace,meta),runtime_authorized=False,
                scientific_acceptance=False,causal_attribution_verified=False)


def bind_held_forward(solver_module,forward_module,adapter_raw,solver_raw,forward_raw,jax,jp,original_adapter):
    """Private namespace factory only. Does not invoke solver or modify modules.

    Caller must independently qualify imported origins and current installed
    adapter identity; this factory is not an admission or worker entrypoint.
    """
    need(solver_module._linesearch is original_adapter and forward_module.solver is solver_module,'R3 live adapter binding')
    adapter_scope=dict(vars(solver_module),traced_alpha=traced_alpha)
    exec(compile(project_adapter(adapter_raw),'<R3 adapter>','exec'),adapter_scope)
    search=adapter_scope['make_cpu_style_linesearch_with_alpha'](jax,jp,solver_module,original_adapter,35)
    solve_scope=dict(vars(solver_module),_linesearch_with_alpha=search)
    exec(compile(project_solver(solver_raw),'<R3 solver>','exec'),solve_scope)
    forward_scope=dict(vars(forward_module),solve_with_witness=solve_scope['solve_with_iteration_witness'])
    exec(compile(project_forward(forward_raw),'<R3 forward>','exec'),forward_scope)
    return forward_scope['forward_with_witness']


def control_capture(scan,forward,euler,full_m,sample,contact_sample,jp,model,initial,target):
    """Held injected producer: ten forward/Euler pairs + one endpoint solve."""
    def unpack_forward(data):
        solved,ex,meta,h=forward(model,data)
        return solved,dict(exit=pack_exit(jp,ex),metadata=meta,history=h)
    def body(pre,_):
        solved,solver=unpack_forward(pre.replace(ctrl=target))
        mass=full_m(model,solved);physical=sample(solved);contact=contact_sample(solved)
        post=euler(model,solved)
        row=capture_pair(pre,solved,post,mass,physical,jp.asarray)
        row.update(raw_mass=solved.qM,contact=contact)
        return post,dict(physics=row,solver=solver)
    integrated,rows=scan(body,initial,None,length=STEPS)
    endpoint,solver=unpack_forward(integrated)
    keys=('qacc','qfrc_constraint','efc_force','qacc_smooth','qfrc_smooth','efc_J','efc_aref')
    return integrated,dict(physics=dict(trace=rows['physics'],start_qpos=initial.qpos,start_qvel=initial.qvel,
        integrated_qpos=integrated.qpos,integrated_qvel=integrated.qvel,endpoint_qpos=endpoint.qpos,
        endpoint_qvel=endpoint.qvel,target=target,endpoint_physical=sample(endpoint)),
        solver=rows['solver'],endpoint_solver=solver,endpoint_mass=full_m(model,endpoint),
        endpoint_trace={k:jp.asarray(getattr(endpoint,k)) for k in keys})


def decode_packet(raw):
    from .fullstate import decode_leaf_packet
    need(type(raw) is bytes and 0<len(raw)<=PACKET_CAP,'R3 packet bound')
    _,leaves=decode_leaf_packet(np,raw);out={}
    for path,v in leaves.items():
        parts=re.findall(r"\['([a-zA-Z0-9_]+)'\]",path)
        need(1<=len(parts)<=4 and path==''.join("['"+p+"']" for p in parts),'R3 leaf path')
        node=out
        for p in parts[:-1]:
            node=node.setdefault(p,{})
            need(type(node) is dict,'R3 path collision')
        need(parts[-1] not in node,'R3 duplicate leaf');node[parts[-1]]=v
    need(set(out)=={'physics','solver','endpoint_solver','endpoint_mass','endpoint_trace'},'R3 packet inventory')
    return out


def read_control(record,row,lane,tick,expected_start,model,limits,metadata):
    """Independent combined measurement; no historical waiver or safety grant."""
    from .lf1_r4_serial_measurement import serial_measurement
    physical=serial_measurement(record['physics'],row,lane,tick,expected_start,model,limits,metadata)
    def at(x,i):
        if type(x) is dict:return {k:at(v,i) for k,v in x.items()}
        need(isinstance(x,np.ndarray) and x.shape[:1]==(STEPS,),'R3 stacked solve')
        return np.asarray(x[i])
    t=record['physics']['trace']
    reports=[read_solve(at(record['solver'],i),t['mass'][i],at(t['trace'],i)) for i in range(STEPS)]
    reports.append(read_solve(record['endpoint_solver'],record['endpoint_mass'],record['endpoint_trace']))
    return dict(physical=physical,solver_reports=reports,measurement_valid=True,
                logical_solve_records=len(reports),actual_dispatch_proven=False,
                warning_origin_verified=False,causal_attribution_verified=False,
                scientific_acceptance=False,runtime_authorized=False,production_authorized=False)


def prior_retention(root):
    """Read-only exact R1/R2 evidence retention; no old grant reuse."""
    from pathlib import Path
    from . import lf1_r4_diagnostic_runtime as old_runtime, lf1_r4_r2_stop_forensics as old
    from .lf1_r3_archive import safe_path
    from .lf1_p1_chain import read_packet,directory
    root=Path(root).resolve()
    prior=old_runtime.prior_stop_metadata(root)
    for name,(size,digest) in old.PINS.items():
        read_packet(safe_path(root,name),dict(bytes=size,sha256=digest),old_runtime.CAP)
    slot=directory(safe_path(root,old.SLOT));actual=set()
    for path in slot.rglob('*'):
        need(not path.is_symlink(),'R3 prior R2 slot symlink')
        if path.is_file():actual.add(path.relative_to(root).as_posix())
        else:need(path.is_dir(),'R3 prior R2 nonregular')
    need(actual=={k for k in old.PINS if k.startswith(old.SLOT+'/')},'R3 prior R2 inventory')
    return dict(r1_files=len(old_runtime.PRIOR_FILES),r2_files=len(old.PINS),
                r1_metadata=len(prior),r1_consumed=True,r2_consumed=True,
                original_r2_actual_completion=None,retry_allowed=False,runtime_authorized=False)


class WarningWitness:
    """Bounded emission-side provenance. Does not infer overflowing operand.

    Host warning hooks are process-global; use only in future isolated worker,
    not in concurrent application threads. Preserve normal warning emission.
    """
    CAP=32
    def __enter__(self):
        import warnings
        self.rows=[]
        self.scope=warnings.catch_warnings()
        self.scope.__enter__()
        warnings.simplefilter('always')
        original=warnings.showwarning
        def capture(message,category,filename,lineno,file=None,line=None):
            import traceback,linecache
            need(len(self.rows)<self.CAP,'R3 warning evidence capacity')
            self.rows.append(dict(category=category.__name__,message=str(message)[:1024],
                filename=str(filename)[:2048],lineno=int(lineno),
                source_line=(line or linecache.getline(filename,lineno)).strip()[:1024],
                stack=[dict(filename=x.filename[:2048],lineno=x.lineno,function=x.name[:256])
                       for x in traceback.extract_stack(limit=16)[:-1]],
                operand_verified=False))
            original(message,category,filename,lineno,file,line)
        warnings.showwarning=capture
        return self
    def __exit__(self,*args):
        return self.scope.__exit__(*args)
    def receipt(self):
        return dict(warnings=self.rows,warning_count=len(self.rows),
                    overflow_operand_verified=False,warning_origin_verified=False,
                    runtime_authorized=False)
