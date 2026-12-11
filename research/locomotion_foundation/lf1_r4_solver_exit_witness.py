"""HELD, source-pinned single-solve exit witness; no native wiring or authority.

The original R15 solver and CPU-style line-search adapter are not modified.
This projection returns additional values from the *same* solve, not a
second solve or counterfactual. It is source preparation only.
"""
import ast
import hashlib
import numpy as np
from .lf1_r4_solver_witness import need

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

def exit_flags(niter, improvement, gradient, tolerance):
    """Independent classification, not a solver convergence threshold change."""
    need(type(niter) is int and 0<=niter<=3,'solver iterations')
    need(np.isfinite(tolerance) and tolerance>0 and np.isfinite(gradient) and gradient>=0,'solver metric domain')
    need(np.isfinite(improvement) or (niter==0 and np.isposinf(improvement)),'solver improvement domain')
    flags=dict(iteration_cap=niter>=3,improvement_stop=bool(improvement<tolerance),gradient_stop=bool(gradient<tolerance))
    need(any(flags.values()),'solver did not meet a termination predicate')
    return dict(flags=flags,negative_improvement=bool(improvement<0),
        solver_convergence_verified=False,causal_attribution_verified=False)

def read_exit_witness(w, mass, trace):
    """Read a single observed solve, independent residuals, exact returned leaves.

    Raw +inf prev_cost is legitimate only at the initial context (niter=0).
    No new tolerance is introduced for force/gradient differences.
    """
    fields={'warm_input','warm_cost','smooth_cost','initial_qacc','initial_cost','initial_grad',
        'qacc','Ma','Jaref','grad','efc_force','qfrc_constraint','active','efc_D','efc_frictionloss',
        'cost','prev_cost','solver_niter','scaled_improvement','scaled_gradient','tolerance','meaninertia',
        'iteration_cap','improvement_stop','gradient_stop'}
    need(type(w) is dict and set(w)==fields,'exit witness inventory')
    def arr(x,shape,kind='f'):
        need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype.kind==kind
             and (kind!='f' or x.dtype==np.float32),'exit array shape/type')
        return x
    def finite(x,shape):
        x=arr(x,shape);need(np.isfinite(x).all(),'exit finite');return x
    v={k:finite(w[k],(35,)).astype(np.float64) for k in
        ('warm_input','initial_qacc','initial_grad','qacc','Ma','grad','qfrc_constraint')}
    f={k:finite(w[k],(96,)).astype(np.float64) for k in ('Jaref','efc_force','efc_D','efc_frictionloss')}
    arr(w['active'],(96,),'b')
    need(np.all(f['efc_D']>=0) and np.all(f['efc_frictionloss']>=0),'constraint parameters')
    for k,shape in (('qacc',(35,)),('qfrc_constraint',(35,)),('efc_force',(96,))):
        need(finite(trace[k],shape).tobytes()==w[k].tobytes(),'same solve '+k)
    n=arr(w['solver_niter'],(),'i').item()
    for k in ('warm_cost','smooth_cost','initial_cost','cost','scaled_gradient','tolerance','meaninertia'):
        finite(w[k],())
    prev=arr(w['prev_cost'],()).item(); imp=arr(w['scaled_improvement'],()).item()
    need(np.isfinite(prev) or (n==0 and np.isposinf(prev)),'previous cost')
    need(w['meaninertia'].item()>0,'inertia scale')
    result=exit_flags(n,imp,w['scaled_gradient'].item(),w['tolerance'].item())
    for k,expected in result['flags'].items():
        need(arr(w[k],(),'b').item() is expected,'exit predicate '+k)
    warm=bool(w['warm_cost']<w['smooth_cost'])
    initial=w['warm_input'] if warm else finite(trace['qacc_smooth'],(35,))
    need(initial.tobytes()==w['initial_qacc'].tobytes(),'warmstart selection')
    m=finite(mass,(35,35)).astype(np.float64)
    need(np.array_equal(m,m.T),'mass symmetry')
    fs=finite(trace['qfrc_smooth'],(35,)).astype(np.float64)
    jac=finite(trace['efc_J'],(96,35)).astype(np.float64)
    aref=finite(trace['efc_aref'],(96,)).astype(np.float64)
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
