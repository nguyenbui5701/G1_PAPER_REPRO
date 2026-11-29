"""One focused host qualification. Pure NumPy, AST and pinned read-only inputs.
No JAX, MJX, environment construction, simulator reset or optimizer execution.
"""
import argparse,ast,hashlib,json,os,re,subprocess,sys
from pathlib import Path
from importlib.machinery import PathFinder
from collections import namedtuple
import numpy as np
from . import config as c
from .state import initial,fields_init
from .reward import transition
from .stability import risk,relative
from .instrumentation import actual_batch,reduce,make_held_source,source_row
from .train import constructor_admission,parent_evidence

f=np.float32;i=np.int32
def require(ok,label):
    if not bool(ok):raise RuntimeError('IARL_HOST_'+label)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(root,*args):return subprocess.check_output(['git',*args],cwd=root,timeout=45).decode().strip()
def legacy_core(root):
    tree=ast.parse((root/'m463_coverage_env.py').read_bytes())
    names={'r11_distance','r12_hull_distance','r12_cost','ptr_clear_reward','ptr_clear_risk'}
    assigns={'R12_PAIRS','PTR_CLEAR_FLOATS','PTR_CLEAR_FIELDS'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names
           or isinstance(n,ast.Assign) and any(isinstance(q,ast.Name) and q.id in assigns for q in n.targets)]
    require(len(nodes)==8,'AST_SELECTION')
    ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),'<IARL legacy pure helpers>','exec'),ns)
    return ns
def packed(load=(1.,0.),xi=(.35,0.),right=.20):
    rects=np.asarray([[-.20,0,1,0,0,1,.09,.03],[right,0,1,0,0,1,.09,.03]],f)
    return np.concatenate((np.asarray(load,f),rects.ravel(),np.asarray(xi,f)))
def witness(pre=None,post=None,**kw):
    w=dict(pre_sample=packed() if pre is None else pre,post_sample=packed() if post is None else post,
           quat=np.asarray([1,0,0,0],f),pre_valid=i(1),post_valid=i(1),safe=i(1),track_l=f(1),track_a=f(.75))
    w.update(kw);return w
def source(**kw):
    s=dict(base=f(-0.),command=np.zeros(3,f),event=False,repeat=False,boundary=False,nominal=False,
           terminal=False,timeout=False,coherent=True,live=True,motion=i(0),direction=i(2),tilt=f(0))
    # np scalar booleans, not Python ~False integer bitwise
    s.update(kw)
    return {k:np.asarray(v,np.bool_) if isinstance(v,(bool,np.bool_)) else v for k,v in s.items()}
def producer_schema(w,carry,out):
    # Verify raw producer outputs before stacking/broadcast; never coerce.
    vals={**w,**carry,**out}
    require(set(vals)==set(c.WITNESS)|set(c.CARRY)|set(c.OUTPUT),'PRODUCER_KEYS')
    for k,v in vals.items():
        sh=c.WITNESS.get(k,(8,) if k=='anchor' else ())
        dt=np.dtype(i if k in c.INTS+c.INT_WITNESS+c.INT_OUTPUT else f)
        a=np.asarray(v)
        if a.shape!=sh or a.dtype!=dt:
            raise RuntimeError(f'IARL_PRODUCER {k}: observed shape={a.shape}, dtype={a.dtype}; expected shape={sh}, dtype={dt}')
def run(s,w=None,**kw):
    w=witness() if w is None else w
    carry,out=transition(np,s,w,source(**kw))
    producer_schema(w,carry,out)
    return carry,out
def mode_dtype_fixtures():
    cases=[]
    for shape in ((),(2,3)):
        for mode,loads in enumerate(((0,0),(1,0),(0,1),(1,1))):
            p=np.broadcast_to(packed(loads),(shape+(20,)))
            shift=np.zeros(shape+(2,),f);valid=np.ones(shape,i)
            _,m,_,good=risk(np,p,shift,valid)
            require(m.dtype==np.dtype(i) and m.shape==shape and np.all(m==mode) and np.all(good),'MODE_DTYPE')
            cases.append({'shape':list(shape),'mode':mode,'dtype':str(m.dtype)})
    return cases
def scalar_fixtures(root):
    ns=legacy_core(root);checks=[]
    for loads in ((0,0),(1,0),(0,1),(.5,.5)):
        for xi in ((0,0),(.35,.1),(-.45,-.2)):
            p=packed(loads,xi)
            r,m,_,ok=risk(np,p,np.zeros(2,f),i(1))
            old,mode,good=ns['r12_cost'](np,(p[:2],p[2:18].reshape(2,8),p[18:],f(0),True,True))
            require(ok and good and m==mode and abs(float(r-old))<=2e-6,'R12_RISK_EQUIVALENCE')
            checks.append('risk_'+str(loads)+str(xi))
    q=np.asarray([np.sqrt(.5),0,0,np.sqrt(.5)],f)
    shift,ok=relative(np,q,np.asarray([.4,0,.8],f))
    require(ok and abs(float(shift[0]))<1e-6 and shift[1]>0,'MOVING_FRAME')
    checks.append('moving_frame')
    p=packed((1,0),(.35,.1));p2=packed((0,1),(-.35,-.1))
    x,_,_,a=risk(np,p,np.zeros(2,f),i(1));y,_,_,b=risk(np,p2,np.zeros(2,f),i(1))
    require(a and b and abs(float(x-y))<=2e-6,'MIRROR');checks.append('mirror')
    s=initial(np);s,o=run(s)
    require(o['eligible']==0 and np.signbit(o['delivered']),'SIGNED_ZERO');checks.append('signed_zero')
    s,o=run(s,event=True);require(s['active']==1 and o['opened']==1 and o['delta']==0,'OPEN');checks.append('open')
    p=packed();low=packed((1,0),(-.20,0))
    s,o=run(s,witness(p,low));require(o['stability']>0 and o['priority']<0,'POS_PROGRESS');checks.append('positive_progress')
    s,o=run(s,witness(low,p));require(o['stability']<0,'NEG_PROGRESS');checks.append('negative_progress')
    s,o=run(s,witness(p,low,safe=i(0)));require(o['stability']==0,'UNSAFE_SUPPRESSION');checks.append('unsafe_suppression')
    s,o=run(s,event=True,repeat=True);require(s['age']==0 and s['chain']==4 and o['restarted']==1 and o['delta']==0,'REPEAT');checks.append('repeat')
    for key in ('terminal','timeout','boundary','nominal','coherent','live'):
        z,out=run(s,**{key:False if key in ('coherent','live') else True})
        require(z['active']==0 and out['delta']==0,'CLOSE_'+key);checks.append('close_'+key)
    badw=witness();badw['quat']=np.asarray([0,0,0,0],f)
    _,o=run(s,badw);require(o['bad']==1 and o['delta']==0,'INVALID');checks.append('invalid_quat')
    # One chain, 3 sole, 3 touchdown, 3 transfer rows (no early credit).
    s,_=run(initial(np),event=True)
    old=packed();new=packed((.4,.6),(.20,0))
    for k in range(1,10):
        p=old if k<4 else new
        s,o=run(s,witness(old if k<=4 else new,p,track_l=f(.5),track_a=f(.2)))
        require(o['bad']==0 and bool(o['confirmed'])==(k==9),'TRANSFER_TIMING')
        if k<9:require(o['placement']==o['transfer']==0,'EARLY_CREDIT')
    require(o['placement']>0 and o['transfer']>0 and s['used']==1,'TRANSFER_CREDIT');checks.append('transfer_3_3_3')
    for k in range(8):
        s,o=run(s,witness(new,new,track_l=f(.5),track_a=f(.2)))
        require(o['confirmed']==0,'TAP_REARM')
    checks.append('no_tap_rearm')
    for variant in ('lost_contact','unsafe_transfer','slip','credit_cap'):
        s,_=run(initial(np),event=True)
        if variant=='credit_cap':s['used']=i(2)
        for k in range(1,10):
            p=old if k<4 else new
            if variant=='lost_contact' and k==5:p=old
            if variant=='slip' and k>=7:p=packed((.4,.6),(.20,0),right=.20+.01*(k-6))
            pre=old if k<=4 else (packed((.4,.6),(.20,0),right=.20+.01*(k-7)) if variant=='slip' and k>=7 else new)
            s,o=run(s,witness(pre,p,safe=i(0) if variant=='unsafe_transfer' and k==8 else i(1),track_l=f(.5),track_a=f(.2)))
            require(o['placement']==o['transfer']==0,'NO_CREDIT_'+variant)
        if variant=='unsafe_transfer':require(s['used']==1,'UNSAFE_SLOT')
        checks.append(variant)
    s,_=run(initial(np),event=True)
    for k in range(10):
        s,o=run(s,witness(low,low))
        require(bool(o['complete_event'])==(k==9),'COMPLETE_TIMING')
    require(o['completion']==f(.04) and s['active']==0 and s['completed']==1,'COMPLETE_CREDIT')
    s,_=run(s,event=True,repeat=True)
    for k in range(10):s,o=run(s,witness(low,low))
    require(o['complete_event']==1 and o['completion']==0,'COMPLETE_CAP');checks.append('completion_once')
    s,_=run(initial(np),event=True)
    for k in range(100):s,o=run(s,witness(packed(),packed(),track_l=f(0),track_a=f(0)))
    require(o['eligible']==1 and s['active']==0,'EXPIRY');checks.append('expiry_100')
    s,_=run(initial(np),event=True)
    for k in range(90):s,o=run(s,witness(packed(),packed(),track_l=f(0),track_a=f(0)))
    s,_=run(s,event=True,repeat=True)
    for k in range(59):s,o=run(s,witness(packed(),packed(),track_l=f(0),track_a=f(0)))
    require(o['chain_age']==150 and s['active']==0,'CHAIN_CAP');checks.append('chain_150')
    s,_=run(initial(np),event=True)
    for k in range(80):
        s,o=run(s,witness(packed(),low,track_l=f(0),track_a=f(0)))
    require(abs(float(s['positive_used'])-.05)<2e-7,'DENSE_CAP');checks.append('dense_cap')
    return checks

def batch_fixture(root,motion):
    import m463_push_ppo_train as t
    import m463_instrument_brax as b
    ns=legacy_core(root);data,pre,post,done,bad=t.ptr_stand_lat_fixture_batch(root,motion=motion)
    require(not np.any(bad),'LEGACY_FIXTURE')
    T=namedtuple('Transition','reward discount extras observation next_observation')
    data=T(data.reward,data.discount,data.extras,data.observation,data.next_observation)
    ex=dict(data.extras['state_extras']);shape=c.SHAPE
    # Existing fixture is intentionally tilted 30deg; set synthetic upright
    # gravity and matching PTR CTRL witness, then run the unchanged checker.
    for key,value in (('gx',0.),('gy',0.),('gz',1.),('tilt',0.),('risk',0.)):
        ex['ptr_'+key]=np.full(shape,value,f)
    command=np.asarray([ex['ptr_pre_native_'+str(j)][0,0] for j in range(3)],f)
    shift,_=relative(np,np.asarray([1,0,0,0],f),command)
    def geom(k):
        # Physical synthetic sequence with same retained sample on adjacent rows.
        loads=(1,0) if k%15<4 else (.4,.6)
        rel=(.35 if k%15!=2 else .45,0) if k%15<4 else (.20,0)
        return packed(loads,np.asarray(rel,f)+shift)
    rows=[];s=initial(np);prior=geom(0)
    for k in range(32):
        vals,r,valid=ns['ptr_clear_reward'](np,np.asarray([-.20,0,0],f),np.asarray([.20,0,0],f),
              ex['ptr_base'][0,k],ex['r12_native'][0,k],ex['ptr_scored'][0,k]==1)
        require(valid,'CLEAR_GEOMETRY')
        for key,val in vals.items():
            if key not in ex:ex[key]=np.zeros(shape,f)
            ex[key][:,k]=val
        scalar={key:v[0,k] for key,v in ex.items()}
        w=witness(prior,geom(k));s,out=transition(np,s,w,source_row(np,scalar))
        producer_schema(w,s,out)
        require(out['bad']==0,'ROW_VALID_'+str(k))
        rows.append({**w,**s,**out});prior=geom(k)
    for key in (*c.WITNESS,*c.OUTPUT,*c.CARRY):
        a=np.asarray([row[key] for row in rows]);ex[c.PREFIX+key]=np.broadcast_to(a,shape+a.shape[1:]).copy()
    # Unchanged historical fixture has only required contract extras; add
    # absent fallback witnesses as synthetic zeros, never on real runtime rows.
    for key in ('m463_fallback','m463_repeat_side_fallback'):
        if key not in ex:ex[key]=np.zeros(shape,i)
    for key in c.CARRY:
        a=initial(np)[key]
        pre[c.PREFIX+key]=np.broadcast_to(a,(8192,)+a.shape).copy()
        a=s[key];post[c.PREFIX+key]=np.broadcast_to(a,(8192,)+a.shape).copy()
    # Synthetic exact privileged fields for native tracking reward verification.
    obs=np.zeros((32,115),f);obs[:,:12]=data.observation['state'][0,:,:12]
    obs[:,112:114]=command[:2];obs[:,105]=command[2]
    actor=np.broadcast_to(obs[:,:103],shape+(103,))
    priv=np.broadcast_to(obs,shape+(115,))
    observations={'state':actor,'privileged_state':priv}
    data=data._replace(reward=ex['iarl_delivered'].copy(),extras={'state_extras':ex},observation=observations,next_observation=observations)
    bad=actual_batch(np,data,pre,post,done,done)
    if np.any(bad):
        indices=np.argwhere(bad)
        raise RuntimeError(f'IARL_HOST_ACTUAL_BATCH_{motion}: bad_rows={len(indices)}, first_rows={indices[:16].tolist()}')
    m=reduce(np,data.reward,ex,bad,np.asarray(True))
    require(m['iarl_open']-m['iarl_close']==m['iarl_pending_delta'],'BATCH_PENDING')
    require(m['iarl_committed']==1 and m['iarl_positive_transfer']>0 and m['iarl_completion_credit']>0 and m['iarl_stability_pos']>0 and m['iarl_stability_neg']>0 and m['iarl_priority_neg']>0,'MATERIAL_BATCH')
    # Independently prove the strict schema rejects an int64 mode; never cast it in checker.
    wrong=dict(ex);wrong['iarl_mode']=ex['iarl_mode'].astype(np.int64)
    try:actual_batch(np,data._replace(extras={'state_extras':wrong}),pre,post,done,done)
    except RuntimeError as exc:require(str(exc).startswith('IARL_FIELD mode:'),'MODE_MUTATION_REJECTION')
    else:raise RuntimeError('IARL_HOST_MODE_MUTATION_ACCEPTED')
    # Mutations batched in distinct lanes; each must be rejected independently.
    changes=(('iarl_risk_post',0,2,f(.123)),('iarl_track_l',1,2,f(.5)),
             ('iarl_age',2,2,i(77)),('iarl_safe',3,2,i(0)),('iarl_positive_used',4,2,f(.20)),
             ('iarl_confirmed',5,9,i(0)),('iarl_completion',6,13,f(.01)),
             ('ptr_clear_delivered',7,2,f(.12)),('iarl_delta',8,2,f(.123)),
             ('iarl_eligible',9,0,i(1)))
    dirty=dict(ex)
    for key,lane,tick,val in changes:
        dirty[key]=dirty[key].copy();dirty[key][lane,tick]=val
    reward=data.reward.copy();reward[10,2]+=f(.01)
    bad=actual_batch(np,data._replace(reward=reward,extras={'state_extras':dirty}),pre,post,done,done)
    require(all(np.any(bad[lane]) for lane in range(11)) and not np.any(bad[11:]),'MUTATION_LOCALITY')
    rejected=reduce(np,reward,dirty,bad,np.asarray(False))
    require(rejected['iarl_committed']==0 and rejected['iarl_rejected']==1 and rejected['iarl_net']==0 and rejected['iarl_delta_sum']==0,'REJECTED_REDUCER')
    return dict(motion=motion,rows=int(np.prod(shape)),mutations_rejected=11,legacy_projection=True,
                positive_transfer=int(m['iarl_positive_transfer']),completion=int(m['iarl_completion_credit']),dtype_mutations_rejected=1)

def main():
    import m463_push_ppo_train as t
    import m463_instrument_brax as b
    p=argparse.ArgumentParser()
    p.add_argument('--expected-head',required=True)
    for name in ('checkpoint','restore-report','reward-report'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();root=Path(__file__).resolve().parents[2]
    require(t.ssrpc_static_no_native(),'NATIVE_IMPORT')
    # Separate corrected attempt, prior STOP artifacts must remain unchanged.
    previous=root/'m463_runs/m470_h4_m37_iarl_host_v1_outer.log'
    receipt=root/'m463_runs/m470_h4_m37_iarl_host_v1_outer.receipt.json'
    require(previous.is_file() and not previous.is_symlink() and previous.stat().st_size==1209 and digest(previous)=='5439b21f81f7b327773fc696d48091392a0e8f5795733963a694e61f45d66599','PREVIOUS_LOG')
    require(receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size==310 and digest(receipt)=='15239e96575cff7f6a25b7de6dd220bad975927b5ba0ef445bcab61a8ef14bf3','PREVIOUS_RECEIPT')
    print('IARL_NUMPY_VERSION',np.__version__,flush=True)
    require(git(root,'rev-parse','HEAD')==args.expected_head and git(root,'symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and not git(root,'status','--porcelain','--untracked-files=no'),'HEAD')
    require(not re.search(rb'(?m)^[A-Z0-9_]+_GO:.*$',(root/'G1_RESEARCH_RULES.md').read_bytes()),'ACTIVE_MARKER')
    require(git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md')==git(root,'rev-parse',c.BASE+':G1_RESEARCH_RULES.md'),'ROOT_IDENTITY')
    legacy=('m463_coverage_env.py','m463_push_ppo_train.py','m463_instrument_brax.py','m463_gate3_cp_eval.py','paper_config.py')
    for path in legacy:require(git(root,'rev-parse','HEAD:'+path)==git(root,'rev-parse',c.BASE+':'+path),'LEGACY_'+path)
    try:constructor_admission(None,None)
    except RuntimeError as e:require(str(e)=='IARL_V1_RUNTIME_HELD','HOLD')
    else:raise RuntimeError('IARL_NOT_HELD')
    pins=t.ptr_clear_bootstrap(args)
    require(t.ssrpc_bootstrap_identity(root)==t.PTR_R8A_STATIC_BOOT,'BOOTSTRAP')
    parent=parent_evidence(root)
    require(parent['parent_pins'][t.PTR_CLEAR_FULL]==c.PARENT_SHA,'PARENT')
    config=parent['reward']
    require(config['scales']['tracking_lin_vel']==1. and config['scales']['tracking_ang_vel']==.75 and config['tracking_sigma']==.25,'TRACKING_CONFIG')
    upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    require(git(upstream,'rev-parse','HEAD')==t.PIN and not git(upstream,'status','--porcelain'),'PLAYGROUND_PIN')
    joystick=upstream/'mujoco_playground/_src/locomotion/g1/joystick.py'
    ast.parse(joystick.read_bytes())
    spec=PathFinder.find_spec('brax',sys.path);require(spec is not None and spec.origin is not None,'BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,original=make_held_source(raw)
    require(original==b.PINNED_SHA and hashlib.sha256(raw).hexdigest()==b.PINNED_SHA,'BRAX_SHA')
    require("raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')" in generated and 'm470_resume_expected_steps != 25690112' in generated and 'total_steps != 35651584' in generated,'GENERATOR_HOLD')
    sources={str(x.relative_to(root)):digest(x) for x in sorted((root/'research/active_recovery').glob('*.py'))}
    sources['m463_iarl_host_launcher.sh']=digest(root/'m463_iarl_host_launcher.sh')
    subprocess.run(['bash','-n',str(root/'m463_iarl_host_launcher.sh')],check=True,timeout=30)
    for path in sources:
        if path.endswith('.py'):compile((root/path).read_bytes(),path,'exec')
    mode_cases=mode_dtype_fixtures()
    require(len(mode_cases)==8,'MODE_CASE_INVENTORY')
    print('IARL_MODE_DTYPE_CASES',len(mode_cases),flush=True)
    cases=scalar_fixtures(root)
    require(len(cases)==37 and len(set(cases))==37,'CASE_INVENTORY')
    print('IARL_SCALAR_CASES',len(cases),flush=True)
    batches=[]
    for motion in (0,3):
        result=batch_fixture(root,motion);batches.append(result)
        print('IARL_ACTUAL_BATCH',json.dumps(result,sort_keys=True),flush=True)
    require(t.ssrpc_static_no_native(),'NATIVE_IMPORT_END')
    report=dict(status='FOCUSED_HOST_PASS',source_head=args.expected_head,source_sha256=hashlib.sha256(json.dumps(sources,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        sources=sources,joystick_sha256=digest(joystick),legacy={k:digest(root/k) for k in legacy},brax_sha256=original,held_generated_sha256=hashlib.sha256(generated.encode()).hexdigest(),
        parent_sha256=c.PARENT_SHA,parent_byte_evidence=True,typed_runtime_restore_verified=False,
        scalar_cases=cases,mode_dtype_cases=mode_cases,numpy_version=np.__version__,previous_stop_head='48d58d6292fca409873fdb6c5916834cd2a3b1fa',batches=batches,zero_native_execution=True,runtime_held=True,promotion_authorized=False)
    raw=(json.dumps(report,sort_keys=True,separators=(',',':'))+'\n').encode()
    out=root/'m463_runs/m470_h4_m37_iarl_host_v1_r1.json'
    require(len(raw)<=65536 and out.parent.is_dir() and not out.parent.is_symlink(),'REPORT')
    with out.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    print('IARL_V1_FOCUSED_HOST_PASS '+hashlib.sha256(raw).hexdigest(),flush=True)
if __name__=='__main__':main()
