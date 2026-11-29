"""Focused H4-M38-R4 fixture inventory, prepared under R3, not run.
Pure NumPy/AST/byte provenance. No JAX, MJX, native reset or SGD."""
import argparse,ast,hashlib,json,os,re,sys,subprocess
from collections import namedtuple
from importlib.machinery import PathFinder
from pathlib import Path
import numpy as np
from . import config as c
from .state import initial,fields_init,exact
from .reserve import risks,reference
from .reward import transition
from .instrumentation import actual_batch,reduce,make_held_source,source_row
from .ledger import metric_names,added_check_names,check_chunk,epoch_closure
from .admission import constructor_admission,make_environment,parent_evidence,constructor_projection
from ..host import packed,witness,source,legacy_core,require,digest,git
from ..stability import risk as v1risk
f=np.float32;i=np.int32

def check(ok,label):
    if not bool(ok):raise RuntimeError('IARL2_HOST_'+label)

def run(s,pre=None,post=None,w=None,**kw):
    if w is None:w=witness(pre,post)
    n,o=transition(np,s,w,source(**kw))
    vals={**w,**n,**o}
    check(set(vals)==set(c.WITNESS)|set(c.CARRY)|set(c.OUTPUT),'FIELD_INVENTORY')
    for k,q in vals.items():
        a=np.asarray(q)
        check(a.shape==c.tail(k) and a.dtype==np.dtype(c.dtype(np,k)),'SCALAR_DTYPE_'+k)
    return n,o

def expect_valid(o):
    check(o['bad']==0,'ROW_BAD')

def zero(o):
    check(o['eligible']==0 and bool(exact(np,o['delivered'],f(-0.))) and
          all(o[k]==o['marginal_'+k]==0 for k in c.COMPONENTS),'ZERO_DELTA')

def geometry_cases():
    cases=[]
    shift=np.zeros(2,f);probe=np.asarray([0,.35/np.sqrt(c.OMEGA2)],f)
    for m,loads in enumerate(((0,0),(1,0),(0,1),(.5,.5))):
        for j,xy in enumerate(((0,0),(.35,.1),(-.45,-.2))):
            p=packed(loads,xy)
            cp,q,mode,_,ok=risks(np,p,shift,probe,i(1))
            old,oldmode,_,good=v1risk(np,p,shift,i(1))
            plus,_,_,gp=v1risk(np,p,shift-probe,i(1));minus,_,_,gm=v1risk(np,p,shift+probe,i(1))
            check(ok and good and gp and gm and mode==oldmode==m and exact(np,cp,old) and
                  q>=cp and abs(float(q-max(old,plus,minus)))<=2e-6,'GEOMETRY_PROJECTION')
            cases.append(f'central_{m}_{j}')
    for m,loads in ((1,(1,0)),(3,(.5,.5))):
        p=packed(loads,(.16,.09));cmd=np.asarray([.2,.15,.8],f)
        quat=np.asarray([1,0,0,0],f);a,b,g=reference(np,quat,cmd)
        cp,q,_,_,ok=risks(np,p,a,b,i(1));check(g and ok,'FRAME_BASE')
        for kind in ('rotate','mirror'):
            z=p.copy();rect=z[2:18].reshape(2,8)
            if kind=='rotate':
                R=np.asarray([[0,-1],[1,0]],f);newq=np.asarray([np.sqrt(.5),0,0,np.sqrt(.5)],f);newcmd=cmd
            else:
                R=np.asarray([[1,0],[0,-1]],f);newq=quat;newcmd=cmd*np.asarray([1,-1,-1],f)
            rect[:,:2]=rect[:,:2]@R.T;rect[:,2:6]=(rect[:,2:6].reshape(2,2,2)@R.T).reshape(2,4)
            z[18:]=z[18:]@R.T
            aa,bb,gg=reference(np,newq,newcmd)
            cc,qq,_,_,oo=risks(np,z,aa,bb,i(1))
            check(gg and oo and abs(float(cc-cp))<=2e-6 and abs(float(qq-q))<=2e-6,'FRAME_'+kind)
            cases.append(f'{kind}_{m}')
    p=packed();p[8]=f(0)
    check(not risks(np,p,shift,probe,i(1))[-1],'BAD_RECT')
    cases.append('invalid_rect')
    check(not risks(np,packed(),shift,probe,i(0))[-1],'BAD_SAMPLE')
    cases.append('invalid_sample')
    check(len(cases)==18 and len(set(cases))==18,'GEOMETRY_COUNT')
    return cases

LOW=lambda:packed((1,0),(-.20,0))
HIGH=lambda:packed((1,0),(.35,0))
MID=lambda:packed((1,0),(.01,0))
BOTH=lambda:packed((.4,.6),(.20,0))

def armed():
    s=initial(np)
    for j in range(10):
        s,o=run(s,LOW(),LOW());expect_valid(o);zero(o)
        check(s['armed']==int(j==9),'ARM10')
    return s

def active():
    s,o=run(armed(),HIGH(),HIGH());expect_valid(o);zero(o)
    check(o['open_reason']==1 and s['active']==1 and s['age']==0 and s['opens']==1,'OPEN')
    return s

SCALAR_CASES=('startup_block','arm10','immediate_open','persistent_open','trend_open','event_only_no_open',
    'event_coincident_risk_open','event_interrupt','age150','event_age150','rearm_two_chain_cap',
    'terminal','timeout','boundary','nominal','incoherent','not_live','invalid_sample',
    'progress_positive','progress_negative','unsafe_positive_suppression','unsafe_negative_retained',
    'episode_progress_caps','priority_max','priority_taper','transfer_positive','transfer_unsafe',
    'completion_distinct_rows','completion_interrupt','episode_paid_once','final_independent_reserve',
    'tracking_blocks_final','signed_zero_inactive','nominal_shadow','trend_refresh_reset','epoch_closure',
    'source_clock_cutoff','constructor_hold','factory_hold')

def scalar_cases():
    checks=[]
    def record(name,ok):
        check(ok,name);checks.append(name)
    s,o=run(initial(np),HIGH(),HIGH());record('startup_block',o['open_block']==1 and s['active']==0)
    s=armed();record('arm10',s['low']==10 and s['armed']==1)
    s=active();record('immediate_open',s['active']==1)
    s,o=run(armed(),MID(),MID());expect_valid(o)
    check(s['active']==0 and s['high']==1,'PERSIST_1')
    s,o=run(s,MID(),MID());record('persistent_open',o['open_reason']==2)
    s=armed();s['trend']=f(.12);p=packed((1,0),(-.025,0))
    s,o=run(s,p,p);record('trend_open',o['open_reason']==3)
    s,o=run(armed(),LOW(),LOW(),event=True);zero(o);record('event_only_no_open',s['active']==0)
    s,o=run(armed(),HIGH(),HIGH(),event=True);zero(o);record('event_coincident_risk_open',o['open_reason']==1)
    s=active()
    for _ in range(3):s,o=run(s,HIGH(),HIGH())
    check(s['stage']==1 and s['age']==3,'PENDING_STEP')
    s,o=run(s,HIGH(),HIGH(),event=True,repeat=True);zero(o)
    record('event_interrupt',s['active']==1 and s['age']==4 and s['stage']==0 and s['sf']==0 and s['opens']==1)
    for ev,name in ((False,'age150'),(True,'event_age150')):
        s=active();s['age']=i(149)
        s,o=run(s,HIGH(),HIGH(),event=ev,repeat=ev)
        expect_valid(o)
        record(name,o['close_reason']==8 and o['row_age']==150 and s['active']==0 and o['eligible']==int(not ev))
    s=active();s['age']=i(149);s,o=run(s,HIGH(),HIGH())
    s,o=run(s,HIGH(),HIGH());check(o['open_block']==1,'REARM_REQUIRED')
    for _ in range(10):s,o=run(s,LOW(),LOW())
    s,o=run(s,HIGH(),HIGH());check(s['opens']==2 and s['active']==1,'SECOND_CHAIN')
    s['age']=i(149);s,o=run(s,HIGH(),HIGH())
    for _ in range(10):s,o=run(s,LOW(),LOW())
    s,o=run(s,HIGH(),HIGH());record('rearm_two_chain_cap',o['open_block']==2 and s['opens']==2 and s['active']==0)
    for name,kw,reason in (('terminal',{'terminal':True},3),('timeout',{'timeout':True},4),
            ('boundary',{'boundary':True},1),('nominal',{'nominal':True},5),
            ('incoherent',{'coherent':False},6),('not_live',{'live':False},6)):
        s,o=run(active(),HIGH(),LOW(),**kw);zero(o);expect_valid(o)
        record(name,o['close_reason']==reason and s['active']==0 and s['opens']==int(name!='boundary'))
    s,o=run(active(),w=witness(HIGH(),LOW(),pre_valid=i(0)))
    record('invalid_sample',o['bad']==1 and o['delivered']==f(-0.))
    s,o=run(active(),HIGH(),LOW());expect_valid(o)
    record('progress_positive',o['progress']>0 and o['reserve']>0 and o['unsafe_cost']==0)
    s,o=run(active(),LOW(),HIGH());expect_valid(o)
    record('progress_negative',o['progress']<0 and o['reserve']<0)
    s,o=run(active(),w=witness(HIGH(),LOW(),safe=i(0)));expect_valid(o)
    record('unsafe_positive_suppression',o['progress']==o['reserve']==0 and o['unsafe_cost']==f(-.002))
    s,o=run(active(),w=witness(LOW(),HIGH(),safe=i(0)));expect_valid(o)
    record('unsafe_negative_retained',o['progress']<0 and o['reserve']<0 and o['unsafe_cost']==f(-.002))
    s=active();s['positive_used']=f(.05);s['reserve_used']=f(.03)
    s,o=run(s,HIGH(),LOW());expect_valid(o)
    record('episode_progress_caps',o['progress']==o['reserve']==0 and s['positive_used']==f(.05) and s['reserve_used']==f(.03))
    s,o=run(active(),HIGH(),HIGH());record('priority_max',abs(float(o['priority'])+.007)<=2e-8)
    s=active();s['age']=i(149);s,o=run(s,HIGH(),HIGH())
    record('priority_taper',abs(float(o['priority'])+.00014)<=2e-8)
    for unsafe,name in ((False,'transfer_positive'),(True,'transfer_unsafe')):
        s=active();prev=HIGH()
        for k in range(9):
            p=HIGH() if k<3 else BOTH()
            s,o=run(s,w=witness(prev,p,safe=i(not(unsafe and k==7))));expect_valid(o);prev=p
            check(o['confirmed']==int(k==8),'TRANSFER_TIMING')
        record(name,s['used']==1 and ((o['placement']>0 and o['transfer']>0) if not unsafe else o['placement']==o['transfer']==0))
    s=active()
    for k in range(10):
        s,o=run(s,LOW(),LOW());expect_valid(o)
        check(o['milestone1']==f(.01 if k==4 else 0) and o['milestone2']==f(.01 if k==9 else 0)
            and o['final']==f(.04 if k==9 else 0),'MILESTONE_TIMING')
    record('completion_distinct_rows',o['attain']==6 and o['phase']==3 and o['close_reason']==7 and s['paidf']==1)
    s=active()
    for _ in range(4):s,o=run(s,LOW(),LOW())
    s,o=run(s,LOW(),LOW(),event=True,repeat=True);zero(o)
    check(s['sf']==s['s1']==0 and ((o['completion_trace']//16384)%16)==8,'STREAK_INTERRUPT')
    for k in range(10):
        s,o=run(s,LOW(),LOW());expect_valid(o);check((o['final']>0)==(k==9),'INTERRUPTED_FINAL')
    record('completion_interrupt',s['paidf']==1 and o['close_reason']==7)
    for _ in range(10):s,o=run(s,LOW(),LOW())
    s,o=run(s,HIGH(),HIGH())
    for k in range(10):
        s,o=run(s,LOW(),LOW());expect_valid(o)
        check(o['milestone1']==o['milestone2']==o['final']==0,'PAID_REPEAT')
    record('episode_paid_once',o['close_reason']==7 and s['opens']==2 and s['paid1']==s['paid2']==s['paidf']==1)
    s=active();p=packed((1,0),(-.20,.05));p[9]=f(.001)
    for _ in range(10):s,o=run(s,p,p);expect_valid(o)
    record('final_independent_reserve',o['final']==f(.04) and o['reserve_post']>f(.65) and o['phase']==1 and o['milestone2']==0)
    s=active()
    for _ in range(10):s,o=run(s,w=witness(LOW(),LOW(),track_a=f(.1)));expect_valid(o)
    record('tracking_blocks_final',s['active']==1 and o['final']==0 and s['sf']==0)
    s,o=run(initial(np),LOW(),LOW());zero(o);record('signed_zero_inactive',np.signbit(o['delivered']))
    s,o=run(initial(np),HIGH(),HIGH(),nominal=True);zero(o)
    record('nominal_shadow',o['shadow_hazard']==1 and o['open_reason']==0)
    s=armed();s['trend']=f(.2);s,o=run(s,HIGH(),LOW(),coherent=False);zero(o)
    record('trend_refresh_reset',s['trend']==s['shadow_trend']==0 and s['armed']==0)
    s=active();s['age']=i(25);s['maxf']=i(7)
    q=epoch_closure(np,{k:np.broadcast_to(a,(2,)+a.shape) for k,a in s.items()})
    record('epoch_closure',q['iarl2_closed']==2 and q['iarl2_epoch_max_streak_7']==2 and q['iarl2_epoch_age_25']==2 and q['iarl2_epoch_age_50']==0)
    x=dict(ptr_clear_delivered=f(-0.),ptr_pre_native_0=f(0),ptr_pre_native_1=f(0),ptr_pre_native_2=f(0),
           m463_event=i(0),m463_repeat=i(0),h4_boundary=i(0),m463_no_push=i(0),r12_terminal=i(0),r12_timeout=i(0),
           ptr_coherent=i(1),ptr_pre_live=i(1),h4_motion=i(0),m463_direction=i(2),ptr_tilt=f(0),ptr_pre_step=i(499))
    ok=source_row(np,x)['live'];x['ptr_pre_step']=i(500)
    record('source_clock_cutoff',ok and not source_row(np,x)['live'])
    for name,fn,args in (('constructor_hold',constructor_admission,(None,None)),('factory_hold',make_environment,(None,))):
        try:fn(*args)
        except RuntimeError as e:record(name,str(e)=='IARL_V2_RUNTIME_HELD')
        else:raise RuntimeError('IARL2_UNHELD')
    check(tuple(checks)==SCALAR_CASES,'SCALAR_INVENTORY')
    return checks

def constructor_fixture(root):
    """Only the projected native AST with an inert fake base. V2 claim holds."""
    import copy,types
    from types import SimpleNamespace as S
    from ..runtime import constructor_source,constructor_definitions
    raw=constructor_source(root);defs=constructor_definitions(raw);tree=ast.parse(raw)
    stages=[n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(v,ast.Name) and v.id=='STAGES' for v in n.targets)]
    check(len(stages)==1,'CONSTRUCTOR_STAGES')
    calls=[]
    class Base:
        def __init__(self,*,task,config):calls.append((self,task,config))
    legacy=types.ModuleType('fixture_coverage');legacy.__dict__.update(joystick=S(Joystick=Base),STAGES=ast.literal_eval(stages[0]))
    for name in ('CoverageJoystick','PTRHeldCoverageJoystick','PTRRedHeldCoverageJoystick','PTRClearHeldCoverageJoystick'):
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name]
        check(len(nodes)==1,'CONSTRUCTOR_CLASS')
        node=copy.deepcopy(nodes[0]);node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'] if name in defs else [ast.Pass()]
        check(len(node.body)==1,'CONSTRUCTOR_METHOD')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<fixture coverage>','exec'),vars(legacy))
    env_tree=ast.parse((root/'research/active_recovery/v2/env.py').read_bytes())
    nodes=[n for n in env_tree.body if isinstance(n,ast.ClassDef) and n.name=='IARLV2HeldCoverageJoystick']
    check(len(nodes)==1,'V2_CLASS')
    from .admission import initialize_v2
    ns=dict(PTRClearHeldCoverageJoystick=legacy.PTRClearHeldCoverageJoystick,initialize_v2=initialize_v2)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<fixture V2 class>','exec'),ns)
    cls=ns['IARLV2HeldCoverageJoystick'];before=dict(vars(legacy))
    init=constructor_projection(root,vars(legacy),legacy.CoverageJoystick)
    cfg=S(push_config=S(enable=False),reward_config=S(scales={str(i):0 for i in range(24)}),
          episode_length=1000,ctrl_dt=.02,action_repeat=1)
    for fn in (lambda:cls(config=cfg),lambda:init(cls.__new__(cls),arm='ctrl',config=cfg)):
        try:fn()
        except RuntimeError as exc:check(str(exc)=='IARL_V2_RUNTIME_HELD','CONSTRUCTOR_REASON')
        else:raise RuntimeError('IARL2_CONSTRUCTOR_UNHELD')
    check(not calls and vars(legacy).keys()==before.keys() and all(vars(legacy)[k] is v for k,v in before.items()),'CONSTRUCTOR_SIDE_EFFECT')
    return dict(projected=True,held_cases=2,fake_native_calls=len(calls))

def batch_fixture(root,motion):
    import m463_push_ppo_train as t
    ns=legacy_core(root)
    data,pre,post,done,bad=t.ptr_stand_lat_fixture_batch(root,motion=motion)
    check(not np.any(bad),'LEGACY_FIXTURE')
    T=namedtuple('Transition','reward discount extras observation next_observation')
    data=T(data.reward,data.discount,data.extras,data.observation,data.next_observation)
    ex=dict(data.extras['state_extras']);shape=c.SHAPE
    for key,value in (('gx',0.),('gy',0.),('gz',1.),('tilt',0.),('risk',0.)):
        ex['ptr_'+key]=np.full(shape,value,f)
    command=np.asarray([ex['ptr_pre_native_'+str(j)][0,0] for j in range(3)],f)
    shift,_,_=reference(np,np.asarray([1,0,0,0],f),command)
    def geom(k):
        if k<10:p=LOW()
        elif k<19:p=packed((1,0),(.25 if k==12 else .45 if k==13 else .35,0))
        else:p=BOTH()
        p=p.copy();p[18:]+=shift
        return p
    rows=[];s=initial(np);prior=geom(-1)
    for k in range(32):
        vals,r,valid=ns['ptr_clear_reward'](np,np.asarray([-.20,0,0],f),np.asarray([.20,0,0],f),
              ex['ptr_base'][0,k],ex['r12_native'][0,k],ex['ptr_scored'][0,k]==1)
        check(valid,'CLEAR_GEOMETRY')
        for key,val in vals.items():
            if key not in ex:ex[key]=np.zeros(shape,f)
            ex[key][:,k]=val
        scalar={key:v[0,k] for key,v in ex.items()}
        w=witness(prior,geom(k));s,out=transition(np,s,w,source_row(np,scalar))
        check(out['bad']==0,'ROW_VALID_'+str(k))
        rows.append({**w,**s,**out});prior=geom(k)
    for key in (*c.WITNESS,*c.OUTPUT,*c.CARRY):
        a=np.asarray([row[key] for row in rows])
        check(a.shape==(32,)+c.tail(key) and a.dtype==np.dtype(c.dtype(np,key)),'PRODUCER_BATCH_'+key)
        ex[c.PREFIX+key]=np.broadcast_to(a,shape+a.shape[1:]).copy()
    for key in c.CARRY:
        a=initial(np)[key];pre[c.PREFIX+key]=np.broadcast_to(a,(8192,)+a.shape).copy()
        a=s[key];post[c.PREFIX+key]=np.broadcast_to(a,(8192,)+a.shape).copy()
    obs=np.zeros((32,115),f);obs[:,:12]=data.observation['state'][0,:,:12]
    obs[:,112:114]=command[:2];obs[:,105]=command[2]
    observations={'state':np.broadcast_to(obs[:,:103],shape+(103,)),
                  'privileged_state':np.broadcast_to(obs,shape+(115,))}
    data=data._replace(reward=ex[c.PREFIX+'delivered'].copy(),extras={'state_extras':ex},
                       observation=observations,next_observation=observations)
    bad=actual_batch(np,data,pre,post,done,done)
    if np.any(bad):raise RuntimeError(f'IARL2_ACTUAL_BATCH_{motion}: first_rows={np.argwhere(bad)[:16].tolist()}')
    m=reduce(np,data.reward,ex,bad,np.asarray(True));v=lambda k:m[c.PREFIX+k]
    check(v('committed')==1 and v('open_noevent')>0 and v('positive_transfer')>0 and v('final_marginal_pos')>0
         and all(v(k)>0 for k in ('progress_marginal_pos','progress_marginal_neg','reserve_marginal_pos','reserve_marginal_neg',
                                  'priority_marginal_neg','milestone1_marginal_pos','milestone2_marginal_pos')),'BATCH_MATERIAL')
    z={k:float(m[k])*5 for k in metric_names()}
    row=dict(index=1,iarl2=z,iarl2_before=0,iarl2_after=0,
             clear={'delivered_sum':float(m['ptr_delivered_sum'])*5,'delivered_abs_sum':float(m['ptr_delivered_abs_sum'])*5})
    check(check_chunk(row),'CHUNK')
    dirty=dict(ex)
    for lane,key in enumerate(c.FIELDS):
        a=dirty[key].copy()
        loc=(lane,12)+( (0,) if a.ndim==3 else ())
        a[loc]=a[loc]+(i(1) if a.dtype==np.int32 else f(.125))
        dirty[key]=a
    n=len(c.FIELDS)
    dirty['ptr_clear_delivered']=dirty['ptr_clear_delivered'].copy();dirty['ptr_clear_delivered'][n,12]+=f(.125)
    reward=data.reward.copy();reward[n+1,12]+=f(.125)
    before=dict(pre);after=dict(post)
    before[c.PREFIX+'age']=before[c.PREFIX+'age'].copy();before[c.PREFIX+'age'][n+2]+=i(1)
    after[c.PREFIX+'age']=after[c.PREFIX+'age'].copy();after[c.PREFIX+'age'][n+3]+=i(1)
    bad=actual_batch(np,data._replace(reward=reward,extras={'state_extras':dirty}),before,after,done,done)
    check(all(np.any(bad[lane]) for lane in range(n+4)) and not np.any(bad[n+4:]),'MUTATION_LOCALITY')
    rejected=reduce(np,reward,dirty,bad,np.asarray(True))
    check(rejected[c.PREFIX+'committed']==0 and rejected[c.PREFIX+'rejected']==1 and rejected[c.PREFIX+'net']==0
          and rejected[c.PREFIX+'delta_sum']==0 and rejected[c.PREFIX+'rejected_bad_rows']>0,'REJECTED_REDUCER')
    wrong=dict(ex);wrong[c.PREFIX+'mode']=wrong[c.PREFIX+'mode'].astype(np.int64)
    try:actual_batch(np,data._replace(extras={'state_extras':wrong}),pre,post,done,done)
    except RuntimeError as exc:check(str(exc).startswith('IARL2_FIELD mode:'),'DTYPE_REJECT')
    else:raise RuntimeError('IARL2_DTYPE_ACCEPTED')
    for key in ('iarl2_fmask_63','iarl2_final_credit_early','iarl2_pending_delta','iarl2_progress_marginal_sum'):
        broken=dict(z);broken[key]+=1
        try:check_chunk(dict(row,iarl2=broken))
        except RuntimeError:pass
        else:raise RuntimeError('IARL2_LEDGER_MUTATION_ACCEPTED '+key)
    return dict(motion=motion,rows=int(np.prod(shape)),field_mutations=n,additional_mutations=4,
                dtype_mutations=1,ledger_mutations=4,positive_transfer=int(v('positive_transfer')),
                final_credit=int(v('final_marginal_pos')),legacy_projection=True,rejected_reducer=True)

def main():
    import m463_push_ppo_train as t
    import m463_instrument_brax as b
    p=argparse.ArgumentParser();p.add_argument('--expected-head',required=True)
    for name in ('checkpoint','restore-report','reward-report'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();root=Path(__file__).resolve().parents[3]
    check(t.ssrpc_static_no_native(),'NATIVE_IMPORT')
    check(git(root,'rev-parse','HEAD')==args.expected_head and git(root,'symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
          and not git(root,'status','--porcelain','--untracked-files=no'),'HEAD')
    check(not re.search(rb'(?m)^[A-Z0-9_]+_GO:.*$',(root/'G1_RESEARCH_RULES.md').read_bytes()),'ACTIVE_MARKER')
    check(git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md')=='e09c35a82f06a97fe5406ba36bb3fd9664913583','ROOT_IDENTITY')
    legacy=['m463_coverage_env.py','m463_push_ppo_train.py','m463_instrument_brax.py','m463_gate3_cp_eval.py','paper_config.py']
    legacy.extend(str(x.relative_to(root)) for x in sorted((root/'research/active_recovery').glob('*.py')))
    for path in legacy:check(git(root,'rev-parse','HEAD:'+path)==git(root,'rev-parse',c.BASE+':'+path),'LEGACY_'+path)
    pins=t.ptr_clear_bootstrap(args)
    check(t.ssrpc_bootstrap_identity(root)==t.PTR_R8A_STATIC_BOOT,'BOOTSTRAP')
    parent=parent_evidence(root);config=parent['reward']
    check(config['scales']['tracking_lin_vel']==1. and config['scales']['tracking_ang_vel']==.75 and config['tracking_sigma']==.25,'TRACKING_CONFIG')
    upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    check(git(upstream,'rev-parse','HEAD')==t.PIN and not git(upstream,'status','--porcelain'),'PLAYGROUND_PIN')
    joystick=upstream/'mujoco_playground/_src/locomotion/g1/joystick.py';ast.parse(joystick.read_bytes())
    spec=PathFinder.find_spec('brax',sys.path);check(spec is not None and spec.origin is not None,'BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,original=make_held_source(raw)
    check(original==b.PINNED_SHA and hashlib.sha256(raw).hexdigest()==b.PINNED_SHA,'BRAX_SHA')
    check("raise RuntimeError('IARL_V2_GENERATED_EXECUTION_HOLD')" in generated and 'm470_resume_expected_steps != 25690112' in generated
        and 'total_steps != 35651584' in generated,'GENERATOR_HOLD')
    sources={str(x.relative_to(root)):digest(x) for x in sorted((root/'research/active_recovery/v2').glob('*.py'))}
    sources['m463_iarl_v2_host_launcher.sh']=digest(root/'m463_iarl_v2_host_launcher.sh')
    subprocess.run(['bash','-n',str(root/'m463_iarl_v2_host_launcher.sh')],check=True,timeout=30)
    for path in sources:
        if path.endswith('.py'):compile((root/path).read_bytes(),path,'exec')
    check(c.scalar_equivalents()==128 and len(added_check_names())==43,'RESOURCE_OR_EXPOSURE_SCHEMA')
    print('IARL2_NUMPY_VERSION',np.__version__,flush=True)
    geom=geometry_cases();scalar=scalar_cases();constructor=constructor_fixture(root)
    print('IARL2_GEOMETRY_SCALAR',len(geom),len(scalar),flush=True)
    batches=[]
    for motion in (0,3):
        r=batch_fixture(root,motion);batches.append(r)
        print('IARL2_ACTUAL_BATCH',json.dumps(r,sort_keys=True),flush=True)
    check(t.ssrpc_static_no_native(),'NATIVE_IMPORT_END')
    report=dict(status='FOCUSED_HOST_PASS',source_head=args.expected_head,
        source_sha256=hashlib.sha256(json.dumps(sources,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        sources=sources,legacy={k:digest(root/k) for k in legacy},joystick_sha256=digest(joystick),brax_sha256=original,
        held_generated_sha256=hashlib.sha256(generated.encode()).hexdigest(),parent_sha256=c.PARENT_SHA,parent_byte_evidence=True,
        typed_runtime_restore_verified=False,geometry_cases=geom,scalar_cases=scalar,constructor_fixture=constructor,batches=batches,scalar_equivalents=c.scalar_equivalents(),
        raw_extra_mib=c.scalar_equivalents(),metric_key_count=len(metric_names()),new_exposure_checks=sorted(added_check_names()),
        numpy_version=np.__version__,zero_native_execution=True,zero_optimizer_updates=True,runtime_held=True,promotion_authorized=False)
    raw=(json.dumps(report,sort_keys=True,separators=(',',':'))+'\n').encode()
    out=root/'m463_runs/m470_h4_m38_iarl_v2_host_v1.json'
    check(len(raw)<=65536 and out.parent.is_dir() and not out.parent.is_symlink(),'REPORT')
    with out.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    print('IARL_V2_FOCUSED_HOST_PASS '+hashlib.sha256(raw).hexdigest(),flush=True)
if __name__=='__main__':main()
