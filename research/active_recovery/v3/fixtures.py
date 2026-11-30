"""H4-M39 focused host suite (R3 authoring only; not executed).
Pure NumPy/AST/source-byte checks. Requires separate Owner R4 GO.
No native model construction, JAX/MJX, PPO or optimizer execution.
"""
import argparse,ast,hashlib,json,os,re,sys
import xml.etree.ElementTree as ET
from collections import namedtuple
from importlib.machinery import PathFinder
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from . import config as c
from .state import initial,exact,carry_valid
from .predict import prediction,pre_risks
from .reward import transition
from .env import root_layout,bind_native_layout,make_environment,shadow
from .instrumentation import replay,actual_batch,reduce_replay,source_row,root_endpoint,endpoint_mask,make_held_source
from .ledger import (metric_names,added_check_names,check_chunk,attach_chunk,epoch_closure,
                     attach_epoch,validate_epochs,aggregate_metrics,TAIL_AGES,CELLS,shadow_groups,SHADOWS)
from ..host import packed,witness as old_witness,source as old_source,legacy_core,digest,git
from ..v2.reserve import risks,reference
f=np.float32;i=np.int32
GEOMETRY=('central_modes','mirror','rotation','no_support','bad_axes','nonfinite','pred_target_consistency','root_layout')
PREDICTION=('constant','worsening','radial_clip','clock_gap','command_change','event','boundary','refresh','terminal','two_rows','precedence','nominal_shadow')
CYCLE=('first_sole','role_flip','three_sole','three_touch','three_transfer','safe_confirm','unsafe_sole','unsafe_swing','unsafe_touch','unsafe_transfer','loss','timeout30','confirm30','repeat_cancel','final_confirm','final_cancel','age150_confirm','age150_cancel','rollout_carry','epoch_cancel','cap','zero_quality')
REWARD=('signed_zero','outside_E','no_duplicate','negative_cycle','unsafe_cost','abort_cost','priority_cap','priority_taper','strict_final','milestone_distinct','native_identity')
BATCH=('standing_actual_8192x32','turning_actual_8192x32')
MUTATIONS=('each_persisted_material_field','each_dtype','base','delivered','before_carry','after_carry','native_safety','native_foot_xy','tracking','adjacent_shadow','reducer_partition','cycle_conservation','epoch_closure','generator_reverse')
def inventory():
    return dict(geometry=GEOMETRY,prediction=PREDICTION,cycle=CYCLE,reward=REWARD,batch=BATCH,mutations=MUTATIONS)

# These are additional focused cases, not historical suite executions.
ADDITIONAL=('arm10','rearm_cap2','constructor_hold','settled_resume','root_endpoint_terminal',
            'epoch_tail_conservation','exact_extrema','guard_projection')
def check(ok,label):
    if not bool(ok):raise RuntimeError('IARL3_HOST_'+label)
def reject(fn,label,prefix=None):
    try:fn()
    except RuntimeError as e:
        if prefix is not None:check(str(e).startswith(prefix),label+'_REASON_'+str(e))
    else:raise RuntimeError('IARL3_HOST_ACCEPTED_'+label)
def near(a,b,tol=2e-6):return abs(float(a)-float(b))<=tol
def W(pre=None,post=None,**kw):
    w=old_witness(pre,post)
    w.update(pre_foot_z=np.zeros(2,f),post_foot_z=np.zeros(2,f),pre_root_z=f(.75),
             post_root_z=f(.75),pre_root_ang_norm=f(.125),post_root_ang_norm=f(.125))
    w.update(kw)
    return w
LOW=lambda:packed((1,0),(-.20,0))
HIGH=lambda:packed((1,0),(.35,0))
BOTH=lambda:packed((.4,.6),(.20,0))
BHI=lambda:packed((.4,.6),(.70,0))
BLOW=lambda:packed((.4,.6),(0,0))
RIGHT=lambda:packed((0,1),(.35,0))
def run(s,pre=None,post=None,w=None,valid=True,**kw):
    w=W(pre,post) if w is None else w
    kw.setdefault('clock',i(int(s['prev_clock'])+1 if s['prev_valid'] else 0))
    n,o=transition(np,s,w,old_source(**kw))
    vals={**w,**n,**{k:o[k] for k in c.OUTPUT}}
    check(set(vals)==set(c.WITNESS)|set(c.CARRY)|set(c.OUTPUT),'FIELD_INVENTORY')
    for k,v in vals.items():
        a=np.asarray(v);check(a.shape==c.tail(k) and a.dtype==np.dtype(c.dtype(np,k)),'FIELD_'+k)
    check(int(o['bad'])==int(not valid),'ROW_VALIDITY')
    if valid:check(carry_valid(np,n),'CARRY_VALID')
    return n,o
def zero(o):
    return o['eligible']==0 and bool(exact(np,o['delivered'],f(-0.))) and all(o[k]==o['marginal_'+k]==0 for k in c.COMPONENTS)
def armed():
    s=initial(np)
    for j in range(10):
        s,o=run(s,LOW(),LOW());check(zero(o) and s['armed']==int(j==9),'ARM10')
    return s
def active():
    s,o=run(armed(),HIGH(),HIGH())
    check(zero(o) and s['active']==1 and o['open_reason']==1,'OPEN')
    return s
def sequence(sole_rows=4,unsafe_at=None,last=None,stop_before_last=False):
    s=active();p=HIGH();out=[]
    rows=[HIGH() for _ in range(sole_rows)]+[BOTH() for _ in range(6)]
    if last is not None:rows[-1]=last
    for j,q in enumerate(rows):
        if stop_before_last and j==len(rows)-1:break
        s,o=run(s,w=W(p,q,safe=i(j!=unsafe_at)));p=q;out.append(o)
    return s,out,p,rows[-1]
def geometry_cases():
    got=[]
    def record(n,ok):check(ok,n);got.append(n)
    shift=np.zeros(2,f);probe=np.asarray([0,.35/np.sqrt(f(9.81/.70))],f)
    for m,loads in enumerate(((0,0),(1,0),(0,1),(.5,.5))):
        for point in ((0,0),(.35,.1),(-.45,-.2)):
            p=packed(loads,point);target=p[18:]+np.asarray([.04,-.02],f)
            cp,q,ch,mode,ok=pre_risks(np,p,shift,probe,target,i(1))
            a,b,md,_,good=risks(np,p,shift,probe,i(1))
            t=p.copy();t[18:]=target
            x,_,_,_,tg=risks(np,t,shift,probe,i(1))
            check(ok and good and tg and mode==md==m and near(a,cp) and near(b,q) and near(x,ch),'CENTRAL_'+str(m))
    record('central_modes',True)
    p=packed((.5,.5),(.16,.09));target=p[18:]+np.asarray([.03,.04],f)
    base=pre_risks(np,p,shift,probe,target,i(1))
    for name,R in (('mirror',np.asarray([[1,0],[0,-1]],f)),('rotation',np.asarray([[0,-1],[1,0]],f))):
        q=p.copy();rr=q[2:18].reshape(2,8);rr[:,:2]=rr[:,:2]@R.T
        rr[:,2:6]=(rr[:,2:6].reshape(2,2,2)@R.T).reshape(2,4);q[18:]=q[18:]@R.T
        a=pre_risks(np,q,shift,R@probe,R@target,i(1))
        record(name,a[-1] and all(near(x,y) for x,y in zip(a[:3],base[:3])))
    a=pre_risks(np,packed((0,0)),shift,probe,target,i(1));record('no_support',a[-1] and a[0]==a[1]==a[2]==1)
    q=p.copy();q[8]=f(0);record('bad_axes',not pre_risks(np,q,shift,probe,target,i(1))[-1])
    q=p.copy();q[18]=f(np.nan);record('nonfinite',not pre_risks(np,q,shift,probe,target,i(1))[-1])
    a=pre_risks(np,p,shift,probe,p[18:],i(1));record('pred_target_consistency',a[-1] and exact(np,a[0],a[2]))
    m=NS(nq=36,nv=35,njnt=30,nbody=31,ngeom=3,
         jnt_type=np.r_[0,np.full(29,3)],jnt_qposadr=np.r_[0,np.arange(7,36)],jnt_dofadr=np.r_[0,np.arange(6,35)],
         jnt_bodyid=np.r_[1,np.arange(2,31)],body_rootid=np.r_[0,np.ones(30,dtype=int)],geom_bodyid=np.asarray([1,2,0]),
         joint=lambda j:NS(name='floating_base_joint'),body=lambda j:NS(name='pelvis'),
         geom=lambda j:NS(name=('left_foot','right_foot','floor')[j]))
    check(root_layout(m,(0,1),2)==(0,1,2),'LAYOUT_POSITIVE')
    for key in ('jnt_type','jnt_qposadr','jnt_dofadr','jnt_bodyid','body_rootid','geom_bodyid'):
        q=NS(**vars(m));v=getattr(q,key).copy();v[0]+=1 if key!='geom_bodyid' else -1;setattr(q,key,v)
        reject(lambda:root_layout(q,(0,1),2),'LAYOUT_'+key,'IARL3_')
    reject(lambda:root_layout(m,(0,0),2),'LAYOUT_IDS','IARL3_')
    reject(lambda:root_layout(m,(1,0),2),'LAYOUT_NAMES','IARL3_NATIVE_NAMES')
    e=NS(_left_foot_geom_id=0,_right_foot_geom_id=1,_floor_geom_id=2)
    check(bind_native_layout(e,m)==e._iarl3_native_layout==(0,1,2),'LAYOUT_BIND')
    data=NS(qpos=np.zeros(36,f),qvel=np.zeros(35,f),geom_xpos=np.zeros((3,3),f))
    data.qpos[2]=f(.72);data.qvel[3:6]=[3,4,0];data.geom_xpos[:2,2]=[.1,.2]
    z,h,a=shadow(np,m,data,(0,1));record('root_layout',np.array_equal(z,np.asarray([.1,.2],f)) and near(h,.72) and a==5)
    check(tuple(got)==GEOMETRY,'GEOMETRY_INVENTORY');return got
def prediction_cases():
    got=[]
    def rec(n,ok):check(ok,n);got.append(n)
    s=initial(np);s.update(prev_valid=i(1),prev_clock=i(10),prev_pre_xi=np.asarray([.01,0],f))
    def pred(x=.01,y=0,allow=True,**kw):
        kw.setdefault('clock',i(11))
        return prediction(np,s,W(packed((1,0),(x,y)),LOW()),old_source(**kw),np.zeros(2,f),np.asarray(allow,np.bool_))
    a,t,g,clip,reason=pred();rec('constant',a and g and not clip and reason==0 and near(t[0],.01))
    a,t,g,clip,reason=pred(.02);rec('worsening',a and not clip and near(t[0],.08))
    a,t,g,clip,reason=pred(.11,.10);rec('radial_clip',a and clip and near(np.linalg.norm(t-np.asarray([.11,.10],f)),.10))
    a,t,g,clip,reason=pred(clock=i(12));rec('clock_gap',not a and reason==4)
    a,t,g,clip,reason=pred(command=np.asarray([.1,0,0],f));rec('command_change',not a and reason==5)
    a,t,g,clip,reason=pred(event=True);rec('event',not a and reason==2)
    for name,kw in (('boundary',{'boundary':True}),('refresh',{'coherent':False}),('terminal',{'terminal':True})):
        n,o=run(s,LOW(),LOW(),**kw);rec(name,n['prev_valid']==0 and not o['pred_available'])
    q=armed()
    for j,x in enumerate((-.033,-.016)):
        z=packed((1,0),(x,0));q,o=run(q,z,z)
        check(q['pred_high']==j+1,'PRED_STREAK')
    rec('two_rows',o['open_reason']==4 and q['active']==1 and zero(o))
    q=armed();q['pred_high']=i(1);q,o=run(q,HIGH(),HIGH())
    rec('precedence',o['open_reason']==1)
    q=armed()
    for x in (-.033,-.016):
        z=packed((1,0),(x,0));q,o=run(q,z,z,nominal=True)
    rec('nominal_shadow',o['open_reason']==0 and zero(o) and (int(o['pred_trace'])&8)!=0)
    check(tuple(got)==PREDICTION,'PREDICTION_INVENTORY');return got
def cycle_cases():
    got=[]
    def rec(n,ok):check(ok,n);got.append(n)
    s,o=run(active(),HIGH(),HIGH());rec('first_sole',s['sole']==1 and s['step_start']==1 and o['cycle_code']==1 and o['progress']==o['reserve']==0)
    s,o=run(s,HIGH(),RIGHT());rec('role_flip',o['cycle_code']==5 and o['abort_cost']==f(-.001) and s['step_start']==0)
    s=active()
    for _ in range(3):s,o=run(s,HIGH(),HIGH())
    rec('three_sole',s['stage']==1 and s['sole']==3)
    for _ in range(3):s,o=run(s,HIGH(),BOTH())
    rec('three_touch',s['stage']==3 and s['transfer_n']==0)
    for j in range(3):
        s,o=run(s,BOTH(),BOTH());check(bool(o['confirmed'])==(j==2),'TRANSFER_TIMING')
    rec('three_transfer',o['confirmed']==1 and s['used']==1)
    s,rows,_,_=sequence();o=rows[-1]
    rec('safe_confirm',o['cycle_code']==3 and o['placement']>0 and o['transfer']>0 and o['progress']>0 and o['reserve']>0)
    for name,j in (('unsafe_sole',0),('unsafe_swing',3),('unsafe_touch',5),('unsafe_transfer',8)):
        s,rows,_,_=sequence(unsafe_at=j);o=rows[-1]
        rec(name,rows[j]['unsafe_cost']==f(-.002) and o['cycle_code']==4 and s['used']==1 and o['placement']==o['transfer']==o['progress']==o['reserve']==0 and o['abort_cost']==f(-.001))
    s,o=run(active(),HIGH(),HIGH())
    s,o=run(s,HIGH(),packed((0,0),(.35,0)));rec('loss',o['cycle_code']==6 and s['step_start']==0)
    s=active()
    for j in range(30):s,o=run(s,HIGH(),HIGH())
    rec('timeout30',o['cycle_code']==7 and o['cycle_elapsed']==30 and s['step_start']==0 and o['abort_cost']==f(-.001))
    s,rows,_,_=sequence(sole_rows=24);o=rows[-1];rec('confirm30',o['cycle_code']==3 and o['cycle_elapsed']==30)
    s,o=run(active(),HIGH(),HIGH());s,o=run(s,HIGH(),HIGH(),event=True,repeat=True)
    rec('repeat_cancel',o['cycle_code']==8 and zero(o) and s['step_start']==0 and s['active']==1)
    s,rows,p,q=sequence(stop_before_last=True);s.update(sf=i(9),maxf=i(9))
    s,o=run(s,p,q);rec('final_confirm',o['close_reason']==7 and o['cycle_code']==3 and o['final']==f(.04))
    s=active()
    for _ in range(3):s,o=run(s,HIGH(),HIGH())
    s.update(age=i(9),sf=i(9),maxf=i(9));s,o=run(s,HIGH(),BOTH())
    rec('final_cancel',o['close_reason']==7 and o['cycle_code']==9 and o['abort_cost']==0 and s['step_start']==0)
    s,rows,p,q=sequence(stop_before_last=True);s.update(age=i(149),step_start=i(140),sf=i(0))
    s,o=run(s,p,q);rec('age150_confirm',o['close_reason']==8 and o['cycle_code']==3 and s['active']==0)
    s,o=run(active(),HIGH(),HIGH());s.update(age=i(149),step_start=i(140));s,o=run(s,HIGH(),HIGH())
    rec('age150_cancel',o['close_reason']==8 and o['cycle_code']==9 and o['abort_cost']==0)
    s=active();s.update(age=i(29))
    for j in range(4):s,o=run(s,HIGH(),HIGH())
    snapshot={k:np.array(v,copy=True) for k,v in s.items()}
    for _ in range(6):s,o=run(s,BOTH(),BOTH())
    rec('rollout_carry',snapshot['step_start']==30 and o['cycle_code']==3 and o['cycle_elapsed']==10)
    closure=epoch_closure(np,{k:np.expand_dims(v,0) for k,v in snapshot.items()})
    rec('epoch_cancel',closure['iarl3_closed']==1 and closure['iarl3_cycle_closed']==1)
    s=active();s['used']=i(2);s,o=run(s,HIGH(),HIGH())
    rec('cap',s['step_start']==0 and s['used']==2 and o['placement']==o['transfer']==0)
    s,rows,p,q=sequence(stop_before_last=True);s['cycle_target']=np.asarray([1.5,0],f)
    s,o=run(s,p,q);rec('zero_quality',o['cycle_code']==3 and o['quality']==0 and s['used']==1)
    check(tuple(got)==CYCLE,'CYCLE_INVENTORY');return got
def reward_cases():
    got=[]
    def rec(n,ok):check(ok,n);got.append(n)
    s,o=run(initial(np),LOW(),LOW());rec('signed_zero',zero(o) and np.signbit(o['delivered']))
    s,o=run(active(),HIGH(),LOW(),event=True);rec('outside_E',zero(o))
    s,rows,_,_=sequence();rec('no_duplicate',all(q['progress']==q['reserve']==0 for q in rows[:-1]) and rows[-1]['progress']>0 and rows[-1]['reserve']>0)
    s=active();s,o=run(s,LOW(),HIGH())
    for _ in range(2):s,o=run(s,HIGH(),HIGH())
    for _ in range(6):s,o=run(s,BHI(),BHI())
    rec('negative_cycle',o['cycle_code']==3 and o['progress']<0 and o['reserve']<0)
    s,o=run(active(),w=W(BHI(),BLOW(),safe=i(0)));rec('unsafe_cost',o['unsafe_cost']==f(-.002) and o['progress']==o['reserve']==0)
    s,o=run(active(),HIGH(),HIGH());s,o=run(s,HIGH(),RIGHT());rec('abort_cost',o['abort_cost']==f(-.001))
    s,o=run(active(),BHI(),BHI());rec('priority_cap',near(o['priority'],-.0035,2e-8))
    s=active();s['age']=i(149);s,o=run(s,BHI(),BHI());rec('priority_taper',near(o['priority'],-.00007,2e-8))
    s=active();ms=[]
    for j in range(10):
        s,o=run(s,BLOW(),BLOW());ms.append((float(o['milestone1']),float(o['milestone2']),float(o['final'])))
    rec('strict_final',o['close_reason']==7 and o['final']==f(.04) and s['paidf']==1)
    rec('milestone_distinct',all(near(x,f(.01) if j==4 else f(0)) and near(y,f(.01) if j==9 else f(0)) and near(z,f(.04) if j==9 else f(0)) for j,(x,y,z) in enumerate(ms)))
    s,o=run(initial(np),LOW(),LOW(),base=f(.123));rec('native_identity',bool(exact(np,o['delivered'],f(.123))))
    check(tuple(got)==REWARD,'REWARD_INVENTORY');return got

def independent_native(z=.75,ang=.125):
    q=np.zeros((c.SHAPE[0],36),f);v=np.zeros((c.SHAPE[0],35),f)
    q[:,2]=f(z);v[:,3]=f(ang);return root_endpoint(np,NS(qpos=q,qvel=v))
def blank_rollout():
    z={k:0. for k in metric_names()};z['iarl3_committed']=1.;z['iarl3_cycle_code_0']=float(np.prod(c.SHAPE))
    return z
def synthetic_chunk(idx,rollouts,**kw):
    return attach_chunk(dict(index=idx,clear={'delivered_sum':sum(float(x['iarl3_base_sum']) for x in rollouts),
        'delivered_abs_sum':sum(float(x['iarl3_base_abs_sum']) for x in rollouts)}),rollouts,
        kw.get('before',0),kw.get('after',0),kw.get('cycle_before',0),kw.get('cycle_after',0))
def batch_fixture(root,motion):
    # Same accepted legacy actual Transition generator, not historical suite.
    import m463_push_ppo_train as t
    ns=legacy_core(root)
    data,pre,post,done,prior_bad=t.ptr_stand_lat_fixture_batch(root,motion=motion)
    check(not np.any(prior_bad),'LEGACY_FIXTURE')
    T=namedtuple('Transition','reward discount extras observation next_observation')
    data=T(data.reward,data.discount,data.extras,data.observation,data.next_observation)
    ex=dict(data.extras['state_extras']);shape=c.SHAPE
    for key,value in (('gx',0.),('gy',0.),('gz',1.),('tilt',0.),('risk',0.)):ex['ptr_'+key]=np.full(shape,value,f)
    command=np.asarray([ex['ptr_pre_native_'+str(j)][0,0] for j in range(3)],f)
    shift,_,_=reference(np,np.asarray([1,0,0,0],f),command)
    def geom(k):
        if k<10:p=LOW()
        elif k<19:p=packed((1,0),(.25 if k==12 else .45 if k==13 else .35,0))
        else:p=BOTH()
        p=p.copy();p[18:]+=shift;return p
    rows=[];s=initial(np);prior=geom(-1)
    for k in range(32):
        vals,r,valid=ns['ptr_clear_reward'](np,np.asarray([-.20,0,0],f),np.asarray([.20,0,0],f),
              ex['ptr_base'][0,k],ex['r12_native'][0,k],ex['ptr_scored'][0,k]==1)
        check(valid,'CLEAR_GEOMETRY')
        for key,val in vals.items():
            if key not in ex:ex[key]=np.zeros(shape,f)
            ex[key][:,k]=val
        scalar={key:v[0,k] for key,v in ex.items()}
        w=W(prior,geom(k));s,out=transition(np,s,w,source_row(np,scalar));check(out['bad']==0,'ROW_VALID_'+str(k))
        rows.append({**w,**s,**{j:out[j] for j in c.OUTPUT}});prior=geom(k)
    for key in (*c.WITNESS,*c.OUTPUT,*c.CARRY):
        a=np.asarray([row[key] for row in rows])
        check(a.shape==(32,)+c.tail(key) and a.dtype==np.dtype(c.dtype(np,key)),'PRODUCER_BATCH_'+key)
        ex[c.PREFIX+key]=np.broadcast_to(a,shape+a.shape[1:]).copy()
    for key in c.CARRY:
        a=initial(np)[key];pre[c.PREFIX+key]=np.broadcast_to(a,(8192,)+a.shape).copy()
        a=s[key];post[c.PREFIX+key]=np.broadcast_to(a,(8192,)+a.shape).copy()
    pre['iarl3_root_endpoint']=independent_native();post['iarl3_root_endpoint']=independent_native()
    for leg in ('left','right'):pre['ptr_clear_'+leg+'_z']=np.zeros(shape[0],f)
    for key in ('post_foot_z','post_root_z','post_root_ang_norm'):post[c.PREFIX+key]=ex[c.PREFIX+key][:,-1].copy()
    obs=np.zeros((32,115),f);obs[:,:12]=data.observation['state'][0,:,:12];obs[:,112:114]=command[:2];obs[:,105]=command[2]
    observations={'state':np.broadcast_to(obs[:,:103],shape+(103,)),'privileged_state':np.broadcast_to(obs,shape+(115,))}
    data=data._replace(reward=ex[c.PREFIX+'delivered'].copy(),extras={'state_extras':ex},observation=observations,next_observation=observations)
    bad,derived=replay(np,data,pre,post,done,done)
    check(not np.any(bad),'ACTUAL_BATCH_'+str(np.argwhere(bad)[:16].tolist()))
    check(not np.any(derived[0]['root_endpoint_exempt']),'SYNTHETIC_LIVE_ENDPOINTS')
    m=reduce_replay(np,data.reward,ex,bad,np.asarray(True),derived);v=lambda k:m[c.PREFIX+k]
    check(v('committed')==1 and v('open_noevent')>0 and v('positive_transfer')>0 and
        v('cycle_progress_marginal_pos')>0 and v('cycle_reserve_marginal_pos')>0 and v('final_marginal_pos')>0,'BATCH_MATERIAL')
    # Aggregate a real synthetic rollout plus four empty-ledger fixtures.
    # This is a ledger arithmetic fixture, NOT evidence of a committed training chunk.
    z={k:float(m[k]) for k in metric_names()}
    row=synthetic_chunk(1,[z,*[blank_rollout() for _ in range(4)]],after=int(s['active'])*8192,
                       cycle_after=int(bool(s['stage'] or s['sole']))*8192)
    check(check_chunk(row),'CHUNK_RECONCILIATION')
    del derived
    # One independent corrupted lane for every persisted field, then native
    # safety/XY/tracking/base/reward/carry and both independent root endpoints.
    dirty=dict(ex);n=len(c.FIELDS)
    for lane,key in enumerate(c.FIELDS):
        a=dirty[key].copy();loc=(lane,12)+((0,) if a.ndim==3 else ())
        a[loc]=a[loc]+(i(1) if a.dtype==np.int32 else f(.125));dirty[key]=a
    for j,(key,delta) in enumerate((('ptr_clear_delivered',f(.125)),('r12_foot_foot',i(1)),
            ('ptr_clear_left_x',f(.125)),('ptr_clear_right_z',f(.125)))):
        a=dirty[key].copy();a[n+j,12]+=delta;dirty[key]=a
    reward=data.reward.copy();reward[n+4,12]+=f(.125)
    before=dict(pre);after=dict(post)
    for j,dct in enumerate((before,after)):
        key=c.PREFIX+'age';dct[key]=dct[key].copy();dct[key][n+5+j]+=i(1)
    for j,dct in enumerate((before,after)):
        key='iarl3_root_endpoint';dct[key]=dct[key].copy();dct[key][n+7+j,0]+=f(.125)
    # Mutate tracking observation rather than echoing producer reward.
    po=observations['privileged_state'].copy();po[n+9,12,112]+=f(1)
    changed_obs=dict(observations,privileged_state=po)
    bad,derived=replay(np,data._replace(reward=reward,extras={'state_extras':dirty},next_observation=changed_obs),before,after,done,done)
    check(all(np.any(bad[lane]) for lane in range(n+10)) and not np.any(bad[n+10:]),'MUTATION_LOCALITY')
    rejected=reduce_replay(np,reward,dirty,bad,np.asarray(True),derived)
    check(rejected[c.PREFIX+'committed']==0 and rejected[c.PREFIX+'rejected']==1 and rejected[c.PREFIX+'net']==0 and
          rejected[c.PREFIX+'delta_sum']==0 and rejected[c.PREFIX+'rejected_bad_rows']>0,'REJECTED_REDUCER')
    del dirty,derived,po,changed_obs,rejected
    for key in c.FIELDS:
        wrong=dict(ex);wrong[key]=wrong[key].astype(np.int64 if wrong[key].dtype==i else np.float64)
        reject(lambda:actual_batch(np,data._replace(extras={'state_extras':wrong}),pre,post,done,done),'DTYPE_'+key,'IARL3_FIELD ')
    # Explicitly mutate endpoints of coherent shadow pair (not detectable by
    # adjacency alone). First and last root mutations must be rejected.
    w={k:ex[c.PREFIX+k] for k in c.WITNESS}
    a=dict(pre);a['iarl3_root_endpoint']=a['iarl3_root_endpoint'].copy();a['iarl3_root_endpoint'][0,1]+=f(.125)
    q,exempt=endpoint_mask(np,w,a,post,done,done,data.discount)
    check(q[0,0],'ROOT_FIRST_ENDPOINT')
    a=dict(post);a['iarl3_root_endpoint']=a['iarl3_root_endpoint'].copy();a['iarl3_root_endpoint'][0,1]+=f(.125)
    q,exempt=endpoint_mask(np,w,pre,a,done,done,data.discount)
    check(q[0,-1] and not exempt[0],'ROOT_LAST_ENDPOINT')
    after_reset=np.ones_like(done)
    q,exempt=endpoint_mask(np,w,pre,a,done,after_reset,data.discount)
    check(exempt.all() and not q[0,-1],'TERMINAL_POST_NATIVE_EXEMPT')
    a[c.PREFIX+'post_root_z']=a[c.PREFIX+'post_root_z'].copy();a[c.PREFIX+'post_root_z'][0]+=f(.125)
    q,_=endpoint_mask(np,w,pre,a,done,after_reset,data.discount);check(q[0,-1],'TERMINAL_RETAINED_MUTATION')
    # One mutation per checked derived group, with specific rejection.
    keys=('committed','forbidden','open_reason_4','close_reason_7','mode_0','risk_0','reserve_bin_0',
          'assoc_0','event_side_1','motion_0','fmask_63','streak_0','close_max_0','open_motion_0',
          'close_motion_0','shadow_motion_0','cell_0_0','net_0_0','final_credit_early','pending_delta',
          'cycle_pending_delta','phase_5','pred_available','pred_unavailable_reason_3','pred_available_mode_0',
          'pred_condition_0_0','cycle_code_3','cycle_safe','cycle_elapsed_1','tail_started_0_1',
          'tail_observed_0_1_50','tail_censored_0_1_50','tail_pending_delta_0_1_50','shadow_all_n',
          'shadow_phase_0_n','shadow_motion_0_n','shadow_confirm_n','shadow_all_foot_dist_pre_min',
          'abort_cost_desired_neg','root_endpoint_exempt','step_6','funnel_1','predicate_1',
          'ordinary_s_sum','ordinary_b_sum','base_sum','final_sum','delta_sum')
    keys=keys+tuple(k+'_'+label+'_sum' for k in c.COMPONENTS for label in ('desired','marginal'))
    for key in keys:
        broken=dict(row['iarl3'])
        # Counts use +1; sums use a material finite mismatch even when the
        # native absolute sum is large. Extrema use a violated range.
        broken[c.PREFIX+key]+=8193*5 if key=='root_endpoint_exempt' else (100 if key.endswith(('_min','_sum')) else 1)
        reject(lambda:check_chunk(dict(row,iarl3=broken)),'LEDGER_'+key,'IARL3_')
    return dict(motion=motion,rows=int(np.prod(shape)),field_mutations=n,dtype_mutations=n,
                additional_lane_mutations=10,ledger_mutations=len(keys),positive_transfer=int(v('positive_transfer')),
                final_credit=int(v('final_marginal_pos')),legacy_projection=True,rejected_reducer=True)
def ledger_cases():
    # Pure scalar reduction fixtures including true min/max with empty group.
    a,b,empty=blank_rollout(),blank_rollout(),blank_rollout()
    k='iarl3_shadow_all_foot_dist_pre_'
    for z,val in ((a,.2),(b,.6)):
        z['iarl3_shadow_all_n']=1;z[k+'min']=z[k+'max']=z[k+'value_sum']=val
    m=aggregate_metrics((a,empty,b))
    check(m[k+'min']==.2 and m[k+'max']==.6 and near(m[k+'value_sum'],.8),'TRUE_EXTREMA')
    # Passive event starts at last row of epoch; no eligible tail is invented.
    chunks=[]
    for idx in range(1,9):
        rolls=[blank_rollout() for _ in range((5,5,5,4)[(idx-1)%4])]
        if idx==4:
            rolls[-1]['iarl3_tail_started_0_1']=1
            for age in TAIL_AGES:rolls[-1][f'iarl3_tail_pending_delta_0_1_{age}']=1
        chunks.append(synthetic_chunk(idx,rolls))
    s=initial(np,(1,));s.update(event_kind=np.ones(1,i),event_side=np.ones(1,i))
    epochs=[attach_epoch({},np,s),attach_epoch({},np,initial(np,(1,)))]
    total,halves=validate_epochs(chunks,epochs)
    check(total['iarl3_tail_started_0_1']==1 and epochs[0]['iarl3_epoch_tail_censored_0_1_100']==1,'EPOCH_TAIL_CONSERVATION')
    wrong=[dict(epochs[0]),epochs[1]];wrong[0]['iarl3_epoch_tail_censored_0_1_50']=0
    reject(lambda:validate_epochs(chunks,wrong),'EPOCH_TAIL_MUTATION','IARL3_EPOCH_TAIL_CENSOR')
    return ['epoch_tail_conservation','exact_extrema']
def additional_cases(root,raw):
    got=[]
    s=armed();check(s['armed']==1,'ARM');got.append('arm10')
    s=active();s['age']=i(149);s,o=run(s,BHI(),BHI())
    for _ in range(10):s,o=run(s,LOW(),LOW())
    s,o=run(s,HIGH(),HIGH());check(s['opens']==2,'REOPEN')
    s['age']=i(149);s,o=run(s,BHI(),BHI())
    for _ in range(10):s,o=run(s,LOW(),LOW())
    s,o=run(s,HIGH(),HIGH());check(o['open_block']==2 and s['opens']==2,'CAP2');got.append('rearm_cap2')
    cls=make_environment(object,np,None);reject(lambda:cls(config=None),'CONSTRUCTOR_HOLD','IARL_V3_CONSTRUCTOR_HOLD');got.append('constructor_hold')
    s,o=run(active(),BLOW(),BLOW());check(o['step_phase']==5,'SETTLED_RESUME');got.append('settled_resume')
    got.extend(ledger_cases())
    generated,original=make_held_source(raw)
    check(original==hashlib.sha256(raw).hexdigest() and "raise RuntimeError('IARL_V3_GENERATED_EXECUTION_HOLD')" in generated
        and 'm470_resume_expected_steps != 25690112' in generated and 'total_steps != 35651584' in generated,'GENERATOR_HOLD')
    check(generated.index('r12_bad,iarl_derived=replay(')<generated.index('r12_valid=~jnp.any(r12_bad)')<
        generated.index('jax.lax.cond(r12_valid,r12_update,r12_reject,None)'),'PRE_SGD_GUARD')
    check('return training_state.optimizer_state,training_state.params,training_state.normalizer_params,met' in generated,'REJECT_STATE_IDENTITY')
    ast.parse(generated);got.append('guard_projection')
    # Actual endpoint terminal test is in each batch fixture, not called here.
    return got,hashlib.sha256(generated.encode()).hexdigest()
def source_provenance(root,manifest):
    sources={}
    for row in manifest['new_sources']:
        p=root/row['path'];check(p.is_file() and not p.is_symlink() and p.stat().st_size==row['bytes'] and digest(p)==row['sha256']
           and git(root,'rev-parse','HEAD:'+row['path'])==row['blob'],'SOURCE_'+row['path'])
        ast.parse(p.read_bytes());sources[row['path']]=row['sha256']
    for row in manifest['immutable_dependencies']:
        check(git(root,'rev-parse','HEAD:'+row['path'])==row['blob'],'DEPENDENCY_'+row['path'])
    check(len(sources)==9,'SOURCE_INVENTORY')
    tree=ast.parse((root/'m463_coverage_env.py').read_bytes())
    sampler=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='r11_sample')
    s=ast.unparse(sampler)
    check('d.geom_xpos' in s and 'd.qpos' in s and 'm.body_rootid' in s,'NATIVE_SOURCE_PROJECTION')
    check('after.data.geom_xpos[self._left_foot_geom_id]' in (root/'m463_coverage_env.py').read_text(),'M30_FOOT_PROJECTION')
    return sources
def upstream_provenance(upstream,manifest):
    pins=manifest['upstream_sources']
    for row in pins:
        p=upstream/row['path']
        check(p.is_file() and not p.is_symlink() and git(upstream,'rev-parse','HEAD:'+row['path'])==row['blob']
              and p.stat().st_size==row['bytes'] and digest(p)==row['sha256'],'UPSTREAM_'+row['path'])
    folder=upstream/'mujoco_playground/_src/locomotion/g1'
    scene=ET.parse(folder/'xmls/scene_mjx_feetonly_flat_terrain.xml').getroot()
    model=ET.parse(folder/'xmls/g1_mjx_feetonly.xml').getroot()
    check([e.attrib['file'] for e in scene.findall('include')]==['g1_mjx_feetonly.xml'] and not list(model.iter('include')),'XML_INCLUDE')
    check(len(scene.findall('worldbody/geom[@name="floor"]'))==1,'XML_FLOOR')
    world=model.find('worldbody');bodies=world.findall('body')
    check(len(bodies)==1 and bodies[0].get('name')=='pelvis' and len(list(world.iter('body')))==30,'XML_BODY')
    free=list(world.iter('freejoint'));joints=list(world.iter('joint'))
    check(len(free)==1 and free[0] is bodies[0].find('freejoint') and free[0].get('name')=='floating_base_joint'
          and len(joints)==29 and all(e.get('type','hinge')=='hinge' for e in model.iter('joint')),'XML_JOINTS')
    for name in ('left_foot','right_foot'):
        geom=[e for e in world.iter('geom') if e.get('name')==name]
        check(len(geom)==1 and geom[0].get('type')=='box','XML_FOOT_'+name)
    for key in scene.findall('keyframe/key'):
        check(len(key.attrib['qpos'].split())==36 and len(key.attrib['ctrl'].split())==29,'XML_KEYFRAME')
    joystick=(folder/'joystick.py').read_text()
    check('consts.task_to_xml(task)' in joystick and 'self._mj_model.geom("left_foot").id' in joystick and
        'self._mj_model.geom("right_foot").id' in joystick and 'data.qpos[2]' in joystick,'XML_JOYSTICK_BIND')
    return {'source_pins':len(pins),'freejoint':1,'hinges':29,'nq_expected':36,'nv_expected':35,
            'root':'pelvis','native_compiled_model_verified':False}

def main():
    import m463_push_ppo_train as t
    import m463_instrument_brax as b
    p=argparse.ArgumentParser();p.add_argument('--expected-head',required=True)
    # Separate explicit R4 authorization is required; no executable marker
    # or launcher is issued in R3. Host run remains user-controlled.
    for name in ('checkpoint','restore-report','reward-report'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=Path(__file__).resolve().parents[3]
    check(t.ssrpc_static_no_native(),'NATIVE_IMPORT')
    check(git(root,'rev-parse','HEAD')==args.expected_head and git(root,'symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
          and not git(root,'status','--porcelain','--untracked-files=no'),'HEAD')
    check(not re.search(rb'(?m)^[A-Z0-9_]+_GO:.*
    manifest_path=root/'docs/research_rules/M39_IARL_V3_R3_COMPLETION_MANIFEST.json'
    manifest=json.loads(manifest_path.read_bytes());sources=source_provenance(root,manifest)
    t.ptr_clear_bootstrap(args)
    from ..v2.admission import parent_evidence
    parent=parent_evidence(root);config=parent['reward']
    check(config['scales']['tracking_lin_vel']==1. and config['scales']['tracking_ang_vel']==.75 and config['tracking_sigma']==.25,'TRACKING_CONFIG')
    upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    check(git(upstream,'rev-parse','HEAD')==t.PIN and not git(upstream,'status','--porcelain'),'PLAYGROUND_PIN')
    upstream_report=upstream_provenance(upstream,manifest)
    joystick=upstream/'mujoco_playground/_src/locomotion/g1/joystick.py';ast.parse(joystick.read_bytes())
    spec=PathFinder.find_spec('brax',sys.path);check(spec is not None and spec.origin is not None,'BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    check(hashlib.sha256(raw).hexdigest()==b.PINNED_SHA,'BRAX_SHA')
    check(c.scalar_equivalents()==124 and len(c.FIELDS)==68 and len(added_check_names())==51,'SCHEMA')
    check(len(metric_names())==manifest['ledger_metric_names_static_count'],'METRIC_INVENTORY')
    geometry=geometry_cases();prediction_checks=prediction_cases();cycles=cycle_cases();rewards=reward_cases()
    extra,generated_hash=additional_cases(root,raw)
    batches=[]
    for motion in (0,3):
        result=batch_fixture(root,motion);batches.append(result);print('IARL3_ACTUAL_BATCH',json.dumps(result,sort_keys=True),flush=True)
    extra.append('root_endpoint_terminal')
    check(set(extra)==set(ADDITIONAL) and len(extra)==len(ADDITIONAL),'ADDITIONAL_INVENTORY')
    check(t.ssrpc_static_no_native(),'NATIVE_IMPORT_END')
    # Explicit limitation: synthetic layout admission is not actual model metadata.
    report=dict(status='FOCUSED_HOST_PASS_PENDING_SA_REVIEW',source_head=args.expected_head,source_manifest_sha256=digest(manifest_path),
        sources=sources,dependency_count=len(manifest['immutable_dependencies']),geometry=geometry,prediction=prediction_checks,
        cycles=cycles,reward=rewards,additional=extra,batches=batches,scalar_equivalents=124,metric_key_count=len(metric_names()),
        exposure_checks=sorted(added_check_names()),total_exposure_gate_count=86,brax_sha256=b.PINNED_SHA,
        joystick_sha256=digest(joystick),upstream_static_model=upstream_report,held_generated_sha256=generated_hash,numpy_version=np.__version__,
        actual_native_model_layout_verified=False,terminal_native_root_endpoint_independent=False,typed_runtime_restore_verified=False,
        zero_native_execution=True,zero_optimizer_updates=True,runtime_held=True,promotion_authorized=False)
    out=args.output
    check(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists(),'REPORT_PATH')
    raw=(json.dumps(report,sort_keys=True,separators=(',',':'))+'\n').encode()
    check(len(raw)<=65536,'REPORT_CAP')
    with out.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    print('IARL_V3_FOCUSED_HOST_PASS_PENDING_SA_REVIEW '+hashlib.sha256(raw).hexdigest(),flush=True)
if __name__=='__main__':main()
,(root/'G1_RESEARCH_RULES.md').read_bytes()),'ACTIVE_RUNTIME_MARKER')
    check(git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md')=='e09c35a82f06a97fe5406ba36bb3fd9664913583','ROOT_IDENTITY')
    manifest_path=root/'docs/research_rules/M39_IARL_V3_R3_COMPLETION_MANIFEST.json'
    manifest=json.loads(manifest_path.read_bytes());sources=source_provenance(root,manifest)
    t.ptr_clear_bootstrap(args)
    from ..v2.admission import parent_evidence
    parent=parent_evidence(root);config=parent['reward']
    check(config['scales']['tracking_lin_vel']==1. and config['scales']['tracking_ang_vel']==.75 and config['tracking_sigma']==.25,'TRACKING_CONFIG')
    upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    check(git(upstream,'rev-parse','HEAD')==t.PIN and not git(upstream,'status','--porcelain'),'PLAYGROUND_PIN')
    joystick=upstream/'mujoco_playground/_src/locomotion/g1/joystick.py';ast.parse(joystick.read_bytes())
    spec=PathFinder.find_spec('brax',sys.path);check(spec is not None and spec.origin is not None,'BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    check(hashlib.sha256(raw).hexdigest()==b.PINNED_SHA,'BRAX_SHA')
    check(c.scalar_equivalents()==124 and len(c.FIELDS)==68 and len(added_check_names())==51,'SCHEMA')
    check(len(metric_names())==manifest['ledger_metric_names_static_count'],'METRIC_INVENTORY')
    geometry=geometry_cases();prediction_checks=prediction_cases();cycles=cycle_cases();rewards=reward_cases()
    extra,generated_hash=additional_cases(root,raw)
    batches=[]
    for motion in (0,3):
        result=batch_fixture(root,motion);batches.append(result);print('IARL3_ACTUAL_BATCH',json.dumps(result,sort_keys=True),flush=True)
    extra.append('root_endpoint_terminal')
    check(set(extra)==set(ADDITIONAL) and len(extra)==len(ADDITIONAL),'ADDITIONAL_INVENTORY')
    check(t.ssrpc_static_no_native(),'NATIVE_IMPORT_END')
    # Explicit limitation: synthetic layout admission is not actual model metadata.
    report=dict(status='FOCUSED_HOST_PASS_PENDING_SA_REVIEW',source_head=args.expected_head,source_manifest_sha256=digest(manifest_path),
        sources=sources,dependency_count=len(manifest['immutable_dependencies']),geometry=geometry,prediction=prediction_checks,
        cycles=cycles,reward=rewards,additional=extra,batches=batches,scalar_equivalents=124,metric_key_count=len(metric_names()),
        exposure_checks=sorted(added_check_names()),total_exposure_gate_count=86,brax_sha256=b.PINNED_SHA,
        joystick_sha256=digest(joystick),held_generated_sha256=generated_hash,numpy_version=np.__version__,
        actual_native_model_layout_verified=False,terminal_native_root_endpoint_independent=False,typed_runtime_restore_verified=False,
        zero_native_execution=True,zero_optimizer_updates=True,runtime_held=True,promotion_authorized=False)
    out=args.output
    check(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists(),'REPORT_PATH')
    raw=(json.dumps(report,sort_keys=True,separators=(',',':'))+'\n').encode()
    check(len(raw)<=65536,'REPORT_CAP')
    with out.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    print('IARL_V3_FOCUSED_HOST_PASS_PENDING_SA_REVIEW '+hashlib.sha256(raw).hexdigest(),flush=True)
if __name__=='__main__':main()
