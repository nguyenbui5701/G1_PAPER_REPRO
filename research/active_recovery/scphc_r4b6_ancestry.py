"""Held R4-B6 OFF evidence/comparison kernels. No native or authorization path."""
import hashlib,json,math,os,stat
from pathlib import Path
import numpy as np

CAL=(18426001,18426003,18426007,18426009)
VAL=(18426011,18426013,18426017,18426019)
POLICIES=('C401M','M30')
CAP=447
HORIZON=500
WINDOWS=((190,200),(100,200),(200,300))
# Exact frozen R3 host arithmetic, not NumPy exp (may differ by one ULP).
TRACK_L=np.float32(math.exp(float(np.float32(-.20**2/.25))))
TRACK_A=np.float32(float(np.float32(.75))*float(np.float32(math.exp(float(np.float32(-.30**2/.25))))))
HEAD='e7a51f3b127f1b886491d8d0f532b74e3643bc8e'
REF='m463_runs/m470_h4_iarl_v1_scphc_r4_mtr'
PINS={
 'manifest.json':'8e9189d50ea360e95fd20e643199e62edea75bf8857a48f19e0cbff1317adb83',
 'decision.json':'4cdb3c93d9c44974dcafdae05f5dafddb09bfd2704433ffcd5e1b186fe8fcfc0',
 'model.json':'47ba49cf335152107bbf53bb5d67f4082a735908b5b6f69d3a5d8ef66a4166e1',
 'plant.json':'26f2ad17010fd0d98cb9d028db5da2304e77a0224dd341ba470ca1b69a4732b7',
 'supervisor.terminal.json':'c59cdebfa322531b4143c59fa45c64652355df844c41e481303ae1c589a4463d',
 'attempt.json':'8256d1f86b41a64b9c34dd02bd41a102a2d9d6dab599ca13cbb592abd98dc8d0',
 'dispatch.started.json':'efdbbeccba1fc897f31b9ec48c36f83d2750c44e84001190e191dc719492855d'}
OUTER_LOG='955b0a00daf635f3167e84444fa31eb5a49fc53bb29769bd1bbd8bca4f9fdc99'
OUTER_RECEIPT='b682df422aeeba062e6cf1fbe76dd853768ee5228a178d31ea2786cb35443631'
CHECKPOINTS={
 'C401M':('m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack','1ccf579ea35d4518713b00ea20d77db8463bc469b7de903b8f10f457b3dc90b8'),
 'M30':('m463_runs/m470_h4_m30_ptr_clear_v1/m463_easy_repeat_support_longtrain_step_025690112.msgpack','05db7c7e53fc203e8a0f305ae353c547d7d9d4f1e7067e7c4dbd4e7db8dc722a')}
INITIAL_EXTRA=('pre_qpos','pre_qvel','pre_rng','pre_actor','pre_critic')
INITIAL_BASE=('pre_sample','pre_quat','pre_commands','pre_step','due')

def require(ok,label):
    if not bool(ok):raise ValueError('R4B6_'+label)

def digest(raw):return hashlib.sha256(raw).hexdigest()

def keys():return tuple((s,v,i,'OFF') for s,vs in (('CAL',CAL),('VAL',VAL)) for v in vs for i in range(12))

def plan():
    k=tuple((p,*q) for p in POLICIES for q in keys())
    require(len(k)==len(set(k))==192,'PLAN')
    return dict(keys=k,resets=192,groups=192,schedule_cap=192*CAP,physical_cap=192*HORIZON,fit=0,ppo_sgd=0,normalizer_updates=0,numerical_approved=False,calibration_authorized=False,promotion_authorized=False)

def read_pinned(path,sha,cap,size=None):
    path=Path(path);require(path.parent.is_dir() and not path.parent.is_symlink(),'PARENT')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(f.fileno());require(stat.S_ISREG(st.st_mode) and 0<st.st_size<=cap and (size is None or st.st_size==size),'SIZE')
        raw=f.read(st.st_size+1)
    require(len(raw)==st.st_size and digest(raw)==sha,'DIGEST_'+path.name)
    return raw

def reference_header(root):
    folder=Path(root)/REF
    v={n:json.loads(read_pinned(folder/n,h,16*1024**2)) for n,h in PINS.items()}
    receipt=json.loads(read_pinned(Path(str(folder)+'_outer.receipt.json'),OUTER_RECEIPT,65536))
    read_pinned(Path(str(folder)+'_outer.log'),OUTER_LOG,16*1024**2,165026)
    m=v['manifest.json'];d=v['decision.json'];t=v['supervisor.terminal.json'];a=m['authorization']
    require(receipt['authorization_head']==HEAD and receipt['status']=='CAPTURE_COMPLETE' and receipt['outer_rc']==receipt['tee_rc']==0 and receipt['outer_log_sha256']==OUTER_LOG,'OUTER')
    require(m['policy_before']==m['policy_after']=='9bdc219d79859b903d9a43a6503e4823541b7e07f002f091e108ca0679b92498' and m['fit']==m['ppo_sgd']==m['normalizer_updates']==0 and m['deterministic_actor'] is True and m['domain_randomization'] is False and m['threefry_partitionable'] is False,'FROZEN')
    require(len(m['groups'])==288 and m['rows']==126985 and len(d['blocks'])==96 and d['groups']==288 and d['rows']==m['rows'] and d['status']=='REPLAY_COMPLETE_HELD' and d['manifest_sha256']==PINS['manifest.json'] and d['partial_branches']==[],'REFERENCE')
    require(t['status']=='COMPLETE_PENDING_SA_REVIEW' and t['decision_sha256']==PINS['decision.json'] and t['promotion_authorized'] is False and d['numerical_approved'] is False and d['calibration_authorized'] is False and d['mastery'] is None,'HELD')
    require(v['attempt.json']['authorization']==a and v['dispatch.started.json']['authorization']==a and v['dispatch.started.json']['pid']==m['worker_pid'],'ATTEMPT')
    require(m['model']['sha256']==PINS['model.json'] and m['plant']['sha256']==PINS['plant.json'],'PLANT_PINS')
    return v

def reference_rows(folder,header,index,row_dtype,extra_dtype):
    require(type(index) is int and 0<=index<96 and row_dtype.itemsize==5116 and extra_dtype.itemsize==3392,'SCHEMA')
    i=index*3;key=keys()[index];m=header['manifest.json'];d=header['decision.json'];p=m['groups'][i]
    name='group_%03d.receipt.json'%i
    require(p['name']==name,'RECEIPT_NAME')
    g=json.loads(read_pinned(Path(folder)/name,p['sha256'],65536,p['bytes']))
    require(g['key']==list(key) and g['model_sha256']==PINS['model.json'] and d['blocks'][index]['key']==list(key[:3]),'KEY')
    arrays=[]
    for name,r,dt in (('group',g['row'],row_dtype),('extra',g['extra'],extra_dtype)):
        n='%s_%03d.bin'%(name,i);require(r['name']==n and r['index']==i and type(r['rows']) is int and 0<r['rows']<=CAP and r['bytes']==r['rows']*dt.itemsize,'BINARY_RECEIPT')
        arrays.append(np.frombuffer(read_pinned(Path(folder)/n,r['sha256'],CAP*dt.itemsize,r['bytes']),dt).copy())
    b,x=arrays;require(len(b)==len(x) and len(b)==d['blocks'][index]['branches']['OFF']['rows'],'ROWS')
    require(np.array_equal(b['age'],np.arange(len(b))) and np.all(b['ordinal']==0) and np.all(b['magnitude']==0) and np.all(b['direction']==-1),'OFF')
    return b,x,g

def initial_match(ref_base,ref_extra,base,extra):
    require(all(len(x)>0 for x in (ref_base,ref_extra,base,extra)),'INITIAL_EMPTY')
    def same(x,y):return x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
    mismatch=[k for k in INITIAL_BASE if not same(ref_base[k][0],base[k][0])]+[k for k in INITIAL_EXTRA if not same(ref_extra[k][0],extra[k][0])]
    return dict(initial_observables_match=not mismatch,mismatch=mismatch,full_hidden_state_verified=False)

def window(base,usable,command,lo,hi):
    require((lo,hi) in WINDOWS and len(usable)==len(base) and usable.dtype==np.bool_,'WINDOW')
    cmd=np.asarray(command,np.float64);require(cmd.shape==(3,) and np.isfinite(cmd).all(),'COMMAND')
    if len(base)<hi or not usable[:hi].all():return dict(complete=False,metrics=None)
    q=base[lo:hi];v=q['velocity'].astype(np.float64);e=v-cmd
    require(np.isfinite(e).all() and np.all(q['pre_commands']==cmd.astype(np.float32)) and np.all(q['post_commands']==cmd.astype(np.float32)) and np.all(q['flags']<=1),'WINDOW_VALUES')
    f=q['flags'].astype(bool);l=q['track_l']>=TRACK_L;a=q['track_a']>=TRACK_A
    physical=f[:,7:11].any(axis=1)|(np.maximum(q['post_sample'][:,0],q['post_sample'][:,1])<np.float32(.05))|(q['tilt']>15)
    mean=e.mean(0);xy=np.linalg.norm(e[:,:2],axis=1);yaw=np.abs(e[:,2])
    return dict(complete=True,metrics=dict(mean_velocity=v.mean(0).tolist(),mean_signed_error=mean.tolist(),bias_xy=float(np.linalg.norm(mean[:2])),bias_yaw=float(abs(mean[2])),rmse_xy=float(np.sqrt(np.mean(xy**2))),rmse_yaw=float(np.sqrt(np.mean(yaw**2))),request_fraction=float(f[:,7].mean()),physical_proxy_any=bool(physical.any()),strict_all_ticks=bool(np.all(~physical&l&a)),instant_tracking_all_ticks=bool(np.all(l&a))))

def compare(ref_base,ref_extra,base,extra,ref_usable,usable,command):
    result=initial_match(ref_base,ref_extra,base,extra);windows={}
    for lo,hi in WINDOWS:
        r=window(ref_base,ref_usable,command,lo,hi);c=window(base,usable,command,lo,hi)
        comparable=result['initial_observables_match'] and r['complete'] and c['complete']
        delta={k:c['metrics'][k]-r['metrics'][k] for k in ('bias_xy','bias_yaw','rmse_xy','rmse_yaw','request_fraction')} if comparable else None
        windows[f'{lo}_{hi-1}']=dict(reference=r,candidate=c,comparable=comparable,delta=delta)
    return dict(**result,windows=windows,phase_verified=False,numerical_approved=False,calibration_authorized=False,mastery=None,promotion_authorized=False)
