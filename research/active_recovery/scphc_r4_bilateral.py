"""Offline, exact B6 evidence only. No native, training or scheduler authority."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path
import numpy as np

ARCHIVE_SHA = 'e815b698b2f01023a354cd664f2f0b5ad211d670fcd63b30bb6e2e3425b65b5b'
PREFIX = 'm470_h4_iarl_v1_scphc_r4b6/'
COMMANDS = np.array([(0,0,0),(.2,0,0),(.6,0,0),(.4,0,.8),(.4,0,-.8),(0,.35,0),(-.2,0,0),(0,-.35,0),(.3,.2,0),(.3,-.2,0),(0,0,.8),(0,0,-.8)],np.float32)
# Exact historical ROW transport, pinned B5 journal blob 754739b1ffc289f845ec2e3e391f08a4f0c4d005.
ROW = np.dtype([('request','<f4',(29,)),('ctrl','<f4',(29,)),('force','<f4',(29,)),('moment','<f4',(29,35)),('gravcomp','<f4',(35,)),('applied','<f4',(35,)),('joint','<f4',(29,)),('pre_sample','<f4',(20,)),('pre_quat','<f4',(4,)),('post_sample','<f4',(20,)),('velocity','<f4',(3,)),('pre_commands','<f4',(3,3)),('post_commands','<f4',(3,3)),('tilt','<f4'),('track_l','<f4'),('track_a','<f4'),('risk','<f4'),('magnitude','<f4'),('age','<u2'),('due','<i2'),('pre_step','<i4'),('post_step','<i4'),('ordinal','u1'),('direction','i1'),('phase_target','u1'),('pre_contact','u1'),('flags','u1',(16,))],align=False)
PAIRS = ((5,7,1),(8,9,1),(3,4,2),(10,11,2))


def require(ok, label):
    if not bool(ok):
        raise ValueError('B7_BILATERAL_'+label)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def window(rows, motion, bounds, limited):
    """Only complete coherent OFF windows; no contact-as-phase or mastery claim."""
    require(rows.dtype == ROW and rows.shape == (100,), 'WINDOW_SCHEMA')
    require(np.array_equal(rows['age'],np.arange(200,300)), 'CLOCK')
    require(all(np.isfinite(rows[k]).all() for k in ROW.names if ROW[k].base.kind == 'f'), 'FINITE')
    require(np.all(rows['flags']<=1) and np.all(rows['pre_contact']<=3), 'FLAGS')
    f=rows['flags']; require(np.all(f[:,0:2]) and not np.any(f[:,2:7]), 'LIFECYCLE')
    require(np.all(rows['ordinal']==0) and np.all(rows['direction']==-1) and np.all(rows['magnitude']==0), 'OFF')
    cmd=COMMANDS[motion]; require(np.all(rows['pre_commands']==cmd) and np.all(rows['post_commands']==cmd), 'COMMAND')
    require(np.array_equal(rows['request'],rows['ctrl']), 'REQUEST_CTRL')
    low=(rows['request']<bounds[:,0])&limited; high=(rows['request']>bounds[:,1])&limited
    excess=low|high; require(np.array_equal(excess.any(1),f[:,7].astype(bool)), 'EXCESS')
    c=rows['pre_contact']; v=rows['velocity'].astype(np.float64); e=v-cmd
    t=np.zeros((4,4),dtype=np.int64); np.add.at(t,(c[:-1],c[1:]),1)
    bins=np.bincount(c,minlength=4); require(bins.sum()==100 and t.sum()==99,'CONTACT_CONSERVATION')
    # Contact is pre-step; velocity and load are retained post-step samples.
    by_contact=[None if not n else v[c==j].mean(0).tolist() for j,n in enumerate(bins)]
    return dict(mean_velocity=v.mean(0).tolist(),rmse_xy=float(np.sqrt(np.mean(np.sum(e[:,:2]**2,1)))),rmse_yaw=float(np.sqrt(np.mean(e[:,2]**2))),contact_bins=bins.tolist(),contact_transitions=t.tolist(),mean_velocity_by_pre_contact=by_contact,post_load_mean=rows['post_sample'][:,:2].astype(float).mean(0).tolist(),ankle_request_below=low[:,[5,11]].sum(0).tolist(),ankle_request_above=high[:,[5,11]].sum(0).tolist(),request_union=int(excess.any(1).sum()),hip_ankle_joint_mean=rows['joint'][:,[1,5,7,11]].astype(float).mean(0).tolist(),physical_flags=f[:,8:11].sum(0).tolist(),phase_verified=False,mastery=None)


def paired(left,right,axis):
    # Signed command-aligned progress. Never abs() wrong-way motion.
    l=float(left['mean_velocity'][axis]); r=-float(right['mean_velocity'][axis])
    return dict(left=l,right=r,gap=l-r,right_over_left=None if l<=0 else r/l,minimum=min(l,r))


def compare_progress(old,new):
    """Descriptive counterexamples, not promotion gates or numerical approval."""
    return dict(left_delta=new['left']-old['left'],right_delta=new['right']-old['right'],minimum_delta=new['minimum']-old['minimum'],gap_change=abs(new['gap'])-abs(old['gap']),mastery=None)


def read_b6(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    require(h.hexdigest()==ARCHIVE_SHA,'ARCHIVE_PIN')
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist())==len(set(z.namelist())),'DUPLICATE_MEMBER')
        def raw(name):return z.read(PREFIX+name)
        def obj(name):return json.loads(raw(name))
        d=obj('decision.json'); m=obj('manifest.json'); model=obj('model.json'); plant=obj('plant.json')
        require(d['status']=='ANCESTRY_REPLAY_COMPLETE_HELD' and d['groups']==192 and d['rows']==85824 and d['reference_groups']==96,'DECISION')
        require(d['manifest_sha256']==digest(raw('manifest.json')) and all(d[k]==0 for k in ('fit','ppo_sgd','normalizer_updates')),'MANIFEST')
        require(plant['actuator_names'][5]=='left_ankle_roll_joint' and plant['actuator_names'][11]=='right_ankle_roll_joint','AXIS')
        bounds=np.frombuffer(bytes.fromhex(model['fields']['actuator_ctrlrange']),'<f4').reshape(29,2)
        limited=np.frombuffer(bytes.fromhex(model['fields']['actuator_ctrllimited']),'<i4').astype(bool)
        require(ROW.itemsize==5116 and len(d['blocks'])==96,'SCHEMA')
        out={p:{} for p in ('C401M','M30','M37')}; seen=set()
        for i in range(192):
            g=obj(f'group_{i:03d}.receipt.json'); p,split,seed,mo,off=g['key']; b=d['blocks'][i%96]
            require(p==('C401M' if i<96 else 'M30') and g['key'][1:]==b['key'] and off=='OFF' and g['native_outcome']==0,'KEY')
            require(g['policy_fingerprint']==m['policies'][p]['before']==m['policies'][p]['after'],'POLICY')
            require(g['model_sha256']==m['model']['sha256']==digest(raw('model.json')),'MODEL')
            r=g['row']; data=raw(r['name']); require(r['index']==i and r['name']==f'group_{i:03d}.bin' and r['rows']==447 and r['bytes']==len(data)==447*ROW.itemsize and r['sha256']==digest(data),'ROW_PIN')
            key=(split,seed,mo); require((p,key) not in seen,'DUPLICATE_KEY'); seen.add((p,key))
            out[p][key]=window(np.frombuffer(data,ROW)[200:300],mo,bounds,limited)
            if p=='M30':
                q=b['comparisons']['M30->M37']['windows']['200_299']['candidate']['metrics']; require(q is not None,'HISTORICAL_WINDOW')
                out['M37'][key]=dict(mean_velocity=q['mean_velocity'],rmse_xy=q['rmse_xy'],rmse_yaw=q['rmse_yaw'],contact_bins=None,phase_verified=False,mastery=None)
        require(all(len(v)==96 for v in out.values()),'INVENTORY')
    result={}
    for p,rows in out.items():
        result[p]=[dict(split=s,seed=seed,left_motion=l,right_motion=r,axis=a,**paired(rows[s,seed,l],rows[s,seed,r],a)) for s,seed in sorted({k[:2] for k in rows}) for l,r,a in PAIRS]
    return dict(status='OFFLINE_DESCRIPTIVE_ONLY',archive_sha256=ARCHIVE_SHA,raw_groups=192,raw_window_ticks=19200,historical_summary_groups=96,rows={p:[dict(split=k[0],seed=k[1],motion=k[2],**v) for k,v in sorted(q.items())] for p,q in out.items()},pairs=result,phase_verified=False,numerical_approved=False,mastery=None,fit=0,native=0,ppo_sgd=0)


if __name__=='__main__':
    require(len(sys.argv)==3,'USAGE_ARCHIVE_OUTPUT')
    result=read_b6(Path(sys.argv[1]))
    with open(sys.argv[2],'x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
