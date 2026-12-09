"""Held, descriptive motion competence over verified TRAIN learning receipts.
No sampling, threshold, calibration, native execution or promotion authority.
"""
import hashlib
import json
import numpy as np

GROUPS = ('original_left','bridge_left','original_right','bridge_right')
COMMANDS = ((0.,.35,0.),(0.,.175,0.),(0.,-.35,0.),(.15,-.275,0.))
REASONS = ('control','joint','force','collision','load','tilt','linear','angular')

def req(ok, label):
    if not ok: raise ValueError('R4_COMPETENCE_'+label)

def sha(row):
    return hashlib.sha256(json.dumps({k:v for k,v in row.items() if k!='sha256'}, sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def describe(report, *, verify_prefix):
    """Caller MUST bind repository's independent reader, not a trust flag.
    All counts from complete epochs only; no epoch-to-epoch carry.
    """
    link=verify_prefix(report)
    host=report['r4_records']; rows=report['r4_learning_records']; n=len(host)
    req(n==len(rows) and 0<n<=24 and link['learning']['receipt_count']==n,'PREFIX')
    req(link['learning']['last_sha256']==rows[-1]['sha256'],'PREFIX_SHA')
    prior_h=prior_l=None
    for i,(h,r) in enumerate(zip(host,rows),1):
        req(h['index']==r['index']==i and h['committed'] is True and h['guarded'] is True and h['source']=='TRAIN','HOST')
        req(h['sha256']==sha(h) and r['sha256']==sha(r) and r['host_sha256']==h['sha256'],'SHA')
        req(h['previous_sha256']==prior_h and r['previous_sha256']==prior_l,'CHAIN')
        req(r['source']=='TRAIN_DIAGNOSTIC' and r['mastery'] is None and r['production_authorized'] is False,'AUTHORITY')
        prior_h,prior_l=h['sha256'],r['sha256']
    epochs=link['learning']['epochs']; req(len(epochs)==n//4,'EPOCH_COUNT')
    out=[]
    for j,e in enumerate(epochs):
        z=np.asarray(e['counts']); req(z.shape==(4,6,2,6) and z.dtype.kind in 'iu' and np.all(z>=0),'WINDOW_SCHEMA')
        req(np.all(z[...,1]<=z[...,0]) and np.all(z[...,2:]<=z[...,1,None]),'WINDOW_SUBSET')
        req(e['relative_R']=='BLOCKED' and e['mastery'] is None,'EPOCH_AUTHORITY')
        ticks=sum(np.asarray(r['ticks'],dtype=np.int64) for r in rows[j*4:j*4+4]); req(ticks.shape==(4,6,3,14) and np.all(ticks>=0),'TICK_SCHEMA')
        req(np.all(ticks[...,1]<=ticks[...,0]) and np.all(ticks[...,2:]<=ticks[...,1,None]),'TICK_SUBSET')
        for g,name in enumerate(GROUPS):
            for level in range(6):
                a,b=z[g,level]; blockers=['RELATIVE_R_BLOCKED','NUMERICAL_APPROVAL_REQUIRED']
                if a[1]==0: blockers.append('PRE_UNOBSERVED_OR_INCOMPLETE')
                elif a[2]<a[1]: blockers.append('PRE_STRICT_FAILURE_PRESENT')
                if b[1]==0: blockers.append('TAIL_UNOBSERVED_OR_INCOMPLETE')
                elif b[2]<b[1]: blockers.append('TAIL_STRICT_FAILURE_PRESENT')
                for phase,p in (('PRE',1),('TAIL',2)):
                    for k,c in zip(REASONS,ticks[g,level,p,6:]):
                        if c: blockers.append(phase+'_'+k.upper())
                out.append(dict(epoch=j+1,group=name,command=list(COMMANDS[g]),level=level,
                    pre=a.tolist(),tail=b.tolist(),pre_not_observed=int(e['pre_not_observed'][g][level]),
                    tail_not_observed_group=int(e['tail_not_observed'][g]),blockers=blockers,
                    decision='HOLD',mastery=None))
    return dict(receipt_count=n,complete_epochs=n//4,partial_chunks=n%4,rows=out,relative_R='BLOCKED',
                mastery=None,production_authorized=False,promotion_authorized=False)
