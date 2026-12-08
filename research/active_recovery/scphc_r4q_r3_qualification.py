"""R4Q-R3 isolated held frozen-M37 qualification; numerical and generated source unchanged."""
import ast
import hashlib
import io
import os
from pathlib import Path

LANES=8192
UNROLL=32
CHUNKS=(5,5,5,4)
CAP=LANES*UNROLL*sum(CHUNKS)
RAW_CAP=512*1024**2
# These are actual native post-step values, not observations after AutoReset.
NATIVE={'q4_request':(29,), 'q4_ctrl':(29,), 'q4_joint':(29,),
        'q4_force':(29,), 'q4_demand':(35,), 'q4_applied':(35,),
        'q4_gravcomp':(35,), 'q4_velocity':(3,)}
INTS=('ext_pre_profile','ext_pre_motion','ext_pre_age','ext_pre_count','ext_post_count','ext_post_last',
      'ext_row_assigned','ext_row_executed','ext_row_outcome','sc3_pre_level','sc3_pre_outcome','sc3_post_outcome',
      'h4_boundary','h4_motion','h4_actor_motion','m463_direction','h4_changed','h4_refresh','r4_variant','r12_terminal','r12_timeout','ptr_coherent',
      'r12_ctrl_excess','r12_joint_excess','r12_force_excess','r12_foot_foot','iarl_post_valid','iarl_safe','ext_row_actual_direction')
FLOATS=('m463_magnitude','ptr_tilt','iarl_track_l','iarl_track_a','r4_variant_draw','ptr_pre_native_0','ptr_pre_native_1','ptr_pre_native_2')
FIELDS=INTS+FLOATS+('iarl_post_sample',)+tuple(NATIVE)


def require(ok,why):
    if not bool(ok):raise ValueError('R4Q_'+why)


def contract():
    return dict(lanes=LANES,unroll=UNROLL,unrolls=19,epoch_ticks=608,chunks=list(CHUNKS),
                transition_cap=CAP,template_reset_lanes=LANES,restore_reset_lanes=LANES,initial_reset_lanes=2*LANES,fit=0,optimizer_updates=0,normalizer_updates=0,evaluation=0,
                source='TRAIN_RESEARCH_QUALIFICATION',native_authorized=False,production_authorized=False,
                calibration_authorized=False,mastery=None,raw_cap_bytes=RAW_CAP)


def blank_native(xp):
    return {k:xp.zeros(s,xp.float32) for k,s in NATIVE.items()}


def native_fields(xp,env,after):
    """Read only the final solve, before the outer AutoReset. No extra physics."""
    d=after.data
    v=dict(q4_request=after.info['motor_targets'],q4_ctrl=d.ctrl,q4_joint=d.qpos[7:],
           q4_force=d.actuator_force,q4_demand=d.actuator_force@d.actuator_moment,
           q4_applied=d.qfrc_actuator,q4_gravcomp=d.qfrc_gravcomp,
           q4_velocity=xp.concatenate((env.get_local_linvel(d,'pelvis')[:2],env.get_gyro(d,'pelvis')[2:3])))
    require(all(v[k].shape==s and v[k].dtype==xp.float32 for k,s in NATIVE.items()),'NATIVE_SCHEMA')
    return v


def anchor_mask(np,x):
    p,m,v=(x[k] for k in ('ext_pre_profile','ext_pre_motion','r4_variant'))
    left=(p==2)&(m==5);right=(p==3)&(m==7)
    require(np.all((v==0)|(left&(v==12))|(right&(v==14))),'IDENTITY')
    return left|right


def compact_rows(np,x,index,*,lanes=LANES):
    """Keep every anchor row, even terminal/censored/invalid. No outcome sampling."""
    require(type(index) is int and 1<=index<=19,'INDEX')
    sh=(lanes,UNROLL)
    require(set(x)==set(FIELDS),'FIELDS')
    for k in FIELDS:
        a=np.asarray(x[k]);tail=NATIVE.get(k,(20,) if k=='iarl_post_sample' else ())
        require(a.shape==sh+tail and a.dtype==(np.int32 if k in INTS else np.float32),'FIELD '+k)
    require(np.all((x['ext_pre_profile']>=0)&(x['ext_pre_profile']<=5)) and np.all((x['ext_pre_motion']>=0)&(x['ext_pre_motion']<12)),'IDENTITY_DOMAIN')
    mask=anchor_mask(np,x);lane,tick=np.nonzero(mask)
    raw={k:np.asarray(x[k])[mask] for k in FIELDS}
    raw.update(lane=lane.astype(np.int32),tick=(tick+(index-1)*UNROLL).astype(np.int32))
    # Retain compact identity of ALL rows to independently check completeness.
    for k in ('ext_pre_profile','ext_pre_motion','r4_variant'):
        raw['all_'+k]=np.asarray(x[k]).astype(np.int8)
    return raw


def read_rows(np,raw,index,*,lanes=LANES):
    sh=(lanes,UNROLL);keys=('ext_pre_profile','ext_pre_motion','r4_variant')
    require(set(raw)==set(FIELDS)|{'lane','tick'}|{'all_'+k for k in keys},'RAW_KEYS')
    x={k:raw['all_'+k] for k in keys}
    require(all(a.shape==sh and a.dtype==np.int8 for a in x.values()),'IDENTITY_SCHEMA')
    require(np.all((x[keys[0]]>=0)&(x[keys[0]]<=5)) and np.all((x[keys[1]]>=0)&(x[keys[1]]<12)),'IDENTITY_DOMAIN')
    mask=anchor_mask(np,x);lane,tick=np.nonzero(mask);n=len(lane)
    require(raw['lane'].dtype==raw['tick'].dtype==np.int32 and np.array_equal(raw['lane'],lane) and np.array_equal(raw['tick'],tick+(index-1)*UNROLL),'RAW_SELECTION')
    for k in FIELDS:
        a=raw[k];tail=NATIVE.get(k,(20,) if k=='iarl_post_sample' else ())
        require(a.shape==(n,)+tail and a.dtype==(np.int32 if k in INTS else np.float32),'RAW_SCHEMA '+k)
        if k not in INTS:require(np.isfinite(a).all(),'RAW_NONFINITE '+k)
    for k in keys:require(np.array_equal(raw[k],x[k][mask]),'RAW_IDENTITY')
    for k in ('h4_boundary','h4_changed','h4_refresh','r12_terminal','r12_timeout','ptr_coherent','iarl_post_valid','iarl_safe'):
        require(np.isin(raw[k],(0,1)).all(),'RAW_FLAG '+k)
    event=raw['ext_row_executed']>0
    require(np.array_equal(raw['ext_row_actual_direction'][event],raw['m463_direction'][event]),'RAW_ACTUAL_DIRECTION')
    require(np.all((raw['ext_pre_age']>=0)&(raw['ext_pre_age']<608)),'RAW_AGE')
    require(np.all((raw['r4_variant_draw']>=0)&(raw['r4_variant_draw']<1)),'RAW_DRAW')
    live=(raw['ptr_coherent']==1)&(raw['sc3_pre_outcome']==0)
    m=raw['ext_pre_motion'];v=raw['r4_variant'];cmd=np.stack([raw['ptr_pre_native_'+str(j)] for j in range(3)],axis=-1)
    want=np.stack((np.where(v==14,.15,0),np.where(v==12,.175,np.where(v==14,-.275,np.where(m==5,.35,-.35))),np.zeros(n)),axis=-1).astype(np.float32)
    require(np.array_equal(cmd[live],want[live]),'RAW_COMMAND')
    return n


def b8_report(np,rows,ctrlrange,limited,*,load,track_l,track_a,pending):
    """Descriptive original/bridge windows; never invent a matched OFF reference."""
    require(ctrlrange.shape==(29,2) and limited.shape==(29,) and np.isfinite(ctrlrange).all() and np.all(ctrlrange[:,0]<=ctrlrange[:,1]) and np.isin(limited,(0,1)).all(),'CTRL_MODEL')
    limited=limited.astype(bool);groups={};result={}
    for raw in rows:
        for k in range(len(raw['lane'])):
            p,m,v,level=(int(raw[f][k]) for f in ('ext_pre_profile','ext_pre_motion','r4_variant','sc3_pre_level'))
            cell=(p,m,v,level);g=result.setdefault(str(cell),dict(rows=0,assignments=0,request_excess=0,stored_ctrl_excess=0,events=0,terminal=0,censored=0,pre_complete=0,pre_incomplete=0,pre_strict=0,tail_complete=0,tail_incomplete=0,tail_strict=0,tail_P_clear=0,tail_C_clear=0,tail_directional_progress=0,native_unsafe_without_four_flags=0,second_events=0,pre_reason_ticks=[0]*8,tail_reason_ticks=[0]*8,request_low=[0]*29,request_high=[0]*29,stored_low=[0]*29,stored_high=[0]*29))
            g['rows']+=1;g['assignments']+=int(raw['h4_boundary'][k]==1)
            req=raw['q4_request'][k];ctrl=raw['q4_ctrl'][k]
            g['request_excess']+=int(np.any(limited&((req<ctrlrange[:,0])|(req>ctrlrange[:,1]))))
            g['stored_ctrl_excess']+=int(np.any(limited&((ctrl<ctrlrange[:,0])|(ctrl>ctrlrange[:,1]))))
            for name,values in (('request_low',req<ctrlrange[:,0]),('request_high',req>ctrlrange[:,1]),('stored_low',ctrl<ctrlrange[:,0]),('stored_high',ctrl>ctrlrange[:,1])):
                g[name]=(np.asarray(g[name])+ (limited&values)).tolist()
            g['second_events']+=int(raw['ext_row_executed'][k]==2)
            g['events']+=int(raw['ext_row_executed'][k]>0);g['terminal']+=int(raw['r12_terminal'][k]>0);g['censored']+=int(raw['ext_row_outcome'][k]==3)
            age=int(raw['ext_pre_age'][k]);count=int(raw['ext_post_count'][k]);last=int(raw['ext_post_last'][k]);rel=age-last
            if raw['sc3_pre_outcome'][k]!=pending or raw['ext_row_executed'][k]>0:continue
            phase='pre' if count==0 and 190<=age<=199 else 'tail' if count==2 and 91<=rel<=100 else None
            if phase is None:continue
            key=(cell,int(raw['lane'][k]),int(raw['tick'][k])-age,phase)
            good=bool(raw['iarl_post_valid'][k] and raw['ptr_coherent'][k] and not any(raw[f][k] for f in ('r12_terminal','r12_timeout','h4_changed','h4_refresh')) and raw['ext_row_outcome'][k]!=3)
            flags=[raw[f][k]>0 for f in ('r12_ctrl_excess','r12_joint_excess','r12_force_excess','r12_foot_foot')]
            unsafe=raw['iarl_safe'][k]!=1
            g['native_unsafe_without_four_flags']+=int(unsafe and not any(flags))
            flags.extend((max(raw['iarl_post_sample'][k,:2])<load,raw['ptr_tilt'][k]>15,raw['iarl_track_l'][k]<track_l,raw['iarl_track_a'][k]<track_a))
            groups.setdefault(key,[]).append((age if phase=='pre' else rel,good,tuple(flags),float(raw['q4_velocity'][k,1]),int(raw['sc3_post_outcome'][k]),bool(unsafe)))
    for (cell,lane,start,phase),items in groups.items():
        g=result[str(cell)];want=list(range(190,200) if phase=='pre' else range(91,101))
        items.sort(key=lambda x:x[0]);complete=[z[0] for z in items]==want and all(z[1] for z in items)
        g[phase+'_reason_ticks']=(np.asarray(g[phase+'_reason_ticks'])+np.asarray([z[2] for z in items if z[1]],dtype=np.int64).reshape(-1,8).sum(axis=0)).tolist()
        if not complete:g[phase+'_incomplete']+=1;continue
        g[phase+'_complete']+=1;strict=not any(z[5] or any(z[2][4:]) for z in items);g[phase+'_strict']+=int(strict)
        if phase=='tail':
            expected=1 if strict else 2 if any(z[5] for z in items) else 3
            require(items[-1][4]==expected,'TAIL_STRICT_BIND')
            g['tail_P_clear']+=int(not any(z[5] or any(z[2][:6]) for z in items));g['tail_C_clear']+=int(not any(any(z[2][6:]) for z in items))
            p,m,v,_=cell;target=.175 if v==12 else -.275 if v==14 else .35 if m==5 else -.35
            signed=np.asarray([z[3] for z in items])*np.sign(target)
            g['tail_directional_progress']+=int(signed.mean()>=.5*abs(target) and (signed>0).sum()>=8)
    for g in result.values():
        g['pre_window_not_observed']=max(0,g['assignments']-g['pre_complete']-g['pre_incomplete'])
        g['tail_window_not_observed']=max(0,g['second_events']-g['tail_complete']-g['tail_incomplete'])
    return dict(cells=result,reason_order=['control','joint','force','collision','load','tilt','linear','angular'],reference='UNMATCHED_OFF_REFERENCE',relative_R='BLOCKED',phase_verified=False,mastery=None,numerical_approved=False,calibration_authorized=False,promotion_authorized=False)


def save_rows(np,out,index,raw,used):
    n=read_rows(np,raw,index);buf=io.BytesIO();np.savez_compressed(buf,**raw);data=buf.getvalue()
    require(0<=used<=RAW_CAP and len(data)<=RAW_CAP-used,'RAW_CAP')
    import shutil
    folder=Path(out);require(sum(p.stat().st_size for p in folder.iterdir() if p.is_file())+len(data)<=RAW_CAP,'OUTPUT_CAP')
    require(shutil.disk_usage(folder).free>=2*1024**3+len(data),'DISK_RESERVE')
    path=folder/f'q4_unroll_{index:02d}.npz'
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(index=index,file=path.name,rows=n,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def replay_rows(np,out,receipts):
    require(len(receipts)<=19,'RECEIPT_COUNT');used=0
    for i,r in enumerate(receipts,1):
        require(r['index']==i and r['file']==f'q4_unroll_{i:02d}.npz' and 0<r['bytes']<=RAW_CAP-used,'RECEIPT_ORDER')
        path=Path(out)/r['file'];require(path.stat().st_size==r['bytes'],'FILE_SIZE');data=path.read_bytes();used+=len(data)
        require(hashlib.sha256(data).hexdigest()==r['sha256'],'FILE_SHA')
        with np.load(io.BytesIO(data),allow_pickle=False) as z:raw={k:z[k] for k in z.files}
        require(read_rows(np,raw,i)==r['rows'],'FILE_ROWS');yield raw


def project_qualification(base,patch):
    """Derive diagnostic generator from exact mixed source, not a muted PPO."""
    def span(a,b):
        require(base.count(a)==base.count(b)==1 and base.index(a)<base.index(b),'SOURCE_ANCHOR '+a)
        return base[base.index(a):base.index(b)]
    drop=span('  gradient_update_fn = gradients.gradient_update_fn(','  def training_step(')
    tail=span('    r12_bad=jnp.broadcast_to(r4_collect_bad,data.discount.shape)\n','  if (num_training_steps_per_epoch != 19 or num_evals != 7')
    start=base.index("  h4x_audit_fn('initial',")
    rest=base[base.index('  if not eval_env:\n',start):]
    diagnostic="""    from research.active_recovery.scphc_r4_treatment import atomic_batch_carry
    from research.active_recovery.scphc_r4_qualification import FIELDS
    x=data.extras['state_extras']
    ok=~r4_collect_bad & h4x_dynamic_finite(state) & h4x_dynamic_finite(data)
    context=dict(r4_state['context'],start_tick=r4_state['context']['start_tick']+jnp.int32(32))
    candidate=(training_state,state,new_key,dict(carry=r4_candidate,context=context))
    evidence=dict(valid=ok,raw={k:x[k] for k in FIELDS},payload=r4_payload,
                  metrics=r4_reduce_fn(jnp,data.reward,x,jnp.broadcast_to(~ok,data.discount.shape),ok))
    return atomic_batch_carry(jax,jnp,ok,r4_old,candidate),evidence

  q4_step=jax.pmap(training_step,axis_name=_PMAP_AXIS_NAME,in_axes=(0,None))

"""
    final="""  epoch_key, local_key = jax.random.split(local_key)
  epoch_keys = jax.random.split(epoch_key, local_devices_to_use)
  h4x_audit_fn('epoch', keys=epoch_keys, local_key=local_key,training_state=training_state,env_state=env_state)
  carry=_strip_weak_type((training_state,env_state,epoch_keys))
  q4_index=0
  for chunk,n in enumerate((5,5,5,4),1):
    prepared_env_state,r4_state=r4_prepare_fn(carry[1],1,chunk)
    carry=(carry[0],prepared_env_state,carry[2],r4_state)
    for _ in range(n):
      before=carry
      h4x_audit_fn('q4_before',index=q4_index+1,chunk=chunk,before=before)
      carry,evidence=q4_step(carry,None)
      q4_index+=1
      evidence=jax.device_get(_unpmap(evidence))
      h4x_audit_fn('q4_unroll',index=q4_index,chunk=chunk,before=before,after=carry,evidence=evidence)
      if not bool(evidence['valid']):raise RuntimeError('R4Q_REJECTED_UNROLL')
    carry=carry[:3]
  h4x_audit_fn('q4_finish',training_state=carry[0],collected=q4_index*262144)
  return None
"""
    source=patch(base,(("raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')","raise RuntimeError('SCPHC_R4_QUALIFICATION_EXECUTION_HELD')"),(drop,'  # R4Q: gradient and optimizer execution removed.\n'),(tail,diagnostic),(rest,final)))
    # Do not remove the only authorization barrier. No optimizer, normalizer,
    # evaluation or checkpoint execution on the qualification path.
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            name=ast.unparse(node.func)
            require(name not in ('gradient_update_fn','gradients.gradient_update_fn','running_statistics.update','evaluator.run_evaluation','m470_state_checkpoint_fn','policy_params_fn','progress_fn'),'FORBIDDEN_CALL '+name)
    owner=[n for n in tree.body if isinstance(n,ast.FunctionDef) and any(isinstance(k,ast.FunctionDef) and k.name=='training_step' for k in n.body)]
    require(len(owner)==1 and any(isinstance(k,ast.Raise) and ast.unparse(k)=="raise RuntimeError('SCPHC_R4_QUALIFICATION_EXECUTION_HELD')" for k in owner[0].body),'SOURCE_HOLD')
    # The collector closes over the wrapped environment, not the state.
    # Compare syntax trees, not version-dependent ast.unparse formatting.
    # Python 3.10 includes parentheses on tuple assignment targets.
    shape=lambda node:ast.dump(node,include_attributes=False)
    target=ast.parse('for chunk,n in (): pass').body[0].target
    loops=[n for n in owner[0].body if isinstance(n,ast.For) and shape(n.target)==shape(target)]
    require(len(loops)==1 and not any(isinstance(n,ast.Name) and n.id=='env' and
            isinstance(n.ctx,ast.Store) for n in ast.walk(loops[0])),'ENV_BINDING')
    expected=ast.parse('prepared_env_state, r4_state = r4_prepare_fn(carry[1], 1, chunk)\n'
                       'carry = (carry[0], prepared_env_state, carry[2], r4_state)').body
    require(len(loops[0].body)>=2 and [shape(n) for n in loops[0].body[:2]]==
            [shape(n) for n in expected],'PREPARED_STATE_BINDING')
    compile(source,'<R4 qualification HELD>','exec');return source


def bind_collector(root,joystick_source):
    from . import scphc_r4_variant as v
    collect=v.bind_approved_collector(root,joystick_source)
    def qualification_collect(env,state,policy,key,extra_fields,carry,context):
        require(not set(extra_fields)&set(NATIVE),'SIDECAR_DUPLICATE')
        return collect(env,state,policy,key,tuple(extra_fields)+tuple(NATIVE),carry,context)
    return qualification_collect


def strip_state_sidecars(state,jax,np,*,reset=False):
    from . import scphc_r4_variant as v
    info=dict(state.info);require({k for k in info if k.startswith('q4_')}==set(NATIVE),'STATE_SIDECAR_KEYS')
    for k,shape in NATIVE.items():
        q=np.asarray(jax.device_get(info.pop(k)));require(q.shape==(1,LANES)+shape and q.dtype==np.float32 and np.isfinite(q).all(),'STATE_SIDECAR '+k)
        if reset:require(not q.any(),'STATE_RESET '+k)
    return v.approved_project_state(state.replace(info=info),jax,np,reset=reset)


def check_anchor_payload(np,raw,payload):
    """Bind retained B8 rows to independent compact physical/dose counters."""
    from . import scphc_r4_variant as v
    physical=np.asarray(payload['physical_counts']);require(physical.shape==(2,24,4),'PHYSICAL_SHAPE')
    for k,ident in enumerate((raw['r4_variant']==0,raw['r4_variant']!=0)):
        events=np.asarray(payload['original_events' if k==0 else 'variant_events']).reshape(24,6,3)
        for cell,p,m in ((5,2,5),(7,3,7)):
            mask=ident&(raw['ext_pre_profile']==p)&(raw['ext_pre_motion']==m)
            assigned=np.where(raw['h4_boundary']==1,1,raw['ext_row_assigned'])
            q=[np.count_nonzero(mask&(assigned==1))]+[np.count_nonzero(mask&(raw['ext_row_outcome']==o)) for o in (v.ext.SUCCESS,v.ext.FAILED,v.ext.CENSORED)]
            require(np.array_equal(q,physical[k,cell]),'ANCHOR_PHYSICAL_BIND')
            require(np.array_equal([[np.count_nonzero(mask&(raw['ext_row_executed']==o)&(raw['m463_direction']==d)) for o in (1,2,3)] for d in range(6)],events[cell]),'ANCHOR_EVENT_BIND')


def read_chunk(np,row,previous):
    """Independent qualification accounting, never production TRAIN credit."""
    from . import scphc_r4_variant as v,hard30_e2_ledger as el,scphc_r3_binding as rb
    j=len(previous)+1
    require(row['index']==j and j<=4 and row['source']=='TRAIN_RESEARCH_QUALIFICATION','CHUNK_ORDER')
    end=sum(CHUNKS[:j])*32;start=end-CHUNKS[j-1]*32
    require(row['cursor_before']==start and row['cursor_after']==end,'CHUNK_CURSOR')
    left=np.asarray(row['before']);right=np.asarray(row['after'])
    require(np.array_equal(left,previous[-1]['after'] if previous else np.zeros_like(left)),'CHUNK_EDGE')
    require(np.array_equal(row['quota_before'],previous[-1]['quota_after'] if previous else np.zeros((16,2),np.int64)),'CHUNK_QUOTA')
    v.read_partition_chunk(np,j,row['all_packed'],row['payload'],left,right)
    v.host_quota_delta(np,1,j,row['quota_before'],row['quota_after'],row['payload']['identity_counts'])
    v.read_physical_partition(np,row,previous)
    old=row['legacy']['extended'];cap=(end-start)*LANES
    require(old['before']==(previous[-1]['legacy']['extended']['after'] if previous else el.empty_edge()),'E2_PREFIX')
    el.read_chunk(old['metrics'],old['before'],old['after'],cap)
    l,r=(z.sum(axis=(0,4,5)).reshape(288,2) for z in (left,right))
    rb.bind_edges(np,l,r,old)
    packed={k:np.asarray(z) for k,z in row['all_packed'].items()}
    rb.read_chunk(np,packed['sc3_counts'],packed['sc3_dose'],packed['sc3_old_tail'],l,r,old['metrics'],cap,1 if j<=2 else 2)
    tails=np.asarray(row['second_tail']);require(tails.shape==(2,24) and tails.dtype.kind in 'iu' and np.all((tails>=0)&(tails<=cap)),'SECOND_TAIL_SCHEMA')
    require(np.array_equal(tails.sum(axis=0),[old['metrics'][f'ext_cell_{p}_{m}_tail_second_100'] for p,m in v.a.CELLS]),'SECOND_TAIL_BIND')
    for k,prefix in enumerate(('original_','variant_')):require(np.all(np.asarray(row['payload'][prefix+'sc3_old_tail'])<=tails[k]),'SECOND_TAIL_SUBSET')
    return True


def snapshot(np,jax,state,carry,tick):
    from . import scphc_r4_variant as v,hard30_e2_ledger as el
    info=jax.device_get({k:state.info[k] for k in ('ext_carry','sc3_carry')});raw=jax.device_get(carry)
    tx=raw['treatment'];ex={k:np.asarray(z)[0] for k,z in info['ext_carry'].items()}
    cursor=np.asarray(tx['cursor']);quota=np.asarray(tx['counts'])
    require(cursor.shape==(1,) and cursor.dtype==np.int32 and cursor.item()==tick and quota.shape==(1,16,2) and quota.dtype==np.int32,'SNAPSHOT_CLOCK')
    return dict(cursor=tick,quota=quota[0].tolist(),edge=v.host_partition_edge(np,info,raw,tick=tick).tolist(),
                physical=v.physical_live_edges(np,ex,np.asarray(tx['variant'])[0]).tolist(),old=el.snapshot(np,ex))


def runtime_clock_abi(np,state,*,lanes=LANES,initial=False):
    """Read-only host gate on the real pmapped state, before native collection."""
    from . import scphc_r4_variant as v
    require(all(k in state.info for k in ('steps','step')),'CLOCK_KEYS')
    clock,step,done=(np.asarray(x) for x in (state.info['steps'],state.info['step'],state.done))
    require(clock.shape==step.shape==done.shape==(1,lanes),'CLOCK_SHAPES')
    boundary,bad=v.outer_episode_boundary(np,clock[0],done[0])
    require(not bool(bad.any()) and step.dtype==np.int32 and bool(np.all(step>=0)),'CLOCK_VALUES')
    if initial:require(bool(boundary.all()),'CLOCK_INITIAL')
    return dict(outer=str(clock.dtype),native=str(step.dtype),done=str(done.dtype),shape=list(clock.shape))


class HeldRecorder:
    """Diagnostic callbacks; separate counters, no production commit/credit.

    frozen_check must verify the exact typed M37 fullstate on every unroll;
    the future runtime must bind that inherited audit before admission.
    """
    def __init__(self,np,jax,out,frozen_check,gpu_snapshot):
        require(callable(frozen_check) and callable(gpu_snapshot),'CALLBACKS')
        self.np,self.jax,self.out=np,jax,Path(out);self.frozen_check=frozen_check;self.gpu_snapshot=gpu_snapshot
        self.receipts=[];self.chunks=[];self.carry=None;self.pending=None;self.failed=False;self.frozen_sha=None
    def frozen(self,state):
        digest=self.frozen_check(state)
        require(type(digest) is str and len(digest)==64 and all(k in '0123456789abcdef' for k in digest),'FROZEN_SHA')
        if self.frozen_sha is None:self.frozen_sha=digest
        require(digest==self.frozen_sha,'FROZEN_CHANGED')
    def prepare(self,state,epoch,chunk):
        from . import scphc_r4_variant as v,scphc_r3_binding as rb,hard30_e2_binding as e2
        import jax.numpy as xp
        require(not self.failed and self.pending is None and epoch==1 and chunk==len(self.chunks)+1 and len(self.receipts)==sum(CHUNKS[:chunk-1]),'PREPARE_ORDER')
        self.failed=True;tick=len(self.receipts)*32;half=1 if chunk<=2 else 2
        if self.carry is None:
            self.carry=dict(treatment=dict(cursor=xp.zeros(1,xp.int32),counts=xp.zeros((1,16,2),xp.int32),variant=xp.zeros((1,LANES),xp.int32)),eligible={k:xp.full((1,LANES),-1,xp.int32) for k in ('assigned','remaining')})
            strip_state_sidecars(state,self.jax,self.np,reset=True)
        abi=runtime_clock_abi(self.np,state,initial=(tick==0))
        print('R4Q_R3_RUNTIME_CLOCK_ABI_PASS',dict(chunk=chunk,**abi),flush=True)
        before=snapshot(self.np,self.jax,state,self.carry,tick);active=rb.initial_levels();cdf=self.np.asarray(e2.initial_cdf(),self.np.float32)
        prepared=rb.context(xp,state,active,half)
        rb.context_receipt(self.np,self.jax,prepared,active,half)
        require(self.np.all(self.np.asarray(self.jax.device_get(prepared.info['ext_cdf']))==cdf),'CDF')
        context=dict(epoch=xp.asarray([1],xp.int32),start_tick=xp.asarray([tick],xp.int32),half=xp.asarray([half],xp.int32),active_table=xp.asarray([[active[k] for k in v.a.CELLS]],xp.int32),cdf=xp.asarray(cdf[None],xp.float32))
        self.pending=dict(before=before,payload={},packed={},metrics={},chunk=chunk);self.failed=False
        return prepared,dict(carry=self.carry,context=context)
    def record(self,index,chunk,before,after,evidence):
        from . import scphc_r4_variant as v,scphc_r3_binding as rb
        np=self.np
        require(not self.failed and self.pending is not None and index==len(self.receipts)+1 and index<=19 and chunk==self.pending['chunk'],'RECORD_ORDER')
        self.failed=True
        require(bool(evidence['valid']),'REJECTED');self.frozen(before[0]);self.frozen(after[0]);v.host_gpu_check(self.gpu_snapshot())
        first=snapshot(np,self.jax,before[1],before[3]['carry'],(index-1)*32);last=snapshot(np,self.jax,after[1],after[3]['carry'],index*32)
        want=self.pending.get('last',self.pending['before']);require(first==want,'UNROLL_EDGE')
        raw=compact_rows(np,evidence['raw'],index);check_anchor_payload(np,raw,evidence['payload'])
        for key,values in (('payload',evidence['payload']),('packed',{k:evidence['metrics'][k] for k in rb.PACKED}),('metrics',{k:z for k,z in evidence['metrics'].items() if k.startswith('ext_cell_')})):
            for k,z in values.items():
                q=np.asarray(z);require(q.dtype.kind in 'iu' and np.all((q>=0)&(q<=LANES*32)),'COUNTER '+k)
                old=self.pending[key].get(k,np.zeros(q.shape,np.int64));self.pending[key][k]=old+q.astype(np.int64)
        receipt=save_rows(np,self.out,index,raw,sum(r['bytes'] for r in self.receipts));receipt['frozen_sha256']=self.frozen_sha
        self.pending['last']=last;self.carry=after[3]['carry']
        if index==sum(CHUNKS[:chunk]):
            start=self.pending['before'];p={k:z.tolist() for k,z in self.pending['payload'].items()};physical=p.pop('physical_counts');tails=p.pop('second_tail')
            row=dict(index=chunk,source='TRAIN_RESEARCH_QUALIFICATION',cursor_before=start['cursor'],cursor_after=last['cursor'],quota_before=start['quota'],quota_after=last['quota'],before=start['edge'],after=last['edge'],physical_before=start['physical'],physical_after=last['physical'],physical_counts=physical,second_tail=tails,payload=p,all_packed={k:z.tolist() for k,z in self.pending['packed'].items()},legacy={'extended':dict(metrics={k:int(z) for k,z in self.pending['metrics'].items()},before=start['old'],after=last['old'])})
            read_chunk(np,row,self.chunks);self.chunks.append(row);self.pending=None
        receipt['previous_sha256']=self.receipts[-1]['record_sha256'] if self.receipts else None
        receipt['record_sha256']=record_digest(receipt)
        write_record(self.out,f'q4_unroll_{index:02d}.receipt.json',receipt)
        self.receipts.append(receipt)
        self.failed=False
    def finish(self,training_state,collected):
        require(not self.failed and self.pending is None and len(self.receipts)==19 and len(self.chunks)==4 and collected==CAP,'FINISH')
        self.frozen(training_state)
        return dict(frozen_sha256=self.frozen_sha,contract=contract(),receipts=self.receipts,chunks=self.chunks,collected=collected,fit=0,optimizer_updates=0,normalizer_updates=0,production_authorized=False)


def read_qualification(np,out,report,ctrlrange,limited):
    from . import scphc_r3_binding as rb
    require(report['contract']==contract() and report['collected']==CAP and len(report['receipts'])==19 and len(report['chunks'])==4,'REPORT_CONTRACT')
    require(report['fit']==report['optimizer_updates']==report['normalizer_updates']==0 and report['production_authorized'] is False,'REPORT_AUTHORITY')
    previous=[]
    for row in report['chunks']:read_chunk(np,row,previous);previous.append(row)
    require(all(r['frozen_sha256']==report['frozen_sha256'] for r in report['receipts']),'REPORT_FROZEN_CHAIN')
    verify_journal(out,report)
    def verified():
        columns=('r4_variant','ext_pre_profile','ext_pre_motion','h4_boundary','ext_row_assigned','ext_row_outcome','ext_row_executed','m463_direction')
        part=[];chunk=0
        for index,raw in enumerate(replay_rows(np,out,report['receipts']),1):
            part.append({k:raw[k] for k in columns})
            if index==sum(CHUNKS[:chunk+1]):
                row=report['chunks'][chunk];check_anchor_payload(np,{k:np.concatenate([z[k] for z in part]) for k in columns},dict(row['payload'],physical_counts=row['physical_counts']))
                part=[];chunk+=1
            yield raw
        require(chunk==4 and not part,'REPORT_CHUNK_BIND')
    return b8_report(np,verified(),ctrlrange,limited,load=rb.r.LOAD,track_l=rb.r.TRACK_L,track_a=rb.r.TRACK_A,pending=rb.PENDING)


def held_admission(root,search_path):
    """Compile the exact new qualification generator, retain every HOLD."""
    import subprocess
    from importlib.machinery import PathFinder
    from . import scphc_r4_variant as v,scphc_r3_binding as rb
    root=Path(root).resolve();old=v.held_original_admission_manifest(root,search_path)
    pins={}
    for name in ('scphc_r4_qualification.py','test_scphc_r4_qualification.py',
                 'scphc_r4q_r3_qualification.py','test_scphc_r4q_r3_qualification.py'):
        path='research/active_recovery/'+name;raw=(root/path).read_bytes();pin=rb.blob(raw.decode())
        require(pin==subprocess.check_output(['git','rev-parse',old['head']+':'+path],cwd=root,timeout=30).decode().strip(),'SOURCE_PIN')
        compile(raw,'<R4Q '+name+'>','exec');pins[name]=pin
    spec=PathFinder.find_spec('brax',search_path);require(spec is not None and spec.origin is not None,'BRAX')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes();base,_=v.generated_approved_held_source(raw)
    require(hashlib.sha256(base.encode()).hexdigest()==old['variant_generated_sha256'],'MIXED_GENERATOR_PIN')
    source=project_qualification(base,rb.patch)
    pg=PathFinder.find_spec('mujoco_playground',search_path);require(pg is not None and pg.origin is not None,'PLAYGROUND')
    js=(Path(pg.origin).resolve().parent/'_src/locomotion/g1/joystick.py').read_text()
    ns,worker=held_runtime_namespace(root,js)
    require(ns['ptr_clear_lat_authorization'] is authorization_held and ns['ptr_clear_lat_guarded_generated_source'] is generated_qualification_held_source,'RUNTIME_AUTH_HELD')
    return dict(runtime_worker_sha256=hashlib.sha256(worker.encode()).hexdigest(),runtime_source_bound=True,status='R4Q_SOURCE_HELD',head=old['head'],source_blobs=pins,qualification_sha256=hashlib.sha256(source.encode()).hexdigest(),contract=contract(),typed_restore_verified=False,native_verified=False,host_runtime_bound=False,b8_numerical_approved=False,production_authorized=False)


RESET_PREFIX=('template_reset_before','template_reset_after','restore_payload','restore_reset_before','restore_reset_after','initial','epoch')


def frozen_fingerprint(jax,np,state):
    """Full tree (including optimizer and normalizer), never policy-only."""
    import json
    h=hashlib.sha256()
    for path,x in jax.tree_util.tree_flatten_with_path(state)[0]:
        v=np.asarray(jax.device_get(x));require(np.isfinite(v).all(),'FROZEN_NONFINITE')
        header=json.dumps([str(path),list(v.shape),str(v.dtype)],separators=(',',':')).encode()
        h.update(len(header).to_bytes(8,'big'));h.update(header);h.update(v.tobytes())
    return h.hexdigest()


class FrozenAudit:
    """Exact inherited restore and reset audit, separate diagnostic event path.

    Instantiation requires an already admitted private runtime. Does not import
    native or create an environment. Runtime dispatch stays HELD.
    """
    def __init__(self,root,out,np,jax,optax,serialization,gpu_snapshot,live_gate):
        self.root=Path(root);self.out=Path(out);self.np,self.jax=np,jax
        require(callable(live_gate),'LIVE_GATE');self.live_gate=live_gate
        self.optax,self.serialization=optax,serialization
        self.events=[];self.restored=None;self.reset=None;self.model=self.axes=None
        self.local=self.keys=self.eval_key=self.next_key=None;self.finished=False;self.failed=False
        self.attempt=None;self.reset_receipts=[];self.partitionable=bool(jax.config.jax_threefry_partitionable)
        self.recorder=HeldRecorder(np,jax,out,self.frozen,gpu_snapshot)
    def same(self,x,y):
        a,b=(self.np.asarray(self.jax.device_get(z)) for z in (x,y))
        require(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'RNG')
    def frozen(self,ts):
        from m463_push_ppo_train import h4m12_tree_equal
        require(self.restored is not None,'RESTORE_MISSING')
        bare=self.jax.tree_util.tree_map(lambda x:x[0],ts)
        h4m12_tree_equal(self.jax,self.np,bare,self.restored,'R4Q_FROZEN_M37')
        return frozen_fingerprint(self.jax,self.np,bare)
    def __call__(self,event,**v):
        from . import hard30_admission as h,scphc_r4_variant as variant
        from m463_push_ppo_train import ptr_reset_model_check
        jax,np=self.jax,self.np
        require(not self.failed and not self.finished,'AUDIT_STOP')
        self.failed=True;self.live_gate();variant.host_gpu_check(self.recorder.gpu_snapshot())
        if len(self.events)<len(RESET_PREFIX):
            require(event==RESET_PREFIX[len(self.events)],'AUDIT_ORDER')
            if event=='template_reset_before':
                _,self.local=jax.random.split(jax.random.PRNGKey(1));self.local=jax.random.fold_in(self.local,0)
                self.local,k,self.eval_key=jax.random.split(self.local,3);self.keys=jax.random.split(k,LANES).reshape(1,LANES,2)
                self.model,self.axes=v['model'],v['axes'];ptr_reset_model_check(jax,np,self.model,self.axes)
            if event.endswith('reset_before'):
                self.same(v['keys'],self.keys);self.same(v['local_key'],self.local);self.same(v['eval_key'],self.eval_key)
                require(v['model'] is self.model and v['axes'] is self.axes,'MODEL_ID')
                row=dict(event=event,lanes=LANES,keys_sha256=hashlib.sha256(np.asarray(jax.device_get(self.keys)).tobytes()).hexdigest())
                write_record(self.out,event+'.json',row);self.reset_receipts.append(row)
            elif event.endswith('reset_after'):
                require(bool(jax.device_get(v['finite'])),'RESET_FINITE');self.reset=v['env_state'];strip_state_sidecars(self.reset,jax,np,reset=True)
            elif event=='restore_payload':
                payload=v['payload'];require(h.verify_typed_payload(jax,np,self.optax,self.serialization,v['template'],payload,self.root),'TYPED_RESTORE')
                self.restored=payload['training_state'];self.local,self.keys,self.eval_key=(payload[k] for k in ('local_key','key_envs','eval_key'))
            elif event=='initial':
                require(self.reset is v['env_state'] and bool(jax.device_get(v['finite'])),'INITIAL');self.frozen(v['training_state'])
            elif event=='epoch':
                key,self.local=jax.random.split(self.local);self.next_key=jax.random.split(key,1)
                self.same(v['keys'],self.next_key);self.same(v['local_key'],self.local)
                self.initial_epoch_key=np.asarray(jax.device_get(self.next_key)).tolist()
                require(v['env_state'] is self.reset,'EPOCH_ENV');self.frozen(v['training_state'])
        elif event=='q4_before':
            i=v['index'];chunk=v['chunk'];require(self.attempt is None and i==len(self.recorder.receipts)+1 and 1<=i<=19 and sum(CHUNKS[:chunk-1])<i<=sum(CHUNKS[:chunk]),'ATTEMPT_ORDER')
            self.same(v['before'][2],self.next_key);self.frozen(v['before'][0])
            want=next_unroll_key(jax,self.next_key)
            row=dict(index=i,chunk=chunk,physical_cap=i*LANES*UNROLL,prior_key=np.asarray(jax.device_get(self.next_key)).tolist(),expected_key=np.asarray(jax.device_get(want)).tolist())
            write_record(self.out,f'q4_attempt_{i:02d}.json',row);self.attempt=(row,want)
        elif event=='q4_unroll':
            require(self.attempt is not None and v['index']==self.attempt[0]['index'] and v['chunk']==self.attempt[0]['chunk'],'ATTEMPT_BIND')
            self.same(v['before'][2],self.next_key);self.same(v['after'][2],self.attempt[1])
            self.recorder.record(v['index'],v['chunk'],v['before'],v['after'],v['evidence'])
            self.next_key=self.attempt[1];self.attempt=None
        elif event=='q4_finish':
            require(self.attempt is None,'FINISH_ATTEMPT')
            self.report=self.recorder.finish(v['training_state'],v['collected'])
            ranges,limited=model_ranges(np,jax,self.model)
            self.report.update(events=self.events+[event],template_reset_lanes=LANES,restore_reset_lanes=LANES,typed_restore_verified=True,model_ctrlrange=ranges.tolist(),model_limited=limited.tolist(),reset_receipts=self.reset_receipts,threefry_partitionable=self.partitionable,initial_epoch_key=self.initial_epoch_key)
            self.finished=True
        else:raise RuntimeError('R4Q_AUDIT_EVENT '+event)
        self.events.append(event);self.failed=False
    def callbacks(self):
        return dict(h4x_audit_fn=self,r4_prepare_fn=self.recorder.prepare)
    def seal(self):
        require(self.finished and not self.failed,'SEAL_STATE')
        self.failed=True
        return persist_diagnostic(self.np,self.out,self.report)


def model_ranges(np,jax,model):
    def uniform(value,shape):
        x=np.asarray(jax.device_get(value))
        if x.shape==shape:return x
        require(x.shape==(LANES,)+shape and np.all(x==x[0]),'MODEL_RANGE_NONUNIFORM')
        return x[0]
    return uniform(model.actuator_ctrlrange,(29,2)),uniform(model.actuator_ctrllimited,(29,))


def persist_diagnostic(np,out,report):
    """Reuse immutable B5 journal writer; validate independently before sealing."""
    import json
    from . import scphc_r4b5_journal as journal
    require(report['typed_restore_verified'] is True and report['events']==list(RESET_PREFIX)+['q4_before','q4_unroll']*19+['q4_finish'],'AUDIT_COMPLETE')
    require(report['template_reset_lanes']==report['restore_reset_lanes']==LANES,'RESET_BUDGET')
    require('b8' not in report,'REPORT_REUSE')
    ctrlrange=np.asarray(report['model_ctrlrange'],np.float32);limited=np.asarray(report['model_limited'])
    result=dict(report,b8=read_qualification(np,out,report,ctrlrange,limited))
    raw=journal.canonical_json(result);folder=Path(out)
    require(sum(p.stat().st_size for p in folder.iterdir() if p.is_file())+len(raw)<=RAW_CAP,'OUTPUT_CAP')
    receipt=journal.write_sidecar(folder,'q4_report.json',result,16*1024**2)
    path=folder/receipt['name'];data=path.read_bytes()
    require(len(data)==receipt['bytes'] and hashlib.sha256(data).hexdigest()==receipt['sha256'] and json.loads(data)==json.loads(raw),'REPORT_READBACK')
    return receipt


def read_sealed(np,out,receipt):
    import json
    require(receipt['name']=='q4_report.json' and 0<receipt['bytes']<=16*1024**2,'SEALED_RECEIPT')
    path=Path(out)/receipt['name'];require(path.stat().st_size==receipt['bytes'],'SEALED_SIZE');raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==receipt['sha256'],'SEALED_SHA')
    report=json.loads(raw)
    require(report['typed_restore_verified'] is True and report['events']==list(RESET_PREFIX)+['q4_before','q4_unroll']*19+['q4_finish'],'SEALED_AUDIT')
    require(report['template_reset_lanes']==report['restore_reset_lanes']==LANES,'SEALED_RESETS')
    b8=read_qualification(np,out,report,np.asarray(report['model_ctrlrange'],np.float32),np.asarray(report['model_limited']))
    require(report['b8']==b8,'SEALED_B8_BIND')
    return b8


def next_unroll_key(jax,key):
    """Pinned mixed PPO outer split: key_generate_unroll, key_sgd, new_key."""
    require(key.shape==(1,2),'KEY_SHAPE')
    return jax.random.split(key[0],3)[2][None,:]


def record_digest(row):
    import json
    return hashlib.sha256(json.dumps({k:v for k,v in row.items() if k!='record_sha256'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write_record(out,name,row):
    from . import scphc_r4b5_journal as journal
    folder=Path(out);raw=journal.canonical_json(row)
    require(sum(p.stat().st_size for p in folder.iterdir() if p.is_file())+len(raw)<=RAW_CAP,'JOURNAL_CAP')
    return journal.write_sidecar(folder,name,row,65536)


def read_record(out,name):
    import json
    p=Path(out)/name
    require(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=65536,'JOURNAL_FILE')
    return json.loads(p.read_bytes())


def verify_journal(out,report):
    """Validate reset/attempt/accepted receipt files; no retry or partial PASS."""
    require(len(report['reset_receipts'])==2,'RESET_RECEIPTS')
    for event,row in zip(('template_reset_before','restore_reset_before'),report['reset_receipts']):
        require(row['event']==event and row['lanes']==LANES and row==read_record(out,event+'.json'),'RESET_RECEIPT_BIND')
    from . import scphc_r4b5_journal as journal
    require(type(report['threefry_partitionable']) is bool,'PRNG_MODE')
    prior=None;key=report['initial_epoch_key']
    for i,row in enumerate(report['receipts'],1):
        attempt=read_record(out,f'q4_attempt_{i:02d}.json')
        require(attempt['index']==i and attempt['physical_cap']==i*LANES*UNROLL and sum(CHUNKS[:attempt['chunk']-1])<i<=sum(CHUNKS[:attempt['chunk']]),'ATTEMPT_CAP')
        require(attempt['prior_key']==key,'ATTEMPT_KEY_CHAIN')
        a=attempt['prior_key'];require(type(a) is list and len(a)==1 and type(a[0]) is list and len(a[0])==2 and all(type(k) is int and 0<=k<2**32 for k in a[0]),'ATTEMPT_KEY_SCHEMA')
        key=[list(journal._split_key(a[0],3,report['threefry_partitionable'])[2])]
        require(attempt['expected_key']==key,'ATTEMPT_KEY_REPLAY')
        require(row['previous_sha256']==prior and row['record_sha256']==record_digest(row) and row==read_record(out,f'q4_unroll_{i:02d}.receipt.json'),'RECEIPT_CHAIN')
        prior=row['record_sha256']
    require({p.name for p in Path(out).glob('q4_attempt_*.json')}=={f'q4_attempt_{i:02d}.json' for i in range(1,20)},'ATTEMPT_INVENTORY')
    return prior


Q4_OUT='m463_runs/m470_h4_iarl_v1_scphc_r4q_r3'
Q4_ROLE='IARL_V1_SCPHC_R4Q_R3_CHILD_ROLE'
Q4_BOOT='IARL_V1_SCPHC_R4Q_R3_BOOTSTRAP_SHA256'
Q4_MARKER='H4IARL_V1_SCPHC_R4Q_R3_GO'
PREDECESSOR='H4IARL_V1_SCPHC_R4Q_R2_GO'


def authorization_held(root):
    raise RuntimeError('R4Q_RUNTIME_AUTHORIZATION_HELD')


def canonical(value):
    import json
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def root_transition(prior,closed,opened,draft):
    """Verify exact root-only closure and marker content; never modify root."""
    import re
    lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',prior)
    require(len(lines)==1 and lines[0].startswith((PREDECESSOR+': ').encode()),'PRIOR_MARKER')
    require(hashlib.sha256(prior).hexdigest()==draft['prior_root_sha256'],'PRIOR_ROOT')
    line=lines[0]+b'\n';require(prior.count(line)==1 and closed==prior.replace(line,b'',1),'ROOT_CLOSURE')
    require(opened==closed+(Q4_MARKER+': ').encode()+canonical(draft)+b'\n','ROOT_OPEN')
    return True


def authorization_draft(root,admission,bootstrap):
    """Prospective marker payload. Owner must separately approve issuance."""
    import subprocess
    from . import hard30 as h,scphc_r4q_r3_dispatch as d
    root=Path(root).resolve()
    git=lambda *args:subprocess.check_output(['git',*args],cwd=root,timeout=30).decode().strip()
    require(git('branch','--show-current')=='experiment/iarl-v1-recovery' and not git('status','--porcelain','--untracked-files=no'),'AUTH_BRANCH')
    head=git('rev-parse','HEAD');require(admission['head']==head and admission['status']=='R4Q_SOURCE_HELD' and admission['contract']==contract(),'AUTH_ADMISSION')
    require(admission['production_authorized'] is admission['native_verified'] is False,'AUTH_ADMISSION_HOLD')
    prior=(root/'G1_RESEARCH_RULES.md').read_bytes()
    require(git('rev-parse',head+':G1_RESEARCH_RULES.md')=='dfe860ccab3a6f770706335a7ecac317c15c2caf','AUTH_ROOT_PIN')
    draft=dict(id='H4-IARL-V1-SCPHC-R4Q-R3',arm='cand',output=Q4_OUT,source_head=head,source_tree=git('rev-parse',head+'^{tree}'),
               prior_root_sha256=hashlib.sha256(prior).hexdigest(),contract_sha256=hashlib.sha256(canonical(contract())).hexdigest(),
               parent_sha256=h.PINS[h.FULL],policy_sha256=h.PINS[h.POLICY],generated_sha256=admission['qualification_sha256'],
               runtime_worker_sha256=admission['runtime_worker_sha256'],bootstrap_sha256=bootstrap,authority='PROPOSED_FROZEN_M37_NATIVE_QUALIFICATION_ONLY')
    require(draft['generated_sha256']==d.HELD_GENERATED and draft['runtime_worker_sha256']==d.HELD_WORKER and bootstrap==d.BOOT_PIN,'AUTH_DRAFT_PINS')
    draft.update(launcher_sha256=hashlib.sha256((root/d.LAUNCHER).read_bytes()).hexdigest(),
                 predecessor=d.predecessor(root),failed_predecessor=d.failed_predecessor(root),
                 failed_r2_predecessor=d.failed_r2_predecessor(root))
    return draft


def verify_root_authority(root,draft):
    """Future separately approved gate; not installed as live authorization."""
    import subprocess
    root=Path(root).resolve();git=lambda *a:subprocess.check_output(['git',*a],cwd=root,timeout=30)
    txt=lambda *a:git(*a).decode().strip()
    require(txt('branch','--show-current')=='experiment/iarl-v1-recovery' and not txt('status','--porcelain','--untracked-files=no'),'AUTH_BRANCH')
    require(txt('rev-parse','HEAD^^')==draft['source_head'] and txt('rev-parse','HEAD^^^{tree}')==draft['source_tree'],'AUTH_ANCESTRY')
    require(txt('diff','--name-only','HEAD^^','HEAD^')==txt('diff','--name-only','HEAD^','HEAD')=='G1_RESEARCH_RULES.md','AUTH_ROOT_ONLY')
    require(root_transition(git('show','HEAD^^:G1_RESEARCH_RULES.md'),git('show','HEAD^:G1_RESEARCH_RULES.md'),(root/'G1_RESEARCH_RULES.md').read_bytes(),draft),'AUTH_ROOT')
    return draft


def qualification_reservation(root,out,auth,*,require_worker):
    from m463_push_ppo_train import ssrpc_bootstrap_identity
    import subprocess
    root=Path(root).resolve();out=Path(out)
    require(out==root/Q4_OUT and out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'RESERVATION_PATH')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,timeout=30).decode().strip()
    require(os.environ.get(Q4_ROLE)=='producer' and os.environ.get(Q4_BOOT)==ssrpc_bootstrap_identity(root)==auth['bootstrap_sha256'],'RESERVATION_BOOT')
    require(read_record(out,'attempt.json')==dict(authorization=auth,authorization_head=head,parent_pid=os.getppid()) and os.getpid()!=os.getppid(),'RESERVATION_PID')
    worker=out/'worker.started.json'
    if require_worker:require(read_record(out,worker.name)==dict(authorization=auth,pid=os.getpid()),'RESERVATION_WORKER')
    else:require(not worker.exists() and not worker.is_symlink(),'RESERVATION_USED')


def qualification_validate_inputs(root,auth):
    from . import hard30 as h
    from m463_push_ppo_train import ssrpc_bootstrap_identity
    require(auth['id']=='H4-IARL-V1-SCPHC-R4Q-R3' and auth['output']==Q4_OUT and auth['arm']=='cand','AUTH_ROUTE')
    require(auth['parent_sha256']==h.PINS[h.FULL] and auth['policy_sha256']==h.PINS[h.POLICY] and auth['contract_sha256']==hashlib.sha256(canonical(contract())).hexdigest(),'AUTH_CONTRACT')
    require(auth['bootstrap_sha256']==ssrpc_bootstrap_identity(root),'AUTH_BOOT')
    verify_root_authority(root,auth);h.parent_evidence(root)


def project_runtime_worker(base,patch):
    """Reuse exact E2 bootstrap and typed parent/config; no production tail."""
    marker='    budget=PTRClearBudget()\n';require(base.count(marker)==1,'WORKER_TAIL')
    tail=base[base.index(marker):]
    new='''    monitor=GPUMonitor()
    initial_gpu=sample_gpu();monitor.samples.append(initial_gpu)
    def live_gate():
        require(authorize(root)==auth,'LIVE_AUTH')
        q4_reservation(root,out,auth,require_worker=True)
    def forbidden(*args,**kwargs):raise RuntimeError('R4Q_FORBIDDEN_CALLBACK')
    audit=Q4FrozenAudit(root,out,np,jax,optax,serialization,monitor.snapshot,live_gate)
    callbacks=audit.callbacks()
    callbacks.update(r4_collect_fn=q4_bind_collector(root,q4_joystick_source),
                     r4_reduce_fn=q4_bind_reducer(root),r4_commit_fn=forbidden,ext_epoch_fn=forbidden)
    q4_bind_runtime(env,audit,callbacks,forbidden)
    cfg.update(callbacks,r12_abort_fn=forbidden)
    with monitor:
        live_gate();q4_gpu_check(monitor.snapshot())
        result=mod.train(environment=env,eval_env=None,wrap_env_fn=extended_wrap(env,api['wrapper'],jax,jax.numpy),
            network_factory=functools.partial(api['networks'].make_ppo_networks,**net),
            progress_fn=forbidden,policy_params_fn=forbidden,m470_state_checkpoint_fn=forbidden,
            h4_chunk_fn=forbidden,**cfg)
        require(result is None and audit.finished,'FINISH_RETURN')
        q4_gpu_check(monitor.snapshot())
    live_gate()
    require(parent_check(root)==parent and ptr_clear_bootstrap(a)==pins and h4c_dependency_pins(api)==deps,'FINAL_IMMUTABILITY')
    audit.report.update(gpu=monitor.snapshot(),authorization=auth)
    receipt=audit.seal()
    write_record(out,'q4_report.receipt.json',receipt)
    return receipt
'''
    s=patch(base,(("raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')","raise RuntimeError('R4Q_WORKER_EXECUTION_HELD')"),
                  ('def ptr_clear_lat_worker(a,auth,root,out):','def q4_worker(a,auth,root,out):'),
                  ('    ptr_clear_lat_validate_inputs(root,auth)\n',"    ptr_clear_lat_validate_inputs(root,auth)\n    require(q4_worker_sha256==auth['runtime_worker_sha256'],'WORKER_SHA')\n"),
                  ("    ev=api['locomotion'].load(api['env_name'],config=source_cfg)\n",'    # R4Q: no evaluator environment.\n'),
                  ("'m463_iarl_v1_hard30m_generated'","'m463_iarl_v1_scphc_r4q_generated'"),
                  ("    h4x_write_json(out/'worker.started.json',{'authorization':auth,'pid':os.getpid()},exclusive=True)\n","    write_record(out,'worker.started.json',{'authorization':auth,'pid':os.getpid()})\n"),(tail,new)))
    node=ast.parse(s).body[0];body=node.body[1:] if ast.get_docstring(node) else node.body
    require(isinstance(body[0],ast.Raise) and ast.unparse(body[0])=="raise RuntimeError('R4Q_WORKER_EXECUTION_HELD')",'WORKER_HOLD')
    require(not any(isinstance(n,ast.Call) and ast.unparse(n.func) in ('save_full','save_policy','ptr_clear_lat_chunk_callback') for n in ast.walk(node)),'WORKER_PRODUCTION')
    return s


def generated_qualification_held_source(raw):
    from . import scphc_r4_variant as v,scphc_r3_binding as rb
    base,pin=v.generated_approved_held_source(raw)
    return project_qualification(base,rb.patch),pin


def held_runtime_namespace(root,joystick_source):
    """Build private HELD worker namespace, never import native or invoke it."""
    from functools import partial
    from . import scphc_r4_variant as v,scphc_r3_binding as rb,hard30_e2_ledger as el
    import m463_push_ppo_train as t
    require(t.ssrpc_static_no_native(),'RUNTIME_PREIMPORT')
    root=Path(root).resolve()
    ns,mixed_sources=v.held_mixed_worker_namespace(root,joystick_source)
    require(type(ns) is dict and type(mixed_sources) is dict and 'ptr_clear_lat_worker' in mixed_sources,'MIXED_NAMESPACE_ABI')
    def forbid(*args,**kw):raise RuntimeError('R4Q_FORBIDDEN_CALLBACK')
    ctx=v.HeldR4ConstructorContext(root,root/Q4_OUT,authorization_held,qualification_reservation,partial(v.held_approved_native_type,root,qualification=True),forbid)
    def bind(env,audit,callbacks,forbidden):
        ctx._check()
        require(env is ctx.environment and ctx.callbacks is None and isinstance(audit,FrozenAudit) and set(callbacks)=={'h4x_audit_fn','r4_prepare_fn','r4_collect_fn','r4_reduce_fn','r4_commit_fn','ext_epoch_fn'} and callbacks['h4x_audit_fn'] is audit and callbacks['r4_prepare_fn']==audit.recorder.prepare and callbacks['r4_commit_fn'] is callbacks['ext_epoch_fn'] is forbidden,'RUNTIME_CALLBACK_ID')
        ctx.callbacks=dict(callbacks)
    code=project_runtime_worker(el.held_worker_sources(root)['ptr_clear_lat_worker'],rb.patch)
    ns.update(require=require,PTR_CLEAR_LAT_OUT=Path(Q4_OUT),PTR_CLEAR_LAT_ROLE=Q4_ROLE,PTR_CLEAR_LAT_BOOT=Q4_BOOT,
              ptr_clear_lat_authorization=authorization_held,ptr_clear_lat_reservation=qualification_reservation,ptr_clear_lat_validate_inputs=qualification_validate_inputs,
              ptr_clear_lat_prepare_environment=ctx.prepare,ptr_clear_lat_make_environment=ctx.make_environment,
              r4_constructor_context=ctx,r4_native_type_factory=ctx.type_factory,
              ptr_clear_lat_bind_callbacks=forbid,ptr_clear_lat_project_state=strip_state_sidecars,
              ptr_clear_lat_guarded_generated_source=generated_qualification_held_source,
              q4_reservation=qualification_reservation,Q4FrozenAudit=FrozenAudit,q4_joystick_source=joystick_source,
              q4_bind_collector=bind_collector,q4_bind_reducer=v.bind_approved_metric_reducer,q4_bind_runtime=bind,
              q4_gpu_check=v.host_gpu_check,write_record=write_record,q4_worker_sha256=hashlib.sha256(code.encode()).hexdigest())
    exec(compile(code,'<R4Q held worker>','exec'),ns)
    require(ns['q4_worker'].__globals__ is ns and ctx.environment is ctx.config is ctx.callbacks is None and t.ssrpc_static_no_native(),'RUNTIME_NAMESPACE')
    require(ns['r4_constructor_context'] is ctx and ns['r4_native_type_factory'] is ctx.type_factory and
            all(ns[k].__self__ is ctx for k in ('ptr_clear_lat_prepare_environment','ptr_clear_lat_make_environment')) and
            ns['ptr_clear_lat_bind_callbacks'] is forbid and ns['ptr_clear_lat_project_state'] is strip_state_sidecars,'RUNTIME_CONTEXT_NAMESPACE')
    return ns,code


def read_qualified_attempt(root,out,auth):
    """Future independent reader; binds raw evidence to admitted parent and authority."""
    import json
    import numpy as np
    from . import hard30 as h,scphc_r4b5_journal as journal,scphc_r4_variant as v
    verify_root_authority(root,auth);require(Path(out)==Path(root).resolve()/Q4_OUT,'READER_OUTPUT')
    receipt=read_record(out,'q4_report.receipt.json');result=read_sealed(np,out,receipt)
    report=json.loads((Path(out)/receipt['name']).read_bytes())
    require(report['authorization']==auth,'READER_AUTH');v.host_gpu_check(report['gpu'])
    parent=h.parent_evidence(root);rng=parent['rng'];mode=report['threefry_partitionable']
    epoch=journal._split_key(rng['local_key'],2,mode)[0]
    require(report['initial_epoch_key']==[list(journal._split_key(epoch,1,mode)[0])],'READER_INITIAL_KEY')
    require(report['reset_receipts'][1]['keys_sha256']==rng['reset_sha256'],'READER_RESET_KEY')
    return dict(status='FROZEN_QUALIFICATION_EVIDENCE_REPLAYED',b8=result,mastery=None,production_authorized=False)
