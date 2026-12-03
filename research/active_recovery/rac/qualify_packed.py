"""R6-C2 CUDA fixture only. Never execute generated train, native env or SGD."""
import argparse,ast,collections,functools,hashlib,json,os,subprocess,sys,textwrap,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'m463_runs/m470_h4_m41_rac_r6c2_qual.json'
FAILED=ROOT/'m463_runs/m470_h4_m41_iarl_rac1/m463_brax_ppo_instrumented.py'
PIN='ffe1aeba6593f4a08c3c3655c66718952e1eb77bf6e694312d29c4705794236f'
def req(ok,label):
    if not bool(ok):raise RuntimeError('RAC_R6C2_'+label)
def sha(b):return hashlib.sha256(b).hexdigest()
def git(*a):return subprocess.check_output(['git','-C',str(ROOT),*a],timeout=45).decode().strip()
def fn(src,name):
    train=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='train')
    nodes=[n for n in train.body if isinstance(n,ast.FunctionDef) and n.name==name]
    req(len(nodes)==1,'AST_'+name)
    n=nodes[0]
    return textwrap.dedent('\n'.join(src.splitlines()[n.lineno-1:n.end_lineno]))+'\n'
def scope(src,jax,jnp):
    ns=dict(jax=jax,jnp=jnp,functools=functools)
    for n in ('rac_metric_groups','rac_pack','rac_unpack'):exec(fn(src,n),ns)
    return ns
def eq(np,a,b,label):
    req(a.shape==b.shape and a.dtype==b.dtype and np.asarray(a).tobytes()==np.asarray(b).tobytes(),label)
def sticky(old,new,jax,jnp,np):
    def step(c,_):
        i,stop,key=c
        m={'r12_batch_rejected':(i==stop).astype(jnp.int32),'h4x_finite':jnp.float32(1),'weak':i+.125}
        for a in range(8):
            m['rac_'+str(a)]=jnp.int32(i+a)
            m['lc_'+str(a)]=jnp.float32(i+a)/7
            m['ptr_'+str(a)]=jnp.float32(i+a)/3
            m['ordinary_'+str(a)]=jnp.arange(8,dtype=jnp.float32).reshape(2,4)/7+i/3+a
        return (i+1,stop,key),m
    ns=scope(new,jax,jnp);ns['training_step']=step
    exec(fn(old,'h4_chunk'),ns);a=jax.pmap(ns['h4_chunk'],static_broadcasted_argnums=(3,))
    exec(fn(new,'h4_chunk'),ns);b=jax.pmap(ns['h4_chunk'],static_broadcasted_argnums=(3,))
    cases=0
    for n in (4,5):
        for stop in range(n+1):
            args=(jnp.array([0],dtype=jnp.int32),jnp.array([stop],dtype=jnp.int32),jnp.array([0],dtype=jnp.int32),n)
            ca,ma=a(*args);cb,mb=b(*args);mb=ns['rac_unpack'](mb)
            req(set(ma)==set(mb),'KEYS')
            for x,y in zip(ca,cb):eq(np,x,y,'CARRY')
            req(int(np.asarray(cb[0])[0])==min(n,stop+1),'STICKY')
            for k in ma:eq(np,ma[k],mb[k],'VALUE '+k)
            cases+=1
    return cases
def nested(old,new,names,jax,jnp,np):
    # Actual generated minibatch and pre-SGD scan/cond, inert counter update.
    ts=collections.namedtuple('TrainingState','optimizer_state params normalizer_params')
    dt=collections.namedtuple('Data','observation')
    def update(params,norm,data,key,*,optimizer_state):
        aux={k:(jnp.float32(params)*.25 if k.endswith('_sum') or not k.startswith(('lc_','rac_')) else jnp.int32(params)) for k in names}
        return (jnp.float32(0),aux),params+1,optimizer_state+1
    def build(src,packed):
        ns=scope(src,jax,jnp) if packed else dict(jax=jax,jnp=jnp,functools=functools)
        ns.update(gradient_update_fn=update,augment_pixels=False,num_minibatches=8,num_updates_per_batch=5,
                  running_statistics=types.SimpleNamespace(update=lambda n,obs,pmap_axis_name:n+1),
                  _remove_pixels=lambda x:x,_PMAP_AXIS_NAME='rac_c2')
        for n in ('minibatch_step','sgd_step'):exec(compile('from __future__ import annotations\n'+fn(src,n),'<'+n+'>','exec'),ns)
        s=fn(src,'training_step');start=s.index('  r12_valid=~jnp.any(r12_bad)');end=s.index('  # M4.63:',start)
        exec('def guard(data,training_state,state,r12_bad,key_sgd):\n'+s[start:end]+'  return r12_valid,optimizer_state,params,normalizer_params,metrics\n',ns)
        return jax.pmap(ns['guard'],axis_name='rac_c2')
    a,b=build(old,False),build(new,True)
    init=ts(*(jnp.array([0],dtype=jnp.int32) for _ in range(3)))
    data=dt(jnp.arange(16,dtype=jnp.float32)[None,:]);key=jax.random.split(jax.random.PRNGKey(7),1)
    for reject in (False,True):
        args=(data,init,jnp.array([0],dtype=jnp.int32),jnp.array([reject]),key)
        x,y=a(*args),b(*args)
        req(jax.tree_util.tree_structure(x)==jax.tree_util.tree_structure(y),'NESTED_TREES')
        for u,v in zip(jax.tree_util.tree_leaves(x),jax.tree_util.tree_leaves(y)):eq(np,u,v,'NESTED_VALUE')
        req(int(np.asarray(y[1])[0])==(0 if reject else 40),'NESTED_COUNT')
    return dict(cases=2,metric_keys=len(names),synthetic_only=True)
def wide(new,names,jax,jnp,np):
    ns=scope(new,jax,jnp)
    def step(c,_):
        i,stop,key=c
        m={k:(jnp.float32(i)*.25 if k.endswith('_sum') else jnp.int32(i)) for k in names}
        m.update(r12_batch_rejected=jnp.int32(i==stop),h4x_finite=jnp.float32(1))
        return (i+1,stop,key),m
    ns['training_step']=step;exec(fn(new,'h4_chunk'),ns)
    f=jax.pmap(ns['h4_chunk'],static_broadcasted_argnums=(3,))
    args=(jnp.array([0],dtype=jnp.int32),jnp.array([6],dtype=jnp.int32),jnp.array([0],dtype=jnp.int32),5)
    ir=str(f.lower(*args).compiler_ir(dialect='stablehlo')).encode()
    c,packed=f(*args);m=ns['rac_unpack'](packed)
    req(set(m)==set(names)|{'r12_batch_rejected','h4x_finite','r12_chunk_failed'},'WIDE_SCHEMA')
    for k in names:
        expected=np.arange(5,dtype=np.float32 if k.endswith('_sum') else np.int32)
        if k.endswith('_sum'):expected*=.25
        req(np.array_equal(np.asarray(m[k]),expected[None,:]),'WIDE_VALUE '+k)
    req(int(np.asarray(c[0])[0])==5,'WIDE_CARRY')
    return dict(schema_keys=len(names),packed_leaves=len(jax.tree_util.tree_leaves(packed)),
                stablehlo_bytes=len(ir),stablehlo_sha256=sha(ir),synthetic_only=True,
                actual_kernel_argument_count_verified=False)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--expected-head',required=True);args=ap.parse_args()
    req(git('rev-parse','HEAD')==args.expected_head and not git('status','--porcelain','--untracked-files=no'),'HEAD')
    req(git('rev-parse','HEAD:G1_RESEARCH_RULES.md')=='ad14744f36db92c39d2ef1f8d27e1bb951ef9970','ROOT')
    req(not OUT.exists() and not OUT.is_symlink() and not FAILED.is_symlink() and FAILED.is_file(),'PATH')
    raw=FAILED.read_bytes();req(len(raw)==49338 and sha(raw)==PIN,'FAILED_SOURCE')
    sys.path.insert(0,str(ROOT.parent/'G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1'))
    from nvcc_compat import apply
    print('RAC_R6C2_NVCC',apply(),flush=True)
    import jax,jaxlib,jax.numpy as jnp,numpy as np
    req(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='gpu' and len(jax.devices())==1,'PINNED_GPU')
    from . import production as p,ledger
    from ..lc.integration import lc_schema
    from ..v3.ledger import metric_names
    req(p.authorization is p.held,'HELD')
    old=raw.decode();new=p.r6_selective_held_source(old)
    req('RAC_R6_PACKED_EXECUTION_HOLD' in new,'GENERATED_HOLD')
    names=set(metric_names())|set(lc_schema())|set(ledger.metric_schema())
    req(all(k.startswith(('iarl3_','lc_','rac_')) for k in names),'LEDGER_SCHEMA')
    loss=sorted({k for k in names if k.startswith(('lc_loss_','rac_loss_'))}|{'total_loss','policy_loss','v_loss','entropy_loss'})
    def gpu():
        s=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=10).strip().splitlines()
        req(len(s)==1,'GPU_COUNT');name,total,used=map(str.strip,s[0].split(','))
        req('RTX 3060' in name and int(total)==12288 and int(used)*100<=95*int(total),'GPU_CAP')
        return dict(name=name,total_mib=int(total),used_mib=int(used))
    g=[gpu()];s=sticky(old,new,jax,jnp,np);g.append(gpu());print('RAC_R6C2_STICKY_PASS',s,flush=True)
    n=nested(old,new,loss,jax,jnp,np);g.append(gpu());print('RAC_R6C2_NESTED_SCAN_PASS',n,flush=True)
    w=wide(new,sorted(names),jax,jnp,np);g.append(gpu());print('RAC_R6C2_WIDE_PASS',w,flush=True)
    q=dict(status='RAC_R6C2_PACKED_FIXTURE_PASS',source_head=args.expected_head,original_sha256=sha(raw),
           corrected_sha256=sha(new.encode()),jax=jax.__version__,jaxlib=jaxlib.__version__,
           backend=jax.default_backend(),sticky_cases=s,loss_scan=n,wide=w,gpu_samples=g,
           full_production_lowering_verified=False,actual_production_metric_shapes_verified=False,
           actual_reader_verified=False,full_rollout_peak_vram_verified=False,runtime_held=True,
           zero_native_execution=True,zero_physical_transitions=True,zero_training_optimizer_updates=True,
           training_authorized=False,promotion_authorized=False)
    data=(json.dumps(q,sort_keys=True,separators=(',',':'))+'\n').encode()
    with OUT.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    print('RAC_R6C2_PACKED_FIXTURE_PASS '+sha(data),flush=True)
if __name__=='__main__':main()
