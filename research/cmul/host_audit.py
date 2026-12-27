#!/usr/bin/env python3
"""CM/UL host audit, independent of LM & Recovery. NumPy only. No simulator,
no pickle execution, no framework imports, no runtime/training authority.
Teacher bytes are not included; use only an authorized local official artifact.
"""
import argparse, ast, hashlib, json, math, operator, pathlib, pickletools, re, zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
import numpy as np

CM = "source/whole_body_tracking/whole_body_tracking/"
CM_PINS = {
    "robots/g1.py": "9b69ceb488efc9f5c16dd5a5428768ff71fd0919",
    "tasks/tracking/mdp/commands.py": "f2d2e4ea582d1cbffad2dfd275b7deb85573c8d3",
    "tasks/tracking/mdp/rewards.py": "81a857410076f0289786ee2c54ba682fcf10cf38",
    "tasks/tracking/config/g1/sitting_env_cfg.py": "7e85329ec72371b0996bd8e944091dae9e11a62e",
}
UL_PINS = {
    "ultra/sim2sim_teacher.py": "6beccb276a99038d461e40f1da3ef1e0dff22193",
    "ultra/env/tasks/humanoid_g1.py": "63c99f0e441636face4d25279e91eabc914094fb",
    "ultra/env/tasks/humanoid.py": "c0247dfd0067ca80e8b51f053182724c3a5edde0",
    "ultra/data/cfg/g1_teacher.yaml": "994b5a99967a8849fd2e05a2e17ccacc64e6ea76",
    "ultra/data/cfg/train/rlg/g1_teacher.yaml": "075320534689f571235a02dea6f1dcde2da790f3",
    "ultra/env/tasks/ultra_g1_retarget.py": "e933946893aef7d52e14c6d29832e38355b32e58",
    "ultra/run_teacher_inference.py": "ca65f9a53e8ccd54e00dd2ab5dbffddf15616870",
}
ART_PINS = {
    "g1_29dof.urdf": "4e7576fa6cafbf248954222f10586849133f475f",
    "ultra_network_builder.py": "e342fa07392b348290937ee7ddcaf49f32f60c24",
    "ultra_models.py": "95db41159a9e0a4e16cb6a9c998f780114f3f96d",
    "g1_teacher_no_dr.yaml": "632224e85a1f37fb3a54d044d735606ec1412544",
    "teacher_ultra_inference.pth": "03dd740e6cb0d5e855ebbf0dbaabd3604446c7ff",
}
CM_URDF_SHA = "dbc8471004e9b0b85c27a4ebc1f0d90a727c1cf7ca9ef507b805596f2004d64b"
WEIGHT_SHA = "705dad30e2530225fef9aa8f030b35591e70c6b18b26b41e99ac723192baa03e"
D1_MANIFEST = "4ec31e91f0fb37177b4ce8dab6aae6e1ce83836a5035e29944f3deb41032b040"
D1_PLAN = "3df078e3a75c32f52452482be8a95068e2c98903ecef45449f780028ca80da49"

def need(x, label):
    if not x: raise ValueError(label)
def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(x): return (json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n").encode()
def pinned(path, blob):
    p=pathlib.Path(path)
    need(p.is_file() and not p.is_symlink() and p.stat().st_size <= 64*1024**2,"FILE_"+p.name)
    b=p.read_bytes()
    need(hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==blob,"BLOB_"+p.name)
    return b

def literal_assignment(source,name):
    matches=[]
    for n in ast.walk(ast.parse(source)):
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets):
            try: matches.append(ast.literal_eval(n.value))
            except (ValueError,TypeError): pass
        elif isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id==name:
            matches.append(ast.literal_eval(n.value))
    need(len(matches)==1,"ASSIGN_"+name)
    return matches[0]

def safe_number(n, names):
    if isinstance(n,ast.Constant) and type(n.value) in (int,float,str): return n.value
    if isinstance(n,ast.Name) and n.id in names: return names[n.id]
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub): return -safe_number(n.operand,names)
    if isinstance(n,ast.BinOp):
        op={ast.Mult:operator.mul,ast.Pow:operator.pow,ast.Div:operator.truediv,
            ast.Add:operator.add,ast.Sub:operator.sub}.get(type(n.op))
        need(op is not None,"ARITH_OP")
        return op(safe_number(n.left,names),safe_number(n.right,names))
    if isinstance(n,(ast.List,ast.Tuple)): return [safe_number(v,names) for v in n.elts]
    if isinstance(n,ast.Dict): return {safe_number(k,names):safe_number(v,names) for k,v in zip(n.keys,n.values)}
    raise ValueError("ARITH_TYPE")

def keyword(call,key):
    return next(k.value for k in call.keywords if k.arg==key)
def cm_parameters(raw,joints):
    tree=ast.parse(raw); constants={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            try: constants[n.targets[0].id]=safe_number(n.value,constants)
            except (ValueError,TypeError): pass
    cfg=next(n.value for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="G1_CYLINDER_CFG")
    groups=keyword(cfg,"actuators")
    initial=safe_number(keyword(keyword(cfg,"init_state"),"joint_pos"),constants)
    factor=safe_number(keyword(cfg,"soft_joint_pos_limit_factor"),constants)
    rows={}
    for call in groups.values:
        kw={k.arg:safe_number(k.value,constants) for k in call.keywords}
        for name in joints:
            if not any(re.fullmatch(rx,name) for rx in kw["joint_names_expr"]):continue
            need(name not in rows,"CM_DUPLICATE")
            def resolve(v,default=None):
                if not isinstance(v,dict):return v
                hits=[x for rx,x in v.items() if re.fullmatch(rx,name)]
                need(len(hits)<=1,"CM_REGEX")
                return hits[0] if hits else default
            kp=resolve(kw["stiffness"]);eff=resolve(kw["effort_limit_sim"])
            rows[name]=dict(default=resolve(initial,0.0),kp=kp,kd=resolve(kw["damping"]),
                            effort=eff,velocity=resolve(kw["velocity_limit_sim"]),scale=.25*eff/kp)
    need(set(rows)==set(joints),"CM_JOINT_COVERAGE")
    return rows,factor

def ratio(n,d,empty=0.):
    return float(n/d) if d else float(empty)

# Reference from upstream body-level logic; independent NumPy reimplementation.
def body_match(expected, actual):
    e=np.asarray(expected,int); a=np.asarray(actual,int)
    active=e>0; c=a>0; tp=int(np.count_nonzero(active & (e==a)))
    fp=int(np.count_nonzero(~active & c)); tn=int(np.count_nonzero(~active & ~c))
    na=int(active.sum()); ni=e.size-na
    return dict(balanced=.5*(ratio(tp,na,1)+ratio(tn,ni,1)),tp_fp=ratio(tp,na)-ratio(fp,ni))

def pair_score(desired, actual, valid):
    d=np.asarray(desired);a=np.asarray(actual);v=np.asarray(valid)
    need(d.dtype==a.dtype==v.dtype==np.bool_ and d.shape==a.shape==v.shape and d.ndim==2,"PAIR_ABI")
    need(np.all(~d|v) and np.all(~a|v),"PAIR_INVALID_MEASUREMENT")
    tp=int(np.sum(d&a&v));fn=int(np.sum(d&~a&v));fp=int(np.sum(~d&a&v));tn=int(np.sum(~d&~a&v))
    return dict(tp=tp,fn=fn,fp=fp,tn=tn,match=ratio(tp,tp+fn)-ratio(fp,fp+tn),
                exact=bool(np.any(v) and fn==0 and fp==0),valid_pairs=int(v.sum()))

def measured_pairs(force, valid, threshold=1.0):
    f=np.asarray(force,float);v=np.asarray(valid)
    need(v.dtype==np.bool_ and f.shape==v.shape and np.isfinite(f).all() and np.all(f>=0),"FORCE_ABI")
    need(not np.any((f>0)&~v),"UNMAPPED_FORCE")
    return (f>threshold)&v

def paired_event_forces(events,n_body,n_part,target_object):
    # Typed fixture evidence. Keep floor/self/other-object observations separate
    # from desired pair measurements; they are not automatically safe.
    out=np.zeros((n_body,n_part));seen=set();other={"floor":0,"self":0,"other_object":0}
    need(isinstance(target_object,str) and target_object,"TARGET_ID")
    for event in events:
        source,object_id,b,p,force=event
        need(np.isfinite(force) and force>=0,"EVENT_FORCE")
        if source in ("floor","self"):other[source]+=1;continue
        need(source=="body_object","EVENT_SOURCE")
        if object_id!=target_object:other["other_object"]+=1;continue
        need(type(b)==type(p)==int and 0<=b<n_body and 0<=p<n_part,"EVENT_PAIR_ID")
        # Fixture assumes unique per-pair force sample, not sum of arbitrary contacts.
        need((b,p) not in seen,"DUPLICATE_PAIR");seen.add((b,p))
        out[b,p]=force
    return out,other

def object_to_world(points, R, t):
    p=np.asarray(points,float);R=np.asarray(R,float);t=np.asarray(t,float)
    need(p.ndim==2 and p.shape[1]==3 and R.shape==(3,3) and t.shape==(3,) and
         np.isfinite(p).all() and np.isfinite(R).all() and np.isfinite(t).all(),"TRANSFORM_ABI")
    need(np.allclose(R.T@R,np.eye(3),atol=1e-10,rtol=0) and abs(np.linalg.det(R)-1)<1e-10,"NOT_SO3")
    return p@R.T+t

def part_distances(body, points, parts, R, t, P):
    world=object_to_world(points,R,t);b=np.asarray(body,float);p=np.asarray(parts)
    need(b.ndim==2 and b.shape[1]==3 and np.isfinite(b).all() and p.shape==(len(world),) and
         p.dtype.kind in "iu" and np.all((p>=0)&(p<P)),"DISTANCE_ABI")
    out=np.full((len(b),P),np.inf)
    for i in range(P):
        if np.any(p==i):out[:,i]=np.linalg.norm(b[:,None,:]-world[None,p==i,:],axis=-1).min(axis=1)
    return out

def distance_metrics(d,desired,valid,sigma=.2,delta=.05):
    d=np.asarray(d,float);e=np.asarray(desired);v=np.asarray(valid)
    need(d.shape==e.shape==v.shape and e.dtype==v.dtype==np.bool_ and np.all(~e|v) and
         np.all(np.isfinite(d[v])) and np.all(d[v]>=0) and sigma>0 and delta>0,"DISTANCE_MASK")
    wanted=e&v;unwanted=(~e)&v
    pos=np.exp(-d[wanted]**2/(2*sigma*sigma))
    hard=(d[unwanted]<delta);linear=np.maximum(0,delta-d[unwanted])/delta
    return dict(paper=ratio(pos.sum(),wanted.sum())-ratio(hard.sum(),unwanted.sum()),
                proposed_dense=ratio(pos.sum(),wanted.sum())-ratio(linear.sum(),unwanted.sum()))

def aligned_interval(previous_tick, action_tick, post_tick, desired_label_tick, measured_tick):
    # Prospective IARL fixture convention: action at t, measure & score reference at t+1.
    # Native collector must expose its real clock; do not infer it from array offsets.
    return (action_tick==previous_tick and post_tick==action_tick+1 and
            desired_label_tick==post_tick and measured_tick==post_tick)

def dwell(prev,score,terminal,valid_interval):
    # No physical threshold is assigned here. Caller validates force safety/support separately.
    return prev+1 if (score["exact"] and valid_interval and not terminal) else 0

def cm_fixtures(n):
    P=3;v=np.ones((n,P),bool);e=np.zeros_like(v);e[0,0]=True
    tests=[]; examples={}
    def check(name,cond):need(bool(cond),"TEST_"+name);tests.append(name)
    def rejects(name,f):
        try:f()
        except ValueError:tests.append(name)
        else:raise ValueError("TEST_"+name)
    for name,keys,expected in [
        ("none",[],(0,1,0,False)),("correct",[(0,0)],(1,0,0,True)),
        ("wrong_part",[(0,1)],(0,1,1,False)),("wrong_body",[(1,0)],(0,1,1,False)),
        ("correct_plus_wrong_part",[(0,0),(0,1)],(1,0,1,False)),
        ("correct_plus_other_body",[(0,0),(1,0)],(1,0,1,False))]:
        f=np.zeros_like(v,float)
        for k in keys:f[k]=2.
        s=pair_score(e,measured_pairs(f,v),v)
        check(name,tuple(s[k] for k in ("tp","fn","fp","exact"))==expected)
        examples[name]=s
    check("wrong_part_score_distinct",examples["wrong_part"]["match"]<examples["none"]["match"])
    z=np.zeros_like(e);all_off=pair_score(z,z,v)
    check("all_off_no_positive",all_off["exact"] and all_off["match"]==0)
    check("all_off_unwanted",not pair_score(z,e,v)["exact"])
    check("all_on",pair_score(v,v,v)["exact"] and pair_score(v,v,v)["match"]==1)
    check("no_valid_pairs",not pair_score(z,z,z)["exact"])
    check("force_strict_gt_1N",not measured_pairs(v.astype(float),v).any())
    check("force_just_over",measured_pairs(v.astype(float)*1.000001,v).all())
    rejects("nan_force",lambda:measured_pairs(np.full(v.shape,np.nan),v))
    rejects("negative_force",lambda:measured_pairs(np.full(v.shape,-1.),v))
    rejects("unmapped_force",lambda:measured_pairs(e.astype(float),z))
    rejects("masked_desired",lambda:pair_score(e,z,z))
    rejects("masked_actual",lambda:pair_score(z,e,z))
    rejects("non_bool_mask",lambda:pair_score(e,z,v.astype(float)))
    check("multi_part_desired",pair_score(e|np.roll(e,1,axis=1),e|np.roll(e,1,axis=1),v)["exact"])
    # "Ground/self" fixture is not assigned an object pair; no positive evidence is fabricated.
    paired_force,incidental=paired_event_forces([("floor","ground",0,0,20.),("self","self",0,0,15.),
        ("body_object","other",0,0,2.)],n,P,"target")
    check("ground_self_wrong_object_not_target",not pair_score(e,measured_pairs(paired_force,v),v)["exact"] and incidental=={"floor":1,"self":1,"other_object":1})
    same,other=paired_event_forces([("body_object","target",0,0,2.)],n,P,"target")
    check("paired_target_identity",pair_score(e,measured_pairs(same,v),v)["exact"] and sum(other.values())==0)
    rejects("unknown_pair_id",lambda:paired_event_forces([("body_object","target",n,0,2.)],n,P,"target"))
    rejects("unknown_event_source",lambda:paired_event_forces([("aggregate","target",0,0,2.)],n,P,"target"))
    rejects("duplicate_pair_sample",lambda:paired_event_forces([("body_object","target",0,0,2.),("body_object","target",0,0,2.)],n,P,"target"))
    p=np.array([[.3,0,0],[0,.4,0],[0,0,.5]]);parts=np.arange(3)
    b=np.array([[.3,0,0],[.1,.1,.1]]);R=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    t=np.array([.4,-.7,.2]);d0=part_distances(b,p,parts,np.eye(3),np.zeros(3),3)
    d1=part_distances(object_to_world(b,R,t),p,parts,R,t,3)
    check("rigid_transform_distance_invariant",np.allclose(d0,d1,atol=1e-12,rtol=0))
    check("rotation_required",not np.allclose(d0,part_distances(object_to_world(b,R,t),p,parts,np.eye(3),t,3)))
    rejects("reflection_not_rotation",lambda:object_to_world(p,np.diag([1,1,-1]),t))
    dd=np.full(v.shape,1.);dd[0,0]=0.
    dm=distance_metrics(dd,e,v);check("single_wanted_not_diluted",dm["paper"]==1 and dm["proposed_dense"]==1)
    check("off_distance_zero",distance_metrics(dd,z,v)["proposed_dense"]<0) # actual point at zero is undesired
    check("no_distance_pairs",distance_metrics(np.full(v.shape,np.inf),z,z)["paper"]==0)
    rejects("missing_semantic_surface",lambda:distance_metrics(np.full(v.shape,np.inf),e,v))
    good=pair_score(e,e,v);check("dwell_progress",dwell(4,good,False,True)==5)
    check("terminal_priority",dwell(4,good,True,True)==0)
    check("post_clock_alignment",aligned_interval(7,7,8,8,8))
    check("stale_contact_rejected",not aligned_interval(7,7,8,8,7))
    check("future_label_rejected",not aligned_interval(7,7,8,9,8))
    check("duplicate_action_rejected",not aligned_interval(7,6,7,7,7))
    check("invalid_interval_resets",dwell(4,good,False,False)==0)
    check("wrong_pair_resets",dwell(4,examples["wrong_part"],False,True)==0)
    # Exhaustive all combinations on a small 3-body x 2-part mask.
    for x in range(64):
        dx=((x>>np.arange(6))&1).reshape(3,2).astype(bool)
        for y in range(64):
            ay=((y>>np.arange(6))&1).reshape(3,2).astype(bool)
            sc=pair_score(dx,ay,np.ones((3,2),bool))
            need(sc["exact"]==(x==y) and -1<=sc["match"]<=1 and sc["tp"]+sc["fp"]+sc["fn"]+sc["tn"]==6,"EXHAUSTIVE")
    tests.append("4096_exhaustive_small_pair_masks")
    e_orig=[1]+[0]*(n-1)
    orig={name:body_match(e_orig,a) for name,a in [("none",[0]*n),("wrong_part",[2]+[0]*(n-1)),("correct",e_orig),("correct_plus_other_body",[1,1]+[0]*(n-2))]}
    return dict(tests=tests,passed=len(tests),exhaustive_pairs=4096,upstream_body_reference=orig,
                proposed_pair=examples,wanted_distance_upstream_at_zero=1/n,wanted_distance_paper_at_zero=1.0,
                gaussian_at_sigma=dict(paper=math.exp(-.5),upstream=math.exp(-1)),
                evidence="synthetic arithmetic only; no native contact sensor or approved physical force cap")

# Narrow declarative reader for the exact pinned PyTorch ZIP. GLOBAL and REDUCE
# are interpreted as inert tags, never resolved to Python objects or called.
@dataclass(frozen=True)
class Symbol: name:str
@dataclass(frozen=True)
class Storage: key:str; dtype:str; count:int
@dataclass(frozen=True)
class Tensor: storage:Storage; shape:tuple; stride:tuple
class OrderedData(dict): pass
MARK=object()
GLOBALS={"collections OrderedDict","torch FloatStorage","torch DoubleStorage","torch._utils _rebuild_tensor_v2"}

def parse_pickle_schema(b, motion_tensor=False):
    need(len(b)<=10000,"PICKLE_CAP");stack=[];memo={}
    def popmark():
        idx=next(i for i in range(len(stack)-1,-1,-1) if stack[i] is MARK)
        q=stack[idx+1:];del stack[idx:];return q
    def put(d, pairs):
        need(isinstance(d,dict) and len(pairs)%2==0,"DICT_OP")
        for k,v in zip(pairs[::2],pairs[1::2]):
            need(isinstance(k,str) and k not in d,"DICT_KEY");d[k]=v
    for op,a,pos in pickletools.genops(b):
        n=op.name
        if n=="PROTO":need(a==2,"PICKLE_PROTOCOL")
        elif n in ("BINPUT","BINGET"):
            need(0<=a<1000,"MEMO_CAP")
            if n=="BINPUT":need(a not in memo,"MEMO_DUP");memo[a]=stack[-1]
            else:stack.append(memo[a])
        elif n=="MARK":stack.append(MARK)
        elif n=="EMPTY_DICT":stack.append({})
        elif n=="EMPTY_TUPLE":stack.append(())
        elif n in ("BINUNICODE","BININT","BININT1","BININT2","LONG1"):stack.append(a)
        elif n=="NEWFALSE":stack.append(False)
        elif n=="TUPLE":stack.append(tuple(popmark()))
        elif n in ("TUPLE1","TUPLE2","TUPLE3"):
            k=int(n[-1]);need(len(stack)>=k,"TUPLE_STACK");q=tuple(stack[-k:]);del stack[-k:];stack.append(q)
        elif n=="GLOBAL":
            need(a in GLOBALS,"GLOBAL_DENY");stack.append(Symbol(a))
        elif n=="BINPERSID":
            q=stack.pop();need(isinstance(q,tuple) and len(q)==5,"PERSISTENT_SCHEMA")
            tag,dt,key,device,count=q
            need(tag=="storage" and isinstance(dt,Symbol) and dt.name in ("torch FloatStorage","torch DoubleStorage") and
                 isinstance(key,str) and re.fullmatch(r"[0-9]{1,3}",key) and (device=="cpu" or (motion_tensor and device=="cuda:0")) and
                 type(count)==int and 0<count<=5000000,"STORAGE_SCHEMA")
            stack.append(Storage(key,"<f4" if dt.name=="torch FloatStorage" else "<f8",count))
        elif n=="REDUCE":
            args=stack.pop();sym=stack.pop();need(isinstance(sym,Symbol) and isinstance(args,tuple),"REDUCE_SCHEMA")
            if sym.name=="collections OrderedDict":
                need(not args,"ORDERED_DICT_ARGS");stack.append(OrderedData())
            elif sym.name=="torch._utils _rebuild_tensor_v2":
                need(len(args)==6,"TENSOR_ARGS")
                s,offset,shape,stride,grad,hooks=args
                need(isinstance(s,Storage) and offset==0 and isinstance(shape,tuple) and isinstance(stride,tuple) and
                     len(shape)==len(stride)<=2 and all(type(x)==int and 0<x<=5000000 for x in shape) and
                     grad is False and isinstance(hooks,OrderedData) and not hooks,"TENSOR_SCHEMA")
                expected=tuple(math.prod(shape[i+1:]) for i in range(len(shape)))
                need(stride==expected and math.prod(shape)==s.count,"TENSOR_LAYOUT")
                stack.append(Tensor(s,shape,stride))
            else:raise ValueError("REDUCE_DENY")
        elif n=="SETITEM":
            val=stack.pop();key=stack.pop();put(stack[-1],[key,val])
        elif n=="SETITEMS":
            pairs=popmark();put(stack[-1],pairs)
        elif n=="BUILD":
            meta=stack.pop();d=stack[-1]
            need(isinstance(d,OrderedData) and isinstance(meta,dict) and set(meta)=={"_metadata"} and
                 isinstance(meta["_metadata"],dict) and all(isinstance(x,dict) and set(x)=={"version"} and
                 type(x["version"])==int for x in meta["_metadata"].values()),"BUILD_DENY")
        elif n=="STOP":
            need(pos==len(b)-1 and len(stack)==1 and isinstance(stack[0],Tensor if motion_tensor else dict),"PICKLE_STOP")
            return stack[0]
        else:raise ValueError("OP_DENY_"+n)
        need(len(stack)<3000,"STACK_CAP")
    raise ValueError("PICKLE_NO_STOP")

def load_teacher(path):
    raw=pinned(path,ART_PINS["teacher_ultra_inference.pth"])
    need(sha(raw)==WEIGHT_SHA,"TEACHER_SHA256")
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos=z.infolist();names=[i.filename for i in infos]
        pre="teacher_ultra_inference/"
        need(len(names)==len(set(names))==27 and all(n.startswith(pre) and ".." not in n.split("/") for n in names)
             and sum(i.file_size for i in infos)<64*1024**2 and all(i.compress_type==zipfile.ZIP_STORED for i in infos),"ZIP_SCHEMA")
        need(z.read(pre+"byteorder")==b"little" and z.read(pre+"version").strip()==b"3","ZIP_BYTEORDER_VERSION")
        desc=parse_pickle_schema(z.read(pre+"data.pkl"))
        need(set(desc)=={"model","running_mean_std","amp_input_mean_std","epoch","frame"},"TOP_KEYS")
        model=desc["model"];rms=desc["running_mean_std"];amp=desc["amp_input_mean_std"]
        shapes={"a2c_network.sigma":(29,),"a2c_network.value.weight":(1,512),"a2c_network.value.bias":(1,),
                "a2c_network.mu.weight":(29,512),"a2c_network.mu.bias":(29,)}
        for kind in ("actor","critic"):
            for i,ins,outs in [(0,4052,1024),(2,1024,1024),(4,1024,512)]:
                shapes[f"a2c_network.{kind}_mlp.{i}.weight"]=(outs,ins)
                shapes[f"a2c_network.{kind}_mlp.{i}.bias"]=(outs,)
        need(set(model)==set(shapes) and set(rms)==set(amp)=={"running_mean","running_var","count"},"TENSOR_KEYS")
        consumed=set()
        def array(t,shape,dtype):
            need(isinstance(t,Tensor) and t.shape==shape and t.storage.dtype==dtype,"EXPECTED_TENSOR_SHAPE")
            s=t.storage;key=pre+"data/"+s.key
            need(key not in consumed and z.getinfo(key).file_size==s.count*np.dtype(dtype).itemsize,"STORAGE_BYTES")
            consumed.add(key);a=np.frombuffer(z.read(key),dtype=dtype).reshape(shape)
            need(np.isfinite(a).all(),"NONFINITE_WEIGHT")
            return a
        m={k:array(model[k],shape,"<f4") for k,shape in shapes.items()}
        ns={k:array(rms[k],() if k=="count" else (4052,),"<f8") for k in rms}
        am={k:array(amp[k],() if k=="count" else (747,),"<f8") for k in amp}
        need(len(consumed)==23 and set(names)==consumed|{pre+"data.pkl",pre+"byteorder",pre+"version",pre+".data/serialization_id"},"STORAGE_INVENTORY")
        need(np.all(ns["running_var"]>=0) and np.all(am["running_var"]>=0) and ns["count"]>0 and am["count"]>0,"NORMALIZER")
    return m,ns,am,desc

def forward(model,normalizer,x):
    x=np.asarray(x,dtype=np.float32)
    need(x.ndim==2 and x.shape[1]==4052 and np.isfinite(x).all(),"OBS_ABI")
    mean=normalizer["running_mean"].astype(np.float32);var=normalizer["running_var"].astype(np.float32)
    z=np.clip((x-mean)/np.sqrt(var+np.float32(1e-5)),-5,5)
    def trunk(kind):
        h=z
        for i in (0,2,4):
            prefix=f"a2c_network.{kind}_mlp.{i}"
            h=np.maximum(h@model[prefix+".weight"].T+model[prefix+".bias"],0)
        return h
    mu=trunk("actor")@model["a2c_network.mu.weight"].T+model["a2c_network.mu.bias"]
    value=trunk("critic")@model["a2c_network.value.weight"].T+model["a2c_network.value.bias"]
    need(np.isfinite(mu).all() and np.isfinite(value).all(),"FORWARD_FINITE")
    return mu,np.clip(mu,-1,1),value

def observation_layout(source, runner, normalizer):
    # Source-derived dimension manifest; names/order verified against the
    # actual teacher concatenation, not assumed from paper table.
    fields=[
        ("root_h_obs",1),("local_body_pos",114),("local_body_rot_obs",234),
        ("local_body_vel",117),("local_body_ang_vel",117),("contact_new",39),
        ("diff_local_body_pos_flat",117),("diff_local_body_rot_obs",234),
        ("diff_body_contact_new",39),("local_ref_body_pos",117),("local_ref_body_rot",234),
        ("diff_local_vel",117),("diff_local_ang_vel",117),("actions[:, -1, :]",29),
        ("self._rand_vec(dof_pos, 0.0)",29),("self._rand_vec(dof_vel, 0.0)",29),
        ("torques",29),("self._rand_vec(last_dof_pos, 0.0)",29),
        ("self._rand_vec(last_dof_vel, 0.0)",29),
        ("local_tar_vel",3),("local_tar_ang_vel",3),("diff_local_obj_pos_flat",3),
        ("diff_local_obj_rot_obs",6),("diff_local_vel",3),("diff_local_ang_vel",3),
        ("ig_all",117),("ref_ig-ig",117)
    ]
    # AST normalizes source whitespace; each cat must exist in the pinned task.
    cats=[]
    for x in ast.walk(ast.parse(source)):
        if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=="cat" and x.args and isinstance(x.args[0],(ast.List,ast.Tuple)):
            cats.append([ast.dump(i,include_attributes=False) for i in x.args[0].elts])
    def ast_names(xs):return [ast.dump(ast.parse(name,mode="eval").body,include_attributes=False) for name in xs]
    need(ast_names([name for name,_ in fields[:19]]) in cats,"TEACHER_BODY_CAT")
    need(ast_names([name for name,_ in fields[19:25]]) in cats,"TEACHER_OBJECT_CAT")
    need(ast_names(["obs","ig_all","ref_ig-ig"]) in cats,"TEACHER_GRAPH_CAT")
    need(ast_names(["self._compute_observations_iter(None, 1)","self._compute_observations_iter(None, 16)"]) in cats,"TEACHER_LOOKAHEAD_CAT")
    need(b"torques = torques * 0" in source and b"[6, 7, 13, 14, 28, 38]" in source and
         b"task._enable_early_termination = False" in runner,"TEACHER_SOURCE_FLAGS")
    cursor=0;layout=[]
    for name,dim in fields:
        layout.append(dict(name=name,start=cursor,stop=cursor+dim));cursor+=dim
    need(cursor==2026,"TEACHER_OBS_PER_FRAME")
    t=next(x for x in layout if x["name"]=="torques")
    slices=[slice(t["start"]+i*cursor,t["stop"]+i*cursor) for i in range(2)]
    mu=np.concatenate([normalizer["running_mean"][sl] for sl in slices])
    var=np.concatenate([normalizer["running_var"][sl] for sl in slices])
    return dict(per_frame=cursor,lookahead_frames=[1,16],total=2*cursor,
        motion_file_columns=630,internal_reference_columns=747,fields=layout,
        source_torque_slots_zeroed=True,torque_slot_mean_abs_max=float(abs(mu).max()),
        torque_slot_variance_max=float(var.max()),torque_slots_nonzero_mean=int(np.sum(np.abs(mu)>1e-6)),
        torque_source_stats_difference=bool(np.max(np.abs(mu))>1e-6 or np.max(var)>1e-6),source_contact_indices=[6,7,13,14,28,38],
        released_inference_disables_early_termination=True,actual_simulator_packing_verified=False)

def teacher_audit(path, source, runner):
    m,n,a,d=load_teacher(path)
    layout=observation_layout(source,runner,n)
    mean=n["running_mean"].astype(np.float32);std=np.sqrt(n["running_var"].astype(np.float32)+np.float32(1e-5))
    x=np.stack([mean,mean+std,mean-std,mean+10*std,np.zeros_like(mean)])
    r=forward(m,n,x);r2=forward(m,n,x)
    need(all(np.array_equal(x,y) for x,y in zip(r,r2)),"DETERMINISM")
    need(r[0].shape==(5,29) and r[2].shape==(5,1) and np.max(np.abs(r[1]))<=1,"OUTPUT_ABI")
    need(np.any(r[0][0]!=r[0][1]),"INPUT_SENSITIVITY")
    # Check parser rejects arbitrary GLOBAL and a prohibited REDUCE even if a known symbol.
    for malicious in [b"\x80\x02cos\nsystem\n.",b"\x80\x02ctorch\nFloatStorage\n)R."]:
        try:parse_pickle_schema(malicious)
        except ValueError:pass
        else:raise ValueError("UNSAFE_PARSER_ACCEPT")
    return dict(weight_bytes=pathlib.Path(path).stat().st_size,weight_sha256=WEIGHT_SHA,git_blob=ART_PINS["teacher_ultra_inference.pth"],
                epoch=d["epoch"],frame=d["frame"],normalizer_count=float(n["count"]),normalizer_dtype=str(n["running_mean"].dtype),
                normalizer_min_variance=float(n["running_var"].min()),normalizer_max_variance=float(n["running_var"].max()),
                amp_count=float(a["count"]),amp_shape=list(a["running_mean"].shape),tensor_count=23,
                model_parameters=sum(t.size for t in m.values()),observation_layout=layout,actor_shapes={k:list(v.shape) for k,v in m.items() if ".actor" in k or ".mu." in k},
                sigma_range=[float(m["a2c_network.sigma"].min()),float(m["a2c_network.sigma"].max())],
                synthetic_forward=dict(inputs=5,obs_dim=4052,output_shape=list(r[1].shape),critic_shape=list(r[2].shape),
                                       finite=True,repeat_exact=True,input_sensitive=True,clipped=True),
                parsing="pickletools declarative schema, no pickle unpickling or dynamic globals",framework_parity_tested=False,
                license_scope="noncommercial research inspection; no checkpoint redistribution; physical use not authorized")

def _file_sha256(path):
    # Python 3.8/3.10 compatibility (hashlib.file_digest was introduced in 3.11).
    dig=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):dig.update(block)
    return dig.hexdigest()

def r38_plan(slot):
    slot=pathlib.Path(slot)
    fs=sorted(slot.iterdir());need(len(fs)==40 and all(f.is_file() and not f.is_symlink() for f in fs),"D1_FILES")
    manifest={f.name:dict(bytes=f.stat().st_size,sha256=_file_sha256(f)) for f in fs}
    need(sha(canonical(manifest))==D1_MANIFEST and manifest["plan.json"]["sha256"]==D1_PLAN,"D1_PROVENANCE")
    p=json.loads((slot/"plan.json").read_bytes());c=json.loads((slot/"compiled_inventory.json").read_bytes())
    m=p["mechanics"];need(c["joints"]==m["joints"] and c["actuators"]==m["actuators"] and len(c["joints"])==29,"R38_JOINTS")
    for i,row in enumerate(m["joints_declared"]):
        need(row["name"]==m["joints"][i] and np.allclose(c["jnt_range"][i+1],row["joint_range_rad"],rtol=0,atol=1e-9) and
             np.allclose(c["jnt_axis"][i+1],row["axis"],rtol=0,atol=1e-9) and
             np.allclose(c["jnt_actfrcrange"][i+1],row["joint_actuator_force_range"],rtol=0,atol=1e-9),"R38_COMPILED_PARITY")
    return m,c

def urdf_inventory(raw):
    need(b"<!DOCTYPE" not in raw and b"<!ENTITY" not in raw,"URDF_XML_DTD")
    root=ET.fromstring(raw);rows={}
    for j in root.findall("joint"):
        if j.get("type")=="fixed":continue
        need(j.get("type")=="revolute","URDF_JOINT_TYPE")
        lim=j.find("limit");axis=j.find("axis")
        need(j.get("name") not in rows and lim is not None and axis is not None,"URDF_SCHEMA")
        rows[j.get("name")]=dict(axis=[float(x) for x in axis.get("xyz").split()],
             range=[float(lim.get("lower")),float(lim.get("upper"))],effort=float(lim.get("effort")),
             velocity=float(lim.get("velocity")),parent=j.find("parent").get("link"),child=j.find("child").get("link"))
    links={x.get("name"): len(x.findall("collision")) for x in root.findall("link")}
    return rows,links

def mapping(m,c,cmraw,ulraw,urdf,cmdraw,simraw,cmurdf=None):
    joints=m["joints"];cm,soft=cm_parameters(cmraw,joints)
    order=literal_assignment(simraw,"JOINT_NAMES_29");bodies=literal_assignment(cmdraw,"PAIRED_CONTACT_BODIES")
    need(len(joints)==29 and len(set(order))==29 and set(joints)==set(order),"UL_JOINT_SET")
    ul,ul_links=urdf_inventory(urdf);need(set(ul)==set(joints),"UL_URDF_SET")
    kp=literal_assignment(ulraw,"stiffness");kd=literal_assignment(ulraw,"damping");eff=literal_assignment(ulraw,"effort")
    need(len(kp)==len(kd)==len(eff)==29,"UL_GAIN_ABI")
    cmu,cml=urdf_inventory(cmurdf) if cmurdf else ({},{})
    if cmurdf:need(set(cmu)==set(joints),"CM_URDF_JOINT_SET")
    rows=[]
    for i,name in enumerate(joints):
        q=m["joints_declared"][i];j=order.index(name);u=ul[name]
        rl=q["joint_range_rad"];rforce=max(abs(f) for f in q["joint_actuator_force_range"])
        rows.append(dict(name=name,r38_index=i,ultra_sim2sim_index=j,ultra_urdf_index=list(ul).index(name),
                         axis_equal=bool(np.allclose(q["axis"],u["axis"],rtol=0,atol=1e-9)),
                         range_equal=bool(np.allclose(rl,u["range"],rtol=0,atol=1e-9)),
                         r38=dict(default=m["default_pose"][i],range=rl,kp=q["declared_position_kp"],joint_damping=q["joint_damping"],force_cap=rforce,scale=.5),
                         contactmimic={**cm[name],"urdf":cmu.get(name),"soft_factor":soft},
                         ultra=dict(default=0.,range=u["range"],axis=u["axis"],kp=kp[j],kd=kd[j],effort=eff[j],
                                    urdf_effort=u["effort"],torque_cap=.8*eff[j],soft_penalty_start=.95*.8*eff[j],action_scale=3.)))
    return dict(joint_count=len(rows),name_order_equal=joints==order,urdf_declared_order_equal=joints==list(ul),
                ul_axis_equal=sum(r["axis_equal"] for r in rows),ul_range_equal=sum(r["range_equal"] for r in rows),
                cm_config_coverage=len(cm),cm_asset_available=bool(cmurdf),cm_urdf_coverage=len(set(cmu)&set(joints)),
                cm_urdf_range_vs_ul_exact=sum(cmu[n]["range"]==ul[n]["range"] for n in joints) if cmu else None,
                ul_range_material_diff=[r["name"] for r in rows if max(abs(a-b) for a,b in zip(r["r38"]["range"],r["ultra"]["range"]))>1e-4],
                cm_body_no_direct_collision=[n for n in bodies if not cml.get(n)] if cml else None,
                cm_scale_range=[min(x["scale"] for x in cm.values()),max(x["scale"] for x in cm.values())],
                cm_paired_bodies=bodies,cm_paired_body_coverage_if_cm_urdf=sum(n in cml for n in bodies) if cml else None,
                cm_contact_collision_coverage_if_cm_urdf=sum(cml.get(n,0)>0 for n in bodies) if cml else None,
                ultra_body_coverage_for_cm_labels=sum(b in ul_links for b in bodies),
                cm_default_diff_count=sum(abs(r["r38"]["default"]-r["contactmimic"]["default"])>1e-5 for r in rows),
                ul_neutral_diff_count=sum(abs(r["r38"]["default"])>1e-5 for r in rows),
                ul_effort_vs_r38_force_equal=sum(abs(r["ultra"]["effort"]-r["r38"]["force_cap"])<1e-6 for r in rows),
                ul_derated_cap_vs_r38_equal=sum(abs(r["ultra"]["torque_cap"]-r["r38"]["force_cap"])<1e-6 for r in rows),
                r38_contact_pairs=m["contact_pairs"],runtime_mapping_verified=False,rows=rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cm-source",type=pathlib.Path,required=True);ap.add_argument("--ul-source",type=pathlib.Path,required=True)
    ap.add_argument("--artifacts",type=pathlib.Path,required=True);ap.add_argument("--r38-slot",type=pathlib.Path,required=True)
    ap.add_argument("--output",type=pathlib.Path,required=True);ap.add_argument("--cm-urdf",type=pathlib.Path)
    args=ap.parse_args()
    cm={k:pinned(args.cm_source/CM/k,v) for k,v in CM_PINS.items()}
    ul={k:pinned(args.ul_source/k,v) for k,v in UL_PINS.items()}
    art={k:pinned(args.artifacts/k,v) for k,v in ART_PINS.items() if k!="teacher_ultra_inference.pth"}
    cmu=None
    if args.cm_urdf:
        need(args.cm_urdf.is_file() and not args.cm_urdf.is_symlink() and args.cm_urdf.stat().st_size<2*1024**2,"CM_URDF_FILE")
        cmu=args.cm_urdf.read_bytes();need(sha(cmu)==CM_URDF_SHA,"CM_URDF_SNAPSHOT")
    m,c=r38_plan(args.r38_slot)
    mp=mapping(m,c,cm["robots/g1.py"],ul["ultra/env/tasks/humanoid_g1.py"],art["g1_29dof.urdf"],
               cm["tasks/tracking/mdp/commands.py"],ul["ultra/sim2sim_teacher.py"],cmu)
    cm_res=cm_fixtures(len(mp["cm_paired_bodies"]))
    ul_res=teacher_audit(args.artifacts/"teacher_ultra_inference.pth",ul["ultra/env/tasks/ultra_g1_retarget.py"],ul["ultra/run_teacher_inference.py"])
    receipt=dict(schema="IARL_CM_UL_HOST_1",cm_commit="3695ec6e0c203bd9e78760e1836290caa353d48d",
        ul_commit="146ddd5f63987f9b41304b368e40f69990e63ec2",r38_d1_manifest=D1_MANIFEST,
        cm=cm_res,ul=ul_res,mapping=mp,cm_asset_sha256=sha(cmu) if cmu else None,
        native_controls=0,optimizer_updates=0,training_transitions=0,runtime_authorized=False,
        status="HOST_FIXTURES_AND_TYPED_ARRAY_CHECK_COMPLETE_NATIVE_HOLD",
        native_blockers=["CM authorized motion or synthetic asset physical validation","UL authorized T×630 motion/object receipt",
                         "actual simulator observation packing, PD, contacts, frame timing & numerical parity",
                         "review independent early-termination safety; separate native budget"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Never overwrite existing evidence.
    with args.output.open("xb") as f:f.write(canonical(receipt))
    print(json.dumps(dict(status=receipt["status"],cm_tests=cm_res["passed"],exhaustive=cm_res["exhaustive_pairs"],
        teacher_tensors=ul_res["tensor_count"],joint_count=mp["joint_count"],native_controls=0,SGD=0,
        receipt_sha256=sha(canonical(receipt))),sort_keys=True))

# Phase 2 extends the same host entrypoint; original phase 1 mode unchanged.
CLIP_NAME="sub10_smallbox_011_072_092_078_080_080_080.pt"
CLIP_SHA="78b48133258fb2283cf76438e67ac1b26ef0e07524a458aa63d4e7c1c8c67d1b"
OBJ_NAME="smallbox_080_080_080"
OBJ_PINS={"urdf":"d2e4046774d1799e2543390e3994f2872720f14a","obj":"e229cd91b9ec435c092d5a67305e1c2ce418dae3"}
UL2_EXTRA={"ultra/env/tasks/ultra.py":"44cd4af4415c9c5037c28c61d96b390498540767",
           "ultra/learning/ultra_players.py":"1eef1a5ba3038573f07f4c670dceded6923c4ec5"}
def load_clip(path):
    # A GPU storage tag in official serialization is metadata only; this reader
    # interprets allowlisted descriptors and raw bytes, never executes pickle.
    need(path.name==CLIP_NAME and path.is_file() and not path.is_symlink() and path.stat().st_size==525643,"CLIP_PATH")
    raw=path.read_bytes();need(sha(raw)==CLIP_SHA,"CLIP_SHA")
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        pre=path.stem+"/"
        need(len(z.infolist())==5 and set(z.namelist())=={pre+x for x in ("data.pkl","byteorder","data/0","version",".data/serialization_id")},"CLIP_ZIP")
        need(sum(i.file_size for i in z.infolist())<2*1024**2 and all(i.compress_type==zipfile.ZIP_STORED for i in z.infolist()),"CLIP_ZIP_CAP")
        need(z.read(pre+"byteorder")==b"little" and z.read(pre+"version").strip()==b"3","CLIP_VERSION")
        t=parse_pickle_schema(z.read(pre+"data.pkl"),motion_tensor=True)
        need(t.shape==(208,630) and t.storage.key=="0" and t.storage.dtype=="<f4" and t.storage.count==208*630 and t.stride==(630,1),"CLIP_ABI")
        need(z.getinfo(pre+"data/0").file_size==208*630*4,"CLIP_BYTES")
        a=np.frombuffer(z.read(pre+"data/0"),dtype="<f4").reshape(t.shape)
    need(np.isfinite(a).all(),"CLIP_NONFINITE")
    qstats={}
    for name,q in (("root",a[:,3:7]),("object",a[:,74:78]),("body",a[:,201:357].reshape(208,39,4))):
        e=float(np.max(np.abs(np.linalg.norm(q,axis=-1)-1)))
        need(e<1e-5,"CLIP_QUATERNION")
        qstats[name]=e
    contact=a[:,591:630];need(np.all((contact==0)|(contact==1)),"CLIP_CONTACT_BINARY")
    hand=contact[:,[28,38]]>0.1
    return a,dict(file=path.name,sha256=sha(raw),bytes=len(raw),frames=208,columns=630,reference_fps=60,
        max_quaternion_norm_error=qstats,serialized_gpu_tag_cpu_read_only=True,
        hand_reference_contact_frames=hand.sum(axis=0).tolist(),bilateral_reference_contact_frames=int(hand.all(axis=1).sum()),
        root_height_m=[float(a[:,2].min()),float(a[:,2].max())],object_height_m=[float(a[:,73].min()),float(a[:,73].max())],
        object_displacement_m=float(np.linalg.norm(a[-1,71:74]-a[0,71:74])),
        contact_labels_are_not_physical_pair_force=True)

def object_asset(directory):
    need(directory.name==OBJ_NAME,"OBJECT_DIR")
    files={k:pinned(directory/(OBJ_NAME+"."+k),v) for k,v in OBJ_PINS.items()}
    root=ET.fromstring(files["urdf"])
    meshes=root.findall(".//collision/geometry/mesh")
    need(len(meshes)==1 and meshes[0].get("filename")==OBJ_NAME+".obj" and meshes[0].get("scale")=="1 1 1","OBJECT_MESH_LINK")
    xyz=np.asarray([[float(v) for v in l.split()[1:4]] for l in files["obj"].decode().splitlines() if l.startswith("v ")])
    need(xyz.ndim==2 and xyz.shape[1]==3 and 8<=len(xyz)<=1000000 and np.isfinite(xyz).all(),"OBJECT_VERTICES")
    span=xyz.max(0)-xyz.min(0);need((span>0).all() and (span<1).all(),"OBJECT_DIMENSIONS")
    return dict(name=OBJ_NAME,file_sha256={k:sha(v) for k,v in files.items()},git_blobs=OBJ_PINS,vertices=len(xyz),
                aabb_span_m=span.tolist(),vertex_mean_m=xyz.mean(0).tolist(),mesh_scale=[1,1,1],
                source_asset_density=25,source_surface_sample_seed=2024,source_surface_samples=256,native_vhacd_verified=False)

def _vec(el,key,default):
    a=np.asarray([float(v) for v in el.get(key,default).split()])
    need(np.isfinite(a).all(),"CM_XML_NONFINITE");return a
def _rot(q):
    need(q.shape==(4,) and abs(np.linalg.norm(q)-1)<1e-4,"CM_QUAT")
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def _hinge(axis,t):
    x,y,z=axis;need(abs(np.linalg.norm(axis)-1)<1e-6,"CM_AXIS")
    k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(t)*k+(1-np.cos(t))*(k@k)
CM_GEOMS=["left_hand_collision","right_hand_collision","left_thigh","right_thigh","left_shin","right_shin","left_foot","right_foot","lm2_torso_guard","lm2_left_forearm_guard","lm2_right_forearm_guard","lm2_left_upperarm_guard","lm2_right_upperarm_guard"]

def cm_fk(robot,mechanics,qpos):
    jointinfo={j["name"]:(i,np.asarray(j["axis"])) for i,j in enumerate(mechanics["joints_declared"])}
    geoms={}
    def body(b,p,r,root=False):
        if root:p=qpos[:3];r=_rot(qpos[3:7])
        else:p=p+r@_vec(b,"pos","0 0 0");r=r@_rot(_vec(b,"quat","1 0 0 0"))
        need(not any(k in b.attrib for k in ("euler","axisangle","xyaxes","zaxis")),"CM_BODY_ROT")
        for j in b.findall("joint"):
            i,axis=jointinfo[j.get("name")]
            need(np.allclose(_vec(j,"pos","0 0 0"),0),"CM_JOINT_PIVOT")
            r=r@_hinge(axis,qpos[7+i])
        for g in b.findall("geom"):
            n=g.get("name")
            if n not in CM_GEOMS:continue
            size=_vec(g,"size","")
            if g.get("type")=="capsule":
                u,v=_vec(g,"fromto","").reshape(2,3);geoms[n]=("capsule",p+r@u,p+r@v,float(size[0]))
            else:
                need(g.get("type")=="box","CM_GEOM_TYPE")
                geoms[n]=("box",p+r@_vec(g,"pos","0 0 0"),r@_rot(_vec(g,"quat","1 0 0 0")),size)
        for child in b.findall("body"):body(child,p,r)
    body(robot.find("./worldbody/body[@name='pelvis']"),np.zeros(3),np.eye(3),True)
    need(set(geoms)==set(CM_GEOMS),"CM_GEOM_INVENTORY")
    return geoms
def cm_gap(x,geom,radius):
    kind,p,v,s=geom
    if kind=="capsule":
        seg=v-p;t=np.clip(np.dot(x-p,seg)/np.dot(seg,seg),0,1)
        return float(np.linalg.norm(x-p-t*seg)-s-radius)
    d=np.abs(v.T@(x-p))-s
    return float(np.linalg.norm(np.maximum(d,0))+min(float(d.max()),0)-radius)
def cm_plan(slot,m):
    robot=ET.parse(slot/"lm2_robot.xml").getroot();scene=ET.parse(slot/"lm2_scene.xml").getroot()
    q0=_vec(scene.find("./keyframe/key[@name='knees_bent']"),"qpos","")[:36]
    need(q0.shape==(36,) and np.allclose(q0[7:],m["default_pose"],atol=1e-7,rtol=0),"CM_RESET_POSE")
    radius=.025;target="left_hand_collision"
    initial=cm_fk(robot,m,q0);lim=np.asarray([row["joint_range_rad"] for row in m["joints_declared"]])
    need(np.all(q0[7:]>=lim[:,0]) and np.all(q0[7:]<=lim[:,1]),"CM_RESET_LIMIT")
    # Prespecified ascending motion magnitudes, and lexicographic axis/part order.
    # Select by geometry constraints only, no simulated rollouts/force tuning.
    chosen=None
    for delta in (.08,.12,.18,.24,.30):
        for joint in ("left_shoulder_pitch_joint","left_shoulder_roll_joint","left_elbow_joint"):
            idx=m["joints"].index(joint)
            for sign in (-1,1):
                q1=q0.copy();q1[7+idx]+=sign*delta
                if not lim[idx,0]+.02<=q1[7+idx]<=lim[idx,1]-.02:continue
                end=cm_fk(robot,m,q1);_,p0,v0,_=initial[target];_,p1,v1,r=end[target]
                # A sphere just beyond the distal capsule endpoint along the
                # direction of motion; slight nominal overlap is an IK geometry
                # criterion, not a measured physical contact or force.
                move=v1-v0
                if np.linalg.norm(move)<.015:continue
                unit=move/np.linalg.norm(move)
                a=v1+unit*(r+radius-.001)
                ga=cm_gap(a,end[target],radius)
                if not -.002<=ga<=-.0005 or cm_gap(a,initial[target],radius)<.012:continue
                for offset in ([0,.15,0],[0,-.15,0],[.15,0,0],[-.15,0,0],[0,0,.15]):
                    b=a+offset
                    if min(a[2],b[2])<.15:continue
                    path=[cm_fk(robot,m,q0+(q1-q0)*t) for t in np.linspace(0,1,65)]
                    ar=min(cm_gap(a,g,radius) for frame in path for n,g in frame.items() if n!=target)
                    br=min(cm_gap(b,g,radius) for frame in path for g in frame.values())
                    if ar>=.008 and br>=.012:
                        chosen=(q1,a,b,joint,sign*delta,ga,ar,br,path);break
                if chosen:break
            if chosen:break
        if chosen:break
    need(chosen is not None,"CM_NO_FEASIBLE_FIXTURE")
    q1,a,b,joint,delta,ga,ar,br,path=chosen
    # Six independent deterministic fixture repetitions, position unchanged;
    # start is exactly the same matched reset (no unapproved random jitter).
    # Seed replicates are not six independent reset states.
    modes={"NO_OBJECT":(False,"reach",None),"CONTACT_OFF":(True,"nominal",None),
           "CONTACT_ON":(True,"reach","A"),"WRONG_PART":(True,"reach","B")}
    need(m["control_dt"]==.02 and m["substeps"]>0,"CM_CONTROL_CLOCK")
    pairs=[dict(part=p,robot_geom=g) for p in ("A","B") for g in CM_GEOMS]
    need(len(pairs)==26 and len({(v["part"],v["robot_geom"]) for v in pairs})==26,"CM_PAIR_COVERAGE")
    # Create physical-model fixture specification, not compile or change model.
    # Use separate fixed spheres; no target asset fabricated as authentic CM.
    return dict(status="STATIC_GEOMETRY_PASS_NATIVE_HOLD",root_free=True,source_model_sha256=sha((slot/"lm2_robot.xml").read_bytes()),
        source_scene_sha256=sha((slot/"lm2_scene.xml").read_bytes()),qpos_reset=q0.tolist(),joint_names=m["joints"],
        q_target_nominal=q0[7:].tolist(),q_target_reach=q1[7:].tolist(),changed_joint=joint,delta_rad=delta,
        fixture=dict(type="independent_synthetic_two_fixed_spheres",radius_m=radius,center_A_m=a.tolist(),center_B_m=b.tolist(),
                     planned_end_gap_A_m=ga,initial_gap_A_m=cm_gap(a,initial[target],radius),
                     min_other_geom_gap_A_m=ar,min_all_geom_gap_B_m=br,interpolation_samples=len(path),
                     explicitly_pair_with=pairs,remove_only_tray_and_holder_geometry=True,keep_original_robot_inertias_and_pairs=True),
        control_dt_s=.02,modes={k:dict(object_present=v[0],reference=v[1],expected_part=v[2]) for k,v in modes.items()},
        seeds=list(range(26021701,26021707)),deterministic_reset_replicates_not_independent=True,episodes=24,horizon=128,controls_cap=3072,
        phases={"settle":16,"smooth_ramp":48,"hold":32,"release":32},
        prospective_gate=dict(contact_pair="left_hand_collision",classification_normal_force_min_N=1.0,
            independent_force_stop_proposed_N=20.0,hold_consecutive_controls=10,all_substep_force_capture=True,
            all_actual_joint_limits=True,no_unintended_pair=True,no_new_target_excess=True,
            stop_on_nonfinite_or_terminal=True,no_reset_after_dispatch=True),
        native_model_compile_verified=False,physical_force_verified=False,runtime_authorized=False)

def cm_fixture_xml(slot,plan,object_present):
    """Pure data transformation. No simulator import, compile, or dispatch."""
    r=ET.parse(slot/"lm2_robot.xml").getroot();s=ET.parse(slot/"lm2_scene.xml").getroot()
    w=r.find("worldbody");tray=w.find("body[@name='lm2_empty_tray']");need(tray is not None,"CM_TRAY_BODY");w.remove(tray)
    holder_names={"lm2_left_holder","lm2_right_holder","lm2_left_holder_top","lm2_right_holder_top"}
    removed=set()
    for parent in r.iter():
        for child in list(parent):
            if child.get("name") in holder_names:
                removed.add(child.get("name"));parent.remove(child)
    need(removed==holder_names,"CM_HOLDER_INVENTORY")
    c=r.find("contact");old_pairs=[]
    for e in list(c):
        if e.get("name","").startswith("lm2_tray_contact_"):c.remove(e)
        else:old_pairs.append(ET.tostring(e))
    need(len(old_pairs)==5,"CM_ORIGINAL_PAIRS")
    f=plan["fixture"]
    if object_present:
        for part in ("A","B"):
            ET.SubElement(w,"geom",name="cm2_part_"+part,type="sphere",size=str(f["radius_m"]),
                pos=" ".join(format(v,".17g") for v in f["center_"+part+"_m"]),contype="0",conaffinity="0",rgba=".8 .5 .1 1")
        for k,row in enumerate(f["explicitly_pair_with"]):
            ET.SubElement(c,"pair",name="cm2_pair_"+str(k),geom1="cm2_part_"+row["part"],geom2=row["robot_geom"],
                          condim="3",friction="0.6 0.6 .005 .0001 .0001",margin="0",gap="0")
    need([ET.tostring(e) for e in c if not e.get("name","").startswith("cm2_pair_")]==old_pairs,"CM_PAIRS_MUTATED")
    keys=s.find("keyframe")
    for k in list(keys):
        if k.get("name") not in ("home","knees_bent"):keys.remove(k)
        else:
            vals=k.get("qpos").split();need(len(vals)==43,"CM_OLD_KEY")
            k.set("qpos"," ".join(vals[:36]));need(len(k.get("ctrl").split())==29,"CM_CTRL")
    s.find("include").set("file","cm2_robot.xml")
    need(len(list(r.iter("freejoint")))==1,"CM_FREE_ROOT")
    body=ET.tostring(r,encoding="utf-8");scene=ET.tostring(s,encoding="utf-8")
    need(b"lm2_empty_tray" not in body and b"lm2_left_holder" not in body and b"lm2_right_holder" not in body,"CM_REMOVAL")
    return {"cm2_robot.xml":body,"cm2_scene.xml":scene}

def phase2_main(argv):
    ap=argparse.ArgumentParser(description="CM2/UL2 host-only qualification")
    ap.add_argument("--ul-source",type=pathlib.Path,required=True)
    ap.add_argument("--clip",type=pathlib.Path,required=True)
    ap.add_argument("--object-dir",type=pathlib.Path,required=True)
    ap.add_argument("--artifacts",type=pathlib.Path,required=True)
    ap.add_argument("--r38-slot",type=pathlib.Path,required=True)
    ap.add_argument("--output",type=pathlib.Path,required=True)
    ap.add_argument("--fixture-dir",type=pathlib.Path,help="Optional fresh directory for uncompiled XML data")
    args=ap.parse_args(argv)
    src={k:pinned(args.ul_source/k,v) for k,v in {**UL_PINS,**UL2_EXTRA}.items()}
    conf=pinned(args.artifacts/"g1_teacher_no_dr.yaml",ART_PINS["g1_teacher_no_dr.yaml"])
    weights=args.artifacts/"teacher_ultra_inference.pth";need(sha(pinned(weights,ART_PINS[weights.name]))==WEIGHT_SHA,"UL_TEACHER_PIN")
    need(b"enableEarlyTermination: true" in conf and b"stateInit: Start" in conf and b"domain_rand_general: false" in conf and b"task._enable_early_termination = False" in src["ultra/run_teacher_inference.py"],"UL_TERMINATION_SOURCE")
    a,clip=load_clip(args.clip);obj=object_asset(args.object_dir)
    m,c=r38_plan(args.r38_slot)
    urdf,_=urdf_inventory(pinned(args.artifacts/"g1_29dof.urdf",ART_PINS["g1_29dof.urdf"]))
    order=literal_assignment(src["ultra/sim2sim_teacher.py"],"JOINT_NAMES_29")
    need(list(urdf)==order and len(order)==29,"UL_REFERENCE_JOINT_ORDER")
    limits=np.array([urdf[j]["range"] for j in order])
    excess=np.maximum(np.maximum(limits[:,0]-a[:,13:42],a[:,13:42]-limits[:,1]),0)
    clip["joint_reference_max_excess_rad"]=float(excess.max())
    clip["joint_reference_excess_frames"]=int(np.any(excess>1e-5,axis=1).sum())
    clip["joint_reference_excess_by_name"]={j:float(excess[:,i].max()) for i,j in enumerate(order) if excess[:,i].max()>1e-5}
    ul=dict(status="OFFICIAL_CLIP_AND_ASSET_PASS_RUNTIME_HOLD",motion=clip,object=obj,
            source_commit="146ddd5f63987f9b41304b368e40f69990e63ec2",source_extra_pins=UL2_EXTRA,teacher_sha256=WEIGHT_SHA,
            native_config="g1_teacher_no_dr.yaml",control_dt_s=.017,physics_dt_s=.001,frames_padded=20,lookahead=[1,16],obs_dim=4052,action_dim=29,
            reset_mode_prospective="Start (unchanged official no-DR config; no post-start reset)",
            seeds=list(range(26021711,26021715)),episodes=4,horizon=207,controls_cap=828,
            disable_early_termination=False,source_grace_period_controls=20,independent_safety_from_first_control_required=True,
            deterministic=True,autoreset=False,clip_reference_joint_excess_review_required=clip["joint_reference_excess_frames"]>0,
            prospective_checks=["source typed teacher and normalizer frozen","actual observation and action numeric parity",
                "reset start frame=0 and source no-DR configuration","source object loading and actual collision identity",
                "native physics terminal before another action; do not run upstream demo","object pose and hand pair force distinct from aggregate contact",
                "native actual joint limits and torque cap; no silent clipping of reference","capture actual pre/post observation and terminal before history clear"],
            source_demo_authorized=False,runtime_authorized=False)
    cm2=cm_plan(args.r38_slot,m)
    variants={k:cm_fixture_xml(args.r38_slot,cm2,on) for k,on in (("object",True),("no_object",False))}
    cm2["fixture_xml_sha256"]={k:{n:sha(v) for n,v in d.items()} for k,d in variants.items()}
    cm2["fixture_mesh_note"]="Unmodified relative source mesh paths; resolve and verify all original mesh receipts at native compile; XML not compiled here"
    cm2["native_required_checks"]=["compiled robot mass/actuation/joint and floor contact parity","two physically distinct sphere geom IDs and all 26 explicit pairs",
        "free root, no contact during initial reset, source mesh SHA256","PD target slew, root-height/tilt and foot-support safety from control zero",
        "all-substep pair force/actual joint/torque hard monitors and no native autorestart","CONTACT_ON and WRONG_PART physical trajectory same, only scoring labels differ"]
    need(not args.output.exists(),"OUTPUT_EXISTS")
    if args.fixture_dir:
        args.fixture_dir.mkdir(parents=True,exist_ok=False)
        for k,d in variants.items():
            sub=args.fixture_dir/k;sub.mkdir()
            for n,v in d.items():
                with (sub/n).open("xb") as f:f.write(v)
    receipt=dict(schema="IARL_CM2_UL2_HOST_PLAN_1",script_sha256=sha(pathlib.Path(__file__).read_bytes()),
        cm2=cm2,ul2=ul,native_controls=0,optimizer_updates=0,training_transitions=0,runtime_authorized=False,
        total_prospective_controls=cm2["controls_cap"]+ul["controls_cap"],status="HOST_PLAN_COMPLETE_NATIVE_NOT_AUTHORIZED")
    need(receipt["total_prospective_controls"]==3900,"BUDGET")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("xb") as f:f.write(canonical(receipt))
    print(json.dumps(dict(status=receipt["status"],cm2=cm2["status"],ul2=ul["status"],
        cm_static_gap=cm2["fixture"]["planned_end_gap_A_m"],UL_joint_reference_excess=clip["joint_reference_excess_by_name"],
        native_controls=0,optimizer_updates=0,sha256=sha(canonical(receipt))),sort_keys=True))

def fetch_ul_clip(argv):
    """Explicit opt-in retrieval of only the pinned official archive member."""
    import io,ssl,urllib.request
    ap=argparse.ArgumentParser(description="Fetch licensed official ULTRA clip using bounded HTTP Range")
    ap.add_argument("--output-dir",type=pathlib.Path,required=True)
    ap.add_argument("--confirm-noncommercial-permission",action="store_true",required=True)
    args=ap.parse_args(argv)
    need(args.confirm_noncommercial_permission,"LICENSE_CONFIRMATION")
    dst=args.output_dir/CLIP_NAME
    need(not dst.exists(),"CLIP_OUTPUT_EXISTS")
    url="https://drive.usercontent.google.com/download?id=1g6OzxXGJczZ4klVqKCpTzy-orKkllCr4&export=download&confirm=t"
    total=2773735059
    class Reader(io.RawIOBase):
        def __init__(self):
            self.pos=0;self.received=0;self.validators=None
        def seekable(self):return True
        def readable(self):return True
        def tell(self):return self.pos
        def seek(self,off,whence=0):
            new=off if whence==0 else self.pos+off if whence==1 else total+off
            need(0<=new<=total,"RANGE_SEEK");self.pos=new;return new
        def read(self,n=-1):
            n=total-self.pos if n<0 else min(n,total-self.pos)
            if n==0:return b""
            need(0<n<=2*1024**2 and self.received+n<=4*1024**2,"RANGE_BUDGET")
            start=self.pos;end=start+n-1
            self.received+=n # charge requested bytes before dispatch
            req=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}","User-Agent":"Mozilla/5.0","Accept-Encoding":"identity"})
            with urllib.request.urlopen(req,timeout=45,context=ssl.create_default_context()) as response:
                need(response.status==206 and response.headers.get("Content-Range")==f"bytes {start}-{end}/{total}","RANGE_RESPONSE")
                val=tuple(response.headers.get(f) for f in ("ETag","Last-Modified","Content-Disposition"))
                if self.validators is None:self.validators=val
                need(self.validators==val,"RANGE_ARCHIVE_CHANGED")
                b=response.read(n+1)
            need(len(b)==n,"RANGE_LENGTH");self.pos+=n;return b
    reader=Reader()
    with zipfile.ZipFile(reader) as z:
        i=z.getinfo("OMOMO_retarget_aug_v4/"+CLIP_NAME)
        need((i.file_size,i.compress_size,i.CRC,i.header_offset)==(525643,411901,0x0b7cdd05,274175542),"CLIP_ARCHIVE_MEMBER")
        b=z.read(i)
    need(sha(b)==CLIP_SHA,"CLIP_ARCHIVE_SHA")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with dst.open("xb") as out:out.write(b)
    _,r=load_clip(dst)
    print(json.dumps(dict(status="OFFICIAL_CLIP_VERIFIED",sha256=r["sha256"],frames=r["frames"],columns=r["columns"],
                          requested_bytes=reader.received,native_controls=0,optimizer_updates=0),sort_keys=True))

if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="prepare-phase2":phase2_main(sys.argv[2:])
    elif len(sys.argv)>1 and sys.argv[1]=="fetch-ul-clip":fetch_ul_clip(sys.argv[2:])
    else:main()
