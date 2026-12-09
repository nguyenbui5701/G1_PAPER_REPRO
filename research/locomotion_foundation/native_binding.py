"""Held native data adapters; dependency injection, no dispatch/import at module load."""
from .learning_contract import contact_slip_array, command_hooks, residual_array
from .foundation_contract import cells, transition_cases


def mjx_contact_witness(jax, jp, support, model, data, geom_ids):
    """Extract flat-foot solver loads and same-point relative velocities.

    Requires data returned by a SAME-STATE forward, not raw post-Euler data.
    Contact slots are static, constraint activity is dist < includemargin
    (pinned MJX 3.2.7); zero-load active feet remain invalid under R0.
    """
    c=data.contact
    if data.ncon!=c.geom.shape[0] or data.ncon<1:
        raise ValueError('contact slot inventory')
    ids=(geom_ids['left_foot'],geom_ids['right_foot'])
    floor=geom_ids['floor']
    if len(set((*ids,floor)))!=3 or min(*ids,floor)<0 or max(*ids,floor)>=model.ngeom:
        raise ValueError('contact geom binding')
    geom_ok=jp.all((c.geom>=0)&(c.geom<model.ngeom),axis=1)
    g=jp.where(geom_ok[:,None],c.geom,0)
    active_geom=c.dist<c.includemargin
    finite_geom=jp.isfinite(c.dist)&jp.isfinite(c.includemargin)
    mask=jp.stack([((g[:,0]==i)&(g[:,1]==floor))|((g[:,1]==i)&(g[:,0]==floor)) for i in ids])
    active=mask&active_geom[None,:]&geom_ok[None,:]
    addresses=tuple(int(a) for a in c.efc_address)
    dims=tuple(int(a) for a in c.dim)
    if len(addresses)!=data.ncon or len(dims)!=data.ncon:
        raise ValueError('contact address inventory')
    # Static address range/overlap checks: never rely on JAX clamped indexing.
    used=set()
    address_ok=[]
    for a,dim in zip(addresses,dims):
        if dim not in (1,3,4,6): raise ValueError('contact dim')
        n=1 if dim==1 else 2*(dim-1) if int(model.opt.cone)==0 else dim
        ok=0<=a and a+n<=data.efc_force.shape[0]
        if ok:
            if used.intersection(range(a,a+n)): raise ValueError('overlapping contact rows')
            used.update(range(a,a+n))
        address_ok.append(ok)
    loads=jp.stack([support.contact_force(model,data,i)[0] if ok else jp.float32(0)
                    for i,ok in enumerate(address_ok)])
    bodies=jp.asarray(model.geom_bodyid)[g]
    # Avoid Jacobian construction on inactive slots with potentially bad geometry.
    def velocity(p,b,valid):
        def yes(args):
            point,body=args
            jac,_=support.jac(model,data,point,body)
            return data.qvel@jac
        return jax.lax.cond(valid,yes,lambda _:jp.zeros(3,dtype=jp.float32),(p,b))
    use=jp.any(active,axis=0)
    v0=jax.vmap(velocity)(c.pos,bodies[:,0],use)
    v1=jax.vmap(velocity)(c.pos,bodies[:,1],use)
    foot_first=jp.stack([g[:,0]==i for i in ids])
    f=jp.where(foot_first[...,None],v0[None,:,:],v1[None,:,:])
    s=jp.where(foot_first[...,None],v1[None,:,:],v0[None,:,:])
    normal=jp.broadcast_to(c.frame[:,0,:],f.shape)
    complete=(jp.all(finite_geom)&jp.all(~active_geom|geom_ok)
              &jp.all(~use|jp.asarray(address_ok))
              &jp.all(~use|jp.all(jp.isfinite(c.pos),axis=1))
              &jp.all(~use|(jp.asarray(dims)==3)))
    load=jp.broadcast_to(loads,active.shape)
    slip,valid=contact_slip_array(jp,active,load,f,s,normal,complete)
    return dict(active=active,load=jp.where(active,load,0),slip=slip,valid=valid)


def post_forward_witness(forward, model, integrated):
    """Separate observation/contact view; never feed changed warmstart to physics."""
    return forward(model,integrated)


def bind_command_and_targets(jax,jp,stage,tier,witness):
    """Actual array binding factory; compiled witness required, no dispatch."""
    if witness.get('compiled_schema_pass') is not True:
        raise ValueError('compiled witness')
    rows=witness['rows']
    if len(rows)!=29: raise ValueError('axis count')
    neutral=jp.asarray(witness['neutral'][7:],dtype=jp.float32)
    lo=jp.asarray([x['control_range'][0] for x in rows],dtype=jp.float32)
    hi=jp.asarray([x['control_range'][1] for x in rows],dtype=jp.float32)
    span=jp.full((29,),.5,dtype=jp.float32)
    assign,advance=command_hooks(jax,jp,cells(stage,tier),transition_cases(stage,tier))
    def targets(action):
        return residual_array(jp,action,neutral,lo,hi,span,span)
    return assign,advance,targets


def fresh_boundary(jax,jp,reset,terminal_state,key,episode,closed):
    """One lane: preserve terminal payload separately, fresh complete reset.

    Caller collects reward/done/truncation from terminal_state BEFORE reset,
    retains returned key/episode; use lax.map or bounded batching on target.
    """
    def yes(args):
        state,rng,ep=args
        rng,reset_key=jax.random.split(rng)
        return reset(reset_key),rng,ep+jp.int32(1)
    return jax.lax.cond(closed,yes,lambda args:args,(terminal_state,key,episode))
