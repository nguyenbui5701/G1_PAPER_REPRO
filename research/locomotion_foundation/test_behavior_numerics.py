"""R15 host/array regressions: exact old packets and pinned pure learning source.

Never import Brax package (its __init__ imports MuJoCo), no simulator or optimizer.
"""
import ast
from collections import namedtuple
from dataclasses import dataclass
import hashlib
from importlib.machinery import PathFinder
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'m463_runs'/'lf0_integrated_native_r14'
PINS={
    'N4_behavior.leaf':(338166,'eb804cc96305a05be8489198a25dd55920c4fafdfb6801067b6dba9c5a57db61'),
    'N4_frozen.leaf':(5511629,'79662799c13d617998dd02bc4e61fffe4b2637f7e58a49e6c02c79ece14a917b'),
    'N5_behavior.leaf':(172492062,'0462e056b817255f5ab43223ea0d4ed72c4b08b3589ab994d6a3d744fb9bbd8d'),
    'N5_frozen.leaf':(5511629,'326fca9baa5d6e4b6a84b4a6b6b1251e091e51ab996821ef354add6d4330a5f0'),
    'N5_behavior.json':(768,'2c572744430a8800ee60910bda1276678ebe6fc148894a2c5879da74324a38e7'),
}
LIMITS=dict(logprob_abs=1e-4,action_abs=1e-6)
FAIL_IDS=[2238,20622,29171,43082,65606,67171,69942,82488,89778,101036,105534,118119,125680,129158,140437,161136,175191,188530,196158,221909,230793,237116,239056,241117,259367]
Norm=namedtuple('Norm','mean std')
Params=namedtuple('Params','policy value')
Transition=namedtuple('Transition','observation action reward discount next_observation extras')


@dataclass
class FF:
    init: object
    apply: object


@dataclass
class Net:
    policy_network: FF
    value_network: FF
    parametric_action_distribution: object


def pinned_source(rel):
    from .source_inventory import PINS as SOURCE_PINS
    spec=PathFinder.find_spec('brax',sys.path)
    if spec is None or not spec.origin:raise ValueError('pinned Brax source missing')
    raw=(Path(spec.origin).parent/rel).read_bytes()
    digest=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if digest!=SOURCE_PINS['brax'][rel]:raise ValueError('pinned Brax source drift '+rel)
    return raw


def isolated_functions(rel,names,scope):
    """Exact function bodies; avoid package imports and native initialization."""
    tree=ast.parse(pinned_source(rel))
    found=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in found}!=set(names):raise ValueError('source function inventory')
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    unit=ast.fix_missing_locations(ast.Module(body=[future]+found,type_ignores=[]))
    env=dict(scope)
    exec(compile(unit,'<LF0-pinned-pure-'+rel+'>','exec'),env)
    return env


def old_bytes(name):
    from .qualification_reader import read_fullstate
    size,sha=PINS[name]
    return read_fullstate(OLD/name,sha,size)


def historical(phase,np):
    from .fullstate import decode_leaf_packet
    _,weights=decode_leaf_packet(np,old_bytes(phase+'_frozen.leaf'))
    _,raw=decode_leaf_packet(np,old_bytes(phase+'_behavior.leaf'))
    return weights,{k[2:-2]:v for k,v in raw.items()}


def actor_params(jp,weights):
    return {'params':{'hidden_'+str(i):{k:jp.asarray(weights["['params'].policy['params']['hidden_"+str(i)+"']['"+k+"']"]) for k in ('kernel','bias')} for i in range(4)}}


def norm_params(jp,weights,keys):
    return Norm(*({k:jp.asarray(weights["['normalizer']."+kind+"['"+k+"']"]) for k in keys} for kind in ('mean','std')))


class BehaviorR15Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as jp
        import numpy as np
        if jax.default_backend()!='cpu' or jax.config.jax_enable_x64:
            raise ValueError('R15 host float32 CPU required')
        cls.jax,cls.jp,cls.np=jax,jp,np
        scope=dict(jax=jax,jnp=jp)
        cls.normalize=staticmethod(isolated_functions('training/acme/running_statistics.py',('normalize',),scope)['normalize'])
        cls.make_infer=staticmethod(isolated_functions('training/agents/ppo/networks.py',('make_inference_fn',),scope)['make_inference_fn'])
        cls.loss=staticmethod(isolated_functions('training/agents/ppo/losses.py',('compute_gae','compute_ppo_loss'),scope)['compute_ppo_loss'])
        env={'__name__':'_lf0_pinned_pure_distribution'}
        exec(compile(pinned_source('training/distribution.py'),'<LF0-pinned-distribution>','exec'),env)
        cls.distribution=env['NormalTanhDistribution']
        if 'mujoco' in sys.modules or 'brax' in sys.modules:
            raise ValueError('R15 host regression native import')

    def make(self,weights,keys=('state',)):
        from .behavior_numerics import bind_behavior_numerics
        jax,jp=self.jax,self.jp
        base=self.distribution(29)
        original=Net(FF(None,None),FF(None,lambda norm,p,o:self.normalize(o,norm)['privileged_state']@p),base)
        net=bind_behavior_numerics(jax,jp,original,self.normalize)
        return net,actor_params(jp,weights),norm_params(jp,weights,keys)

    def test_r15_actual_r14_failure_pins(self):
        from .qualification_reader import replay_behavior_packet
        weights,packet=historical('N5',self.np)
        report=replay_behavior_packet(self.np,weights,packet,8192,32,LIMITS)
        old=json.loads(old_bytes('N5_behavior.json'))
        self.assertFalse(report['pass'])
        self.assertEqual(report['invalid_flat_ids'],FAIL_IDS)
        self.assertEqual(report['stacked'],old['stacked'])
        self.assertEqual(report['matched'],old['matched'])
        self.assertEqual(report['independent']['violations'],7)
        self.assertEqual(report['independent']['first_failures'],old['independent']['first_failures'])

    def test_r15_full_archived_n4_n5_candidate(self):
        from .qualification_reader import replay_behavior_packet
        np,jp=self.np,self.jp
        for phase,lanes in (('N4',16),('N5',8192)):
            weights,old=historical(phase,np)
            net,params,norm=self.make(weights)
            act=net.policy_network.apply;density=net.parametric_action_distribution
            obs=jp.asarray(old['obs']);raw=jp.asarray(old['raw'])
            stacked=np.asarray(density.log_prob(act(norm,params,{'state':obs}),raw))
            matched=np.stack([np.asarray(density.log_prob(act(norm,params,{'state':obs[:,t]}),raw[:,t])) for t in range(32)],axis=1)
            # Hypothetical candidate density, not relabeled historical delivered evidence.
            packet=dict(old,delivered=stacked,stacked=stacked,matched=matched,
                        stacked_finite=np.isfinite(stacked),matched_finite=np.isfinite(matched))
            report=replay_behavior_packet(np,weights,packet,lanes,32,LIMITS)
            self.assertTrue(report['pass'],str(report))
            self.assertEqual(report['rows'],lanes*32)
            self.assertEqual(report['invalid_flat_ids'],[])
            print('LF0_R15_ARCHIVED_CPU_REPLAY '+json.dumps(dict(phase=phase,report=report),sort_keys=True),flush=True)
            self.assertFalse(self.jax.config.jax_enable_x64)

    def test_r15_pinned_inference_capture_rng_identity(self):
        from .behavior_numerics import capture_inference
        jax,jp,np=self.jax,self.jp,self.np
        weights,old=historical('N4',np);net,p,n=self.make(weights)
        obs={'state':jp.asarray(old['obs'][:,0])};key=jax.random.PRNGKey(411)
        captured=[]
        a,e=self.make_infer(net)((n,p,None))(obs,key)
        aa,ee=capture_inference(net,self.make_infer,captured)((n,p,None))(obs,key)
        np.testing.assert_array_equal(a,aa)
        self.assertEqual(set(e),set(ee))
        for k in e:np.testing.assert_array_equal(e[k],ee[k])
        self.assertEqual(len(captured),1)
        np.testing.assert_array_equal(captured[0],net.policy_network.apply(n,p,obs))
        base=self.distribution(29)
        np.testing.assert_array_equal(e['raw_action'],base.sample_no_postprocessing(captured[0],key))
        np.testing.assert_array_equal(a,base.postprocess(e['raw_action']))

    def test_r15_pinned_ppo_loss_gradient_no_update(self):
        jax,jp,np=self.jax,self.jp,self.np
        weights,old=historical('N4',np);net,p,n=self.make(weights,('state','privileged_state'))
        # Actual frozen Actor; synthetic critic/rollout solely for pure API/AD smoke.
        obs={'state':jp.asarray(old['obs'][:4,:3]),'privileged_state':jp.zeros((4,3,216),jp.float32)}
        vp=jp.zeros((216,),jp.float32);params=Params(p,vp);key=jax.random.PRNGKey(12)
        action,extra=self.make_infer(net)((n,p,vp))(obs,key)
        data=Transition(obs,action,jp.linspace(-1.,1.,12,dtype=jp.float32).reshape(4,3),jp.ones((4,3),jp.float32),obs,
                        dict(policy_extras=extra,state_extras=dict(truncation=jp.zeros((4,3),jp.float32))))
        from .scratch_ppo import PPO
        def loss(q):return self.loss(q,n,data,key,net,**PPO)[0]
        value,grads=jax.jit(jax.value_and_grad(loss))(params)
        self.assertTrue(np.isfinite(np.asarray(value)))
        leaves=jax.tree_util.tree_leaves(grads.policy)
        self.assertTrue(all(x.dtype==jp.float32 and np.isfinite(np.asarray(x)).all() for x in leaves))
        self.assertTrue(any(np.any(np.asarray(x)!=0) for x in leaves))
        self.assertEqual(jax.tree_util.tree_structure(params),jax.tree_util.tree_structure(grads))
        # Exercise the bounded-map branch and reverse-mode affine JVP without SGD.
        x=jp.asarray(np.tile(old['obs'][0,0],(2050,1)))
        norm=norm_params(jp,weights,('state',))
        value,g=jax.jit(jax.value_and_grad(lambda q:jp.mean(net.policy_network.apply(norm,q,{'state':x}))))(p)
        self.assertTrue(np.isfinite(np.asarray(value)))
        self.assertTrue(all(np.isfinite(np.asarray(a)).all() and a.dtype==jp.float32 for a in jax.tree_util.tree_leaves(g)))

    def test_r15_shape_and_distribution_fail_closed(self):
        from .behavior_numerics import StableDensity
        jp,np=self.jp,self.np
        weights,old=historical('N4',np);net,p,n=self.make(weights)
        with self.assertRaises(ValueError):net.policy_network.apply(n,{}, {'state':jp.zeros((1,103),jp.float32)})
        with self.assertRaises(ValueError):net.policy_network.apply(n,p,{'state':jp.zeros((0,103),jp.float32)})
        with self.assertRaises(ValueError):net.parametric_action_distribution.log_prob(jp.zeros((1,58),jp.float32),jp.zeros((1,28),jp.float32))
        with self.assertRaises(ValueError):StableDensity(self.jax,jp,self.distribution(29,min_std=.01))
        with self.assertRaises(ValueError):StableDensity(self.jax,jp,self.distribution(29,var_scale=2))

    def test_r15_logits_diagnostic_mask_and_binding(self):
        from .qualification_reader import replay_behavior_logits
        np,jp=self.np,self.jp
        weights,old=historical('N4',np);net,p,n=self.make(weights)
        l=np.asarray(net.policy_network.apply(n,p,{'state':jp.asarray(old['obs'])}))
        logp=np.asarray(net.parametric_action_distribution.log_prob(jp.asarray(l),jp.asarray(old['raw'])))
        packet=dict(old,delivered=logp,stacked=logp,matched=logp,
                    stacked_finite=np.ones((16,32),bool),matched_finite=np.ones((16,32),bool))
        logits={k+s:(l.copy() if not s else np.ones(l.shape,bool)) for k in ('delivered','stacked','matched') for s in ('','_finite')}
        r=replay_behavior_logits(np,packet,logits,16,32)
        self.assertEqual(r['rows'],512)
        self.assertEqual(r['stacked']['max_logit_delta_from_delivered'],0)
        logits['stacked'][0,0,0]=0;logits['stacked_finite'][0,0,0]=False
        self.assertEqual(replay_behavior_logits(np,packet,logits,16,32)['stacked']['nonfinite_rows'],1)
        logits['stacked'][0,0,0]=1
        with self.assertRaises(ValueError):replay_behavior_logits(np,packet,logits,16,32)
