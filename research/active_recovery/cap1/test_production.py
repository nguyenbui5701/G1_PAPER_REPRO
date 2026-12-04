import unittest
from . import production as p


class Env:
    pass


def fixture():
    c=p._Constructor();c.env_type=Env;e=Env();cfg=object()
    ctx=dict(constructor_attempted=False,environment=None,config=cfg,env_type=Env)
    calls=[]
    def init(env,*,arm,config):
        calls.append('init');env._PTRHeldCoverageJoystick__ptr_arm=arm;c.claim(env,config)
        env._r12_red_timing=True;env._r12=True;env._h4_arm='control';env._m463_stage='easy_repeat_support';env._ffe=False;env._mj_model=object()
    def layout(env,model):
        assert model is env._mj_model;calls.append('layout')
    return c,e,cfg,ctx,calls,init,layout


class Tests(unittest.TestCase):
    def test_claim_once(self):
        c,e,cfg,ctx,calls,init,layout=fixture();c.initialize(ctx,e,cfg,init,layout)
        self.assertIs(ctx['environment'],e);self.assertIsNone(c.context);self.assertEqual(calls,['init','layout'])
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,cfg,init,layout)
        self.assertEqual(calls,['init','layout'])
    def test_reject_context(self):
        c,e,cfg,ctx,calls,init,layout=fixture()
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,object(),init,layout)
        with self.assertRaises(RuntimeError):c.initialize(ctx,object(),cfg,init,layout)
        with self.assertRaises(RuntimeError):c.claim(e,cfg)
        self.assertEqual(calls,[]);self.assertFalse(ctx['constructor_attempted'])
    def test_fail_consumed(self):
        c,e,cfg,ctx,calls,init,layout=fixture()
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,cfg,lambda *a,**k:None,layout)
        self.assertTrue(ctx['constructor_attempted']);self.assertIsNone(c.context)
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,cfg,init,layout)
    def test_flags(self):
        c,e,cfg,ctx,calls,init,layout=fixture()
        def bad(*a,**k):init(*a,**k);e._ffe=True
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,cfg,bad,layout)
        self.assertEqual(calls,['init']);self.assertIsNone(c.context)
    def test_holds(self):
        for f in (lambda:p.require_context(None),lambda:p.make_environment(None,None),lambda:p.bind_callbacks(None,None,None,None,None),p.runtime_main):
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):f()

if __name__=='__main__':unittest.main()
