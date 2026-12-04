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
    def test_r4_evidence(self):
        import tempfile
        import shutil
        from pathlib import Path
        root=Path(p.__file__).resolve().parents[3]
        accepted=p.read_r4_evidence(root)
        self.assertEqual(accepted['status'],'R4_EVIDENCE_ACCEPTED')
        self.assertTrue(accepted['disposable_learning_verified'])
        for key in ('native_scheduler_verified','production_typed_restore_verified','production_peak_vram_verified','training_authorized','promotion_authorized'):
            self.assertIs(accepted[key],False)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/p.R4_EVIDENCE
            dest.parent.mkdir(parents=True)
            shutil.copytree(root/p.R4_EVIDENCE,dest)
            for name in p.R4_PINS:
                target=dest/name
                raw=target.read_bytes()
                target.write_bytes(raw+b'x')
                with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_R4_SHA'):
                    p.read_r4_evidence(tmp)
                target.write_bytes(raw)
            target=dest/'attempt.json'
            target.unlink()
            target.symlink_to(root/p.R4_EVIDENCE/'attempt.json')
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_R4_FILE'):
                p.read_r4_evidence(tmp)

    def test_scheduler_cases(self):
        for support,phase in ((0,0),(1,1),(2,1),(3,2)):
            cases=p.scheduler_cases(phase,support)
            self.assertEqual(len(cases),10)
            for name,boundary,age,count,due,direction,target,nominal,event,repeat in cases:
                side={2:1,3:2}.get(direction,0)
                matched=support==side if count and side else target in (0,phase)
                actual=not boundary and not nominal and age>=due and (matched or age>=due+8) and count<2
                self.assertEqual(int(actual),event,(support,name))
                self.assertEqual(int(actual and count>0),repeat)
        for phase,support in ((2,1),(1,3),(3,0),(0,4)):
            with self.assertRaises(ValueError):p.scheduler_cases(phase,support)
    def test_scheduler_strip(self):
        from dataclasses import dataclass,replace
        @dataclass
        class State:
            info:dict
            def replace(self,**kw):return replace(self,**kw)
        s=State({'rng':object(),'cap1_lane':1})
        out=p.strip_scheduler_fields(s,('cap1_lane',))
        self.assertIs(out.info['rng'],s.info['rng'])
        self.assertIn('cap1_lane',s.info)
        for fields in ((),('cap1_lane','cap1_epoch')):
            with self.assertRaises(ValueError):p.strip_scheduler_fields(s,fields)
    def test_edge_context_collision(self):
        from unittest.mock import patch
        from . import edge_admission,qualification_admission
        with patch.object(edge_admission,'_CONTEXT',{}),patch.object(qualification_admission,'_CONTEXT',{}):
            with self.assertRaisesRegex(RuntimeError,'CONTEXT_COLLISION'):p.require_context(None)

    def test_scheduler_runtime_hold(self):
        with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):
            p.qualify_native_scheduler(None,None)

    def test_holds(self):
        for f in (lambda:p.require_context(None),lambda:p.make_environment(None,None),lambda:p.bind_callbacks(None,None,None,None,None),p.runtime_main):
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):f()


    def test_edge_r1_evidence(self):
        import shutil
        import tempfile
        from pathlib import Path
        root = Path(p.__file__).resolve().parents[3]
        accepted = p.read_edge_r1_evidence(root)
        self.assertEqual(accepted['status'],'R5B_R1_EVIDENCE_ACCEPTED')
        self.assertEqual((accepted['protected_cases'],accepted['learning_cases'],accepted['compared_leaves']),(10,4,5220))
        for k in ('wrapper_step_verified','production_native_scheduler_verified','production_typed_restore_verified',
                  'production_peak_vram_verified','training_authorized','promotion_authorized'):
            self.assertIs(accepted[k],False)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/p.EDGE_R1_EVIDENCE
            dest.parent.mkdir(parents=True)
            shutil.copytree(root/p.EDGE_R1_EVIDENCE,dest)
            for name in p.EDGE_R1_PINS:
                target = dest/name
                raw = target.read_bytes()
                target.write_bytes(raw+b'x')
                with self.assertRaisesRegex(RuntimeError,'EDGE_R1_SHA'):
                    p.read_edge_r1_evidence(tmp)
                target.write_bytes(raw)
            target = dest/'attempt.json'
            target.unlink()
            target.symlink_to(root/p.EDGE_R1_EVIDENCE/'attempt.json')
            with self.assertRaisesRegex(RuntimeError,'EDGE_R1_FILE'):
                p.read_edge_r1_evidence(tmp)



    def test_integrated_evidence(self):
        import shutil
        import tempfile
        from pathlib import Path
        root = Path(p.__file__).resolve().parents[3]
        accepted = p.read_integrated_evidence(root)
        self.assertEqual(accepted['status'],'INTEGRATED_SOURCE_EVIDENCE_ACCEPTED')
        self.assertEqual(accepted['source_head'],p.INTEGRATED_HEAD)
        self.assertEqual(accepted['compile_pass'],41)
        for k in ('production_native_scheduler_verified','production_typed_restore_verified',
                  'production_peak_vram_verified','training_authorized','promotion_authorized'):
            self.assertIs(accepted[k],False)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/p.INTEGRATED_EVIDENCE
            dest.parent.mkdir(parents=True)
            shutil.copytree(root/p.INTEGRATED_EVIDENCE,dest)
            for name in p.INTEGRATED_PINS:
                target = dest/name
                raw = target.read_bytes()
                target.write_bytes(raw+b'x')
                with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_INTEGRATED_EVIDENCE_SHA'):
                    p.read_integrated_evidence(tmp)
                target.write_bytes(raw)
            name = 'm470_h4_m42_cap1_integrated_source_qual_outer.receipt.json'
            target = dest/name
            target.unlink()
            target.symlink_to(root/p.INTEGRATED_EVIDENCE/name)
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_INTEGRATED_EVIDENCE_FILE'):
                p.read_integrated_evidence(tmp)
            target.unlink()
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_INTEGRATED_EVIDENCE_FILE'):
                p.read_integrated_evidence(tmp)


    def test_integrated_delta(self):
        code=p.INTEGRATED_CODE
        docs=p.INTEGRATED_DOCS
        evidence={p.EDGE_R1_EVIDENCE+'/'+n for n in p.EDGE_R1_PINS}
        changed=code|docs|evidence|{p.INTEGRATED_LAUNCHER}
        recent={p.CAP_PREFIX+n for n in ('actor.py','rollout_binding.py','production.py',
            'test_binding.py','test_production.py')}|docs|{p.INTEGRATED_LAUNCHER}
        p.integrated_delta(changed,recent)
        for a,b in ((changed|{'G1_RESEARCH_RULES.md'},recent),
                    (changed-{'research/active_recovery/cap1/actor.py'},recent),
                    (changed,recent|{'m463_push_ppo_train.py'}),
                    (changed,recent-{'research/active_recovery/cap1/test_binding.py'})):
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_INTEGRATED_'):
                p.integrated_delta(a,b)


if __name__=='__main__':unittest.main()
