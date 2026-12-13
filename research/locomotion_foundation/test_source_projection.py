"""Host-only tests for exact-anchor rejection, no native imports."""
import unittest
from .source_projection import ANCHORS, project_joystick, replace_unique


class SourceProjectionTest(unittest.TestCase):
    def test_unique_anchor_and_rejection(self):
        self.assertEqual(replace_unique('abc', 'b', 'B'), 'aBc')
        for text in ('ac', 'abbc'):
            with self.assertRaises(ValueError):
                replace_unique(text, 'b', 'B')

    def test_reject_wrong_source(self):
        for value in (b'', b'def fake(): pass', 'not bytes'):
            with self.assertRaises(ValueError):
                project_joystick(value)

    def test_projection_anchor_inventory(self):
        self.assertEqual(len(ANCHORS), 12)
        self.assertEqual(len({a for a,b in ANCHORS}), 12)
        self.assertTrue(all(a != b for a,b in ANCHORS))
        self.assertIn('jp.abs(cmd[1]) > 0.1', ANCHORS[10][1])

        # WP4 held host finalization: extend this existing method, no test-ID drift.
        from . import source_projection as sp
        from dataclasses import dataclass, replace
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        source=('from __future__ import annotations\n'
                'class Fixture:\n'
                '  n_substeps = 10\n'
                '  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:\n'
                '    motor_targets = action\n'
                '    data, substeps = self._lf0_step_evidence(state.data, motor_targets)\n'
                '    state.info["lf0_substeps"] = substeps\n'
                '    integrated_data = data\n'
                '    data = self._lf0_forward_view(integrated_data)\n'
                '    state.info["motor_targets"] = motor_targets\n'
                '    state.info["last_act"] = action\n'
                '    return state.replace(data=integrated_data, obs=data.qpos)\n')
        with patch.object(sp,'project_bound_joystick',return_value=source,create=True), \
             patch.object(sp,'FIXTURE_ANCHORS',(),create=True), patch.object(sp,'RAW_EVIDENCE_ANCHORS',(),create=True):
            self.assertEqual(sp.project_fixture_joystick(b''),source)
            projected=sp.project_fixture_joystick(b'',canonical_control=True)
            with self.assertRaises(ValueError):sp.project_fixture_joystick(b'',canonical_control=1)
        self.assertNotIn('_lf0_step_evidence(',projected)
        self.assertNotIn('_lf0_forward_view(',projected)
        ns={'jp':np};exec(compile(projected,'<synthetic canonical fixture>','exec'),ns)
        @dataclass(frozen=True)
        class State:
            data: object
            info: dict
            metrics: dict
            obs: object=None
            def replace(self,**kw):return replace(self,**kw)
        qvel=np.zeros(35,np.float32);applied=np.full(29,.125,np.float32)
        raw=SimpleNamespace(qpos=np.zeros(36,np.float32),qvel=qvel,ctrl=applied)
        evaluated=SimpleNamespace(qpos=np.ones(36,np.float32),qvel=qvel.copy(),ctrl=applied.copy())
        request=np.full(29,.25,np.float32);initial=State(object(),{},{});calls=[]
        def provider(data,target):
            self.assertIs(data,initial.data);self.assertIs(target,request);calls.append(1)
            return dict(raw=raw,evaluated=evaluated),dict(count=10,finite=True)
        env=ns['Fixture']();out=env.step(initial,request,control=provider)
        self.assertEqual(calls,[1]);self.assertIs(out.data,raw);self.assertIs(out.obs,evaluated.qpos)
        self.assertIs(out.info['last_act'],request);self.assertIs(out.info['motor_targets'],applied)
        self.assertEqual(initial.info,{})
        with self.assertRaises(TypeError):env.step(initial,request)
        for view,substeps in ((dict(raw=raw,evaluated=None),dict(count=10,finite=True)),
                              (dict(raw=raw,evaluated=evaluated),dict(count=9,finite=True)),
                              (dict(raw=raw,evaluated=evaluated),dict(count=10,finite=False)),
                              (dict(raw=raw,evaluated=SimpleNamespace(qpos=evaluated.qpos,qvel=qvel+1,ctrl=applied)),dict(count=10,finite=True)),
                              (dict(raw=raw,evaluated=SimpleNamespace(qpos=evaluated.qpos,qvel=qvel,ctrl=applied+1)),dict(count=10,finite=True))):
            with self.assertRaises(ValueError):env.step(initial,request,control=lambda *_:(view,substeps))
            self.assertEqual(initial.info,{})


    def test_ppo_wrong_source(self):
        from .source_projection import audit_ppo, PPO_AUDIT_ANCHORS
        self.assertEqual(len(PPO_AUDIT_ANCHORS),9)
        with self.assertRaises(ValueError):
            audit_ppo(b'def train(): pass')
