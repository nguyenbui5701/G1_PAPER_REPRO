"""V1 slope and physical fall/get-up/resume building blocks.

New task semantics must not change the pinned original V1 modules. These
functions are shared by prospective training and evaluation adapters.
There is no standalone PPO, simulator loop, runtime grant or legacy marker.
The native binding must supply actual same-episode pre-AutoReset operands.
"""
import math
from dataclasses import dataclass

FLAT, FALLEN, STABILIZE, RESUMED = range(4)


@dataclass(frozen=True)
class RecoverySpec:
    # Initial engineering proposal, not experimentally calibrated thresholds.
    fall_height: float = .35
    fall_up: float = .50
    upright_height: float = .65
    upright_up: float = .90
    max_stable_angular_speed: float = 1.0
    stable_ticks: int = 25
    resume_ticks: int = 50
    tracking_error: float = .20
    min_motion_command: float = .10
    recovery_timeout_ticks: int = 500

    def __post_init__(self):
        if not (0 < self.fall_height < self.upright_height and
                -1 <= self.fall_up < self.upright_up <= 1 and
                self.max_stable_angular_speed > 0 and self.tracking_error > 0 and
                self.min_motion_command > 0 and
                all(type(x) is int and x > 0 for x in
                    (self.stable_ticks, self.resume_ticks, self.recovery_timeout_ticks)) and
                self.stable_ticks + self.resume_ticks < self.recovery_timeout_ticks):
            raise ValueError("invalid recovery proposal")


def slope_quaternion(degrees):
    """MuJoCo wxyz plane rotation; +angle rises along world +X."""
    if not math.isfinite(degrees) or abs(degrees) > 20:
        raise ValueError("slope outside proposed development range")
    theta=math.radians(degrees)*.5
    return (math.cos(theta),0.,-math.sin(theta),0.)


def plane_height(x, x0, z0, degrees):
    slope_quaternion(degrees)
    return z0+(x-x0)*math.tan(math.radians(degrees))


def configure_slope_plane(mujoco, model, floor_id, degrees):
    """Configure a freshly constructed, caller-owned CPU model before MJX transfer.

    The underlying model must have the original horizontal world-body plane.
    Do not mutate the shared baseline, change gravity, or rotate sensor frames.
    Caller must rebuild MJX model and use actual contact-safe reset on this plane.
    No reset pose or model validity is inferred from this function alone.
    """
    import numpy as np
    if type(floor_id) is not int or not 0 <= floor_id < model.ngeom:
        raise ValueError("floor geometry id")
    if (int(model.geom_type[floor_id])!=int(mujoco.mjtGeom.mjGEOM_PLANE) or
        int(model.geom_bodyid[floor_id])!=0 or
        not np.array_equal(model.geom_quat[floor_id],np.array([1.,0.,0.,0.]))):
        raise ValueError("expected original horizontal world plane")
    model.geom_quat[floor_id]=slope_quaternion(degrees)
    # MuJoCo updates derived constants on the new model, not a legacy model.
    data=mujoco.MjData(model)
    mujoco.mj_setConst(model,data)
    return model


def recovery_initial(xp):
    """Scalar lane carry, compatible with vmap/scan."""
    i=xp.int32
    return dict(phase=xp.asarray(FLAT,i),stable=xp.asarray(0,i),
                tracking=xp.asarray(0,i),age=xp.asarray(0,i),
                seen_fall=xp.asarray(False),seeded_fall=xp.asarray(False),
                paid=xp.asarray(False))


def recovery_transition(xp, old, *, height, up, angular_speed, tracking_error,
                        command_norm, nonfoot_ground_contact, both_feet,
                        valid, reset, seeded_fallen_reset, spec=RecoverySpec()):
    """Post-physics event accounting, before any AutoReset.

    height is measured relative to the actual local ground plane; up is
    pelvis vertical alignment with world gravity, not a commanded pose.
    tracking_error is measured actual command tracking; command_norm must be
    nonzero for resumed walking. A reset never yields get-up credit.
    Fatal simulator/physical invalidity closes the attempt. A natural fall
    starts recovery rather than automatically counting as an episode success.
    The caller must bind actual reset/terminal and preserve native state.
    """
    i=xp.int32
    finite=(xp.isfinite(height)&xp.isfinite(up)&xp.isfinite(angular_speed)&
            xp.isfinite(tracking_error)&xp.isfinite(command_norm))
    good=(valid&finite&(up>=-1)&(up<=1)&(angular_speed>=0)&
          (tracking_error>=0)&(command_norm>=0))
    active=good&~reset
    fallen=(height<=spec.fall_height)&(up<=spec.fall_up)&nonfoot_ground_contact
    upright=(height>=spec.upright_height)&(up>=spec.upright_up)&both_feet&~nonfoot_ground_contact
    stable_now=upright&(angular_speed<=spec.max_stable_angular_speed)
    moving=(command_norm>=spec.min_motion_command)&(tracking_error<=spec.tracking_error)
    begin=active&fallen&(old['phase']==FLAT)&~old['paid']
    seen=old['seen_fall']|begin
    recovering=seen&~old['paid']
    age=xp.where(recovering,old['age']+1,0).astype(i)
    timeout=recovering&(age>=spec.recovery_timeout_ticks)
    eligible=active&recovering&~timeout
    stable=xp.where(eligible&stable_now,old['stable']+1,0).astype(i)
    # After stabilization, walking need not maintain double support.
    established=(old['phase']==STABILIZE)|(stable>=spec.stable_ticks)
    walk_upright=(height>=spec.upright_height)&(up>=spec.upright_up)&~nonfoot_ground_contact
    tracking=xp.where(eligible&established&walk_upright&moving,old['tracking']+1,0).astype(i)
    success=eligible&established&walk_upright&(tracking>=spec.resume_ticks)
    phase=xp.where(old['paid']|success,RESUMED,
          xp.where(recovering,xp.where(established&walk_upright,STABILIZE,FALLEN),FLAT)).astype(i)
    # A relapsed lane must earn stabilization again.
    stable=xp.where(walk_upright,stable,0).astype(i)
    new=dict(phase=phase,stable=stable,tracking=tracking,age=age,
             seen_fall=seen,seeded_fall=old['seeded_fall'],paid=old['paid']|success)
    fresh=recovery_initial(xp)
    seeded=reset&good&seeded_fallen_reset&fallen
    fresh['phase']=xp.where(seeded,FALLEN,FLAT).astype(i)
    fresh['seen_fall']=seeded
    fresh['seeded_fall']=seeded
    new={k:xp.where(reset,v,new[k]) for k,v in fresh.items()}
    out=dict(fall_event=begin,success=success,physical_fall_success=success&~old['seeded_fall'],
             seeded_getup_success=success&old['seeded_fall'],
             fatal=~good,timeout=active&timeout,
             keep_recovery_episode=eligible&~success,
             stable_ticks=stable,tracking_ticks=tracking)
    return new,out


def development_contract():
    """Proposed bounded budgets, not a live training plan or mastery gate."""
    from . import hard30
    return dict(schema="IARL_V1_SLOPE_GETUP_RESUME_DEV_1",
                parent=hard30.PARENT,policy_sha256=hard30.PINS[hard30.POLICY],
                fullstate_sha256=hard30.PINS[hard30.FULL],historical_steps=hard30.INITIAL["steps"],
                envs=8192,unroll=32,minibatch_lanes=1024,minibatches=8,epochs=5,
                steps_per_rollout=262144,updates_per_rollout=40,
                proposed_rollouts_per_stage=38,proposed_steps_per_stage=9961472,
                slope_train_deg=(0,5,-5,10,-10),slope_eval_deg=(0,5,-5,10,-10,15,-15),
                recovery_spec=vars(RecoverySpec()),optimizer_policy="fresh on changed MDP after review",
                runtime_authorized=False,scientific_acceptance=False)
