"""Unitree Go1 carrying a loose parcel over floors with different grip, in MuJoCo.

The walking policy is MIT's pretrained walk-these-ways network. It takes a gait
command (speed, step frequency, stance width, ...) and drives the 12 joints at 50 Hz.
Nothing here learns: this file is the robot and the floor.
"""
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GO1 = ROOT / "third_party/unitree_go1/go1.xml"
WEIGHTS = ROOT / "third_party/walk_these_ways/policy.npz"

LEGS = ["FL", "FR", "RL", "RR"]  # the policy's order; Menagerie's differs
JOINTS = [f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf")]
Q0 = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])
ACTION_SCALE = np.tile([0.125, 0.25, 0.25], 4)  # hips are halved
TORQUE_LIMIT = np.tile([23.7, 23.7, 35.55], 4)
OBS_SCALE = np.array([2, 2, 0.25, 2, 1, 1, 1, 1, 1, 0.15, 0.3, 0.3, 1, 1, 1])

DT = 0.02  # policy step
MOTOR_STEPS = 4  # motor network at 200 Hz
PHYSICS_STEPS = 2  # physics at 400 Hz
LAG = 6  # motor steps between a target and its effect, as in training

TRAY_Z = 0.075
TRAY = np.array([0.17, 0.12])
GAITS = {"trot": (0.5, 0.0, 0.0), "pronk": (0.0, 0.0, 0.0), "bound": (0.0, 0.5, 0.0), "pace": (0.0, 0.0, 0.5)}


def command(vx=1.0, freq=3.0, gait="trot", height=0.0, swing=0.08, width=0.25, pitch=0.0, length=0.40):
    phase, offset, bound = GAITS[gait]
    return np.array([vx, 0, 0, height, freq, phase, offset, bound, 0.5, swing, pitch, 0, width, length, 0.0])


class Net:
    """The exported MLPs, in numpy so that worker processes do not need torch."""

    def __init__(self, weights, name, act):
        self.layers = [(weights[f"{name}.{i}.weight"], weights[f"{name}.{i}.bias"]) for i in (0, 2, 4, 6)
                       if f"{name}.{i}.weight" in weights]
        self.act = act

    def __call__(self, x):
        for w, b in self.layers[:-1]:
            x = self.act(x @ w.T + b)
        w, b = self.layers[-1]
        return x @ w.T + b


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def softsign(x):
    return x / (1 + np.abs(x))


_weights = np.load(WEIGHTS)
WEIGHT = {k: _weights[k].astype(np.float32) for k in _weights.files}
ADAPT, BODY, MOTOR = Net(WEIGHT, "adapt", elu), Net(WEIGHT, "body", elu), Net(WEIGHT, "motor", softsign)


@dataclass
class World:
    """One floor and one parcel."""
    floor: list = field(default_factory=lambda: [(40.0, 0.8, "concrete")])  # (length m, friction, look)
    slope: float = 0.0  # degrees, uphill positive
    parcel_mass: float = 1.5
    parcel_size: tuple = (0.09, 0.07, 0.07)  # half extents
    tray_friction: float = 0.4
    lip: float = 0.0  # tray edge height, m
    motor: float = 1.0  # motor strength
    weak_leg: tuple = ()  # (leg name, strength), e.g. ("FL", 0.4)
    load_x: float = 0.0  # where the parcel is put on the tray, m
    seed: int = 0


LOOK = {"concrete": (0.62, 0.62, 0.60, 1), "ice": (0.72, 0.88, 0.97, 1), "wet": (0.42, 0.50, 0.58, 1),
        "snow": (0.95, 0.96, 0.98, 1), "rubber": (0.25, 0.25, 0.27, 1)}


def build(world, visual=False):
    spec = mujoco.MjSpec.from_file(str(GO1))
    spec.option.timestep = DT / MOTOR_STEPS / PHYSICS_STEPS
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.gravity = 9.81 * np.array([-np.sin(np.radians(world.slope)), 0, -np.cos(np.radians(world.slope))])
    for key in list(spec.keys):
        spec.delete(key)
    for act in list(spec.actuators):
        spec.delete(act)
    for name in JOINTS:
        j = spec.joint(name)
        j.damping, j.frictionloss = [0, 0, 0], 0.0  # the motor network already contains both
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gainprm[0], a.forcelimited, a.ctrllimited = 1.0, 0, 0
    for leg in LEGS:
        foot = spec.geom(leg)
        foot.priority = 0  # Menagerie's 1 would override the floor's friction
        foot.condim = 3

    w = spec.worldbody
    if visual:
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
        spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.86, 0.89, 0.92], rgb2=[0.55, 0.62, 0.70], width=256, height=1536)
        w.add_light(pos=[0, 0, 6], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
    x = -2.0
    for i, (length, mu, look) in enumerate(world.floor):
        first, last = i == 0, i == len(world.floor) - 1
        size = length + (2.0 if first else 0) + (20.0 if last else 0)
        w.add_geom(name=f"floor{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[size / 2, 15.0, 0.1],
                   pos=[x + size / 2, 0, -0.1], friction=[mu, 0.005, 0.0001], priority=2, condim=3,
                   rgba=LOOK[look])
        x += size

    trunk = spec.body("trunk")
    tray = dict(friction=[world.tray_friction, 0.005, 0.0001], priority=1, condim=3, rgba=[0.15, 0.16, 0.18, 1])
    trunk.add_geom(name="tray", type=mujoco.mjtGeom.mjGEOM_BOX, size=[*TRAY, 0.004], pos=[0, 0, TRAY_Z], mass=0.3, **tray)
    if world.lip > 0:
        h = world.lip / 2
        for s in (-1, 1):
            trunk.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, TRAY[1], h], pos=[s * TRAY[0], 0, TRAY_Z + h], mass=0.02, **tray)
            trunk.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[TRAY[0], 0.004, h], pos=[0, s * TRAY[1], TRAY_Z + h], mass=0.02, **tray)
    parcel = w.add_body(name="parcel", pos=[0, 0, 0.34 + TRAY_Z + 0.004 + world.parcel_size[2]])
    parcel.add_freejoint()
    parcel.add_geom(name="parcel", type=mujoco.mjtGeom.mjGEOM_BOX, size=world.parcel_size, mass=world.parcel_mass,
                    friction=[0.6, 0.005, 0.0001], condim=3, rgba=[0.76, 0.57, 0.36, 1])
    return spec


class Robot:
    def __init__(self, world, noise=True, visual=False):
        self.world, self.noise = world, noise
        self.rng = np.random.default_rng([world.seed, 2])
        self.model = build(world, visual).compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = np.array([m.joint(n).qposadr[0] for n in JOINTS])
        self.vadr = np.array([m.joint(n).dofadr[0] for n in JOINTS])
        self.aid = np.array([m.actuator(n).id for n in JOINTS])
        self.feet = np.array([m.geom(leg).id for leg in LEGS])
        self.strength = np.full(12, world.motor)
        if world.weak_leg:
            leg = LEGS.index(world.weak_leg[0])
            self.strength[3 * leg : 3 * leg + 3] *= world.weak_leg[1]
        self.trunk, self.parcel = m.body("trunk").id, m.body("parcel").id
        self.reset()

    def reset(self):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:3] = [0, 0, 0.34]
        d.qpos[self.qadr] = Q0 + self.rng.normal(0, 0.03, 12)
        d.qpos[-7:-4] = [0, 0, 0.34 + TRAY_Z + 0.004 + self.world.parcel_size[2] + 0.001]
        self.action = np.zeros(12, np.float32)
        self.last_action = np.zeros(12, np.float32)
        self.history = np.zeros((30, 70), np.float32)
        self.phase, self.clock = 0.0, np.zeros(4)
        self.lag = [np.zeros(12) for _ in range(LAG + 1)]
        self.err = [np.zeros(12)] * 3
        self.vel = [np.zeros(12)] * 3
        self.torque = np.zeros(12)
        self.cmd = command(0.0)
        self.t = 0.0
        mujoco.mj_forward(self.model, d)

    # state helpers
    def rot(self):
        return self.data.xmat[self.trunk].reshape(3, 3)

    def heading(self):
        r = self.rot()
        return np.arctan2(r[1, 0], r[0, 0])

    def parcel_offset(self):
        """Parcel position in the tray frame, m."""
        return self.rot().T @ (self.data.xpos[self.parcel] - self.data.xpos[self.trunk])

    def fallen(self):
        return self.rot()[2, 2] < 0.5 or self.data.xpos[self.trunk][2] < 0.12

    def dropped(self):
        p = self.parcel_offset()
        return abs(p[0]) > TRAY[0] or abs(p[1]) > TRAY[1] or p[2] < TRAY_Z

    def observe(self):
        d, u = self.data, self.rng.uniform
        up = self.rot().T @ (self.model.opt.gravity / 9.81)
        q, v = d.qpos[self.qadr] - Q0, d.qvel[self.vadr]
        if self.noise:
            up, q, v = up + u(-0.05, 0.05, 3), q + u(-0.01, 0.01, 12), v + u(-1.5, 1.5, 12)
        self.sensed = up, q, v
        return np.concatenate([up, self.cmd * OBS_SCALE, q, v * 0.05, self.action, self.last_action, self.clock])

    def step(self, cmd):
        """One 20 ms policy step under a gait command."""
        d = self.data
        self.cmd = cmd
        self.history = np.roll(self.history, -1, axis=0)
        self.history[-1] = self.observe()
        h = self.history.ravel()
        self.latent = ADAPT(h)
        self.last_action = self.action
        self.action = np.clip(BODY(np.concatenate([h, self.latent])), -10, 10)
        target = self.action * ACTION_SCALE
        for _ in range(MOTOR_STEPS):
            self.lag = self.lag[1:] + [target]
            q, v = d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy()
            self.err = [q - (self.lag[0] + Q0)] + self.err[:2]
            self.vel = [v] + self.vel[:2]
            x = np.stack(self.err + self.vel, axis=1).astype(np.float32)
            self.torque = np.clip(MOTOR(x)[:, 0] * self.strength, -TORQUE_LIMIT, TORQUE_LIMIT)
            d.ctrl[self.aid] = self.torque
            for _ in range(PHYSICS_STEPS):
                mujoco.mj_step(self.model, d)
        self.phase = (self.phase + DT * cmd[4]) % 1.0
        ph, off, bd = cmd[5], cmd[6], cmd[7]
        self.clock = np.sin(2 * np.pi * (self.phase + np.array([ph + off + bd, off, bd, ph])))
        self.t += DT
