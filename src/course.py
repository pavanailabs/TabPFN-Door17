"""Delivery sites: leave the loading bay, take the corners between the shelves, stop at the dock."""
import numpy as np

from sim import TRAY_Z, Robot, World, command

BAY = 1.0  # m of concrete before the unknown floor starts
AISLE = 0.45  # m either side of the centre line before the robot hits a shelf
DOCK = 0.45  # m either side of the dock mark that counts as arrived
TIME_LIMIT = 45.0  # s after loading

# gait knobs the controller may turn, inside the ranges the policy was trained on
KNOBS = {"freq": (2.0, 4.0), "height": (-0.12, 0.08), "swing": (0.03, 0.12), "width": (0.18, 0.40)}


class Route:
    """Straights and arcs, sampled every centimetre."""

    def __init__(self, parts, ds=0.01):
        k = np.concatenate([np.full(int(round(length / ds)), curv) for length, curv in parts])
        self.ds, self.k = ds, k
        self.th = np.concatenate([[0], np.cumsum(k * ds)])[:-1]
        self.x = np.concatenate([[0], np.cumsum(np.cos(self.th) * ds)])[:-1]
        self.y = np.concatenate([[0], np.cumsum(np.sin(self.th) * ds)])[:-1]
        self.length = len(k) * ds

    def at(self, s):
        return min(max(int(s / self.ds), 0), len(self.k) - 1)

    def locate(self, xy, s):
        """Progress along the route and signed distance from its centre line, searching near s."""
        a, b = self.at(s - 0.3), self.at(s + 0.6) + 1
        i = a + int(np.argmin((self.x[a:b] - xy[0]) ** 2 + (self.y[a:b] - xy[1]) ** 2))
        dx, dy = xy[0] - self.x[i], xy[1] - self.y[i]
        along = np.cos(self.th[i]) * dx + np.sin(self.th[i]) * dy
        return i * self.ds + (along if i in (0, len(self.k) - 1) else 0.0), -np.sin(self.th[i]) * dx + np.cos(self.th[i]) * dy


def corner(radius, degrees):
    a = np.radians(degrees)
    return (abs(a) * radius, np.sign(a) / radius)


def sample_route(rng):
    """One to three corners of random radius, angle and direction."""
    parts, heading = [(float(rng.uniform(2.0, 4.5)), 0)], 0.0
    for _ in range(rng.integers(1, 4)):
        turn = float(rng.uniform(45, 100)) * rng.choice([-1, 1])
        if abs(heading + turn) > 100:
            turn = -turn
        heading += turn
        parts += [corner(float(rng.uniform(0.5, 1.1)), turn), (float(rng.uniform(1.0, 3.5)), 0)]
    return Route(parts)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Delivery:
    """One trip. The caller sets speed and gait; steering is the same for everyone."""

    def __init__(self, world, route, noise=True, visual=False, watch=None):
        self.robot, self.route = Robot(world, noise, visual), route
        self.s, self.cross, self.v = 0.0, 0.0, 0.0
        self.rng = np.random.default_rng([world.seed, 3])
        self.localise()
        march = []
        for k in range(50):  # march on the spot for a second, then take the parcel
            self.robot.step(command(0.0))
            if k >= 20:
                march.append(self.robot.err[0] + self.robot.rng.normal(0, 0.01, 12))
            if watch:
                watch(self, True)
        self.march = np.mean(march, 0)  # how far each joint sags below where it was told to be
        place(self.robot)

    def localise(self):
        """What the robot's external localisation reports: 1.5 cm and 1 degree of noise."""
        n, rt = self.rng.normal(0, 1, 3), self.route
        self.seen_s = self.s + 0.015 * n[0]
        self.seen_cross = self.cross + 0.015 * n[1]
        self.seen_heading = self.robot.heading() + 0.017 * n[2]

    def step(self, speed, **gait):
        r, rt = self.robot, self.route
        self.v += np.clip(speed - self.v, -0.08, 0.06)  # no jumps in the speed command
        i = rt.at(self.seen_s + 0.12 + 0.10 * self.v)
        head = wrap(rt.th[i] - self.seen_heading)
        cmd = command(self.v, **gait)
        cmd[1] = np.clip(-1.5 * self.seen_cross, -0.4, 0.4)
        cmd[2] = np.clip(self.v * rt.k[i] + 3.0 * head - 2.0 * self.seen_cross, -4, 4)
        r.step(cmd)
        self.s, self.cross = rt.locate(r.data.qpos[:2], self.s)
        self.localise()

    def follow(self, plan, **gait):
        left = self.route.length - self.seen_s
        self.step(plan[self.route.at(self.seen_s + 0.1)] if left > 0.05 else 0.0, **gait)

    def status(self):
        r = self.robot
        if r.fallen():
            return "fell"
        if r.dropped():
            return "dropped"
        if abs(self.cross) > AISLE:
            return "hit shelf"
        if self.s > self.route.length + DOCK:
            return "overran dock"
        if abs(self.s - self.route.length) < DOCK and np.linalg.norm(r.data.qvel[:2]) < 0.15 and self.v < 0.1:
            return "delivered"
        return "late" if r.t >= TIME_LIMIT else None


def place(robot):
    """Put the parcel on the tray of a standing robot and start the clock."""
    d, r = robot.data, robot.rot()
    d.qpos[-7:-4] = d.xpos[robot.trunk] + r @ np.array([robot.world.load_x, 0, TRAY_Z + 0.005 + robot.world.parcel_size[2]])
    d.qpos[-4:] = d.qpos[3:7]
    d.qvel[-6:-3] = d.qvel[:3]
    d.qvel[-3:] = 0
    robot.t = 0.0


def grip_under(world, x):
    """True grip of the floor strip at x. For labels and the reference arm, never for the controller."""
    starts = np.cumsum([0.0] + [length for length, _, _ in world.floor[:-1]])
    return world.floor[max(int(np.searchsorted(starts, x, side="right")) - 1, 0)][1]


def speed_plan(route, vmax, grip):
    """Textbook speed profile: corner at sqrt(grip / curvature), brake in time at grip / 2."""
    v = np.minimum(vmax, np.sqrt(grip / np.maximum(np.abs(route.k), 1e-6)))
    v[-1] = 0.0
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + grip * route.ds))
    return v


ICE, WET, DRY = (0.10, 0.20), (0.20, 0.45), (0.45, 1.0)


def look(mu):
    return "ice" if mu < ICE[1] else "wet" if mu < WET[1] else "concrete"


def sample_site(seed, grip=(0.10, 1.0), **change):
    """A random site: one or two floors, a slight slope, a parcel and a route."""
    rng = np.random.default_rng(seed)
    mus = [float(m) for m in np.exp(rng.uniform(*np.log(grip), 2 if rng.random() < 0.4 else 1))]
    floor = [(BAY, 0.8, "concrete"), (float(rng.uniform(1.0, 3.0)), mus[0], look(mus[0])), (12.0, mus[-1], look(mus[-1]))]
    world = World(floor=floor, slope=float(rng.uniform(-2, 2)), parcel_mass=float(rng.uniform(0.5, 4.0)),
                 parcel_size=(0.09, 0.07, float(rng.uniform(0.05, 0.12))), tray_friction=float(rng.uniform(0.2, 0.6)),
                 lip=0.01, motor=float(rng.uniform(0.85, 1.0)), seed=seed)
    for key, value in change.items():
        setattr(world, key, value)
    return world, sample_route(rng)


def time_table(plan, ds=0.01):
    """Seconds from every point of the route to the dock if the plan is followed."""
    return np.cumsum((ds / np.maximum(plan, 0.08))[::-1])[::-1]
