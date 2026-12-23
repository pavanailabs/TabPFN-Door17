"""The delivery route: leave the loading bay, take two corners between the shelves, stop at the dock."""
import numpy as np

from sim import TRAY_Z, Robot, World, command

BAY = 1.0  # m of concrete before the unknown floor starts
AISLE = 0.45  # m either side of the centre line before the robot hits a shelf
DOCK = 0.45  # m either side of the dock mark that counts as arrived
TIME_LIMIT = 25.0  # s after loading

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


def s_route(radius=0.7):
    return Route([(3.5, 0), corner(radius, 90), (2.0, 0), corner(radius, -90), (3.0, 0)])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Delivery:
    """One trip. The caller sets speed and gait; steering is the same for everyone."""

    def __init__(self, world, route, noise=True):
        self.robot, self.route = Robot(world, noise), route
        self.s, self.cross, self.v = 0.0, 0.0, 0.0
        for _ in range(50):
            self.robot.step(command(0.0))
        place(self.robot)

    def step(self, speed, **gait):
        r, rt = self.robot, self.route
        self.v += np.clip(speed - self.v, -0.08, 0.06)  # no jumps in the speed command
        i = rt.at(self.s + 0.12 + 0.10 * self.v)
        head = wrap(rt.th[i] - r.heading())
        cmd = command(self.v, **gait)
        cmd[1] = np.clip(-1.5 * self.cross, -0.4, 0.4)
        cmd[2] = np.clip(self.v * rt.k[i] + 3.0 * head - 2.0 * self.cross, -4, 4)
        r.step(cmd)
        self.s, self.cross = rt.locate(r.data.qpos[:2], self.s)

    def follow(self, plan, **gait):
        left = self.route.length - self.s
        self.step(plan[self.route.at(self.s + 0.1)] if left > 0.05 else 0.0, **gait)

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
    d.qpos[-7:-4] = d.xpos[robot.trunk] + r @ np.array([0, 0, TRAY_Z + 0.005 + robot.world.parcel_size[2]])
    d.qpos[-4:] = d.qpos[3:7]
    d.qvel[-6:-3] = d.qvel[:3]
    d.qvel[-3:] = 0
    robot.t = 0.0


def speed_plan(route, vmax, grip):
    """Textbook speed profile: corner at sqrt(grip / curvature), brake in time at grip / 2."""
    v = np.minimum(vmax, np.sqrt(grip / np.maximum(np.abs(route.k), 1e-6)))
    v[-1] = 0.0
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + grip * route.ds))
    return v


def planned_trip(world, route, vmax, grip, **gait):
    trip = Delivery(world, route)
    while (end := trip.status()) is None:
        trip.follow(speed_plan(route, vmax, grip), **gait)
    return end, trip.robot.t, trip.s


ICE, WET, DRY = (0.10, 0.20), (0.20, 0.45), (0.45, 1.0)


def look(mu):
    return "ice" if mu < ICE[1] else "wet" if mu < WET[1] else "concrete"


def sample_world(rng, seed=0, grip=(0.10, 1.0)):
    """A random site: one or two floors, a slight slope, and a parcel."""
    mus = [float(m) for m in np.exp(rng.uniform(*np.log(grip), 2 if rng.random() < 0.4 else 1))]
    floor = [(BAY, 0.8, "concrete"), (float(rng.uniform(1.0, 3.0)), mus[0], look(mus[0])), (12.0, mus[-1], look(mus[-1]))]
    return World(floor=floor, slope=float(rng.uniform(-2, 2)), parcel_mass=float(rng.uniform(0.5, 4.0)),
                 parcel_size=(0.09, 0.07, float(rng.uniform(0.05, 0.12))), tray_friction=float(rng.uniform(0.2, 0.6)),
                 lip=0.01, motor=float(rng.uniform(0.85, 1.0)), seed=seed)
