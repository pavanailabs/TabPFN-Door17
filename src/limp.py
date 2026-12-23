"""A robot with one weak leg, one gait per trip, one row per trip.

Nobody tells the robot which leg is weak or how weak. It picks a gait, tries a delivery, and what
happened becomes a row in its table.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

import course
from sim import LEGS

VMAX, LIMIT = 2.2, 30.0
KNOBS = {"budget": (0.2, 1.2), "freq": (2.0, 4.0), "height": (-0.15, 0.10), "swing": (0.03, 0.15),
         "width": (0.12, 0.42), "pitch": (-0.30, 0.30), "length": (0.35, 0.45)}  # inside the policy's training ranges
GAIT = list(KNOBS)
USUAL = dict(budget=0.42, freq=3.9, height=-0.01, swing=0.03, width=0.19, pitch=0.0, length=0.40)  # tuned on healthy robots
STRENGTH = {"FL": (0.62, 0.85), "FR": (0.62, 0.85), "RL": (0.54, 0.75), "RR": (0.54, 0.75)}
JOINT = [f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf")]


def gait_pool(n=127, seed=1):
    u = qmc.Sobol(len(KNOBS), seed=seed).random(128)[:n]
    lo, hi = np.array(list(KNOBS.values())).T
    x = lo + u * (hi - lo)
    x[:, 0] = lo[0] * (hi[0] / lo[0]) ** u[:, 0]
    return pd.concat([pd.DataFrame([USUAL]), pd.DataFrame(x, columns=GAIT)], ignore_index=True)


def injury(robot):
    """Leg and remaining strength of robot number `robot`."""
    rng = np.random.default_rng(robot + 5_000_000)
    leg = str(rng.choice(LEGS))
    return leg, round(float(rng.uniform(*STRENGTH[leg])), 3)


def trial(gait, seed, weak_leg=()):
    """One delivery on a random route and floor. Returns what the robot itself can write down."""
    world, route = course.sample_site(seed, grip=(0.25, 1.0), weak_leg=weak_leg)
    trip = course.Delivery(world, route)
    plan = course.speed_plan(route, VMAX, gait["budget"])
    rest = {k: gait[k] for k in GAIT if k != "budget"}
    while (end := trip.status()) is None and trip.robot.t < LIMIT:
        trip.follow(plan, **rest)
    out = dict(arrived=int(end == "delivered"), done=float(np.clip(trip.s / route.length, 0, 1)), time=trip.robot.t,
               end=end or "late", route_m=route.length, bends=int((np.diff(route.k) != 0).sum() + 1) // 2)
    return out | dict(zip([f"sag_{j}" for j in JOINT], trip.march))


def march(seed, weak_leg=()):
    """What the robot feels in one second of marching on the spot, before it is given the parcel."""
    world, route = course.sample_site(seed, grip=(0.25, 1.0), weak_leg=weak_leg)
    return dict(zip([f"sag_{j}" for j in JOINT], course.Delivery(world, route).march))


def _cell(job):
    robot, g, k, gait = job
    weak = injury(robot) if robot >= 0 else ()
    return dict(robot=robot, gait=g, trip=k) | trial(gait, 7_000_000 + 1000 * (robot + 1) + k, weak)


def sweep(robots, trips, out, workers):
    """Every gait on every robot: an outcome table to replay search methods against."""
    pool_ = gait_pool().to_dict("records")
    Path(out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for r in robots:
            path = Path(out) / f"robot{r}.parquet"
            if path.exists():
                continue
            jobs = [(r, g, k, gait) for g, gait in enumerate(pool_) for k in range(trips)]
            df = pd.DataFrame(ex.map(_cell, jobs, chunksize=8))
            df.to_parquet(path)
            m = df.groupby("gait").arrived.mean()
            print(f"robot {r} {injury(r) if r >= 0 else 'healthy'}: usual gait {m[0]:.2f}, mean {m.mean():.2f}, best {m.max():.2f}", flush=True)


def _logged(job):
    robot, k = job
    rng = np.random.default_rng([robot, k, 1])  # its own stream: the site is drawn from the trip's seed
    u = {n: float(rng.uniform(*r)) for n, r in KNOBS.items()}
    u["budget"] = float(np.exp(rng.uniform(*np.log(KNOBS["budget"]))))
    return dict(robot=robot, trip=k) | u | trial(u, 9_000_000 + 100 * robot + k, injury(robot))


def fleet_log(robots, trips, out, workers):
    """Past trips of other robots, each with its own unrecorded injury, walking with random gaits."""
    with ProcessPoolExecutor(workers) as ex:
        df = pd.DataFrame(ex.map(_logged, [(r, k) for r in robots for k in range(trips)], chunksize=8))
    df.to_parquet(out)
    print(f"{len(df)} trips by {df.robot.nunique()} robots, {df.arrived.mean():.0%} arrived")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, nargs=2, default=(0, 24))
    ap.add_argument("--trips", type=int, default=6)
    ap.add_argument("--out", default="data/sweep")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--log", action="store_true", help="log random gaits instead of sweeping the pool")
    a = ap.parse_args()
    (fleet_log if a.log else sweep)(range(*a.robots), a.trips, a.out, a.workers)
