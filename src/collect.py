"""Log trips with randomly chosen commands: the workshop's laptop full of sensor logs.

Each trip wanders for a moment under random commands, then holds one random command all the way to
the dock. A row is what the robot felt, the command it was holding, and whether the parcel arrived.
Commands are drawn without looking at the sensors, so the table shows what each command does on each
floor and not what a driver preferred.
"""
import argparse
import functools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import course
from sensors import Sensors

EVERY = 1.5  # s between rows while a command is held
VMAX = 2.2
ACTIONS = ["budget", *course.KNOBS]


def sample_action(rng):
    return dict(budget=float(np.exp(rng.uniform(np.log(0.15), np.log(3.0)))), **{k: float(rng.uniform(*r)) for k, r in course.KNOBS.items()})


def roll(trip, sensors, action, seconds):
    """Hold one command. Returns how it ended (None if still going) and the progress in metres."""
    gait = {k: action[k] for k in course.KNOBS}
    plan = course.speed_plan(trip.route, VMAX, action["budget"])
    s0, t0 = trip.s, trip.robot.t
    while (end := trip.status()) is None and trip.robot.t - t0 < seconds - 1e-9:
        trip.follow(plan, **gait)
        sensors.tick()
    return end, trip.s - s0, trip.robot.t - t0


def random_trip(seed, change=None):
    rng = np.random.default_rng(seed + 10_000_000)
    world, route = course.sample_site(seed, **(change or {}))
    trip = course.Delivery(world, route)
    sensors = Sensors(trip)
    for _ in range(25):  # half a second of standing still, so the first window is not empty
        trip.step(0.0)
        sensors.tick()
    rows, end = [], None
    for _ in range(rng.integers(0, 4)):
        if end is None:
            end, _, _ = roll(trip, sensors, sample_action(rng), float(rng.uniform(0.5, 2.0)))
    action = sample_action(rng)
    while end is None:
        x = trip.robot.data.qpos[0]
        rows.append(dict(trip=seed, **sensors.row(), **action, t=trip.robot.t, true_grip=course.grip_under(world, x)))
        end, _, _ = roll(trip, sensors, action, EVERY)
    return [r | dict(end=end, seconds_left=trip.robot.t - r["t"]) for r in rows]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=int, default=1500)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--out", default="data/logs.parquet")
    ap.add_argument("--change", type=json.loads, default={}, help='override the site, e.g. {"lip": 0} for a tray without a rim')
    a = ap.parse_args()
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 4)) as pool:
        rows = [r for t in pool.map(functools.partial(random_trip, change=a.change), range(a.first_seed, a.first_seed + a.trips), chunksize=8) for r in t]
    df = pd.DataFrame(rows)
    df["lost"] = (df.end != "delivered").astype(int)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_parquet(a.out)
    print(f"{len(df)} rows from {a.trips} trips; lost in {df.lost.mean():.1%} of rows;", df.end.value_counts().to_dict())
