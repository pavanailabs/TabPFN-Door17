"""Log trips with randomly chosen commands: the workshop's laptop full of sensor logs.

Every row is one command held for up to HOLD seconds: what the robot felt just before,
what it was told to do, and what happened next. Commands are drawn without looking at the
sensors, so the table shows what each command does on each floor and not what a driver preferred.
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

HOLD = 2.0  # s
VMAX = 2.2
ACTIONS = ["budget", *course.KNOBS]


def sample_action(rng):
    return dict(budget=float(np.exp(rng.uniform(np.log(0.2), np.log(4.0)))), **{k: float(rng.uniform(*r)) for k, r in course.KNOBS.items()})


def roll(trip, sensors, action, seconds=HOLD):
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
    while end is None:
        if rng.random() < 0.5:  # so the sensor window sometimes spans a change of command, as it does live
            end, _, _ = roll(trip, sensors, sample_action(rng), 0.5)
            if end:
                break
        sensed, action = sensors.row(), sample_action(rng)
        x = trip.robot.data.qpos[0]
        mu = [m for start, m in zip(np.cumsum([0] + [f[0] for f in world.floor[:-1]]), [f[1] for f in world.floor]) if x >= start or start == 0][-1]
        end, gain, took = roll(trip, sensors, action)
        rows.append(dict(trip=seed, **sensed, **action, progress=gain, took=took, end=end or "going", true_grip=mu))
    return rows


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
    df["lost"] = df.end.isin(["fell", "dropped", "hit shelf", "overran dock"]).astype(int)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_parquet(a.out)
    print(f"{len(df)} rows from {a.trips} trips; lost in {df.lost.mean():.1%} of rows;", df.end.value_counts().to_dict())
