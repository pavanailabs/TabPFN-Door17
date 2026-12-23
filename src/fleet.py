"""Run many deliveries in lockstep, so one model call can decide for every robot at once."""
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

import course
from collect import VMAX, roll
from sensors import Sensors

DECIDE = 0.5  # s between decisions


def _worker(pipe, seeds, budgets, change):
    trips = {}

    def look(trip, sensors, plans):
        x, floor = trip.robot.data.qpos[0], trip.robot.world.floor
        under = [f[1] for f, start in zip(floor, np.cumsum([-99] + [f[0] for f in floor[:-1]]) + np.r_[0, [99] * (len(floor) - 1)]) if x >= start][-1]
        return sensors.row() | {"gain": planned_gain(trip, plans), "_true_grip": under}  # the last is for the reference arm only

    for seed in seeds:
        world, route = course.sample_site(seed, **change)
        trip = course.Delivery(world, route)
        sensors = Sensors(trip)
        for _ in range(25):
            trip.step(0.0)
            sensors.tick()
        trips[seed] = trip, sensors, np.array([course.speed_plan(route, VMAX, b) for b in budgets])
    pipe.send({s: look(*t) for s, t in trips.items()})
    while (actions := pipe.recv()) is not None:
        out = {}
        for seed, action in actions.items():
            trip, sensors, plans = trips[seed]
            end, _, _ = roll(trip, sensors, action, DECIDE)
            out[seed] = (end, trip.robot.t, look(trip, sensors, plans))
        pipe.send(out)


def run_fleet(seeds, decide, budgets, workers=None, **change):
    """decide(list of sensor rows) -> list of actions. Returns one result per site."""
    workers = min(workers or max(1, (os.cpu_count() or 4) - 4), len(seeds))
    ctx, links = mp.get_context("spawn"), []
    for i in range(workers):
        here, there = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(there, seeds[i::workers], budgets, change), daemon=True)
        p.start()
        links.append((here, p))
    live = {}
    for here, _ in links:
        live |= here.recv()
    done, log = {}, []
    while live:
        order = list(live)
        actions = dict(zip(order, decide([live[s] for s in order])))
        busy = []
        for i, (here, _) in enumerate(links):
            mine = {s: actions[s] for s in seeds[i::workers] if s in actions}
            if mine:
                here.send(mine)
                busy.append(here)
        for here in busy:
            for s, (end, t, row) in here.recv().items():
                log.append(dict(site=s, t=t, **actions[s], v=row["v_now"], slip=row["slip"]))
                if end:
                    done[s] = dict(site=s, end=end, time=t, left=row["to_dock"])
                    del live[s]
                else:
                    live[s] = row
    for here, p in links:
        here.send(None)
        p.join()
    return pd.DataFrame(done.values()).sort_values("site"), pd.DataFrame(log)


def planned_gain(trip, plans, seconds=2.0):
    """Metres the robot would cover in the next two seconds under each speed plan."""
    rt, n = trip.route, len(plans)
    s, v = np.full(n, trip.seen_s), np.full(n, trip.v)
    for _ in range(int(seconds / 0.04)):
        i = np.clip(((s + 0.1) / rt.ds).astype(int), 0, len(rt.k) - 1)
        v += np.clip(plans[np.arange(n), i] - v, -0.16, 0.12)
        s += v * 0.04
    return np.minimum(s, rt.length) - trip.seen_s
