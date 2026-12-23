"""Run many deliveries in lockstep, so one model call can decide for every robot at once."""
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

import course
from collect import VMAX, roll
from sensors import Sensors

DECIDE = 0.5  # s between decisions


def _worker(pipe, seeds):
    trips = {}
    for seed in seeds:
        trip = course.Delivery(course.sample_world(np.random.default_rng(seed), seed), course.s_route())
        sensors = Sensors(trip)
        for _ in range(25):
            trip.step(0.0)
            sensors.tick()
        trips[seed] = trip, sensors
    pipe.send({s: t[1].row() for s, t in trips.items()})
    while (actions := pipe.recv()) is not None:
        out = {}
        for seed, action in actions.items():
            trip, sensors = trips[seed]
            end, _, _ = roll(trip, sensors, action, DECIDE)
            out[seed] = (end, trip.robot.t, sensors.row())
        pipe.send(out)


def run_fleet(seeds, decide, workers=None):
    """decide(list of sensor rows) -> list of actions. Returns one result per site."""
    workers = min(workers or max(1, (os.cpu_count() or 4) - 4), len(seeds))
    ctx, links = mp.get_context("spawn"), []
    for i in range(workers):
        here, there = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(there, seeds[i::workers]), daemon=True)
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
                    done[s] = dict(site=s, end=end, time=t)
                    del live[s]
                else:
                    live[s] = row
    for here, p in links:
        here.send(None)
        p.join()
    return pd.DataFrame(done.values()).sort_values("site"), pd.DataFrame(log)


def planned_progress(route, s, v, budget, seconds=2.0):
    """Metres a robot would cover in the next few seconds if it follows its plan."""
    plan, s0 = course.speed_plan(route, VMAX, budget), s
    for _ in range(int(seconds / 0.02)):
        v += np.clip(plan[route.at(s + 0.1)] - v, -0.08, 0.06)
        s += v * 0.02
    return min(s, route.length) - s0
