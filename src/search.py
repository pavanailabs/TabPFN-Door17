"""Ways for an injured robot to choose its next gait, all with the same candidates, robots and trips.

Every method sees only what a robot could write down: the gait it used, how far it got, whether the
parcel arrived. `fleet` is the same kind of log from other robots with other injuries.
"""
import json
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import course
from limp import GAIT, JOINT, KNOBS, injury, march, trial

warnings.filterwarnings("ignore")
LO, HI = np.array(list(KNOBS.values())).T


def unit(pool):
    return (pool[GAIT].to_numpy() - LO) / (HI - LO)


def score(arrived, done):
    return 0.5 * np.asarray(arrived) + 0.5 * np.asarray(done)


class Usual:
    def pick(self, mine):
        return 0


class Robust:
    """The one gait that did best on the other robots, never changed."""

    def __init__(self, fleet_mean):
        self.g = int(np.argmax(fleet_mean))

    def pick(self, mine):
        return self.g


class RandomSearch:
    """Try random gaits, but repeat the best one as soon as something arrived."""

    def __init__(self, n, seed):
        self.order = np.random.default_rng(seed).permutation(n)

    def pick(self, mine):
        for g, arrived, _ in reversed(mine):
            if arrived:
                return g
        return int(self.order[len(mine)])


class FleetOrder:
    """Go down the list of the fleet's best gaits, staying with one while it works."""

    def __init__(self, fleet_mean):
        self.order = np.argsort(-fleet_mean, kind="stable")

    def pick(self, mine):
        if mine and mine[-1][1]:
            return mine[-1][0]
        tried = {g for g, _, _ in mine}
        return int(next(g for g in self.order if g not in tried))


class GaussianProcess:
    """Bayesian optimisation: a Matern GP on the gap to the fleet's average, next gait by upper confidence bound."""

    def __init__(self, X, prior, length=0.4, noise=0.25, spread=0.35, explore=0.5):
        self.prior, self.noise, self.explore = prior, noise, explore
        d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)) / length
        self.K = spread**2 * (1 + np.sqrt(5) * d + 5 * d**2 / 3) * np.exp(-np.sqrt(5) * d)

    def pick(self, mine):
        if not mine:
            return int(np.argmax(self.prior))
        g = np.array([m[0] for m in mine])
        y = np.array([score(m[1], m[2]) for m in mine]) - self.prior[g]
        A = np.linalg.solve(self.K[np.ix_(g, g)] + self.noise**2 * np.eye(len(g)), np.c_[y, self.K[g]])
        mean = self.prior + self.K[:, g] @ A[:, 0]
        var = np.maximum(np.diag(self.K) - np.einsum("ij,ji->i", self.K[:, g], A[:, 1:]), 1e-9)
        return int(np.argmax(mean + self.explore * np.sqrt(var)))


SAG = [f"sag_{j}" for j in JOINT]


class Table:
    """One table of past trips: how the joints sagged, the gait, the route, how it went.

    memory: what a robot does with its own trips so far. "none" ignores them, "rows" adds them to the
    table, "gap" corrects the table's guess near gaits it has tried by how far off the guess was.
    """

    def __init__(self, make_model, log, pool, memory="none", feel=True, explore=0.0):
        self.cols = GAIT + (SAG if feel else []) + ["route_m", "bends"]
        self.make_model, self.pool, self.memory, self.explore = make_model, pool[GAIT], memory, explore
        self.log = log[self.cols].assign(y=score(log.arrived, log.done))
        self.model = self._fit(self.log)
        self.guess = {}
        d = np.sqrt(((unit(pool)[:, None] - unit(pool)[None]) ** 2).sum(-1)) / 0.4
        self.K = 0.25**2 * (1 + np.sqrt(5) * d + 5 * d**2 / 3) * np.exp(-np.sqrt(5) * d)

    def _fit(self, table):
        model = self.make_model()
        model.fit(table[self.cols], table.y.to_numpy())
        return model

    def pick_all(self, past, now):
        """past[robot]: its own trips. now[robot]: today's route and how the joints sag today."""
        n, robots = len(self.pool), list(now)
        if self.memory == "rows" and any(past.values()):
            own = pd.DataFrame([t for r in robots for t in past[r]])
            self.model = self._fit(pd.concat([self.log, own[self.cols].assign(y=score(own.arrived, own.done))], ignore_index=True))
        X = pd.DataFrame([now[r] for r in robots]).loc[np.repeat(np.arange(len(robots)), n)].reset_index(drop=True)
        X[GAIT] = np.tile(self.pool.to_numpy(), (len(robots), 1))
        guess = np.concatenate([np.asarray(self.model.predict(X[self.cols].iloc[i:i + 6144])) for i in range(0, len(X), 6144)])
        picks = {}
        for r, q in zip(robots, guess.reshape(-1, n)):
            if self.memory == "gap" and past[r]:
                g = np.array([t["gait"] for t in past[r]])
                off = np.array([score(t["arrived"], t["done"]) - t["guess"] for t in past[r]])
                q = q + self.K[:, g] @ np.linalg.solve(self.K[np.ix_(g, g)] + 0.35**2 * np.eye(len(g)), off)
            picks[r] = int(q.argmax())
        self.guess = {r: float(q[picks[r]]) for r, q in zip(robots, guess.reshape(-1, n))}
        self.scores = dict(zip(robots, guess.reshape(-1, n)))
        return picks


class LegLookup:
    """What an engineer would write: name the weak leg from the march, then use the gait that suits that leg.

    The marches used to learn the four signatures come with the weak leg's name, which no other method is given.
    """

    def __init__(self, marches, gait_for=None, log=None, pool=None):
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.name = make_pipeline(StandardScaler(), KNeighborsClassifier(7)).fit(marches[SAG], marches.robot.map(lambda r: injury(r)[0]))
        self.guess = {}
        if gait_for is None:  # smooth the logged trips of robots with the same weak leg over the gaits
            legs, tried, y = self.name.predict(log[SAG]), unit(log), score(log.arrived, log.done)
            d = ((unit(pool)[:, None] - tried[None]) ** 2).sum(-1)
            gait_for = {}
            for leg in np.unique(legs):
                w = np.exp(-d[:, legs == leg] / (2 * 0.25**2))
                gait_for[leg] = int(((w @ y[legs == leg] + 3 * y.mean()) / (w.sum(1) + 3)).argmax())
        self.gait_for = gait_for

    def pick_all(self, past, now):
        legs = self.name.predict(pd.DataFrame(list(now.values()))[SAG])
        self.guess = dict.fromkeys(now, np.nan)
        return {r: self.gait_for[leg] for r, leg in zip(now, legs)}


def _trial(job):
    gait, seed, weak = job
    return trial(gait, seed, weak)


def _march(job):
    return march(*job)


class Remembered:
    """Outcomes already simulated. A trip is fixed by its seed, gait and injury, so no method needs it run twice."""

    def __init__(self, path="cache/trips.sqlite"):
        Path(path).parent.mkdir(exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("create table if not exists seen (key text primary key, value text)")

    def map(self, work, jobs, executor):
        keys = [json.dumps([work.__name__, job]) for job in jobs]
        have = {k: v for k in keys for v in self.db.execute("select value from seen where key = ?", (k,)).fetchone() or ()}
        new = [(k, j) for k, j in zip(keys, jobs) if k not in have]
        for (k, _), out in zip(new, executor.map(work, [j for _, j in new], chunksize=2)):
            have[k] = json.dumps(out)
        self.db.executemany("insert or ignore into seen values (?, ?)", [(k, have[k]) for k, _ in new])
        self.db.commit()
        return [json.loads(have[k]) for k in keys]


def live(robots, method, pool, trips, executor, first_seed=8_000_000, weak=injury):
    """Every robot makes `trips` real deliveries, choosing a gait before each."""
    gaits, past, rows, seen = pool.to_dict("records"), {r: [] for r in robots}, [], Remembered()
    for k in range(trips):
        seeds = {r: first_seed + 1000 * r + k for r in robots}
        if hasattr(method, "pick_all"):
            felt = seen.map(_march, [(seeds[r], weak(r)) for r in robots], executor)
            picks = method.pick_all(past, {r: route_facts(seeds[r]) | f for r, f in zip(robots, felt)})
        else:
            picks = {r: method[r].pick([(p["gait"], p["arrived"], p["done"]) for p in past[r]]) for r in robots}
        for r, out in zip(robots, seen.map(_trial, [(gaits[picks[r]], seeds[r], weak(r)) for r in robots], executor)):
            guess = method.guess[r] if hasattr(method, "pick_all") else np.nan
            past[r].append(out | gaits[picks[r]] | {"gait": picks[r], "guess": guess})
            rows.append(dict(robot=r, trip=k, gait=picks[r], guess=guess) | out)
    return pd.DataFrame(rows)


def route_facts(seed):
    _, route = course.sample_site(seed, grip=(0.25, 1.0))
    return dict(route_m=route.length, bends=int((np.diff(route.k) != 0).sum() + 1) // 2)


def load(folder="data/sweep"):
    df = pd.concat([pd.read_parquet(p) for p in sorted(Path(folder).glob("robot*.parquet"))], ignore_index=True)
    table = {}
    for r, d in df.groupby("robot"):
        table[r] = tuple(d.pivot(index="gait", columns="trip", values=v).to_numpy() for v in ("arrived", "done"))
    return df, table
