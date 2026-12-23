"""Ways for an injured robot to choose its next gait, all with the same candidates, robots and trips.

Every method sees only what a robot could write down: the gait it used, how far it got, whether the
parcel arrived. `fleet` is the same kind of log from other robots with other injuries.
"""
import warnings

import numpy as np
import pandas as pd

import course
from limp import GAIT, JOINT, KNOBS, injury, trial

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


def remember(past):
    """Everything a robot knows from its own trips so far, as one row: how its joints sagged, what it tried last, what worked best."""
    out = {"trips_so_far": len(past)}
    if not past:
        return out | dict.fromkeys([f"felt_{s}" for s in SAG] + [f"last_{g}" for g in GAIT] + [f"best_{g}" for g in GAIT] + ["last_score", "best_score"], np.nan)
    marks = [score(p["arrived"], p["done"]) for p in past]
    best, last = past[int(np.argmax(marks))], past[-1]
    out |= {f"felt_{s}": float(np.nanmean([p[s] for p in past])) for s in SAG}
    out |= {f"last_{g}": last[g] for g in GAIT} | {"last_score": float(marks[-1])}
    return out | {f"best_{g}": best[g] for g in GAIT} | {"best_score": float(max(marks))}


def lessons(log, orders=2, seed=0):
    """Turn other robots' logs into examples of: knowing this much, trying that gait, how did it go?"""
    rng, rows, y = np.random.default_rng(seed), [], []
    for _, d in log.groupby("robot"):
        trips = d.to_dict("records")
        for _ in range(orders):
            order = [trips[i] for i in rng.permutation(len(trips))]
            for k, t in enumerate(order):
                rows.append(remember(order[:k]) | {g: t[g] for g in GAIT} | {"route_m": t["route_m"], "bends": t["bends"]})
                y.append(score(t["arrived"], t["done"]))
    return pd.DataFrame(rows), np.array(y)


class Table:
    """One table for the whole fleet: every robot asks the same model about every candidate gait."""

    def __init__(self, model, log, pool, drop=()):
        X, y = lessons(log)
        self.cols = [c for c in X if not c.startswith(tuple(drop) or "\0")]
        model.fit(X[self.cols], y)
        self.model, self.pool = model, pool[GAIT]

    def pick_all(self, past, routes):
        n, robots = len(self.pool), list(past)
        known = pd.DataFrame([remember(past[r]) | routes[r] for r in robots])
        X = known.loc[np.repeat(np.arange(len(robots)), n)].reset_index(drop=True)
        X[GAIT] = np.tile(self.pool.to_numpy(), (len(robots), 1))
        guess = np.asarray(self.model.predict(X[self.cols])).reshape(-1, n)
        return {r: int(g) for r, g in zip(robots, guess.argmax(1))}


def _trial(job):
    gait, seed, weak = job
    return trial(gait, seed, weak)


def live(robots, method, pool, trips, executor, first_seed=8_000_000):
    """Every robot makes `trips` real deliveries, choosing a gait before each."""
    gaits, past, rows = pool.to_dict("records"), {r: [] for r in robots}, []
    for k in range(trips):
        seeds = {r: first_seed + 1000 * r + k for r in robots}
        if isinstance(method, Table):
            picks = method.pick_all(past, {r: route_facts(seeds[r]) for r in robots})
        else:
            picks = {r: method[r].pick([(p["gait"], p["arrived"], p["done"]) for p in past[r]]) for r in robots}
        for r, out in zip(robots, executor.map(_trial, [(gaits[picks[r]], seeds[r], injury(r)) for r in robots])):
            past[r].append(out | gaits[picks[r]] | {"gait": picks[r]})
            rows.append(dict(robot=r, trip=k, gait=picks[r]) | out)
    return pd.DataFrame(rows)


def route_facts(seed):
    _, route = course.sample_site(seed, grip=(0.25, 1.0))
    return dict(route_m=route.length, bends=int((np.diff(route.k) != 0).sum() + 1) // 2)


def load(folder="data/sweep"):
    from pathlib import Path
    df = pd.concat([pd.read_parquet(p) for p in sorted(Path(folder).glob("robot*.parquet"))], ignore_index=True)
    table = {}
    for r, d in df.groupby("robot"):
        table[r] = tuple(d.pivot(index="gait", columns="trip", values=v).to_numpy() for v in ("arrived", "done"))
    return df, table
