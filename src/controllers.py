"""Who sets the speed and the gait. Everyone sees the same sensor rows and picks from the same candidates."""
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

import course
from collect import ACTIONS

PENALTY = 60.0  # s of someone's time to pick up a lost parcel
NOT_FEATURES = ["trip", "t", "seconds_left", "end", "true_grip", "lost"]

SHUFFLE = dict(freq=3.9, height=-0.01, swing=0.03, width=0.19)  # quick, low, narrow steps
STRIDE = dict(freq=2.7, height=-0.07, swing=0.08, width=0.39)
DEFAULT = dict(freq=3.0, height=0.0, swing=0.08, width=0.25)


def candidates(n=60):
    u = qmc.Sobol(len(ACTIONS), seed=0).random(64)[:n]
    out = [dict(budget=float(0.15 * 20 ** a[0]), **{k: float(lo + x * (hi - lo)) for (k, (lo, hi)), x in zip(course.KNOBS.items(), a[1:])}) for a in u]
    return out + [dict(budget=b, **g) for b in (0.25, 0.35, 0.5, 0.8, 1.6) for g in (SHUFFLE, STRIDE)]


CANDIDATES = candidates()
BUDGETS = [c["budget"] for c in CANDIDATES]


LOGS = "data/logs.parquet"


def load_logs(path=None, trips=None):
    df = pd.read_parquet(path or LOGS)
    if trips:
        df = df[df.trip.isin(df.trip.unique()[:trips])]
    return df[[c for c in df if c not in NOT_FEATURES + ACTIONS] + ACTIONS], df


class Fixed:
    def __init__(self, budget, gait):
        self.action = dict(budget=budget, **gait)

    def __call__(self, rows):
        return [self.action] * len(rows)


class Rule:
    """What an engineer would write: estimate grip, corner at a fraction of it, shuffle when it is low."""

    def __init__(self, fraction, switch=0.35, told=False):
        self.fraction, self.switch, self.told = fraction, switch, told
        if not told:
            import lightgbm as lgb
            X, df = load_logs()
            self.cols = [c for c in X if c not in ACTIONS]
            self.model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20, verbose=-1, n_jobs=2)
            self.model.fit(X[self.cols], np.log(df.true_grip))

    def __call__(self, rows):
        grip = [r["_true_grip"] for r in rows] if self.told else np.exp(self.model.predict(pd.DataFrame(rows)[self.cols]))
        return [dict(budget=float(np.clip(self.fraction * 9.81 * g, 0.2, 4.0)), **(SHUFFLE if g < self.switch else DEFAULT)) for g in grip]


class Risk:
    """For every candidate: if I hold this command to the dock, how long does it take and does the parcel arrive?

    Picks the lowest expected cost in seconds, then asks again half a second later.
    """

    def __init__(self, model, caution=1.0, trips=None, drop=(), new_logs=None, new_trips=0, keep_old=True, draw=0, stick=0.0):
        X, df = load_logs(trips=trips)
        y = df.lost
        if new_logs:  # a few trips on the changed robot, marked as such
            N, dn = load_logs(new_logs)
            chosen = np.random.default_rng(draw).choice(dn.trip.unique()[:200], new_trips, replace=False)
            mine = dn.trip.isin(chosen)
            X = pd.concat([X.assign(changed=0)] * keep_old + [N[mine].assign(changed=1)], ignore_index=True)
            y = pd.concat([y] * keep_old + [dn.lost[mine]], ignore_index=True)
        self.cols = [c for c in X if c not in drop]
        model.fit(X[self.cols], y)
        self.model, self.caution, self.stick, self.last = model, caution, stick, {}
        self.commands = pd.DataFrame(CANDIDATES)
        self.risks = []

    def __call__(self, rows):
        n = len(CANDIDATES)
        X = pd.DataFrame(rows).loc[np.repeat(np.arange(len(rows)), n)].reset_index(drop=True)
        X["changed"] = 1  # only read by a model that was given new logs
        X[ACTIONS] = np.tile(self.commands[ACTIONS].to_numpy(), (len(rows), 1))
        p = self.model.predict_proba(X[self.cols])[:, 1].reshape(-1, n)
        eta = np.array([r["eta"] for r in rows])
        cost = eta + self.caution * PENALTY * p
        for i, r in enumerate(rows):  # changing gait is itself a jolt: only do it when it is worth it
            if r["site"] in self.last:
                cost[i, self.last[r["site"]]] -= self.stick
        best = cost.argmin(1)
        self.last = {r["site"]: j for r, j in zip(rows, best)}
        return [CANDIDATES[j] | {"risk": float(p[i, j])} for i, j in enumerate(best)]


class Paced:
    """The API allows 60 predictions a minute for the whole account: stay under it and wait when told to."""

    def __init__(self, model, per_minute=40):
        self.model, self.gap, self.last, self.seconds = model, 60 / per_minute, 0.0, []

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        for _ in range(8):
            time.sleep(max(0.0, self.last + self.gap - time.time()))
            self.last = time.time()
            try:
                p = self.model.predict_proba(X)
                self.seconds.append(time.time() - self.last)
                return p
            except RuntimeError as e:
                if "429" not in str(e):
                    raise
                wait = re.search(r"Retry in (\d+)", str(e))
                time.sleep(int(wait.group(1)) + 2 if wait else 20)
        raise RuntimeError("still rate limited after 8 tries")


def tabpfn(version="v3.5-fast_default"):
    import tabpfn_client
    from tabpfn_client import TabPFNClassifier
    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
    return Paced(TabPFNClassifier(model_path=version, fit_mode="fit_with_cache", n_estimators=1))


def lightgbm(**kw):
    import lightgbm as lgb
    return lgb.LGBMClassifier(**(dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4) | kw))


def parcels_per_hour(result, penalty=PENALTY):
    ok = result.end == "delivered"
    return 3600 * ok.sum() / (result.time.sum() + penalty * (~ok).sum())
