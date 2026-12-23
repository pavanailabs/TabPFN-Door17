"""Injured robots look for a gait that delivers. One method at a time, same robots, same trips.

    python src/compare.py tabpfn --set dev
"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import limp
import search

warnings.filterwarnings("ignore")
SETS = {"dev": range(200, 296), "test": range(3000, 3200)}  # robots 0-23 are the sweep, 1000-2199 the fleet
FLEET = "data/fleet_*.parquet"


class Hosted:
    """TabPFN on the Prior Labs API. The fleet's table is sent once and kept there."""

    def __init__(self, version):
        import tabpfn_client
        from tabpfn_client import TabPFNRegressor
        tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
        self.model = TabPFNRegressor(model_path=version, fit_mode="fit_with_cache")
        self.seconds = []

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        for wait in (5, 20, 40, 60, None):
            try:
                t = time.time()
                p = self.model.predict(X)
                self.seconds.append(time.time() - t)
                return p
            except RuntimeError as e:
                if "429" not in str(e) or wait is None:
                    raise
                time.sleep(wait)


def tuned_lightgbm(log):
    """The settings that rank gaits best for robots left out of the log."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    X, y = log[limp.GAIT + search.SAG + ["route_m", "bends"]], search.score(log.arrived, log.done)

    def make(leaves, trees, least):
        return lgb.LGBMRegressor(n_estimators=trees, learning_rate=0.02, num_leaves=leaves, min_child_samples=least, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.6, verbose=-1, n_jobs=4)

    def auc(setting):
        guess = np.zeros(len(X))
        for tr, va in GroupKFold(4).split(X, groups=log.robot):
            guess[va] = make(*setting).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
        return roc_auc_score(log.arrived, guess)

    best = max([(lv, n, m) for lv in (4, 7, 15, 31) for n in (300, 800, 1500) for m in (20, 60)], key=auc)
    print("LightGBM leaves, trees, smallest leaf:", best, flush=True)
    return lambda: make(*best)


def methods(name, robots, pool, log_robots=None):
    base, *options = name.split("-")  # e.g. tabpfn, fast-rows, lgb-numb
    if base in ("tabpfn", "fast", "lgb"):
        log = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(FLEET))], ignore_index=True)
        log = log[log.robot.isin(log.robot.unique()[:log_robots])]
        make = tuned_lightgbm(log) if base == "lgb" else lambda: Hosted({"tabpfn": "v4_default", "fast": "v3.5-fast_default"}[base])
        memory = next((o for o in options if o in ("rows", "gap")), "none")
        return search.Table(make, log, pool, memory, feel="numb" not in options)
    df, _ = search.load()
    df["score"] = search.score(df.arrived, df.done)
    out = {}
    for r in robots:  # the sweep's averages, never including the robot itself
        mean = df[df.robot != r].groupby("gait").score.mean().sort_index().to_numpy()
        out[r] = {"usual": lambda: search.Usual(), "robust": lambda: search.Robust(mean), "random": lambda: search.RandomSearch(len(pool), r),
                  "list": lambda: search.FleetOrder(mean), "gp": lambda: search.GaussianProcess(search.unit(pool), mean),
                  "cold": lambda: search.GaussianProcess(search.unit(pool), np.full(len(pool), df.score.mean()))}[base]()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--set", choices=SETS, default="dev")
    ap.add_argument("--trips", type=int, default=10)
    ap.add_argument("--log-robots", type=int)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    name = a.method + (f"_log{a.log_robots}" if a.log_robots else "")
    out = Path("results/limp") / a.set / f"{name}.parquet"
    if out.exists():
        raise SystemExit(f"{name}: already done")
    robots, pool, t = list(SETS[a.set]), limp.gait_pool(), time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        df = search.live(robots, methods(a.method, robots, pool, a.log_robots), pool, a.trips, ex)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    by = df.groupby("trip").arrived.mean()
    print(f"{name:18s} delivered {df.arrived.mean():.2f}  by trip {' '.join(f'{v:.2f}' for v in by)}  last 5 {by[-5:].mean():.2f}  ({time.time() - t:.0f}s)", flush=True)
