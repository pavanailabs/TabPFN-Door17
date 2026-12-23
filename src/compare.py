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


def rivals(kind):
    """Settings to try for each rival; the one that ranks gaits best for robots left out of the log is used."""
    if kind == "lgb":
        import lightgbm as lgb
        return [lambda lv=lv, n=n, m=m: lgb.LGBMRegressor(n_estimators=n, learning_rate=0.02, num_leaves=lv, min_child_samples=m, subsample=0.8,
                                                          subsample_freq=1, colsample_bytree=0.6, verbose=-1, n_jobs=4)
                for lv in (4, 7, 15, 31) for n in (300, 800, 1500) for m in (20, 60)]
    if kind == "forest":
        from sklearn.ensemble import ExtraTreesRegressor
        return [lambda m=m, f=f: ExtraTreesRegressor(400, min_samples_leaf=m, max_features=f, n_jobs=4, random_state=0)
                for m in (2, 5, 15) for f in (0.4, 0.8)]
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "kriging":  # a Gaussian process over gait, joint sag and route
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern
        return [lambda l=l, a=a: make_pipeline(StandardScaler(), GaussianProcessRegressor(Matern(l, nu=2.5), alpha=a, optimizer=None, normalize_y=True))
                for l in (2.0, 3.5, 6.0, 10.0, 20.0) for a in (0.25, 0.5, 1.0, 2.0)]
    from sklearn.neural_network import MLPRegressor
    return [lambda h=h, a=a: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=h, alpha=a, early_stopping=True, random_state=0, max_iter=300))
            for h in ((32,), (64, 64), (128, 128)) for a in (0.01, 1.0, 10.0)]


def tuned(kind, log):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    X, y, options, folds = log[limp.GAIT + search.SAG + ["route_m", "bends"]], search.score(log.arrived, log.done), rivals(kind), 4
    rows = np.arange(len(X)) if kind != "kriging" else np.flatnonzero(log.robot.isin(log.robot.unique()[:500]))  # its cost grows with the cube

    def auc(make):
        guess = np.zeros(len(X))
        for tr, va in GroupKFold(folds).split(rows, groups=log.robot.iloc[rows]):
            guess[rows[va]] = make().fit(X.iloc[rows[tr]], y[rows[tr]]).predict(X.iloc[rows[va]])
        return roc_auc_score(log.arrived.iloc[rows], guess[rows])

    marks = [auc(make) for make in options]
    print(f"{kind}: setting {int(np.argmax(marks))} of {len(marks)}, AUC {max(marks):.3f} on robots left out", flush=True)
    return options[int(np.argmax(marks))]


def read_log(robots=None, part=0):
    """The fleet's past trips, or those of `robots` robots; each part is a different set of robots."""
    log = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(FLEET))], ignore_index=True)
    ids = np.sort(log.robot.unique())
    return log[log.robot.isin(ids[part * robots:(part + 1) * robots])].reset_index(drop=True) if robots else log


def methods(name, robots, pool, log_robots=None, part=0):
    base, *options = name.split("-")  # e.g. tabpfn, fast-rows, lgb-numb, leg-sweep
    if base in ("tabpfn", "fast", "lgb", "forest", "kriging", "mlp"):
        log = read_log(log_robots, part)
        hosted = {"tabpfn": "v4_default", "fast": "v3.5-fast_default"}.get(base)
        make = (lambda: Hosted(hosted)) if hosted else tuned(base, log)
        memory = next((o for o in options if o in ("rows", "gap")), "none")
        return search.Table(make, log, pool, memory, feel="numb" not in options)
    df, _ = search.load()
    df["score"] = search.score(df.arrived, df.done)
    if base == "leg":
        marches = df[df.gait == 0].reset_index(drop=True)  # one march per robot and trip
        if "sweep" in options:
            best = df.assign(leg=df.robot.map(lambda r: limp.injury(r)[0])).groupby(["leg", "gait"]).score.mean().unstack()
            return search.LegLookup(marches, {leg: int(best.loc[leg].idxmax()) for leg in best.index})
        return search.LegLookup(marches, log=read_log(log_robots, part), pool=pool)
    out = {}
    for r in robots:  # the sweep's averages, never including the robot itself
        mean = df[df.robot != r].groupby("gait").score.mean().sort_index().to_numpy()
        out[r] = {"usual": lambda: search.Usual(), "healthy": lambda: search.Usual(), "robust": lambda: search.Robust(mean), "random": lambda: search.RandomSearch(len(pool), r),
                  "list": lambda: search.FleetOrder(mean), "gp": lambda: search.GaussianProcess(search.unit(pool), mean),
                  "cold": lambda: search.GaussianProcess(search.unit(pool), np.full(len(pool), df.score.mean()))}[base]()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--set", choices=SETS, default="dev")
    ap.add_argument("--trips", type=int, default=10)
    ap.add_argument("--log-robots", type=int)
    ap.add_argument("--part", type=int, default=0, help="which set of --log-robots robots")
    ap.add_argument("--out", default="results/limp", help="another folder runs everything again")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    name = a.method + (f"_log{a.log_robots}" if a.log_robots else "") + (f"_part{a.part}" if a.part else "")
    out = Path(a.out) / a.set / f"{name}.parquet"
    if out.exists():
        print(f"{name}: already done, see {out}")
        raise SystemExit(0)
    robots, pool, t = list(SETS[a.set]), limp.gait_pool(), time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        weak = (lambda r: ()) if a.method == "healthy" else limp.injury  # healthy: the usual gait on the same trips with no weak leg
        df = search.live(robots, methods(a.method, robots, pool, a.log_robots, a.part), pool, a.trips, ex, weak=weak)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    by = df.groupby("trip").arrived.mean()
    print(f"{name:18s} delivered {df.arrived.mean():.2f}  by trip {' '.join(f'{v:.2f}' for v in by)}  last 5 {by[-5:].mean():.2f}  ({time.time() - t:.0f}s)", flush=True)
