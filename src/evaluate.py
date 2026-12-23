"""Run one controller over a set of sites and save every outcome and command.

    python src/evaluate.py tabpfn --set dev --change rimless --new-trips 5
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import controllers as c
import fleet

warnings.filterwarnings("ignore")
SETS = {"dev": range(100000, 100096), "test": range(200000, 200280)}
CHANGES = {"none": {}, "rimless": {"lip": 0.0}}
BIG = dict(num_leaves=7, n_estimators=600, learning_rate=0.015, min_child_samples=60, reg_lambda=5)
SMALL = dict(num_leaves=7, n_estimators=150, learning_rate=0.03, min_child_samples=5)
GAITS = {"shuffle": c.SHUFFLE, "default": c.DEFAULT, "stride": c.STRIDE}


def controller(a):
    if a.arm.startswith("fixed"):
        _, gait, budget = a.arm.split(":")
        return c.Fixed(float(budget), GAITS[gait])
    if a.arm.startswith("rule"):
        _, source, fraction = a.arm.split(":")
        return c.Rule(float(fraction), told=source == "told")
    model = {"lgb": lambda: c.lightgbm(**BIG), "lgb-small": lambda: c.lightgbm(**SMALL), "tabpfn": c.tabpfn,
             "tabpfn4": lambda: c.tabpfn("v4_default")}[a.arm]()
    new = dict(new_logs=f"data/{a.change}.parquet", new_trips=a.new_trips, keep_old=not a.new_only, draw=a.draw) if a.new_trips else {}
    return c.Risk(model, a.caution, trips=a.trips, stick=a.stick, **new)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--set", choices=SETS, default="dev")
    ap.add_argument("--change", choices=CHANGES, default="none")
    ap.add_argument("--caution", type=float, default=1.0)
    ap.add_argument("--trips", type=int)
    ap.add_argument("--new-trips", type=int, default=0)
    ap.add_argument("--new-only", action="store_true")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--stick", type=float, default=0.0)
    ap.add_argument("--logs", default=c.LOGS)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    c.LOGS = a.logs
    name = f"{a.arm.replace(':', '-')}_{a.change}_c{a.caution:g}" + (f"_s{a.stick:g}" if a.stick else "") + (f"_{Path(a.logs).stem}" if a.logs != "data/logs.parquet" else "") + (f"_t{a.trips}" if a.trips else "") + \
        (f"_n{a.new_trips}{'only' if a.new_only else ''}d{a.draw}" if a.new_trips else "")
    out = Path("results") / a.set / name
    if (out / "trips.parquet").exists():
        raise SystemExit(f"{name}: already done")
    t = time.time()
    trips, log = fleet.run_fleet(list(SETS[a.set]), controller(a), c.BUDGETS, a.workers, **CHANGES[a.change])
    out.mkdir(parents=True, exist_ok=True)
    trips.to_parquet(out / "trips.parquet")
    log.to_parquet(out / "log.parquet")
    (out / "run.json").write_text(json.dumps(vars(a) | {"wall_seconds": round(time.time() - t, 1)}, indent=1))
    ok = trips.end == "delivered"
    print(f"{name:40s} {ok.sum():3d}/{len(ok)}  {trips.time[ok].mean():4.1f} s  {c.parcels_per_hour(trips):4.0f}/h  {trips.end.value_counts().to_dict()}", flush=True)
