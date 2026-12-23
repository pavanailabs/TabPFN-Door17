"""Film the trips shown in the README and the video. Which trips is fixed by a rule, not by looking.

For each leg: the lowest-numbered test robot with that leg weak whose first trip fails with the usual gait
and arrives with TabPFN-4's (first test log). Then the lowest-numbered robot TabPFN-4 fails with on its first trip.
"""
from pathlib import Path

import pandas as pd

import limp
from demo import FIRST_SEED, side_by_side
from film import film


def first_trips():
    ours, usual = (pd.read_parquet(f"results/limp/test/{m}.parquet").query("trip == 0").set_index("robot") for m in ("tabpfn_log100_part2", "usual"))
    d = pd.DataFrame(dict(gait=ours.gait, ours=ours.arrived, usual=usual.arrived)).sort_index()
    d["leg"] = [limp.injury(r)[0] for r in d.index]
    return d


if __name__ == "__main__":
    d, gaits = first_trips(), limp.gait_pool().to_dict("records")
    show = {leg: d[(d.leg == leg) & (d.ours == 1) & (d.usual == 0)].index[0] for leg in limp.LEGS} | {"missed": d[d.ours == 0].index[0]}
    print("first trips, usual gait (rows) against TabPFN-4 (columns), 1 = delivered:\n", pd.crosstab(d.usual, d.ours).to_string())
    folder = Path("results/clips")
    folder.mkdir(parents=True, exist_ok=True)
    for name, r in show.items():
        weak, clips = limp.injury(r), []
        for g, tag, title in ((0, "usual", "Usual gait"), (int(d.gait[r]), "tabpfn", f"TabPFN-4's pick: gait {int(d.gait[r])}")):
            path = str(folder / f"{name}-{tag}.mp4")
            clips.append((path, title, *film(FIRST_SEED + 1000 * r, weak, gaits[g], path)))
        side_by_side(clips, str(folder / f"{name}.mp4"))
        print(name, "robot", r, weak, *(f"| {title}: {end} at {t:.1f} s" for _, title, end, t in clips), flush=True)
