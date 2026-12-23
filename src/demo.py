"""One injured robot, one parcel: march, ask TabPFN-4 for a gait, deliver. Films it next to the usual gait.

    python src/demo.py --robot 3004                 # asks TabPFN-4 (needs TABPFN_TOKEN)
    python src/demo.py --robot 3004 --from-results  # uses the gait saved by the test run, no token needed
"""
import argparse
import tempfile
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import compare
import limp
import search
from film import film

FIRST_SEED = 8_000_000  # as in search.live


def ask(robot, seed, part, save=None):
    """What TabPFN-4 says after the march. Returns the chosen gait's number."""
    pool, felt = limp.gait_pool(), limp.march(seed, limp.injury(robot))
    print("joint sag felt while marching, rad:")
    for leg in limp.LEGS:
        print(f"  {leg}  " + "  ".join(f"{p} {felt[f'sag_{leg}_{p}']:+.2f}" for p in ("hip", "thigh", "calf")))
    log = compare.read_log(100, part)
    table = search.Table(lambda: compare.Hosted("v4_default"), log, pool)
    t = time.time()
    pick = table.pick_all({robot: []}, {robot: search.route_facts(seed) | felt})[robot]
    print(f"TabPFN-4 scored {len(pool)} gaits from {len(log)} past trips in {time.time() - t:.1f} s")
    print(f"  best: gait {pick}, expected score {table.guess[robot]:.2f}  " + "  ".join(f"{k} {v:.2f}" for k, v in pool.iloc[pick].items()))
    if save:
        pool.assign(expected_score=table.scores[robot]).rename_axis("gait").round(4).to_csv(save)
        pd.Series(felt).rename("rad").rename_axis("joint").round(4).to_csv(save.replace(".csv", "-march.csv"))
    return pick


def caption(frame, title, line, colour):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([0, 0, img.width, 64], fill=(25, 25, 25, 215))
    draw.text((16, 8), title, font=ImageFont.load_default(24), fill="white")
    draw.text((16, 38), line, font=ImageFont.load_default(18), fill=colour)
    return np.asarray(img)


def side_by_side(clips, out, fps=25):
    """clips: (path, title, how it ended, seconds). The shorter clip waits on its last frame."""
    frames = [[f for f in imageio.get_reader(path)] for path, *_ in clips]
    n = max(map(len, frames))
    with imageio.get_writer(out, fps=fps, quality=8, macro_block_size=4) as w:
        for i in range(n + fps):
            row = []
            for f, (_, title, end, seconds) in zip(frames, clips):
                t = i / fps - 1.0  # the first second is the march
                over = t >= seconds
                line = "marching on the spot" if t < 0 else f"{t:.1f} s" if not over else f"{end} at {seconds:.1f} s"
                colour = "#c8c8c8" if not over else "#5fd38a" if end == "delivered" else "#ff8a7a"
                row.append(caption(f[min(i, len(f) - 1)], title, line, colour))
            w.append_data(np.hstack(row))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", type=int, default=3004)
    ap.add_argument("--trip", type=int, default=0)
    ap.add_argument("--part", type=int, default=2, help="which 800-trip log")
    ap.add_argument("--from-results", action="store_true")
    ap.add_argument("--save", help="write all 128 scores and the march to CSV")
    ap.add_argument("--out", default="demo.mp4")
    a = ap.parse_args()
    seed, weak = FIRST_SEED + 1000 * a.robot + a.trip, limp.injury(a.robot)
    if a.from_results:
        d = pd.read_parquet(f"results/limp/test/tabpfn_log100_part{a.part}.parquet")
        pick = int(d[(d.robot == a.robot) & (d.trip == a.trip)].gait.iloc[0])
    else:
        pick = ask(a.robot, seed, a.part, a.save)
    gaits, clips = limp.gait_pool().to_dict("records"), []
    with tempfile.TemporaryDirectory() as tmp:
        for g, title in ((0, "Usual gait"), (pick, f"TabPFN-4's pick: gait {pick}")):
            path = str(Path(tmp) / f"{title[:3]}.mp4")
            end, seconds = film(seed, weak, gaits[g], path)
            clips.append((path, title, end, seconds))
            print(f"{title}: {end} at {seconds:.1f} s")
        side_by_side(clips, a.out)
    print(f"weak leg, which nobody told the robot: {weak[0]} at {weak[1]:.0%} strength. Film: {a.out}")
