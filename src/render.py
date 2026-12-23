"""Replay a logged delivery from its seed and commands, and film it."""
import argparse

import imageio.v2 as imageio
import mujoco
import numpy as np
import pandas as pd

import course
from collect import VMAX
from fleet import DECIDE


def replay(site, commands, on_step=None, visual=False, **change):
    """Same seed, same commands, same physics. Returns how the trip ended and when."""
    world, route = course.sample_site(site, **change)
    trip = course.Delivery(world, route, visual=visual)
    for _ in range(25):
        trip.step(0.0)
    for c in commands:
        plan, t0 = course.speed_plan(route, VMAX, c["budget"]), trip.robot.t
        gait = {k: c[k] for k in course.KNOBS}
        while (end := trip.status()) is None and trip.robot.t - t0 < DECIDE - 1e-9:
            trip.follow(plan, **gait)
            if on_step:
                on_step(trip, c)
        if end:
            break
    return end, trip.robot.t


def add_route(scene, route):
    """Aisle edges and the dock, drawn as thin boxes."""
    def box(x, y, th, size, rgba):
        if scene.ngeom < scene.maxgeom:
            m = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array(size), np.array([x, y, size[2]]), m.ravel(), np.array(rgba, np.float32))
            scene.ngeom += 1
    for i in range(0, len(route.k), 25):
        for side in (-1, 1):
            off = side * (course.AISLE + 0.12)
            box(route.x[i] - off * np.sin(route.th[i]), route.y[i] + off * np.cos(route.th[i]), route.th[i], (0.13, 0.02, 0.05), (0.85, 0.45, 0.12, 1))
    box(route.x[-1], route.y[-1], route.th[-1], (course.DOCK, course.AISLE, 0.002), (0.20, 0.65, 0.35, 1))


def film(site, commands, out, size=(960, 540), fps=25, **change):
    writer, state = imageio.get_writer(out, fps=fps, quality=8), {}

    def shoot(trip, _):
        if "renderer" not in state:
            state["renderer"] = mujoco.Renderer(trip.robot.model, size[1], size[0])
            state["camera"] = cam = mujoco.MjvCamera()
            cam.distance, cam.elevation, cam.azimuth = 2.6, -24, 120
            cam.lookat[:] = trip.robot.data.xpos[trip.robot.trunk]
            state["n"] = 0
        state["n"] += 1
        if state["n"] % int(50 / fps):
            return
        cam = state["camera"]
        cam.lookat[:] += 0.12 * (trip.robot.data.xpos[trip.robot.trunk] - cam.lookat)
        state["renderer"].update_scene(trip.robot.data, cam)
        add_route(state["renderer"].scene, trip.route)
        writer.append_data(state["renderer"].render())

    result = replay(site, commands, shoot, visual=True, **change)
    writer.close()
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="action log written by evaluate.py")
    ap.add_argument("site", type=int)
    ap.add_argument("out")
    a = ap.parse_args()
    log = pd.read_parquet(a.log)
    print(film(a.site, log[log.site == a.site].sort_values("t").to_dict("records"), a.out))
