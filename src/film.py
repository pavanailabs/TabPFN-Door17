"""Film one delivery by a robot with a weak leg: the march, then the trip. Same seed, same trip as in the results.

    python src/film.py --seed 8200003 --leg RR --strength 0.6 --gait 0 --out trip.mp4
"""
import argparse

import imageio.v2 as imageio
import mujoco
import numpy as np

import course
import limp

RED = (0.90, 0.12, 0.10, 1)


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


def paint(model, leg):
    """Colour the weak leg. Only the picture changes."""
    for g in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        if body.startswith(leg + "_"):
            model.geom_matid[g], model.geom_rgba[g] = -1, RED


def film(seed, weak_leg, gait, out, size=(960, 540), fps=25, hold=1.2):
    """Returns how the trip ended, and when."""
    writer, state = imageio.get_writer(out, fps=fps, quality=8, macro_block_size=4), {"n": 0}
    world, route = course.sample_site(seed, grip=(0.25, 1.0), weak_leg=weak_leg)

    def shoot(trip, marching=False):
        data, model = trip.robot.data, trip.robot.model
        if "renderer" not in state:
            if weak_leg:
                paint(model, weak_leg[0])
            state["renderer"] = mujoco.Renderer(model, size[1], size[0])
            state["camera"] = cam = mujoco.MjvCamera()
            cam.distance, cam.elevation, cam.azimuth = 2.0, -18, 125
            cam.lookat[:] = data.xpos[trip.robot.trunk]
            state["parcel"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "parcel")
        model.geom_rgba[state["parcel"], 3] = 0.0 if marching else 1.0
        state["n"] += 1
        if state["n"] % int(50 / fps):
            return
        cam = state["camera"]
        cam.lookat[:] += 0.15 * (data.xpos[trip.robot.trunk] - cam.lookat)
        state["renderer"].update_scene(data, cam)
        add_route(state["renderer"].scene, trip.route)
        state["frame"] = state["renderer"].render()
        writer.append_data(state["frame"])

    trip = course.Delivery(world, route, visual=True, watch=shoot)
    plan = course.speed_plan(route, limp.VMAX, gait["budget"])
    rest = {k: gait[k] for k in limp.GAIT if k != "budget"}
    while (end := trip.status()) is None and trip.robot.t < limp.LIMIT:
        trip.follow(plan, **rest)
        shoot(trip)
    for _ in range(int(hold * 50)):  # keep filming after the end: a dropped parcel should be seen to fall
        trip.step(0.0, **rest) if end != "fell" else trip.robot.step(course.command(0.0))
        shoot(trip)
    writer.close()
    return end or "late", trip.robot.t - hold


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--leg", choices=limp.LEGS, required=True)
    ap.add_argument("--strength", type=float, required=True)
    ap.add_argument("--gait", type=int, default=0, help="number of the candidate gait; 0 is the usual one")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(*film(a.seed, (a.leg, a.strength), limp.gait_pool().iloc[a.gait].to_dict(), a.out))
