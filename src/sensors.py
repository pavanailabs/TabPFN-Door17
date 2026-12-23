"""What the robot can feel: joint encoders, IMU, foot contacts, external localisation and load cells under the tray.

Every reading carries noise. Grip, slope, tray friction, motor strength and true velocity stay in the simulator.
Left and right are measured relative to the next corner, so a left turn and a right turn look the same.
"""
import collections

import numpy as np

WINDOW = 50  # policy steps, 1 s


class Sensors:
    def __init__(self, trip):
        self.trip, self.rows = trip, collections.deque(maxlen=WINDOW)
        self.rng = np.random.default_rng(trip.robot.world.seed + 77)
        self.prev_feet = None
        self.worst_slip = 0.0

    def tick(self):
        r = self.trip.robot
        d, R = r.data, r.rot()
        feet = (d.geom_xpos[r.feet] - d.xpos[r.trunk]) @ R + self.rng.normal(0, 0.0005, (4, 3))  # joint angles only
        gyro = d.qvel[3:6] + self.rng.normal(0, 0.02, 3)
        contact = np.zeros(4, bool)
        for c in d.contact[: d.ncon]:
            for g in (c.geom1, c.geom2):
                contact |= r.feet == g
        slip = odo = np.nan
        if self.prev_feet is not None and contact.any():
            v = -((feet - self.prev_feet) / 0.02 + np.cross(gyro, feet))[contact, :2]  # body velocity according to each planted foot
            odo = np.linalg.norm(v.mean(0))
            slip = np.linalg.norm(v - v.mean(0), axis=1).mean() if len(v) > 1 else np.nan
        self.prev_feet = feet
        parcel = r.parcel_offset()[:2] + self.rng.normal(0, 0.003, 2)
        up = r.sensed[0]
        self.rows.append(np.concatenate([
            [slip, odo, contact.mean()], gyro, up[:2], d.qpos[:2] + self.rng.normal(0, 0.015, 2),
            np.abs(r.err[0]).reshape(4, 3).mean(0), np.abs(r.torque).reshape(4, 3).mean(0), parcel, r.latent]))
        recent = np.array([x[0] for x in list(self.rows)[-25:]])
        if np.isfinite(recent).sum() > 10:
            self.worst_slip = max(self.worst_slip, float(np.nanmean(recent)))

    def row(self):
        a = np.array(self.rows)
        t, rt, r = self.trip, self.trip.route, self.trip.robot
        half = a[-25:]
        speed = np.linalg.norm(a[-5:, 8:10].mean(0) - a[:5, 8:10].mean(0)) / max((len(a) - 5) * 0.02, 0.02)
        slip = float(np.nan_to_num(np.nanmean(half[:, 0]) if np.isfinite(half[:, 0]).any() else 0))
        out = dict(slip=slip, slip_max=float(np.nanmax(np.r_[a[:, 0], 0])), worst_slip=self.worst_slip,
                   odo=float(np.nan_to_num(np.nanmean(a[:, 1]))), speed=speed, contact=half[:, 2].mean(),
                   yaw_rate=half[:, 5].mean(), roll_rms=half[:, 3].std(), pitch_rms=half[:, 4].std(),
                   lean_x=half[:, 6].mean(), lean_y=half[:, 7].mean())
        out |= {f"err_{n}": v for n, v in zip(("hip", "thigh", "calf"), half[:, 10:13].mean(0))}
        out |= {f"tau_{n}": v for n, v in zip(("hip", "thigh", "calf"), half[:, 13:16].mean(0))}
        out |= dict(parcel_x=half[-5:, 16].mean(), parcel_y=half[-5:, 17].mean(),
                    parcel_move=np.linalg.norm(half[-5:, 16:18].mean(0) - a[:5, 16:18].mean(0)),
                    parcel_kg=r.world.parcel_mass + self.rng.normal(0, 0.1), latent0=half[:, 18].mean(), latent1=half[:, 19].mean())
        i = rt.at(t.seen_s)
        bend = np.flatnonzero(rt.k[i:])
        if len(bend):  # the next corner: how far, how tight, how much of it is left
            a0 = i + bend[0]
            stop = np.flatnonzero(rt.k[a0:] != rt.k[a0])
            left = (stop[0] if len(stop) else len(rt.k) - a0) * rt.ds
            side, corner = np.sign(rt.k[a0]), (bend[0] * rt.ds, abs(rt.k[a0]), left * abs(rt.k[a0]))
        else:
            side, corner = 1.0, (np.nan, 0.0, 0.0)
        for name in ("yaw_rate", "lean_y", "parcel_y"):
            out[name] *= side
        head = float((rt.th[i] - t.seen_heading + np.pi) % (2 * np.pi) - np.pi)
        out |= dict(cross=side * t.seen_cross, heading=side * head, v_now=t.v, to_dock=rt.length - t.seen_s,
                    to_corner=corner[0], corner_curve=corner[1], corner_left=corner[2])
        return out
