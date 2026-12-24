# A robot with a bad leg picks its own limp

Entry for door 17 of the Advent of TabPFN-4, Give Tabby Limbs. Simulation only.

Pine's loading robots carry a loose parcel on an open tray, around corners, over floors
nobody has measured. With four sound legs their usual gait delivers 99.6% of parcels in our
simulator. Weaken one leg and the same gait, on the same trips, delivers 39%. Nobody has time to
tune a new one for every worn motor.

Here the robot does it itself. Before it takes the parcel it marches on the spot for a
second and records how far each of its twelve joints sags. That is one row of a table.
TabPFN-4, with a log of other robots' past trips as its context, scores 128 gaits for
that row, and the robot walks with the best one. No training, no tuning, and nobody
tells the robot which leg is weak.

![The usual gait against TabPFN-4's pick, same robot, same route](results/clips/FR.gif)

Test robot 3012, first trip. Its front right leg, painted red for the viewer only, is at 78%
strength. Left, the gait tuned on healthy robots. Right, the gait TabPFN-4 picked after the march.

## Results

200 robots that were not used for any choice, 8 trips each. The robots, the methods and the
main comparison were fixed in [`TEST_PLAN.md`](TEST_PLAN.md) before the test ran.

| Method | Learns from | Delivered | TabPFN-4 minus it, points |
|---|---|---:|---|
| **TabPFN-4, defaults** | 800 random trips | **75.4%** | |
| Gaussian process, tuned | same 800 | 71.4% | +4.0 [+2.3, +6.2] |
| Extra trees, tuned | same 800 | 70.6% | +4.8 [+3.2, +6.5] |
| LightGBM, tuned | same 800 | 70.4% | +5.1 [+2.7, +7.5] |
| Neural network, tuned | same 800 | 66.8% | +8.6 [+6.2, +11.1] |
| Leg lookup | same 800, and 144 marches with leg names | 65.0% | +10.4 [+6.6, +14.9] |
| Leg lookup | 18,432 planned trips, with leg names | 76.6% | -1.1 [-3.9, +1.7] |
| Best single gait | 18,432 planned trips | 62.3% | +13.1 [+9.9, +16.3] |
| Usual gait | tuned on healthy robots | 39.1% | +36.3 [+32.3, +40.3] |

The rows that learn from 800 trips are averages over five separate logs. Intervals are 95%
bootstraps over robots and logs.

1. **From 800 random trips, TabPFN-4 chose better than every tuned rival**, in each of the
   five logs.
2. **On average it was level with a lookup an engineer could build by hand, but not leg by leg.**
   The lookup names the weak leg from the march, then uses the gait that did best for that leg when
   all 128 gaits were tried on 24 robots: 23 times as many trips, and someone to say which leg was
   weak. On the three legs that sweep covered with 5 to 11 robots each, the lookup is ahead (82.7%
   against 77.6%, gap 5.0 [2.4, 8.0]). On the rear left leg, where it had only two robots, TabPFN-4
   is ahead (69.3% against 59.7%, gap 9.6 [3.1, 15.8]).
3. **The march is what makes it work.** Without the joint readings TabPFN-4 falls from 74.7% to
   58.0% on the same three logs (gap 16.7 points [3.4, 26.8]). The gap is wide because it depends
   on the log: in one of the three it happened on a good all-round gait and lost only 3 points.
4. **The advantage is in small logs.** With all 9,600 trips a tuned LightGBM is level with it
   (80.9% against 79.7%).
5. **Sharing trips helps.** If every robot's own trips are added to the table after each round,
   TabPFN-4 goes from 74.7% to 78.9%. The Gaussian process gains as well.

![Delivered against the number of past trips](results/figures/log-size.png)

On first trips, TabPFN-4's gait delivered 79 of the 125 parcels the usual gait lost and lost 2 of
the 75 it delivered. Clips for each leg are in [`results/clips`](results/clips), chosen by the
rule in `src/clips.py`; `missed.mp4` is a trip TabPFN-4 got wrong. All tables are in
[`results/report.md`](results/report.md).

## How it works

1. **Feel.** One second of marching with no parcel. Each joint's average gap between
   where it was told to be and where it is (12 numbers, with sensor noise).
2. **Ask.** The context is a table of past trips. One row is one trip: 7 gait settings,
   the 12 joint readings, the route's length and number of bends, and how it went (half
   for the share of the route completed, half for arriving). The query is 128 rows,
   today's readings with each candidate gait.
3. **Walk.** The gait with the highest predicted value is used for the whole trip.

A gait is seven numbers: how hard to corner and brake, step frequency, body height, foot
lift, stance width, body pitch and stance length. TabPFN-4 decides all seven. It does not
move the joints: a pretrained walking policy does that, 50 times a second.

The past trips come from other robots, each with its own weak leg, walking with random
gaits. 40% of those trips arrive. The log does not say which leg was weak.

## The simulator

- MuJoCo, with the Unitree Go1 model from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
- The walking policy is the pretrained one from
  [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways) (Margolis and
  Agrawal, 2022), which was trained to accept gait settings. The motors are that project's
  actuator network, fitted to a real Go1. Both run here in plain numpy.
- The parcel is a free body on a tray with a 1 cm rim. It can slide, tip and fall.
- Each trip draws a new route with one to three bends, one or two floors (friction 0.25 to
  1.0), a slope of up to 2 degrees, a parcel of 0.5 to 4 kg, and tray friction.
- A weak leg has its three motors scaled down: front legs to 62-85% strength, rear legs to
  54-75%. Below that, even the best of our gaits rarely delivered.
- A trip fails if the parcel drops, the robot falls, it leaves the 0.9 m aisle, overruns
  the dock or takes more than 30 s.

## Run it

Python 3.12 and [uv](https://github.com/astral-sh/uv). The simulated data and every saved
trip are in the repo.

```
make setup
make report                  # tables and figures from the saved trips, no key needed
.venv/bin/python src/demo.py --robot 3004 --from-results     # film one trip, no key needed
```

With a [Prior Labs](https://platform.priorlabs.ai) token in `TABPFN_TOKEN`:

```
make demo                    # the robot marches, asks TabPFN-4 and walks
make test                    # every arm in TEST_PLAN.md; skips the ones already in results/
```

To run the test again from nothing, add `--out other-folder` to the `make test` line. On a Linux
machine without a screen the films need `MUJOCO_GL=egl`. Single trips can end differently on
another processor; the averages should not move much.

`make sweep` and `make log` simulate the data again (about 20 minutes on 16 cores). The 60 test
arms used about 6.5 million TabPFN tokens. Everything except TabPFN-4 ran on a MacBook Pro (M5 Pro).

| File | What it does |
|---|---|
| `src/sim.py` | the robot, its motors, the walking policy |
| `src/course.py` | routes, floors, the parcel, what counts as delivered |
| `src/limp.py` | weak legs, the march, one trip, the sweep and the log |
| `src/search.py` | every way of choosing a gait |
| `src/compare.py` | runs one method on a set of robots; tuning for the rivals |
| `src/report.py` | tables, intervals and figures |
| `src/demo.py`, `src/film.py` | one trip, filmed next to the usual gait |

## Limits

- **Simulation only.** Nothing ran on a real robot. The march needs only joint encoders and the
  commanded joint angles, which a real Go1 has. The motor model was fitted to a real one, but
  weakening it by a constant factor is a simplification.
- **It decides once per trip.** The answer comes from the Prior Labs API in about 1.2 s, before the
  robot leaves. A single decision, including sending the 800-trip log, cost 22,000 tokens. It is
  not in the 50 Hz loop.
- **Every robot here has a weak leg.** TabPFN-4 was not tested on healthy robots, two weak legs or a
  stuck joint. The healthy figure at the top is the usual gait on the 1,600 test trips with no leg
  weakened; it was added after the test.
- **Front left and rear left legs are harder.** TabPFN-4 delivers 65% and 69% there, against 83% and
  85% for the right legs. The usual gait shows the same difference (46% and 19% against 61% and 36%).
- The position on the route comes from an outside tracking system with 1.5 cm of noise.

## What did not work

- **Choosing a new gait every half second on healthy robots.** This was the first version. One
  careful shuffle already delivered 85 to 89 of 96 parcels, depending on its speed. TabPFN-3.5
  delivered 76 to 90, depending on how the question was put: level at best.
- **A tray without its rim.** The best fixed gait delivered 47 of 96. TabPFN-3.5 delivered 25, and 2
  after 5 or 20 extra practice trips, because random trips on a changed robot nearly all fail and
  teach little. The code for both is in the history, up to commit `0f5dd9f`.
- **Learning from one robot's own trips.** Correcting the guess near gaits a robot had tried did not
  help on the development robots (76.6% against 77.0%).
- **A bug worth knowing about.** The first log drew each trip's gait and site from the same random
  seed, so gaits were correlated with floors and parcels (up to 0.60) and the comparison
  flattered TabPFN-4. Fixed in `cf14b7b`; everything under Results comes after the fix. The two
  dropped experiments above used an older log that drew gaits and sites from separate seeds.

## Related work

Cully, Clune, Tarapore and Mouret, [Robots that can adapt like
animals](https://arxiv.org/abs/1407.3501) (Nature, 2015): a damaged robot recovers by trial
and error over a map of behaviours. The Gaussian-process search in
[`results/report.md`](results/report.md) (67.1% delivered) is a simple version of that idea on our
gaits. Here the choice is made before the first trip, from what
the joints feel and what happened to other robots.

## Licence

Apache-2.0. The Go1 model (BSD-3-Clause) and the Walk These Ways weights (MIT) keep their own
licences in `third_party/`.
