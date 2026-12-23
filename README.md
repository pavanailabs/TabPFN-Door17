# A robot with a bad leg picks its own limp

Entry for door 17 of the Advent of TabPFN-4, Give Tabby Limbs. Simulation only.

Pine's loading robots carry a loose parcel on an open tray, around corners, over floors
nobody has measured. When a motor weakens in one leg, the gait that used to work
tips the parcel off, and nobody has time to tune a new one.

Here the robot does it itself. Before it takes the parcel it marches on the spot for a
second and records how far each of its twelve joints sags. That is one row of a table.
TabPFN-4, with a log of other robots' past trips as its context, scores 128 gaits for
that row, and the robot walks with the best one. No training, no tuning, and nobody
tells the robot which leg is weak.

<!-- RESULTS -->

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
make test                    # every arm in TEST_PLAN.md
```

`make sweep` and `make log` simulate the data again (about 20 minutes on 16 cores).

| File | What it does |
|---|---|
| `src/sim.py` | the robot, its motors, the walking policy |
| `src/course.py` | routes, floors, the parcel, what counts as delivered |
| `src/limp.py` | weak legs, the march, one trip, the sweep and the log |
| `src/search.py` | every way of choosing a gait |
| `src/compare.py` | runs one method on a set of robots; tuning for the rivals |
| `src/report.py` | tables, intervals and figures |
| `src/demo.py`, `src/film.py` | one trip, filmed next to the usual gait |

<!-- LIMITS -->

## Related work

Cully, Clune, Tarapore and Mouret, [Robots that can adapt like
animals](https://arxiv.org/abs/1407.3501) (Nature, 2015): a damaged robot recovers by trial
and error over a map of behaviours. The Gaussian-process search in the table is a simple
version of that idea on our gaits. Here the choice is made before the first trip, from what
the joints feel and what happened to other robots.

## Licence

Apache-2.0. The Go1 model (BSD-3-Clause) and the Walk These Ways weights (MIT) keep their own
licences in `third_party/`.
