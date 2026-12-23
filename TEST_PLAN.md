# Test plan

Written before any test robot was simulated. All choices so far were made on robots 0-23 (the gait sweep)
and 200-295 (development).

**Robots.** 3000-3199: 200 robots, each with one weak leg it is not told about, 8 trips each on routes and
floors not used before. The leg and its remaining strength come from `limp.injury`.

**Logs.** Each learned method gets 800 trips by 100 other robots with random gaits. This is repeated with five
separate logs (parts 2-6). Parts 0 and 1 were used in development.

**Main comparison.** Parcels delivered, averaged over the 8 trips and the five logs: TabPFN-4 with its defaults
against a Gaussian process, LightGBM, extra trees and a neural network, each tuned by cross-validation on the
same log. The headline gap is against whichever of the four does best on the test robots. Intervals: 95%
bootstrap over robots and over logs together. The gap for each log is reported too.

**Also reported**

- The usual gait, the single best gait, the list of proven gaits and Gaussian-process search. These use the
  sweep: 128 gaits x 24 robots x 6 trips.
- An engineer's lookup that names the weak leg from the march and uses that leg's best gait, built once from the
  sweep and once from each 800-trip log. It is given leg names that no other method gets.
- 200 trips (parts 8-10) and all 9,600 trips. In development LightGBM matched TabPFN-4 on 9,600 trips.
- TabPFN-4 without the march (parts 2-4), to show whether feeling the legs matters.
- The shared table: every robot's trips are added to the log after each round (parts 2-4), for TabPFN-4 and the
  Gaussian process.

**Decided in development and not tested again.** Correcting a guess with only the robot's own trips did not help
(0.766 against 0.770 without it).

Every arm is run once. Nothing is tuned after this.
