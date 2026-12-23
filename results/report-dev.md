# Results on the dev robots

96 robots with one weak leg, 8 trips each. Gaps are TabPFN-4 minus the other method, in points, with 95% intervals.

## 800 logged trips, 2 separate logs

| Method | Delivered | TabPFN-4 minus it |
|---|---|---|
| **TabPFN-4, defaults** | **76.4%** | |
| Gaussian process, tuned (best rival) | 71.4% | +5.0 [+0.3, +10.8] |
| LightGBM, tuned | 70.4% | +6.0 [+1.8, +10.3] |
| Extra trees, tuned | 70.4% | +6.0 [+3.3, +9.1] |
| Neural network, tuned | 67.6% | +8.8 [+2.9, +15.6] |
| Leg lookup from the same trips* | 68.0% | +8.4 [+3.5, +14.1] |
| Leg lookup from the sweep* | 77.1% | -0.7 [-3.3, +2.1] |
| List of proven gaits (sweep) | 66.8% | +9.6 [+6.2, +13.2] |
| Gaussian-process search (sweep) | 63.5% | +12.9 [+8.8, +16.9] |
| Best single gait (sweep) | 60.3% | +16.1 [+11.8, +20.4] |
| Usual gait | 41.4% | +35.0 [+29.1, +41.0] |

\* The leg lookups are given the weak leg's name for the robots they learn from. No other method is.

Gap to the best rival (Gaussian process, tuned) in each log: +1.6, +8.5.

## How many past trips are needed

| Method | 200 trips | 800 trips | 9,600 trips |
|---|---|---|---|
| TabPFN-4, defaults | 71.1% | 76.4% | 80.1% |
| Gaussian process, tuned | 63.7% | 71.4% | 76.0% |
| LightGBM, tuned | 56.2% | 70.4% | 79.8% |
| Neural network, tuned | 54.3% | 67.6% | 77.7% |

With 200 trips, TabPFN-4 minus: Gaussian process, tuned +7.4 [+4.0, +10.8]; LightGBM, tuned +14.8 [+11.7, +18.1]; Neural network, tuned +16.8 [+12.8, +21.0].

With 9,600 trips, TabPFN-4 minus: Gaussian process, tuned +4.0 [+1.8, +6.2]; LightGBM, tuned +0.3 [-2.1, +2.6]; Neural network, tuned +2.3 [+0.1, +4.6].

## What the march and the shared table are worth (800 trips)

| Change | Delivered | Gain |
|---|---|---|
| TabPFN-4, defaults, against TabPFN-4 without the march | 77.0% against 64.5% | +12.5 [+9.0, +16.1] |
| TabPFN-4, shared table, against TabPFN-4, defaults | 79.2% against 77.0% | +2.2 [+0.9, +3.6] |
| Gaussian process, shared table, against Gaussian process, tuned | 77.1% against 75.4% | +1.7 [-0.1, +3.4] |
| TabPFN-4, shared table, against Gaussian process, shared table | 79.2% against 77.1% | +2.1 [+0.4, +3.8] |

## By weak leg (800 trips)

| Weak leg | Strength left | Robots | Usual gait | Best single gait (sweep) | Leg lookup from the sweep* | Gaussian process, tuned | TabPFN-4, defaults |
|---|---|---|---|---|---|---|---|
| FL | 62% to 85% | 22 | 56.8% | 61.4% | 71.6% | 58.0% | 61.1% |
| FR | 62% to 85% | 33 | 54.5% | 66.7% | 74.6% | 77.1% | 79.9% |
| RL | 54% to 75% | 17 | 8.1% | 44.1% | 66.9% | 62.5% | 65.4% |
| RR | 54% to 75% | 24 | 32.8% | 62.0% | 92.7% | 82.3% | 93.5% |
