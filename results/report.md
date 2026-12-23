# Results on the test robots

200 robots with one weak leg, 8 trips each. Gaps are TabPFN-4 minus the other method, in points, with 95% intervals.

## 800 logged trips, 5 separate logs

| Method | Delivered | TabPFN-4 minus it |
|---|---|---|
| **TabPFN-4, defaults** | **75.4%** | |
| Gaussian process, tuned (best rival) | 71.4% | +4.0 [+2.3, +6.2] |
| LightGBM, tuned | 70.4% | +5.1 [+2.7, +7.5] |
| Extra trees, tuned | 70.6% | +4.8 [+3.2, +6.5] |
| Neural network, tuned | 66.8% | +8.6 [+6.2, +11.1] |
| Leg lookup from the same trips* | 65.0% | +10.4 [+6.6, +14.9] |
| Leg lookup from the sweep* | 76.6% | -1.1 [-3.9, +1.7] |
| List of proven gaits (sweep) | 66.2% | +9.2 [+6.1, +12.2] |
| Gaussian-process search (sweep) | 67.1% | +8.3 [+5.2, +11.3] |
| Best single gait (sweep) | 62.3% | +13.1 [+9.9, +16.3] |
| Usual gait | 39.1% | +36.3 [+32.3, +40.3] |

\* The leg lookups are given the weak leg's name for the robots they learn from. No other method is.

Gap to the best rival (Gaussian process, tuned) in each log: +3.9, +2.3, +7.2, +3.1, +3.6.

## How many past trips are needed

| Method | 200 trips | 800 trips | 9,600 trips |
|---|---|---|---|
| TabPFN-4, defaults | 64.6% | 75.4% | 79.7% |
| Gaussian process, tuned | 60.3% | 71.4% | 75.6% |
| LightGBM, tuned | 59.5% | 70.4% | 80.9% |
| Neural network, tuned | 50.7% | 66.8% | 77.4% |

With 200 trips, TabPFN-4 minus: Gaussian process, tuned +4.4 [+0.3, +9.6]; LightGBM, tuned +5.1 [+2.4, +7.9]; Neural network, tuned +13.9 [+6.6, +22.4].

With 9,600 trips, TabPFN-4 minus: Gaussian process, tuned +4.1 [+2.7, +5.6]; LightGBM, tuned -1.2 [-2.8, +0.2]; Neural network, tuned +2.3 [+0.9, +3.8].

## What the march and the shared table are worth (800 trips)

| Change | Delivered | Gain |
|---|---|---|
| TabPFN-4, defaults, against TabPFN-4 without the march | 74.7% against 58.0% | +16.7 [+3.4, +26.8] |
| TabPFN-4, shared table, against TabPFN-4, defaults | 78.9% against 74.7% | +4.2 [+1.9, +7.1] |
| Gaussian process, shared table, against Gaussian process, tuned | 75.8% against 70.2% | +5.6 [+2.6, +8.4] |
| TabPFN-4, shared table, against Gaussian process, shared table | 78.9% against 75.8% | +3.1 [+0.1, +6.8] |

## By weak leg (800 trips)

| Weak leg | Strength left | Robots | Usual gait | Best single gait (sweep) | Leg lookup from the sweep* | Gaussian process, tuned | TabPFN-4, defaults |
|---|---|---|---|---|---|---|---|
| FL | 62% to 85% | 50 | 46.2% | 56.8% | 74.8% | 63.9% | 64.7% |
| FR | 62% to 85% | 39 | 61.2% | 73.7% | 84.9% | 78.8% | 83.1% |
| RL | 54% to 75% | 53 | 19.1% | 54.0% | 59.7% | 65.8% | 69.3% |
| RR | 54% to 75% | 58 | 36.4% | 67.0% | 87.9% | 77.9% | 85.1% |
