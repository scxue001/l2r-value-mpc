## held-out targets: 27 cells, seed 1, episodes per cell [64]

| cell | success | 95% CI | block moved | median final error (cm) |
|---|---:|---:|---:|---:|
| goal only@3 | 0/64 | 0–6% | 0/64 | 17.9 |
| L2R@3 | 4/64 | 2–15% | 64/64 | 20.9 |
| push-point@3 | 14/64 | 14–33% | 64/64 | 16.4 |
| V + goal only@3 [s0] | 21/64 | 23–45% | 62/64 | 3.4 |
| V + goal only@3 [s1] | 14/64 | 14–33% | 50/64 | 11.4 |
| V + goal only@3 [s2] | 18/64 | 19–40% | 58/64 | 5.7 |
| V + L2R@3 [s0] | 18/64 | 19–40% | 64/64 | 4.2 |
| V + L2R@3 [s1] | 8/64 | 6–23% | 56/64 | 9.9 |
| V + L2R@3 [s2] | 25/64 | 28–51% | 64/64 | 5.4 |
| goal only@5 | 4/64 | 2–15% | 18/64 | 15.2 |
| L2R@5 | 4/64 | 2–15% | 64/64 | 20.1 |
| push-point@5 | 21/64 | 23–45% | 64/64 | 11.9 |
| V + goal only@5 [s0] | 34/64 | 41–65% | 64/64 | 1.9 |
| V + goal only@5 [s1] | 22/64 | 24–47% | 59/64 | 4.5 |
| V + goal only@5 [s2] | 33/64 | 40–63% | 64/64 | 1.8 |
| V + L2R@5 [s0] | 30/64 | 35–59% | 64/64 | 2.2 |
| V + L2R@5 [s1] | 12/64 | 11–30% | 63/64 | 8.8 |
| V + L2R@5 [s2] | 32/64 | 38–62% | 64/64 | 1.9 |
| goal only@10 | 28/64 | 32–56% | 57/64 | 3.5 |
| L2R@10 | 27/64 | 31–54% | 64/64 | 4.8 |
| push-point@10 | 37/64 | 46–69% | 64/64 | 1.5 |
| V + goal only@10 [s0] | 63/64 | 92–100% | 64/64 | 1.0 |
| V + goal only@10 [s1] | 46/64 | 60–81% | 64/64 | 1.4 |
| V + goal only@10 [s2] | 59/64 | 83–97% | 64/64 | 1.0 |
| V + L2R@10 [s0] | 49/64 | 65–85% | 64/64 | 1.6 |
| V + L2R@10 [s1] | 38/64 | 47–71% | 64/64 | 1.7 |
| V + L2R@10 [s2] | 54/64 | 74–91% | 64/64 | 1.3 |

| value cell | against | success | only value / only other | McNemar p |
|---|---|---:|---:|---:|
| V + goal only@3 [s0] | goal only@3 | 21 vs 0 | +21 / −0 | 9.54e-07 |
| V + goal only@3 [s0] | L2R@3 | 21 vs 4 | +19 / −2 | 0.000221 |
| V + goal only@3 [s0] | push-point@3 | 21 vs 14 | +17 / −10 | 0.248 |
| V + goal only@3 [s1] | goal only@3 | 14 vs 0 | +14 / −0 | 0.000122 |
| V + goal only@3 [s1] | L2R@3 | 14 vs 4 | +12 / −2 | 0.0129 |
| V + goal only@3 [s1] | push-point@3 | 14 vs 14 | +9 / −9 | 1 |
| V + goal only@3 [s2] | goal only@3 | 18 vs 0 | +18 / −0 | 7.63e-06 |
| V + goal only@3 [s2] | L2R@3 | 18 vs 4 | +15 / −1 | 0.000519 |
| V + goal only@3 [s2] | push-point@3 | 18 vs 14 | +10 / −6 | 0.454 |
| V + L2R@3 [s0] | goal only@3 | 18 vs 0 | +18 / −0 | 7.63e-06 |
| V + L2R@3 [s0] | L2R@3 | 18 vs 4 | +15 / −1 | 0.000519 |
| V + L2R@3 [s0] | push-point@3 | 18 vs 14 | +12 / −8 | 0.503 |
| V + L2R@3 [s1] | goal only@3 | 8 vs 0 | +8 / −0 | 0.00781 |
| V + L2R@3 [s1] | L2R@3 | 8 vs 4 | +7 / −3 | 0.344 |
| V + L2R@3 [s1] | push-point@3 | 8 vs 14 | +5 / −11 | 0.21 |
| V + L2R@3 [s2] | goal only@3 | 25 vs 0 | +25 / −0 | 5.96e-08 |
| V + L2R@3 [s2] | L2R@3 | 25 vs 4 | +25 / −4 | 0.000104 |
| V + L2R@3 [s2] | push-point@3 | 25 vs 14 | +20 / −9 | 0.0614 |
| V + goal only@5 [s0] | goal only@5 | 34 vs 4 | +31 / −1 | 1.54e-08 |
| V + goal only@5 [s0] | L2R@5 | 34 vs 4 | +31 / −1 | 1.54e-08 |
| V + goal only@5 [s0] | push-point@5 | 34 vs 21 | +16 / −3 | 0.00443 |
| V + goal only@5 [s1] | goal only@5 | 22 vs 4 | +21 / −3 | 0.000277 |
| V + goal only@5 [s1] | L2R@5 | 22 vs 4 | +19 / −1 | 4.01e-05 |
| V + goal only@5 [s1] | push-point@5 | 22 vs 21 | +13 / −12 | 1 |
| V + goal only@5 [s2] | goal only@5 | 33 vs 4 | +30 / −1 | 2.98e-08 |
| V + goal only@5 [s2] | L2R@5 | 33 vs 4 | +29 / −0 | 3.73e-09 |
| V + goal only@5 [s2] | push-point@5 | 33 vs 21 | +18 / −6 | 0.0227 |
| V + L2R@5 [s0] | goal only@5 | 30 vs 4 | +28 / −2 | 8.68e-07 |
| V + L2R@5 [s0] | L2R@5 | 30 vs 4 | +28 / −2 | 8.68e-07 |
| V + L2R@5 [s0] | push-point@5 | 30 vs 21 | +18 / −9 | 0.122 |
| V + L2R@5 [s1] | goal only@5 | 12 vs 4 | +10 / −2 | 0.0386 |
| V + L2R@5 [s1] | L2R@5 | 12 vs 4 | +10 / −2 | 0.0386 |
| V + L2R@5 [s1] | push-point@5 | 12 vs 21 | +5 / −14 | 0.0636 |
| V + L2R@5 [s2] | goal only@5 | 32 vs 4 | +29 / −1 | 5.77e-08 |
| V + L2R@5 [s2] | L2R@5 | 32 vs 4 | +29 / −1 | 5.77e-08 |
| V + L2R@5 [s2] | push-point@5 | 32 vs 21 | +22 / −11 | 0.0801 |
| V + goal only@10 [s0] | goal only@10 | 63 vs 28 | +35 / −0 | 5.82e-11 |
| V + goal only@10 [s0] | L2R@10 | 63 vs 27 | +37 / −1 | 2.84e-10 |
| V + goal only@10 [s0] | push-point@10 | 63 vs 37 | +26 / −0 | 2.98e-08 |
| V + goal only@10 [s1] | goal only@10 | 46 vs 28 | +25 / −7 | 0.0021 |
| V + goal only@10 [s1] | L2R@10 | 46 vs 27 | +23 / −4 | 0.000311 |
| V + goal only@10 [s1] | push-point@10 | 46 vs 37 | +19 / −10 | 0.136 |
| V + goal only@10 [s2] | goal only@10 | 59 vs 28 | +34 / −3 | 1.23e-07 |
| V + goal only@10 [s2] | L2R@10 | 59 vs 27 | +34 / −2 | 1.94e-08 |
| V + goal only@10 [s2] | push-point@10 | 59 vs 37 | +25 / −3 | 2.74e-05 |
| V + L2R@10 [s0] | goal only@10 | 49 vs 28 | +25 / −4 | 0.000104 |
| V + L2R@10 [s0] | L2R@10 | 49 vs 27 | +27 / −5 | 0.000113 |
| V + L2R@10 [s0] | push-point@10 | 49 vs 37 | +18 / −6 | 0.0227 |
| V + L2R@10 [s1] | goal only@10 | 38 vs 28 | +21 / −11 | 0.11 |
| V + L2R@10 [s1] | L2R@10 | 38 vs 27 | +22 / −11 | 0.0801 |
| V + L2R@10 [s1] | push-point@10 | 38 vs 37 | +12 / −11 | 1 |
| V + L2R@10 [s2] | goal only@10 | 54 vs 28 | +30 / −4 | 6.16e-06 |
| V + L2R@10 [s2] | L2R@10 | 54 vs 27 | +33 / −6 | 1.43e-05 |
| V + L2R@10 [s2] | push-point@10 | 54 vs 37 | +23 / −6 | 0.00232 |

| controller@H | successes per value seed | mean over seeds | seed pairs: a vs b (+only a / −only b), McNemar p |
|---|---|---:|---|
| V + goal only@3 | s0 21/64, s1 14/64, s2 18/64 | 17.7/64 (28%) | s0 vs s1: +15 / −8, p = 0.21; s0 vs s2: +13 / −10, p = 0.678; s1 vs s2: +7 / −11, p = 0.481 |
| V + L2R@3 | s0 18/64, s1 8/64, s2 25/64 | 17.0/64 (27%) | s0 vs s1: +15 / −5, p = 0.0414; s0 vs s2: +9 / −16, p = 0.23; s1 vs s2: +4 / −21, p = 0.000911 |
| V + goal only@5 | s0 34/64, s1 22/64, s2 33/64 | 29.7/64 (46%) | s0 vs s1: +20 / −8, p = 0.0357; s0 vs s2: +14 / −13, p = 1; s1 vs s2: +9 / −20, p = 0.0614 |
| V + L2R@5 | s0 30/64, s1 12/64, s2 32/64 | 24.7/64 (39%) | s0 vs s1: +27 / −9, p = 0.00393; s0 vs s2: +17 / −19, p = 0.868; s1 vs s2: +6 / −26, p = 0.000535 |
| V + goal only@10 | s0 63/64, s1 46/64, s2 59/64 | 56.0/64 (88%) | s0 vs s1: +18 / −1, p = 7.63e-05; s0 vs s2: +5 / −1, p = 0.219; s1 vs s2: +2 / −15, p = 0.00235 |
| V + L2R@10 | s0 49/64, s1 38/64, s2 54/64 | 47.0/64 (73%) | s0 vs s1: +18 / −7, p = 0.0433; s0 vs s2: +9 / −14, p = 0.405; s1 vs s2: +5 / −21, p = 0.00249 |

