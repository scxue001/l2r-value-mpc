27 cells, start seed 1, episodes per cell [64]

| cell | success | 95% CI | handle held | mean final opening (cm) |
|---|---:|---:|---:|---:|
| goal only@3 | 0/64 | 0–6% | 0/64 | 0.0 |
| L2R@3 | 64/64 | 94–100% | 16/64 | 21.7 |
| staged shaping@3 | 63/64 | 92–100% | 12/64 | 21.3 |
| V + goal only@3 [s0] | 52/64 | 70–89% | 0/64 | 18.1 |
| V + goal only@3 [s1] | 50/64 | 67–86% | 0/64 | 16.9 |
| V + goal only@3 [s2] | 56/64 | 77–94% | 0/64 | 19.1 |
| V + L2R@3 [s0] | 42/64 | 53–76% | 3/64 | 14.8 |
| V + L2R@3 [s1] | 52/64 | 70–89% | 6/64 | 17.5 |
| V + L2R@3 [s2] | 56/64 | 77–94% | 22/64 | 18.1 |
| goal only@5 | 1/64 | 0–8% | 0/64 | 0.3 |
| L2R@5 | 64/64 | 94–100% | 5/64 | 21.9 |
| staged shaping@5 | 63/64 | 92–100% | 6/64 | 21.4 |
| V + goal only@5 [s0] | 63/64 | 92–100% | 0/64 | 21.5 |
| V + goal only@5 [s1] | 64/64 | 94–100% | 0/64 | 21.5 |
| V + goal only@5 [s2] | 64/64 | 94–100% | 0/64 | 21.9 |
| V + L2R@5 [s0] | 64/64 | 94–100% | 10/64 | 21.1 |
| V + L2R@5 [s1] | 64/64 | 94–100% | 4/64 | 21.6 |
| V + L2R@5 [s2] | 64/64 | 94–100% | 21/64 | 21.3 |
| goal only@10 | 62/64 | 89–99% | 0/64 | 21.4 |
| L2R@10 | 64/64 | 94–100% | 24/64 | 21.9 |
| staged shaping@10 | 64/64 | 94–100% | 10/64 | 21.6 |
| V + goal only@10 [s0] | 62/64 | 89–99% | 0/64 | 21.2 |
| V + goal only@10 [s1] | 64/64 | 94–100% | 0/64 | 21.9 |
| V + goal only@10 [s2] | 64/64 | 94–100% | 0/64 | 21.9 |
| V + L2R@10 [s0] | 64/64 | 94–100% | 18/64 | 21.4 |
| V + L2R@10 [s1] | 64/64 | 94–100% | 16/64 | 21.5 |
| V + L2R@10 [s2] | 64/64 | 94–100% | 9/64 | 21.5 |

| value cell | against | success | only value / only other | McNemar p |
|---|---|---:|---:|---:|
| V + goal only@3 [s0] | goal only@3 | 52 vs 0 | +52 / −0 | 4.44e-16 |
| V + goal only@3 [s0] | L2R@3 | 52 vs 64 | +0 / −12 | 0.000488 |
| V + goal only@3 [s0] | staged shaping@3 | 52 vs 63 | +1 / −12 | 0.00342 |
| V + goal only@3 [s1] | goal only@3 | 50 vs 0 | +50 / −0 | 1.78e-15 |
| V + goal only@3 [s1] | L2R@3 | 50 vs 64 | +0 / −14 | 0.000122 |
| V + goal only@3 [s1] | staged shaping@3 | 50 vs 63 | +1 / −14 | 0.000977 |
| V + goal only@3 [s2] | goal only@3 | 56 vs 0 | +56 / −0 | 2.78e-17 |
| V + goal only@3 [s2] | L2R@3 | 56 vs 64 | +0 / −8 | 0.00781 |
| V + goal only@3 [s2] | staged shaping@3 | 56 vs 63 | +1 / −8 | 0.0391 |
| V + L2R@3 [s0] | goal only@3 | 42 vs 0 | +42 / −0 | 4.55e-13 |
| V + L2R@3 [s0] | L2R@3 | 42 vs 64 | +0 / −22 | 4.77e-07 |
| V + L2R@3 [s0] | staged shaping@3 | 42 vs 63 | +1 / −22 | 5.72e-06 |
| V + L2R@3 [s1] | goal only@3 | 52 vs 0 | +52 / −0 | 4.44e-16 |
| V + L2R@3 [s1] | L2R@3 | 52 vs 64 | +0 / −12 | 0.000488 |
| V + L2R@3 [s1] | staged shaping@3 | 52 vs 63 | +0 / −11 | 0.000977 |
| V + L2R@3 [s2] | goal only@3 | 56 vs 0 | +56 / −0 | 2.78e-17 |
| V + L2R@3 [s2] | L2R@3 | 56 vs 64 | +0 / −8 | 0.00781 |
| V + L2R@3 [s2] | staged shaping@3 | 56 vs 63 | +1 / −8 | 0.0391 |
| V + goal only@5 [s0] | goal only@5 | 63 vs 1 | +62 / −0 | 4.34e-19 |
| V + goal only@5 [s0] | L2R@5 | 63 vs 64 | +0 / −1 | 1 |
| V + goal only@5 [s0] | staged shaping@5 | 63 vs 63 | +1 / −1 | 1 |
| V + goal only@5 [s1] | goal only@5 | 64 vs 1 | +63 / −0 | 2.17e-19 |
| V + goal only@5 [s1] | L2R@5 | 64 vs 64 | +0 / −0 | 1 |
| V + goal only@5 [s1] | staged shaping@5 | 64 vs 63 | +1 / −0 | 1 |
| V + goal only@5 [s2] | goal only@5 | 64 vs 1 | +63 / −0 | 2.17e-19 |
| V + goal only@5 [s2] | L2R@5 | 64 vs 64 | +0 / −0 | 1 |
| V + goal only@5 [s2] | staged shaping@5 | 64 vs 63 | +1 / −0 | 1 |
| V + L2R@5 [s0] | goal only@5 | 64 vs 1 | +63 / −0 | 2.17e-19 |
| V + L2R@5 [s0] | L2R@5 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@5 [s0] | staged shaping@5 | 64 vs 63 | +1 / −0 | 1 |
| V + L2R@5 [s1] | goal only@5 | 64 vs 1 | +63 / −0 | 2.17e-19 |
| V + L2R@5 [s1] | L2R@5 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@5 [s1] | staged shaping@5 | 64 vs 63 | +1 / −0 | 1 |
| V + L2R@5 [s2] | goal only@5 | 64 vs 1 | +63 / −0 | 2.17e-19 |
| V + L2R@5 [s2] | L2R@5 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@5 [s2] | staged shaping@5 | 64 vs 63 | +1 / −0 | 1 |
| V + goal only@10 [s0] | goal only@10 | 62 vs 62 | +2 / −2 | 1 |
| V + goal only@10 [s0] | L2R@10 | 62 vs 64 | +0 / −2 | 0.5 |
| V + goal only@10 [s0] | staged shaping@10 | 62 vs 64 | +0 / −2 | 0.5 |
| V + goal only@10 [s1] | goal only@10 | 64 vs 62 | +2 / −0 | 0.5 |
| V + goal only@10 [s1] | L2R@10 | 64 vs 64 | +0 / −0 | 1 |
| V + goal only@10 [s1] | staged shaping@10 | 64 vs 64 | +0 / −0 | 1 |
| V + goal only@10 [s2] | goal only@10 | 64 vs 62 | +2 / −0 | 0.5 |
| V + goal only@10 [s2] | L2R@10 | 64 vs 64 | +0 / −0 | 1 |
| V + goal only@10 [s2] | staged shaping@10 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@10 [s0] | goal only@10 | 64 vs 62 | +2 / −0 | 0.5 |
| V + L2R@10 [s0] | L2R@10 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@10 [s0] | staged shaping@10 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@10 [s1] | goal only@10 | 64 vs 62 | +2 / −0 | 0.5 |
| V + L2R@10 [s1] | L2R@10 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@10 [s1] | staged shaping@10 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@10 [s2] | goal only@10 | 64 vs 62 | +2 / −0 | 0.5 |
| V + L2R@10 [s2] | L2R@10 | 64 vs 64 | +0 / −0 | 1 |
| V + L2R@10 [s2] | staged shaping@10 | 64 vs 64 | +0 / −0 | 1 |
