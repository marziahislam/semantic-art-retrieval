# Held-out test results (seed 42)

Recall is in percent. Each run is restored from its validation-selected checkpoint.
`*` marks, per split, the adapted configuration with the highest validation MRR.
Compare rows only within a split: gallery sizes and training sets differ.

| Split | Method | Gallery | R@1 | R@5 | R@10 | MRR | Val MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| artist_disjoint | frozen | 2089 | 9.67 | 25.90 | 34.47 | 0.1811 |  |
| artist_disjoint | both_2blocks * | 2089 | 12.35 | 31.02 | 42.80 | 0.2239 | 0.2250 |
| artist_disjoint | both_4blocks | 2089 | 12.92 | 31.64 | 43.13 | 0.2266 | 0.2196 |
| artist_disjoint | image_only_2blocks | 2089 | 12.25 | 31.93 | 42.36 | 0.2212 | 0.2189 |
| official | frozen | 1069 | 18.05 | 39.94 | 50.23 | 0.2832 |  |
| official | both_2blocks | 1069 | 25.82 | 51.82 | 64.17 | 0.3799 | 0.3744 |
| official | both_4blocks * | 1069 | 26.94 | 52.95 | 64.73 | 0.3909 | 0.3796 |

Single seed; no significance claims. These numbers were computed once after all
development choices were fixed and must not be used for further tuning.
