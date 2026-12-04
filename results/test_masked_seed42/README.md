# Test results with artist names masked (seed 42)

Recall is in percent. Each run is restored from its validation-selected checkpoint.
`*` marks, per split, the adapted configuration with the highest validation MRR.
Compare rows only within a split: gallery sizes and training sets differ.

| Split | Method | Gallery | R@1 | R@5 | R@10 | MRR | Val MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| artist_disjoint | frozen | 2089 | 9.05 | 23.60 | 31.45 | 0.1665 |  |
| artist_disjoint | both_2blocks * | 2089 | 12.11 | 30.64 | 40.98 | 0.2152 | 0.2250 |
| artist_disjoint | both_4blocks | 2089 | 11.87 | 30.73 | 41.02 | 0.2147 | 0.2196 |
| artist_disjoint | image_only_2blocks | 2089 | 11.63 | 29.78 | 39.49 | 0.2089 | 0.2189 |
| official | frozen | 1069 | 15.72 | 33.68 | 44.25 | 0.2484 |  |
| official | both_2blocks | 1069 | 22.26 | 45.93 | 58.65 | 0.3378 | 0.3744 |
| official | both_4blocks * | 1069 | 23.48 | 47.90 | 60.15 | 0.3519 | 0.3796 |

We swapped each comment's own artist name for "the artist" before scoring. Nothing was retrained.
- artist_disjoint: 1156 of 2089 test comments changed
- official: 610 of 1069 test comments changed

## Masked minus unmasked

Negative means the score dropped when names were hidden. Recall is in percentage points.

| Split | Method | R@1 | R@5 | R@10 | MRR | MRR unmasked -> masked |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| artist_disjoint | frozen | -0.62 | -2.30 | -3.02 | -0.0146 | 0.1811 -> 0.1665 |
| artist_disjoint | both_2blocks | -0.24 | -0.38 | -1.82 | -0.0087 | 0.2239 -> 0.2152 |
| artist_disjoint | both_4blocks | -1.05 | -0.91 | -2.11 | -0.0119 | 0.2266 -> 0.2147 |
| artist_disjoint | image_only_2blocks | -0.62 | -2.15 | -2.87 | -0.0123 | 0.2212 -> 0.2089 |
| official | frozen | -2.34 | -6.27 | -5.99 | -0.0348 | 0.2832 -> 0.2484 |
| official | both_2blocks | -3.55 | -5.89 | -5.52 | -0.0421 | 0.3799 -> 0.3378 |
| official | both_4blocks | -3.46 | -5.05 | -4.58 | -0.0391 | 0.3909 -> 0.3519 |

Single seed; no significance claims. These numbers were computed once after all
development choices were fixed and must not be used for further tuning.
