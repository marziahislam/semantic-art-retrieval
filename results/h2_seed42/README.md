# H2 encoder comparison

Recall is a percentage; MRR is a fraction.

| Split | Mode | Blocks | Stage | R@1 | R@5 | R@10 | MRR |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| official | both | 2 | frozen | 17.12 | 38.45 | 49.30 | 0.2787 |
| official | both | 2 | adapted | 25.35 | 50.89 | 62.02 | 0.3744 |
| official | both | 4 | frozen | 17.12 | 38.45 | 49.30 | 0.2787 |
| official | both | 4 | adapted | 25.35 | 51.54 | 63.89 | 0.3796 |
| artist_disjoint | both | 2 | frozen | 10.05 | 24.89 | 34.99 | 0.1805 |
| artist_disjoint | both | 2 | adapted | 13.07 | 32.02 | 41.65 | 0.2250 |
| artist_disjoint | both | 4 | frozen | 10.05 | 24.89 | 34.99 | 0.1805 |
| artist_disjoint | both | 4 | adapted | 12.73 | 31.59 | 41.55 | 0.2196 |

mixed recall directions; full hypothesis not supported by this run. Descriptive single-seed validation comparison after MRR checkpoint selection; no statistical confirmation. Compare within each split/gallery. Test sets remain reserved.
