# H3 encoder comparison

Recall is a percentage; MRR is a fraction.

| Split | Mode | Blocks | Stage | R@1 | R@5 | R@10 | MRR |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| artist_disjoint | both | 2 | frozen | 10.05 | 24.89 | 34.99 | 0.1805 |
| artist_disjoint | both | 2 | adapted | 13.07 | 32.02 | 41.65 | 0.2250 |
| artist_disjoint | image_only | 2 | frozen | 10.05 | 24.89 | 34.99 | 0.1805 |
| artist_disjoint | image_only | 2 | adapted | 12.83 | 30.59 | 40.64 | 0.2189 |

no predicted recall direction observed (ties possible). Descriptive single-seed validation comparison after MRR checkpoint selection; no statistical confirmation. Compare within each split/gallery. Test sets remain reserved.
