# H1 metadata comparison

Recall values below are percentages. MRR is a fraction.

| Split | Text | Stage | R@1 | R@5 | R@10 | MRR |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| official | comment_only | frozen | 14.97 | 32.27 | 41.07 | 0.2384 |
| official | comment_only | adapted | 17.68 | 38.73 | 50.42 | 0.2839 |
| official | comment_metadata | frozen | 16.28 | 34.14 | 45.00 | 0.2592 |
| official | comment_metadata | adapted | 21.80 | 47.99 | 59.87 | 0.3431 |
| artist_disjoint | comment_only | frozen | 7.61 | 19.91 | 27.33 | 0.1439 |
| artist_disjoint | comment_only | adapted | 9.05 | 23.50 | 32.46 | 0.1671 |
| artist_disjoint | comment_metadata | frozen | 8.23 | 22.40 | 31.02 | 0.1603 |
| artist_disjoint | comment_metadata | adapted | 11.82 | 29.39 | 41.17 | 0.2128 |

opposes H1 predicted direction. Validation-selected single-seed descriptive comparison, not statistical confirmation. Splits differ in training/gallery size and composition; artist overlap is not isolated.

## Main finding

| Split | Adapted comment-only MRR | Adapted comment + metadata MRR | Absolute gain | Relative gain |
| --- | ---: | ---: | ---: | ---: |
| Official | 0.2839 | 0.3431 | +0.0592 | +20.86% |
| Artist-disjoint | 0.1671 | 0.2128 | +0.0456 | +27.30% |

H1 predicted a larger **relative** gain on the official split. The observed direction
is opposite: artist-disjoint gain is larger by 6.44 percentage points. Metadata helps
both protocols, but these results do not support H1's predicted direction. The absolute
MRR increase is larger on the official split; that is a different comparison and does
not replace the stated relative-gain hypothesis. One seed and validation checkpoint
selection do not establish significance or independent test performance.

The official gallery has 1,069 paintings; the disjoint gallery has 2,089. Training sets
also differ in size/composition, and the official runs used a V100 while disjoint runs
used a Quadro RTX 6000. Hardware is matched within each paired comparison, as are
library versions, CLIP revision, query/gallery IDs, shared comment tokens and all
optimization settings. Do not attribute the cross-protocol difference solely to
artist overlap. Artist exposure during CLIP pretraining is unknown.

## Available files

- `metrics.csv`: all frozen/adapted metrics, Recall as fractions, run identities and selected epochs.
- `metrics.tex`: formatted table for LaTeX (`booktabs` required); Recall as percentages.
- `metadata_effects.csv`: absolute/relative MRR gains and Recall changes in percentage points.
- `conclusion.json`: descriptive direction check, hardware records and limitations.
- `experiment_evidence.json`: condition identities, common policy, metrics and verification flags.
- `metadata_mrr_gain.png` / `.svg`: the same aggregate gain figure in raster/vector formats.
- `figure_captions.md`: caption and interpretation boundaries.
- Each sibling `h1_<split>_<mode>_<id>/source_evidence/`: byte-preserved original evidence.

The saved [policy](../../splits/h1_text_policy.json) is shared by all four runs.
Use `compare_h1.py` with the four `source_evidence/` folders to reproduce this comparison
without checkpoints, GPU access or the original images. Choose a new output directory;
the exporter refuses to overwrite an existing report. The original PACE run folders
remain ignored under `artifacts/`; the committed evidence is sufficient for analysis.

## Next work

H1 training and aggregate validation analysis are complete. Do not rerun these four
conditions merely to obtain these tables. H2/H3 code is prepared in
`semart_encoder_ablation.ipynb`, but full PACE encoder-ablation training has not been
completed or GPU-benchmarked. See the [current handoff](../../README.md#current-handoff)
for the five required conditions, remaining implementation and checkpoint transfer.
No held-out test results or new H1 qualitative-image analysis have been produced.
