# Artist-disjoint projection baseline: projection_f090c419

Completed comment-only SemArt adaptation using OpenAI CLIP ViT-B/32. The saved
artist-disjoint partition is `splits/artist_disjoint_seed42/`; reuse it for all
subsequent artist-disjoint comparisons. Artist separation concerns this project's
fine-tuning, not CLIP's original pretraining.

## Split and protocol

| Partition | Painting-comment pairs | Normalized artist groups |
| --- | ---: | ---: |
| Train | 16,708 | 2,609 |
| Validation | 2,089 | 326 |
| Test | 2,089 | 326 |

496 records with unknown/anonymous author labels were excluded by the saved policy.
Original metadata contains 21,382 pairs; 20,886 remain eligible. Normalized artist
groups and image IDs are disjoint across all three partitions. Train/validation
share 9 distinct description values; 205 validation rows belong to repeated-description
groups. Artist aliases are not resolved by fuzzy matching.

Only `visual.proj` and `text_projection` were trained (655,360 parameters).
Backbones and logit scale remained frozen. Settings: float32, comment-only input,
77-position tokenizer truncation, batch size 32, AdamW learning rate 1e-5,
weight decay 0.01, gradient-norm clipping 1.0, seed 42, three epochs. Evaluation
ranks the full 2,089-image validation gallery. Highest validation MRR selected
epoch 3; restoring its checkpoint reproduced the saved metrics. The first-step
parameter audit verified changed projections and unchanged frozen parameters.

## Results

| Method | R@1 (%) | R@5 (%) | R@10 (%) | MRR |
| --- | ---: | ---: | ---: | ---: |
| Frozen CLIP | 10.05 | 24.89 | 34.99 | 0.1805 |
| Projection-only CLIP | 12.54 | 30.45 | 40.21 | 0.2172 |

MRR improved by 0.03675 (20.36% relative); Recall@1 improved by 2.49 percentage
points. These are single-seed, validation-selected results, not independent test
results or evidence of statistical significance. The test partition has not been
evaluated. Different galleries, training sets, and library versions mean raw scores
should not be compared directly with the official-split experiment.

Training ran on an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb using
PyTorch 2.9.1+cu128 and torchvision 0.24.1+cu128. Logged training plus per-epoch
validation totaled about 24.23 minutes, excluding initial baseline evaluation,
final checkpoint verification, setup and checkpoint writes. Peak PyTorch allocated
GPU memory was 738,456,064 bytes; this is not total device memory usage. First-epoch
timing includes the parameter-update audit. See provenance and history for details.

## Evidence and checkpoint handoff

`source_evidence/` retains the run's original JSON and CSV files, including frozen,
per-epoch and best rankings; config; history; update audit; provenance; summary; and
split identity. `metrics.csv` and `metrics.md` are readable summaries.

Model checkpoints remain outside Git in `artifacts/projection_f090c419/`:

- `best_projections.pt`: selected projection weights for evaluation.
- `last_training.pt`: epoch-boundary weights, optimizer and random states for resume.

Both files are present in the originating local checkout. Transfer them separately
through team storage or PACE when needed; do not assume they exist after cloning.
No shared checkpoint download location has been configured. Keep a separate backup
of both files. New H1 runs start from pretrained CLIP, not these adapted weights.

## Continuing with H1

The official-split comment-only control is `results/projection_90b55b2d/`; this run
is the artist-disjoint comment-only control. Next implement the metadata input
condition (technique, type, date and school), then train projection-only models on
both splits. Fix the text template, missing-value handling and token budget before
comparison; verify metadata is not truncated away. If input budgeting changes the
comment-only input, rerun the corresponding control. Record the different package
versions across existing controls and keep paired comparisons matched where possible.
Use validation for development and reserve test evaluation until choices are fixed.
The existing milestone report generator is specific to the official-split run and
has not been extended to this experiment.


## Follow-up status

The four controlled H1 runs are complete; see the
[H1 comparison](../h1_seed42/README.md) for their new 35-token controls and metadata
results. The original full-comment experiment documented here remains unchanged.
H2/H3 code is prepared, with training still pending; the root README's current
handoff records remaining work and checkpoint availability.
