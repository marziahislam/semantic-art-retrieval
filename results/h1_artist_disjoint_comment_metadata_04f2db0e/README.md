# H1 run: h1_artist_disjoint_comment_metadata_04f2db0e

Completed `artist_disjoint` / `comment_metadata` condition, seed 42,
three epochs of projection-only ViT-B/32 adaptation. Training pairs:
16,708. Validation queries and gallery: 2,089 each.
Epoch 3 selected by validation MRR; restored metrics were verified.
These are single-seed validation findings, not final test results.

| Method | Trainable parameters | R@1 (%) | R@5 (%) | R@10 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen CLIP | 0 | 8.23 | 22.40 | 31.02 | 0.1603 |
| Projection-only CLIP | 655360 | 11.82 | 29.39 | 41.17 | 0.2128 |


## Inputs and reproducibility

The shared [text policy](../../splits/h1_text_policy.json) gives both conditions the
same 35-token comment prefix. The metadata condition appends technique, type, date,
and school in fixed, separately budgeted fields; controls receive no metadata.
The model retains its 77-position context. Do not substitute the older full-comment
controls for this paired comparison. Frozen encoder weights and logit scale remain
unchanged; only the two projection matrices (655,360 parameters) train.

`source_evidence/` contains byte-preserved original JSON/CSV files, including all
rankings, selected metrics, config, policy, token audits, history, split identity,
versions, GPU information and first-step update checks. Recall in `metrics.csv` /
`metrics.md` is a percentage; Recall in the original evidence and
`training_history.csv` is a fraction. The LaTeX table requires `booktabs`.

## Handoff

See the [four-condition H1 comparison](../h1_seed42/README.md) for the hypothesis
conclusion and [root README](../../README.md) for H2/H3 instructions and remaining
work. H1 training is complete; no rerun is needed to reproduce its saved tables.

Model weights are excluded from Git under the established repository policy.
Separate checkpoint files are `artifacts/h1_artist_disjoint_comment_metadata_04f2db0e/best_projections.pt` and
`last_training.pt` in the originating checkout/PACE run. Checksums and availability
are recorded in [the checkpoint inventory](../checkpoint_inventory.json).
A teammate can analyze the committed evidence without weights, but needs the best
checkpoint for later model evaluation. No shared checkpoint URL is configured.
