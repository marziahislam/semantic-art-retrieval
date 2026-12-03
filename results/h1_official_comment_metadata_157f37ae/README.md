# H1 run: h1_official_comment_metadata_157f37ae

Completed `official` / `comment_metadata` condition, seed 42,
three epochs of projection-only ViT-B/32 adaptation. Training pairs:
19,244. Validation queries and gallery: 1,069 each.
Epoch 3 selected by validation MRR; restored metrics were verified.
These are single-seed validation findings, not final test results.

| Method | Trainable parameters | R@1 (%) | R@5 (%) | R@10 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen CLIP | 0 | 16.28 | 34.14 | 45.00 | 0.2592 |
| Projection-only CLIP | 655360 | 21.80 | 47.99 | 59.87 | 0.3431 |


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
Separate checkpoint files are `artifacts/h1_official_comment_metadata_157f37ae/best_projections.pt` and
`last_training.pt` in the originating checkout/PACE run. Checksums and availability
are recorded in [the checkpoint inventory](../checkpoint_inventory.json).
A teammate can analyze the committed evidence without weights, but needs the best
checkpoint for later model evaluation. No shared checkpoint URL is configured.
