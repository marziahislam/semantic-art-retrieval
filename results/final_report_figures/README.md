# Final-report figures

Regenerate from the project root with `python final_report_figures.py` (matplotlib,
NumPy and Pillow required; no GPU, model weights or original SemArt download needed).
The script verifies saved H1/H2/H3 comparisons and independently recalculates test
metrics from ranks before plotting.

Use the large-text PNGs at full report width. See `placement.md` for exact placement
and `insert_figures.tex` for ready-to-copy figure blocks and concise captions.

Recommended main-text combination: `method_overview.png`, `hypothesis_summary.png`,
plus a held-out test-results table. Use
`validation_to_test.png` to discuss the validation/test ordering reversal. Add
`encoder_training_progress.png` and `qualitative_success_failure.png` if useful for
space and analysis; the latter can replace the draft's success-only teaser.
See captions.md for precise captions and limitations. Every PNG has an SVG counterpart.

The draft is still largely milestone-era: revise planned-experiment language, include
completed H1-H3/test evidence, add the Data and Conclusion sections, remove the duplicate
Team Contribution heading, and ensure 6-8 pages of main text (contributions/references
excluded). An artist-name frequency audit is not a masking experiment.
