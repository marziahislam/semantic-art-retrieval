# Figure placement guide

Use full text width to preserve the large labels. The PNG files are 300 dpi and
have matching vector SVG files. Copy selected figure blocks from insert_figures.tex;
do not input the entire file unless you intend to include all five figures.

| Priority | Figure | Where it belongs | Why |
| --- | --- | --- | --- |
| 1 | method_overview.png | Method/Approach, after introducing CLIP and before the loss/training details | Shows the retrieval architecture and exactly what is trained |
| 2 | hypothesis_summary.png | Experiments and Results, after the H1-H3 comparison protocols | Shows each hypothesis outcome in one labeled figure |
| 3 | validation_to_test.png | Results or Discussion, immediately after the held-out test table | Shows validation-based selection and the artist-disjoint ordering reversal |
| Optional | qualitative_success_failure.png | Introduction replacing the old success-only teaser, OR qualitative-results subsection | Adds a persistent failure using actual stored painting images |
| Optional | encoder_training_progress.png | Optimization/checkpoint-selection paragraph, OR supporting figure | Shows decreasing loss alongside validation peaks; can replace the old training plot |

## Using the images

Upload selected PNGs beside the main report .tex file, add the graphicx package to
the preamble, and copy the corresponding blocks from insert_figures.tex. The snippets
use the full line width. For a two-column layout, use figure* and textwidth instead.
Keep full-size labels; avoid shrinking three-panel figures into a narrow column.
SVG files are available for vector editing, but PNGs work directly in standard LaTeX.
Most labels are 9-11 pt in the source figures, with 14 pt titles. Choose the first
three figures for main text; the other two are optional, not additional requirements.

## Interpretation boundaries

- H1's y-axis is relative MRR gain in percent. H2/H3 use Recall percentage points.
  H2 plots four minus two blocks; H3 plots image-only minus both encoders with
  the same final-two image blocks. These quantities must not be conflated.
- The qualitative panel is from the original projection-only official-validation
  experiment. Do not relabel those paintings as H2/H3 test examples.
- The validation/test panels have different y-axis ranges. Compare configurations
  within a split. Stars identify validation-selected configurations, even when
  another configuration has a higher test score.
- These are single-seed comparisons, without significance or causal conclusions.
  Artist-disjoint controls SemArt fine-tuning exposure, not CLIP pretraining exposure.
- Avoid a chart and table that duplicate the exact same values. The test table and
  validation/test ordering figure provide complementary evidence.
- Keep key conclusions in main-text prose even if an optional figure is supplementary.
  Preserve the rubric's 6-8 pages of main text, excluding contributions/references.
