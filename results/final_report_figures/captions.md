# Final-report figure captions and placement

These figures use saved experiment evidence; no new model training or test tuning
was performed. PNGs are 300 dpi; SVGs preserve vector labels/plots.

## method_overview (Methods; recommended)
Dual-encoder text-to-painting retrieval and the evaluated adaptation settings.
Normalized 512-dimensional image/text embeddings are ranked by cosine similarity;
training averages image-to-text and text-to-image contrastive cross-entropy. Filled
cells identify trainable transformer blocks/projections; other parameters and the
logit scale are frozen. H1 uses projection-only adaptation with matched 35-token
comment prefixes and optional separately budgeted metadata. H2/H3 use full comments
with CLIP's standard 77-position truncation. Parameter totals are rounded in the
figure: projection-only 655,360; both-final-2 21,135,872; both-final-4 41,616,384;
image-only-final-2 14,568,960. Transformer blocks are numbered 0-11.

## hypothesis_summary (Experiments; recommended)
Validation outcomes for the three prespecified hypotheses, using one seed. H1:
metadata yields relative adapted-MRR gains of 20.86% (official) and 27.30%
(artist-disjoint), opposite the predicted ordering. H2: four-minus-two-block Recall
changes improve official R@5/10 with R@1 tied, while all three disjoint Recall changes
are negative; this is partial agreement rather than full confirmation. H3: image-only
minus both-encoder changes are negative at all three disjoint Recall cutoffs,
opposing the prediction. H1's vertical units are relative percent MRR gain; H2/H3's
units are Recall percentage points. Checkpoints are selected by validation MRR.
H1 inputs differ from H2/H3 inputs, and no cross-panel raw-score comparison is implied.

## validation_to_test (Results/discussion; recommended)
Validation and held-out test MRR for the encoder configurations and matching frozen
baselines, shown separately for official and artist-disjoint protocols. Stars mark
the configurations selected by validation MRR, not by test outcomes. Two-block
adaptation is the disjoint validation choice, although four blocks have the higher
test MRR, showing that the validation ordering did not persist. The official gallery
contains 1,069 paintings and the disjoint gallery 2,089 at each evaluation stage;
validation and test contain different paintings. Panel y-axis ranges differ. Compare
methods within each split; no significance or unseen-CLIP-pretraining claim is made.

## encoder_training_progress (Supporting results; optional)
Training contrastive loss and validation MRR over three epochs for partial-encoder
adaptation. Epoch 0 is frozen CLIP and has no training loss. Stars mark the selected
validation checkpoint for each condition. Loss decreases throughout, but disjoint
MRR peaks at epoch 2 for both-encoder adaptation and epoch 1 for image-only adaptation.
Official MRR continues improving through epoch 3. These curves motivate validation
checkpoint selection; lower training loss does not imply better held-out retrieval.

## qualitative_success_failure (Introduction/qualitative analysis; optional)
Two illustrative queries from the original official-validation projection-only run,
not the H2/H3 test experiment. The success moves the paired painting from rank 3 to
rank 1; the persistent failure stays at rank 2 even after adaptation. Columns show
the paired painting and each model's top-ranked result; green borders mark the paired
painting. Excerpts are shortened for display; model input used ordinary CLIP
truncation and all ranks refer to the complete 1,069-image gallery. Cases retain the
original deterministic median-gain selection, not a random estimate of performance.
Images are recovered from the original figures' embedded painting rasters; no artwork
was generated or substituted. See qualitative_examples.json for exact source IDs.
