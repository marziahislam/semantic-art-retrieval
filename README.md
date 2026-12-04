# Deep Learning: Semantic Art Retrieval
CS 7643 / 4644

## Current handoff

| Work | Status | Start here |
| --- | --- | --- |
| Official frozen/projection-only baseline | Completed, original full-comment protocol | [Original results](results/projection_90b55b2d/README.md) |
| Artist-disjoint frozen/projection baseline | Completed, full-comment protocol | [Disjoint results](results/projection_f090c419/README.md) |
| H1 metadata experiment | All four training runs and aggregate validation analysis completed | [H1 results and limitations](results/h1_seed42/README.md) |
| H2 block-depth / H3 image-only ablations | All five training runs and comparisons completed | [H2 results](results/h2_seed42/README.md), [H3 results](results/h3_seed42/README.md) |
| Final test evaluation | Completed once for frozen CLIP and all five H2/H3 runs | [Test results](results/test_seed42/README.md) |
| Artist names in comments | Audit and test-time masking check completed | [Audit](results/artist_mentions/README.md), [masked test results](results/test_masked_seed42/README.md) |
| Qualitative analysis | Rule-selected test examples and visual vs. contextual breakdown | [Qualitative examples](results/qualitative_test/README.md) |
| Final report/video | Pending | All experiments are done; see [Final results summary](#final-results-summary) |

**H1 finding:** metadata increases adapted MRR by 20.86% relative on the official
split and 27.30% on the artist-disjoint split, opposite H1's predicted direction.
This is preliminary, single-seed validation evidence, not a significance or test claim.
The comment-only controls are budgeted to 35 tokens and are distinct from the older
full-comment results. The exact shared [text policy](splits/h1_text_policy.json)
and [artist-disjoint partition](splits/artist_disjoint_seed42/manifest.json) are committed.

**H2 finding:** not fully supported (mixed). Four blocks scored below two blocks on all
Recall metrics on the artist-disjoint split and above on Recall@5/10 on the official
split, but official Recall@1 was tied. **H3 finding:** not supported; image-only adaptation
scored slightly below adapting both encoders on all Recall metrics. Both are single-seed
validation comparisons with differences under 2 percentage points.

**Test finding:** the validation-selected models beat frozen CLIP on both test sets
(MRR +23.6% artist-disjoint, +38.0% official), but the ordering among adapted
configurations did not carry over from validation to test. See
[Final results summary](#final-results-summary).

### Final results summary

| Test set | Frozen CLIP MRR | Selected model | Selected MRR | Masked: frozen -> selected |
| --- | ---: | --- | ---: | --- |
| Artist-disjoint (2,089) | 0.1811 | both encoders, 2 blocks | 0.2239 | 0.1665 -> 0.2152 |
| Official (1,069) | 0.2832 | both encoders, 4 blocks | 0.3909 | 0.2484 -> 0.3519 |

- Models were selected by validation MRR before any test scoring; `evaluate_test.py`
  was run once, then once more with `--mask-artist-names`.
- About 56-62% of comments name their own artist (about half within CLIP's 77 tokens).
  Hiding those names lowers every model's score, frozen CLIP included, but the gain
  from adaptation remains (+29.2% / +41.7% MRR with names masked).
- 55-59% of comments are longer than CLIP's 77-token limit
  (`results/h1_*/source_evidence/text_audit.json`).
- Comments that mostly describe visible content are retrieved far more often than
  mostly historical ones ([qualitative breakdown](results/qualitative_test/README.md)).
- Limitations: one seed; validation-selected checkpoints; test evaluation ran on a V100
  while H2/H3 trained on an RTX PRO 6000; masking is test-time only; H1 used a 35-token
  comment budget, unlike the full-comment H2/H3 runs.

Remaining work is the final report and video.

**Storage convention:** match the original repository: code, small JSON/CSV evidence,
tables and PNG/SVG report figures go in Git under `results/`; datasets, environments,
caches and model/optimizer binaries stay ignored. All four H1 run evidence folders
are committed under their corresponding `results/h1_*/source_evidence/` paths.
`compare_h1.py` accepts these folders directly, so analysis needs no model weights.

**Checkpoint handoff still requires a separate transfer.** The five H2/H3 checkpoints
(`artifacts/encoder_*`) are in Marziah's PACE scratch folder
(`~/scratch/semantic-art-retrieval/artifacts/`). The tracked
[checkpoint inventory](results/checkpoint_inventory.json) lists filenames, sizes,
SHA256 hashes and purposes for the weights present in the originating local checkout.
These binaries are NOT included in a clone and no shared download URL is configured.
Transfer the listed `best_projections.pt` / `last_training.pt` files to team storage
or the recipient's PACE account before evaluating/resuming existing models. The
original official `projection_90b55b2d` weights are not present here; request them from
the original trainer if that model is needed for final evaluation. Do not silently
retrain a model and label it as the existing checkpoint.

Original SemArt images/metadata also need to be obtained separately. The
[official dataset page](https://researchdata.aston.ac.uk/id/eprint/380/) provides the
archive; place the three official CSVs and `Images/` under `SemArt/`. Source metadata
hashes in the saved split/run manifests check that the benchmark files match.


## Research questions

1. Does adaptation of pretrained CLIP improve text-to-painting retrieval on SemArt?
2. Do improvements persist when evaluation artists are absent from fine-tuning data?
3. Does artwork metadata supply useful context or encourage shortcuts?

An artist-disjoint split controls exposure during our SemArt fine-tuning. It does
not establish that those artists were absent from CLIP's original pretraining.

## First milestone: frozen CLIP baseline

- Suggested starting checkpoint: OpenAI CLIP `ViT-B/32`.
- Query: artistic comment only; no added metadata.
- Similarity: cosine similarity between normalized text and image embeddings.
- Development: official validation split; rank against its complete image gallery.
- Final standard evaluation: official test split after development choices are fixed.
- Metrics: Recall@1, Recall@5, Recall@10, and mean reciprocal rank (MRR).
- Initial long-text policy: tokenizer truncation; measure the fraction affected.
- Preserve raw comments and metadata for later controlled experiments.

Checkpoint and truncation are initial implementation choices, not completed
experimental findings. Never compare results from different gallery sizes as
though they used the same retrieval task.

## Where files live

| Location | Contents |
| --- | --- |
| Local Git checkout | Notebook, dependency list, documentation, small results |
| ICE `~/scratch/semantic-art-retrieval` | Working directory, data, caches, embeddings, checkpoints |
| ICE `~/scratch/envs/semantic-art` | Persistent Python environment |

The local notebook sends cells to an ICE kernel. Imports, relative paths, and
files created by Python refer to ICE. Local `.py` files do not synchronize
automatically. Save and back up remote results explicitly; scratch is working storage.

Suggested remote layout (create once the download location is known):

```text
semantic-art-retrieval/
  data/             # original SemArt files; retain original split definitions
  cache/            # downloaded model weights
  artifacts/        # embeddings, IDs, model checkpoints
  results/          # small metrics/configuration summaries to copy back to Git
```

## ICE setup

Run these inside an allocated compute shell. Reuse an existing environment if
it is already installed; do not recreate it each session.

```bash
module spider anaconda3
module load anaconda3
```

If needed, follow the module system's version/prerequisite instructions.
First-time environment creation:

```bash
mkdir -p ~/scratch/envs
conda create --prefix ~/scratch/envs/semantic-art python=3.11 pip -y
conda activate ~/scratch/envs/semantic-art
```

Install CUDA-enabled PyTorch and torchvision using the Linux/Pip command from
https://pytorch.org/get-started/locally/ compatible with the allocated GPU and
driver. Then copy this dependency file to the remote workspace and run:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name semantic-art --display-name "Python (semantic-art ICE)"
```

`requirements.txt` is intentionally an initial dependency list. After the setup
works, record installed versions and the exact CLIP revision before comparing runs.

## Each interactive session

From the ICE login node, request resources:

```bash
srun --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --gres=gpu:1 --time=02:00:00 --pty bash
```

Course-specific account, partition, or QoS options may be required. Once granted:

```bash
hostname
nvidia-smi
module load anaconda3
conda activate ~/scratch/envs/semantic-art
mkdir -p ~/scratch/semantic-art-retrieval
cd ~/scratch/semantic-art-retrieval
```

Start Jupyter from this directory:

```bash
jupyter lab --no-browser --ip=127.0.0.1 --port=8888 --ServerApp.port_retries=0
```

Keep that terminal open. In a second **local** terminal, substitute your username
and the hostname returned by `hostname`:

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -J GTUSERNAME@login-ice.pace.gatech.edu \
  -L 127.0.0.1:8888:127.0.0.1:8888 GTUSERNAME@COMPUTE_NODE
```

This requires SSH access to your allocated compute node. If ICE rejects it,
inspect that error before continuing; do not assume the tunnel is established.
In local VS Code, open `semart.ipynb`, select an existing Jupyter server, enter
`http://127.0.0.1:8888/?token=YOUR_TOKEN`, and choose the registered ICE kernel.
Keep tokens out of Git. End Jupyter with Ctrl+C and leave the compute shell with
`exit` when finished.

## Work possible before SemArt finishes downloading

1. Verify the notebook kernel's hostname, Python path, and CUDA access.
2. Load frozen CLIP with its supplied preprocessing and tokenizer.
3. Test one permitted image with two short descriptions; check finite outputs,
   matching embedding dimensions, and normalized similarities. This is only a
   smoke test, not an accuracy measurement.
4. Specify artwork-ID alignment and retrieval conventions before dataset code.
5. Hand-check metrics on correct-match ranks `[1, 2, 10, 11]`: R@1 = 0.25,
   R@5 = 0.50, R@10 = 0.75, MRR approximately 0.422727.

## Later experiments

All items below are now complete; see [Current handoff](#current-handoff).

- Add a deterministic artist-grouped split with artist-disjoint train/validation/test
  groups; save a split manifest, seed, counts, and unknown-artist handling.
- Compare frozen CLIP with projection-only adaptation, then partial fine-tuning;
  consider full fine-tuning only if resources and validation evidence justify it.
- Use bidirectional contrastive loss for fine-tuning; keep text-to-image retrieval
  as the primary reported task.
- Compare comment-only queries with selected metadata subsets under the same
  checkpoint/split protocol. Audit artist mentions already present in comments.
- Develop preprocessing and model-selection choices on validation data.
- Save qualitative failures involving visible content versus historical context.

For each run, record the Git commit, model/checkpoint, library versions, split and
gallery IDs, query fields, truncation policy, exclusions, and metrics. Report
dataset counts from the actual downloaded files rather than copying inconsistent
approximate counts from the proposal. An initial baseline on the official split
should pass basic checks before building artist-disjoint experiments.

## Rerunning training versus regenerating the report

Do not use **Run All** just to regenerate figures. The notebook contains ICE
training cells and a separate local report section.

| Goal | What to run |
| --- | --- |
| Regenerate figures/tables from the completed run | Local kernel; run only **Milestone report artifacts**. Set `RUN_NAME` explicitly. No training or checkpoint loading occurs. |
| Start a new adaptation experiment | ICE kernel; `RESUME_FROM = None`; run the fine-tuning section from its configuration cell. This starts from pretrained CLIP weights in a new directory. |
| Resume interrupted training | ICE kernel; set `RESUME_FROM` to the run's `last_training.pt`; rerun the fine-tuning section from the configuration cell. |
| Re-evaluate a finished run | Resume from `last_training.pt` with the original total epoch budget. No epochs run if the saved epoch already reaches that budget; the selected checkpoint is restored and evaluated. |
| Continue past three completed epochs | Resume and increase the total `config["epochs"]` budget, for example to 5. Other settings and dataset contents must match. |

Resumption starts at the next epoch boundary; an interrupted partial epoch is
repeated. Checkpoints include optimizer and random states. New checkpoint files
embed the best projection state to recover consistently if saving the separate
best file was interrupted. Older checkpoint pairs remain supported when consistent.
This does not guarantee identical GPU results across hardware/library changes.

For the downloaded run, report outputs are in `results/projection_90b55b2d/`.
`methodology.md` drafts the completed method/conditions; `report_checklist.md`
maps artifacts to the milestone sections and identifies remaining writing.
`source_evidence/` retains small raw JSON/CSV evidence for regeneration; model
weights and optimizer checkpoints remain in ignored `artifacts/`. If the artifact
folder is absent, report generation can use `source_evidence/` plus the original
local SemArt files. Back up checkpoints separately from Git.

The report section overwrites generated files for the explicitly selected run.
For a new training run, download its folder and change `RUN_NAME` before plotting.

## Artist-disjoint baseline experiments on PACE

Copy `prepare_splits.py` alongside `semart.ipynb` in the remote project directory.
The helper uses only the Python standard library; split creation needs no GPU.
From that directory, prepare the partition **once**:

```bash
python prepare_splits.py --semart-root SemArt --output-dir splits/artist_disjoint_seed42 --seed 42
```

This combines the official metadata partitions, preserves `ORIGINAL_SPLIT`, and
normalizes author labels with Unicode NFKC, case folding, and collapsed whitespace.
It excludes empty author labels, labels beginning with unknown/anonymous/anon/
unidentified, and explicit missing-value labels. Excluded IDs and raw labels are
recorded in `manifest.json`. Named artist aliases are not fuzzy-matched; different
names for the same person can remain a limitation. Review the recorded artist groups
before training and freeze the policy and partition before comparing models.

Whole artist groups are allocated toward 80%/10%/10% of eligible paintings, using
largest groups first, seeded tie ordering, and target-weighted squared count error.
Actual proportions can differ because artists cannot be divided. The command prints
painting/artist counts, actual fractions, and exclusion count. It saves UTF-8
`train.tsv`, `val.tsv`, `test.tsv`, and a manifest containing artist groups, artwork
IDs, source hashes, partition hashes, policy, and seed. It checks nonempty partitions,
coverage, artist/ID disjointness, and image existence. It refuses to overwrite an
existing directory. Back up this folder with your run evidence; it defines the
benchmark shared by every adaptation experiment.

Verify an existing partition without regenerating it:

```bash
python prepare_splits.py --semart-root SemArt --output-dir splits/artist_disjoint_seed42 --verify-only
```

In the notebook's **Fine Tuning (Projection Only)** configuration cell, set:

```python
SPLIT_PROTOCOL = "artist_disjoint"
SPLIT_DIRECTORY = "artist_disjoint_seed42"
SMOKE_TEST = False
RESUME_FROM = None
```

Run that fine-tuning section in order on the PACE GPU kernel. Epoch 0 evaluates
frozen float32 CLIP against the complete artist-disjoint validation gallery. The
next three epochs train projections on the saved training partition; validation
MRR selects the checkpoint, including epoch 0 as a candidate. Run outputs retain
the split identity, baseline/best rankings, history, metrics, and checkpoints.
The loader verifies all saved split metadata but supplies only train/validation
records to training; the test partition is not encoded or scored.

Use `SPLIT_PROTOCOL = "official"` to retain the original benchmark. Older official
checkpoints remain resumable without the new selector in their configuration.
Artist-disjoint checkpoints cannot resume against a different partition. The early
notebook smoke/baseline exploration cells still use the official validation data;
the selector applies to the fine-tuning section and its matched epoch-0 baseline.
The local milestone report section remains specific to the original official-split
report; do not use it to label a new artist-disjoint run.

New runs record GPU model and CUDA runtime in `provenance.json`, and training/
validation seconds and peak allocated GPU bytes per epoch in `history.json`.
Timing excludes checkpoint writes; first-epoch timing includes the parameter-update
audit. Peak allocated bytes include training and validation and are not total device
memory usage. Use measured epochs to budget subsequent PACE jobs.

CPU-only split verification tests (no dataset download or PyTorch required):

```bash
python -m unittest discover -s tests -p 'test_prepare_splits.py' -v
```

## Completed artist-disjoint experiment and handoff

Run `projection_f090c419` completed three epochs of comment-only projection adaptation
with seed 42; epoch 3 was selected by validation MRR. It used 16,708 training pairs
and a 2,089-painting validation gallery with no normalized artist-group overlap.
Frozen/adapted MRR was 0.1805/0.2172 and Recall@1 was 10.05%/12.54%.
These are validation-selected, single-seed results; the test set remains unevaluated.

- [Run summary, conditions, limitations and next steps](results/projection_f090c419/README.md)
- [Saved run evidence](results/projection_f090c419/source_evidence/)
- [Exact shared partition](splits/artist_disjoint_seed42/manifest.json)

H1 is now complete; see [the four-condition comparison](results/h1_seed42/README.md).
Its fair controls use 35-token comments, so the earlier full-comment runs remain
separate reference experiments. Do not recreate the artist-disjoint split.
H2/H3 implementation is prepared in `semart_encoder_ablation.ipynb`; full PACE
training and final test evaluation remain pending.

New clones need the original SemArt files and a PACE Python environment separately.
The notebook uses `Path.home() / "scratch" / "semantic-art-retrieval"` for its PACE
project root; set that explicitly if your remote folder differs. OnDemand GPU VS Code
can run the notebook directly using the `semantic-art` environment. Its GPU allocation
replaces a separate `srun` request for that session.

The completed run used the CUDA 12.8 PyTorch build; the CUDA 12.6 build failed on the
allocated Blackwell GPU. The recorded pairing can be installed inside the environment:

```bash
mkdir -p ~/scratch/.cache/pip
export PIP_CACHE_DIR="$HOME/scratch/.cache/pip"
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Check a real CUDA tensor operation, not only `torch.cuda.is_available()`, before
training. The pip cache setting keeps large installation downloads out of home.
Model checkpoints remain ignored under `artifacts/projection_f090c419/`; transfer
and back them up separately. The run README identifies the two required checkpoint
files; a shared download location has not yet been configured.

## H1: controlled metadata comparison

H1 predicts a larger relative metadata gain in MRR on the official split than on
artist-disjoint validation. Metadata here means `TECHNIQUE`, `TYPE`, `DATE`, and
`SCHOOL`, in that order; artist names are not appended. This experiment assumes
those attributes accompany the query. Existing artist mentions in comments remain
unmasked and should be discussed as a limitation.

### Prepare one shared text policy (CPU, once)

Copy `h1_text.py`, `prepare_splits.py`, `compare_h1.py`, and the updated `semart.ipynb`
to your PACE project directory. Activate the existing environment, then run:

```bash
cd ~/scratch/semantic-art-retrieval
python h1_text.py --semart-root SemArt \
  --split-dir splits/artist_disjoint_seed42 \
  --output splits/h1_text_policy.json
```

This needs CLIP's tokenizer but loads no model weights and uses no GPU. It verifies
the existing partition and uses ONLY records in the intersection of official train
and artist-disjoint train to fit budgets (15,071 records in the saved split).
Neither validation nor test text influences the policy. The script refuses to
overwrite an existing policy. Keep and share the resulting JSON unchanged for all
four conditions; don't change budgets based on validation performance.

Each field's starting value budget is its training-intersection 95th-percentile
BPE length. The largest value budget is repeatedly reduced until metadata labels,
values, and separators fit within the default 40-token metadata limit. Every field
retains at least one value token. The rest of CLIP's 75 content positions is the
comment budget. On the current saved training data and recorded CLIP tokenizer,
this yields **35 comment tokens + up to 40 metadata tokens + BOS/EOS = 77**.
The command reports the actual allocation and saves all calibration statistics.

Token assembly is explicit: BOS, shared comment prefix, optional labeled metadata
segments (`Technique:`, `Type:`, `Date:`, `School:`), EOS, then zero padding. Values
are tokenized and clipped independently so an early long field cannot consume later
fields. Missing/placeholder values become `missing`. No decoding and re-tokenizing
of a clipped comment is performed. Both conditions receive exactly the same comment
prefix; the control does not fill the unused metadata budget with more comment.
Consequently **the old full-comment runs cannot serve as these budgeted controls**.
Metadata values can still be clipped, which is measured rather than hidden.

### Run four fresh projection-adaptation experiments

In **Fine Tuning (Projection Only)**, select each row below in turn. Restart the
kernel between experiments, select the same `semantic-art` environment, and run
only that section. Keep `SMOKE_TEST = False`, `RESUME_FROM = None`,
`TEXT_POLICY_FILE = "h1_text_policy.json"`, and `SPLIT_DIRECTORY = "artist_disjoint_seed42"`.

| Run | `SPLIT_PROTOCOL` | `TEXT_MODE` |
| --- | --- | --- |
| Official control | `"official"` | `"comment_only"` |
| Official metadata | `"official"` | `"comment_metadata"` |
| Artist-disjoint control | `"artist_disjoint"` | `"comment_only"` |
| Artist-disjoint metadata | `"artist_disjoint"` | `"comment_metadata"` |

Use the same Python environment, CLIP revision, seed, batch size, learning rate,
weight decay, epoch budget and preprocessing. Prefer the same GPU type when available;
hardware differences are recorded in the comparison. All runs start from pretrained
CLIP, not earlier adapted checkpoints. Epoch 0 supplies the corresponding frozen
baseline; each adapted checkpoint is selected by validation MRR. The test partition
is not encoded or scored.

Runs are named `artifacts/h1_<split>_<text_mode>_<id>/`. Each saves the ordinary run
evidence plus `text_policy.json` and `text_audit.json`. The audit includes per-split
comment truncation rates, ordinary 75-content-token truncation rates, field missingness
and clipping rates/lengths, field inclusion counts, and token hashes. Metadata field
statistics in control runs describe potential metadata, while `included_rows` is 0.
The policy and its hash are embedded in config/checkpoints; resume rejects changed
modes, policy, settings or splits. Use `TEXT_MODE = "legacy_comment"` to resume the
earlier full-comment experiments; leave it off for H1.

### Compare completed runs (CPU)

Substitute the four actual run directories printed by the notebook:

```bash
python compare_h1.py --runs \
  artifacts/h1_official_comment_only_ID \
  artifacts/h1_official_comment_metadata_ID \
  artifacts/h1_artist_disjoint_comment_only_ID \
  artifacts/h1_artist_disjoint_comment_metadata_ID \
  --output results/h1_seed42 --plot
```

The comparator checks config/history/checkpoint-selection consistency, exact policy
identity, paired split membership and comment-prefix hashes, environment/preprocessing
agreement, and independently recalculates metrics from rankings. It rejects old
full-comment controls and smoke runs. No model weights, images, or GPU are needed;
`--plot` needs matplotlib. It refuses to replace an existing output directory.

Outputs include metrics for all eight frozen/adapted conditions, absolute and relative
metadata MRR gains, Recall changes in percentage points, a descriptive direction check
for H1, hardware records, and PNG/SVG gain plots. Relative gain is
`100 * (MRR_metadata / MRR_comment_only - 1)`, calculated separately within each split.
The reported difference subtracts the artist-disjoint relative gain from the official
relative gain. Positive values match H1's prediction; zero or negative values do not.
Single-seed, validation-selected differences do not establish statistical significance.
Differences in training/gallery size and composition also prevent isolating artist
overlap as the sole cause. Reserve final test evaluation until development is fixed.

Back up each run and the shared policy, and retain the original splits unchanged.
For a Git handoff, copy the new runs' JSON/CSV evidence under `results/` as with the
previous experiment, including their text policy/audits. Keep model weights outside
Git. The old milestone report generator does not support H1.

H1 CPU checks (synthetic fixtures; no PyTorch installation required):

```bash
python -m unittest discover -s tests -p '*h1*.py' -v
```

## H2 and H3: selective encoder adaptation

Use **`semart_encoder_ablation.ipynb`**, a separate seven-cell training notebook.
The H1 notebook and its run folders are unchanged by this addition. Finish active
H1 runs before replacing files or restarting their kernel on PACE. For encoder
experiments, upload the new notebook, `encoder_adaptation.py`,
`compare_encoder_ablations.py`, and the existing `prepare_splits.py` into the same
remote project folder. No additional package dependencies are required beyond the
working `semantic-art` environment.

### Comparisons and run order

H2 predicts that unfreezing the final **four** blocks of both encoders gives higher
Recall@1/5/10 on the official split but lower Recall@1/5/10 on artist-disjoint data
than unfreezing the final **two** blocks. Both projections train in both conditions.
H3 predicts that image-only adaptation gives higher artist-disjoint Recall@1/5/10
than adapting both encoders with the same selected image blocks. For H3 we fix the
depth to two blocks and reuse H2's artist-disjoint both-encoder reference.

Exactly **five fresh runs** cover both hypotheses; only four are needed for H2:

| Suggested order | Used for | `SPLIT_PROTOCOL` | `ENCODER_MODE` | `UNFREEZE_BLOCKS` |
| --- | --- | --- | --- | ---: |
| 1 | H2 and H3 shared reference | `"artist_disjoint"` | `"both"` | 2 |
| 2 | H3 image-only condition | `"artist_disjoint"` | `"image_only"` | 2 |
| 3 | H2 disjoint four-block condition | `"artist_disjoint"` | `"both"` | 4 |
| 4 | H2 official two-block reference | `"official"` | `"both"` | 2 |
| 5 | H2 official four-block condition | `"official"` | `"both"` | 4 |

H2 can be prioritized by doing runs 1, 3, 4, 5 before run 2. The proposed order above
finishes H3 earlier while building the same H2 evidence. Do not run a second copy of
the shared reference just for H3. If time is limited, describe incomplete hypotheses
honestly rather than inferring missing results.

### What changes and what stays fixed

All encoder runs use **full comment-only inputs with ordinary 77-position CLIP
truncation**, not H1's 35-token prefixes. This isolates the encoder comparisons from
metadata/text-budget changes and follows the original comment-only benchmark.
H1's shorter-comment results cannot substitute for these runs. Each encoder run
recomputes a matched frozen baseline on its own complete validation gallery.

Use pretrained OpenAI CLIP ViT-B/32, float32, batch size 32, AdamW learning rate 1e-5,
weight decay 0.01, clipping norm 1.0, seed 42, and three epochs. Keep preprocessing,
full-gallery ranking, validation-MRR checkpoint selection, and all optimization
settings fixed within each comparison. The earlier checkpoint wins exact MRR ties;
epoch 0 can win. Keep the same environment/CLIP revision for all runs, and preferably
the same GPU type. Keep the original artist-disjoint partition unchanged. The test
partition remains unevaluated.

`encoder_adaptation.py` selects residual blocks by their actual parameter names:

- **Both, final 2:** visual and text blocks 10–11, plus both projections.
- **Both, final 4:** visual and text blocks 8–11, plus both projections.
- **Image-only, final 2:** visual blocks 10–11 and `visual.proj`; every text-side
  parameter, including `text_projection`, remains frozen.

Block numbering is zero-based. Embeddings, visual stem, layer norms outside selected
residual blocks, and logit scale remain frozen in every condition. Layer norms inside
selected blocks train with those blocks. Encoder behavior stays in evaluation mode;
autograd remains enabled for selected parameters. The first optimizer step checks
finite gradients and a nonzero update in each selected block/projection, and exact
unchanged values for every frozen parameter. Zero-gradient individual entries are
allowed; an entire selected block/projection receiving no gradient is rejected.

Expected trainable counts, checked against the actual OpenAI ViT-B/32 architecture:

| Adaptation | Trainable parameters |
| --- | ---: |
| Both encoders, final 2 | 21,135,872 |
| Both encoders, final 4 | 41,616,384 |
| Image-only, final 2 | 14,568,960 |

### Running and recovering on PACE

In the new notebook, choose the run's three settings from the table, then leave:

```python
SMOKE_TEST = False
RESUME_FROM = None
```

Select the working `semantic-art` kernel and run its seven cells in order. Restart
the kernel between conditions. No H1 policy generation or H1 text-helper upload is
needed for this notebook. A new run directory is created under
`artifacts/encoder_<split>_<mode>_<depth>blocks_<id>/`. Wait for final restored-metric
verification before considering a condition complete.

For a quick implementation/memory smoke check, set `SMOKE_TEST = True`. This uses
128 training / 64 validation pairs for one epoch and creates a separate run folder.
Those scores are not comparable with the full gallery. Return `SMOKE_TEST = False`
and `RESUME_FROM = None` before the full run. Do not change batch size for only one
condition after an out-of-memory error; choose a common feasible size and rerun the
paired conditions if a change is required.

Measure the first full training epoch and validation pass using `history.json`.
The logs include training/validation seconds and peak allocated GPU bytes. Request
time based on those measurements; CPU image loading, GPU type, and selected encoder
depth affect duration. No GPU runtime has been measured locally for these methods.

To resume an interrupted run, set `RESUME_FROM` to its absolute `last_training.pt`
path, keep its split, mode, block depth, and other settings unchanged, then rerun all
seven cells. Resume starts after the last completed epoch and repeats a partial
epoch. The total epoch budget may be increased deliberately, but paired comparisons
must use the same budget. Existing H1/projection-only checkpoints cannot be used as
encoder checkpoints. Each fresh condition must start from pretrained CLIP.

### Checkpoints and evidence

The old projection-only checkpoint format is insufficient once encoder blocks train.
The new schema saves **every trainable encoder and projection parameter**, selected
parameter names/shapes, and the configured adaptation specification:

- `best_trainable.pt`: selected trainable weights, metrics, config, split identity.
- `last_training.pt`: current trainable weights, optimizer, RNG/shuffle states,
  history, first-step audit, and embedded best state for consistent recovery.
- `adaptation_spec.json`: selected indices, exact parameter names/shapes and count.
- Usual `config.json`, `split_manifest.json`, `provenance.json`, `history.json`,
  `update_checks.json`, `summary.json`, and baseline/epoch/best ranking CSV files.

Restoration reloads the unchanged base CLIP checkpoint, then all saved trainable
weights; it rejects missing/extra names, incorrect tensor shapes/dtypes, non-finite
weights, or a changed adaptation specification. Final validation re-evaluates the
selected weights and checks reproduction of its metrics. Back up the complete run
folder: encoder checkpoints are substantially larger than projection-only adapters
and remain outside Git. Small JSON/CSV evidence can be copied into `results/` later.

### H2/H3 comparison commands

Replace the placeholder directory names with your completed runs. Comparison needs
only their JSON/CSV files, not images, checkpoints, model downloads, or a GPU.

```bash
python compare_encoder_ablations.py --hypothesis h2 --runs \
  artifacts/encoder_official_both_2blocks_ID \
  artifacts/encoder_official_both_4blocks_ID \
  artifacts/encoder_artist_disjoint_both_2blocks_ID \
  artifacts/encoder_artist_disjoint_both_4blocks_ID \
  --output results/h2_seed42 --plot

python compare_encoder_ablations.py --hypothesis h3 --runs \
  artifacts/encoder_artist_disjoint_both_2blocks_ID \
  artifacts/encoder_artist_disjoint_image_only_2blocks_ID \
  --output results/h3_seed42 --plot
```

The comparator verifies the required conditions, matched optimization and input
settings, environment/preprocessing, paired split identity, trainable specifications,
first-step audit, history/selection consistency, and metrics recalculated from saved
ranks. H3 also requires identical image-side trainable names/shapes. Hardware is
recorded even if it differs. The commands refuse to overwrite existing result folders.

Outputs: frozen/adapted metrics, within-split Recall differences in percentage points,
MRR differences and gains over each run's own frozen baseline, logged compute/memory
summaries, and optional PNG/SVG Recall plots. H2 checks four-minus-two Recall changes
for a positive sign on official data and a negative sign on disjoint data. H3 checks
image-only-minus-both for a positive sign at all three Recall cutoffs. Ties and mixed
directions are reported explicitly. These single-seed validation comparisons do not
establish significance; keep final test evaluation separate.

CPU checks (PyTorch required for encoder/autograd and notebook integration tests):

```bash
python -m unittest discover -s tests -p 'test_encoder*.py' -v
python -m unittest discover -s tests -p 'test_compare_encoder_ablations.py' -v
```

## Final-report figures

The [figure pack](results/final_report_figures/README.md) contains verified,
large-text PNG/SVG figures for the final report. Use the method overview in Methods,
the H1-H3 summary in Results, and the validation/test ordering plot in Discussion.
Training curves and the original-run qualitative success/failure panel are optional.
The [placement guide](results/final_report_figures/placement.md),
[full captions](results/final_report_figures/captions.md), and
[LaTeX figure blocks](results/final_report_figures/insert_figures.tex) explain insertion
and interpretation. Regenerate with `python final_report_figures.py`; no GPU,
model weights, original images, or new training are needed.

## Test evaluation, artist-name audit and qualitative examples

Run from the project folder on PACE. Only `evaluate_test.py` needs a GPU (about 15
minutes; a CPU session also works, just slower). Each script refuses to overwrite an
existing output folder.

```bash
# Test sets, run once after validation choices are fixed
python evaluate_test.py --runs artifacts/encoder_* --output results/test_seed42
# Same models with each comment's own artist name replaced by "the artist"
python evaluate_test.py --runs artifacts/encoder_* --output results/test_masked_seed42 \
    --mask-artist-names --compare-to results/test_seed42/test_metrics.csv
# How many comments name their own artist (CPU)
python audit_artist_mentions.py --output results/artist_mentions
# Rule-selected qualitative examples from the test rankings (CPU, needs SemArt images)
python qualitative_examples.py --output results/qualitative_test
```

`evaluate_test.py` scores each run only on its own split's test set, because both
splits contain the same paintings. Name matching in the audit and in masking uses the
capitalized part of SemArt's `AUTHOR` field, so anglicized names (e.g. "Titian") are
not counted; the counts are a lower bound.
