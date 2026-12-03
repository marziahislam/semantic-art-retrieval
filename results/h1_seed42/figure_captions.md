# H1 figure caption

## metadata_mrr_gain

Relative change in validation MRR from adding technique, type, date and school to a
matched 35-token comment prefix after projection-only CLIP ViT-B/32 adaptation.
Official split: +20.86%; artist-disjoint split: +27.30%. Each comparison uses the
same training pairs, query IDs, candidate gallery, token policy and optimization
settings within its split; checkpoints are selected by validation MRR. Both models
are trained for three epochs with seed 42. The official gallery contains 1,069
paintings and the artist-disjoint gallery 2,089. These single-seed validation gains
oppose H1's predicted relative-gain direction but do not establish significance or
isolate artist overlap from other split/hardware differences. No error bars or
held-out test claims are implied.
