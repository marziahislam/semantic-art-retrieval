"""Test-set evaluation for our H2/H3 runs. Run once, after all choices are final.

Scores frozen CLIP and each run's best checkpoint on its own split's test set
(no cross-split testing, since both splits contain the same paintings).
--mask-artist-names swaps each comment's artist name for "the artist" (no retraining).

    python evaluate_test.py --runs artifacts/encoder_* --output results/test_seed42
    python evaluate_test.py --runs artifacts/encoder_* --output results/test_masked_seed42 \
        --mask-artist-names --compare-to results/test_seed42/test_metrics.csv
"""
import argparse
import importlib.metadata
import json
import re
import sys
import unicodedata
from pathlib import Path

import clip
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from audit_artist_mentions import artist_names
from encoder_adaptation import configure_model, restore_trainable
from prepare_splits import artist_key, load_artist_disjoint, load_training_metadata, read_table, sha256, unknown_artist

CHECKPOINT = "ViT-B/32"
METRIC_KEYS = ("num_queries", "gallery_size", "recall@1", "recall@5", "recall@10", "mrr")
PLACEHOLDER = "the artist"


def mask_artist(text, author):
    """Swap the comment's own artist name for "the artist"; everything else stays."""
    names = artist_names(author)
    if not names or unknown_artist(artist_key(author)):
        return text, 0
    # Search a lowercase, accent-free copy, but replace in the original text.
    chars, origin = [], []
    for i, c in enumerate(text):
        for d in unicodedata.normalize("NFKD", c):
            if not unicodedata.combining(d):
                for low in d.lower():
                    chars.append(low)
                    origin.append(i)
    pattern = re.compile(r"(?<![a-z])(" + "|".join(re.escape(n) for n in names) + r")(?![a-z])")
    spans = [(origin[m.start()], origin[m.end() - 1] + 1) for m in pattern.finditer("".join(chars))]
    for start, end in reversed(spans):
        text = text[:start] + PLACEHOLDER + text[end:]
    return text, len(spans)


class SemArtPairs(Dataset):
    """Image + comment pairs, preprocessed like the training notebook."""

    def __init__(self, rows, images_root, preprocess, mask_names=False):
        self.rows = rows
        self.images_root = images_root
        self.preprocess = preprocess
        self.mask_names = mask_names

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.images_root / row["IMAGE_FILE"]) as source:
            image = self.preprocess(source.convert("RGB"))
        comment = row["DESCRIPTION"]
        if self.mask_names:
            comment, _ = mask_artist(comment, row["AUTHOR"])
        tokens = clip.tokenize([comment], truncate=True)[0]
        return image, tokens, row["IMAGE_FILE"]


@torch.inference_mode()
def evaluate_retrieval(model, loader, device):
    """Same ranking and metrics as the notebook."""
    model.eval()
    image_batches, text_batches, artwork_ids = [], [], []
    for images, tokens, filenames in loader:
        image_batches.append(F.normalize(model.encode_image(images.to(device)).float(), dim=-1).cpu())
        text_batches.append(F.normalize(model.encode_text(tokens.to(device)).float(), dim=-1).cpu())
        artwork_ids.extend(filenames)
    assert artwork_ids and len(artwork_ids) == len(set(artwork_ids))
    image_features, text_features = torch.cat(image_batches), torch.cat(text_batches)
    assert torch.isfinite(image_features).all() and torch.isfinite(text_features).all()
    similarities = text_features @ image_features.T
    ranked = similarities.argsort(dim=1, descending=True, stable=True)
    matches = ranked == torch.arange(len(artwork_ids))[:, None]
    assert matches.sum(dim=1).eq(1).all()
    ranks = matches.long().argmax(dim=1) + 1
    metrics = {
        "num_queries": len(artwork_ids), "gallery_size": len(artwork_ids),
        "recall@1": (ranks <= 1).float().mean().item(),
        "recall@5": (ranks <= 5).float().mean().item(),
        "recall@10": (ranks <= 10).float().mean().item(),
        "mrr": ranks.float().reciprocal().mean().item(),
    }
    rows = []
    for i, artwork_id in enumerate(artwork_ids):
        top = ranked[i, :5].tolist()
        rows.append({
            "query_id": artwork_id, "correct_rank": int(ranks[i]),
            "top5_image_ids": json.dumps([artwork_ids[j] for j in top]),
            "top5_similarities": json.dumps([float(similarities[i, j]) for j in top]),
        })
    return metrics, pd.DataFrame(rows)


def load_base_model(device, cache_dir):
    # Fresh CLIP each time so runs don't affect each other.
    model, preprocess = clip.load(CHECKPOINT, device=device, download_root=str(cache_dir), jit=False)
    return model.float(), preprocess


def load_split(semart_root, protocol, split_dir):
    """Load a split's train/val/test rows and check test doesn't overlap train/val."""
    train_rows, val_rows, identity = load_training_metadata(semart_root, protocol=protocol, split_dir=split_dir)
    if protocol == "official":
        test_path = semart_root / "semart_test.csv"
        _, test_rows = read_table(test_path, "cp1252")
        test_identity = {"metadata_sha256": sha256(test_path)}
    else:
        partitions, manifest = load_artist_disjoint(semart_root, split_dir)
        test_rows = partitions["test"]
        test_identity = {"partition_sha256": manifest["partition_sha256"]["test"]}
    test_ids = [row["IMAGE_FILE"] for row in test_rows]
    assert len(test_ids) == len(set(test_ids)), "Duplicate test IDs."
    seen = {row["IMAGE_FILE"] for row in train_rows} | {row["IMAGE_FILE"] for row in val_rows}
    assert seen.isdisjoint(test_ids), "Test images overlap training/validation images."
    if protocol == "artist_disjoint":
        seen_artists = {row["ARTIST_GROUP"] for row in train_rows} | {row["ARTIST_GROUP"] for row in val_rows}
        assert seen_artists.isdisjoint(row["ARTIST_GROUP"] for row in test_rows), "Test artists overlap."
    return train_rows, val_rows, identity, test_rows, test_identity


def check_run(run_dir):
    """Reject smoke tests, unfinished runs, and non-H2/H3 runs."""
    summary_path, checkpoint_path = run_dir / "summary.json", run_dir / "best_trainable.pt"
    if not summary_path.is_file() or not checkpoint_path.is_file():
        raise SystemExit(f"{run_dir}: missing summary.json or best_trainable.pt (unfinished run?).")
    summary = json.loads(summary_path.read_text())
    config = summary["config"]
    if config.get("experiment") != "encoder_ablations" or config.get("checkpoint_schema") != 2:
        raise SystemExit(f"{run_dir}: not an encoder-ablation run.")
    if config.get("smoke_test"):
        raise SystemExit(f"{run_dir}: smoke-test run; its scores are not reportable.")
    if not summary.get("checkpoint_reproduced"):
        raise SystemExit(f"{run_dir}: validation checkpoint was not verified.")
    return summary, checkpoint_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--split-directory", default="artist_disjoint_seed42")
    parser.add_argument("--batch-size", type=int, default=32)  # same as validation
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mask-artist-names", action="store_true",
                        help="swap each comment's own artist name for 'the artist' before scoring")
    parser.add_argument("--compare-to", type=Path,
                        help="normal (unmasked) test_metrics.csv, to show how much masking changed each score")
    args = parser.parse_args()

    # Never overwrite test results.
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; choose a new folder (test results are run once).")
    if args.compare_to and not args.mask_artist_names:
        raise SystemExit("--compare-to only makes sense together with --mask-artist-names.")
    if args.compare_to and not args.compare_to.is_file():
        raise SystemExit(f"{args.compare_to} not found.")
    runs = [(run_dir, *check_run(run_dir)) for run_dir in args.runs]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: no GPU found; this will be slow.", file=sys.stderr)

    root = args.project_root
    semart_root, images_root = root / "SemArt", root / "SemArt" / "Images"
    split_dir = root / "splits" / args.split_directory
    cache_dir = root / "cache"
    args.output.mkdir(parents=True)
    rankings_dir = args.output / "rankings"
    rankings_dir.mkdir()

    results, splits_done = [], {}
    # Per split: frozen baseline, then each run trained on it.
    protocols = sorted({summary["config"]["split_protocol"] for _, summary, _ in runs})
    for protocol in protocols:
        train_rows, val_rows, identity, test_rows, test_identity = load_split(semart_root, protocol, split_dir)
        missing = [r["IMAGE_FILE"] for r in test_rows if not (images_root / r["IMAGE_FILE"]).is_file()]
        assert not missing, f"Missing test images: {missing[:5]}"
        splits_done[protocol] = {"test_pairs": len(test_rows), **test_identity}
        if args.mask_artist_names:
            changed = sum(mask_artist(r["DESCRIPTION"], r["AUTHOR"])[1] > 0 for r in test_rows)
            splits_done[protocol]["comments_with_name_masked"] = changed
            print(f"[{protocol}] masking artist names in {changed} of {len(test_rows)} test comments")

        base_model, preprocess = load_base_model(device, cache_dir)
        loader = DataLoader(SemArtPairs(test_rows, images_root, preprocess, args.mask_artist_names), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        metrics, rankings = evaluate_retrieval(base_model, loader, device)
        rankings.to_csv(rankings_dir / f"{protocol}_frozen.csv", index=False)
        results.append({"split": protocol, "method": "frozen", "run": "", "val_mrr": None, **metrics})
        print(f"[{protocol}] frozen CLIP: {metrics}")
        del base_model

        for run_dir, summary, checkpoint_path in runs:
            config = summary["config"]
            if config["split_protocol"] != protocol:
                continue
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            manifest = saved["split_manifest"]
            # Check the run used the same train/val data.
            assert manifest["train_ids"] == [r["IMAGE_FILE"] for r in train_rows], f"{run_dir}: train IDs differ"
            assert manifest["val_ids"] == [r["IMAGE_FILE"] for r in val_rows], f"{run_dir}: val IDs differ"
            for key, value in identity.items():
                assert manifest.get(key) == value, f"{run_dir}: split identity differs ({key})"

            # Load the run's trained weights into fresh CLIP.
            model, _ = load_base_model(device, cache_dir)
            parameters, names, spec = configure_model(model, config["encoder_mode"], config["unfreeze_blocks"])
            assert saved["adaptation_spec"] == spec, f"{run_dir}: trainable parameter selection differs"
            restore_trainable(parameters, names, saved["trainable_weights"])
            model.requires_grad_(False)
            metrics, rankings = evaluate_retrieval(model, loader, device)
            label = f"{config['encoder_mode']}_{config['unfreeze_blocks']}blocks"
            rankings.to_csv(rankings_dir / f"{protocol}_{label}.csv", index=False)
            results.append({"split": protocol, "method": label, "run": run_dir.name,
                            "selected_epoch": summary["best_epoch"],
                            "val_mrr": summary["best_metrics"]["mrr"], **metrics})
            print(f"[{protocol}] {label} ({run_dir.name}): {metrics}")
            del model

    table = pd.DataFrame(results)
    # Star each split's best model by validation MRR.
    table["validation_selected"] = False
    for protocol in protocols:
        adapted = table[(table["split"] == protocol) & (table["method"] != "frozen")]
        if len(adapted):
            table.loc[adapted["val_mrr"].idxmax(), "validation_selected"] = True
    table.to_csv(args.output / "test_metrics.csv", index=False)

    title = "# Test results with artist names masked (seed 42)" if args.mask_artist_names else "# Held-out test results (seed 42)"
    lines = [title, "",
             "Recall is in percent. Each run is restored from its validation-selected checkpoint.",
             "`*` marks, per split, the adapted configuration with the highest validation MRR.",
             "Compare rows only within a split: gallery sizes and training sets differ.", "",
             "| Split | Method | Gallery | R@1 | R@5 | R@10 | MRR | Val MRR |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in table.to_dict("records"):
        star = " *" if row["validation_selected"] else ""
        val = "" if pd.isna(row["val_mrr"]) else f"{row['val_mrr']:.4f}"
        lines.append(f"| {row['split']} | {row['method']}{star} | {row['gallery_size']} | "
                     f"{100 * row['recall@1']:.2f} | {100 * row['recall@5']:.2f} | "
                     f"{100 * row['recall@10']:.2f} | {row['mrr']:.4f} | {val} |")
    if args.mask_artist_names:
        lines += ["", f"We swapped each comment's own artist name for \"{PLACEHOLDER}\" before scoring. Nothing was retrained."]
        lines += [f"- {p}: {d['comments_with_name_masked']} of {d['test_pairs']} test comments changed"
                  for p, d in splits_done.items()]
    if args.compare_to:
        before = pd.read_csv(args.compare_to)
        merged = table.merge(before, on=["split", "method"], suffixes=("", "_unmasked"))
        assert len(merged) == len(table), "Unmasked results don't cover the same models."
        for key in ("recall@1", "recall@5", "recall@10", "mrr"):
            merged[f"{key}_change"] = merged[key] - merged[f"{key}_unmasked"]
        merged.to_csv(args.output / "masking_comparison.csv", index=False)
        lines += ["", "## Masked minus unmasked", "",
                  "Negative means the score dropped when names were hidden. Recall is in percentage points.", "",
                  "| Split | Method | R@1 | R@5 | R@10 | MRR | MRR unmasked -> masked |",
                  "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
        for row in merged.to_dict("records"):
            lines.append(f"| {row['split']} | {row['method']} | {100 * row['recall@1_change']:+.2f} | "
                         f"{100 * row['recall@5_change']:+.2f} | {100 * row['recall@10_change']:+.2f} | "
                         f"{row['mrr_change']:+.4f} | {row['mrr_unmasked']:.4f} -> {row['mrr']:.4f} |")
    lines += ["", "Single seed; no significance claims. These numbers were computed once after all",
              "development choices were fixed and must not be used for further tuning."]
    (args.output / "README.md").write_text("\n".join(lines) + "\n")

    versions = {}
    for package in ("torch", "torchvision", "clip"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    provenance = {
        "runs": [str(run_dir) for run_dir, _, _ in runs], "splits": splits_done,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cuda_runtime": torch.version.cuda, "packages": versions, "checkpoint": CHECKPOINT,
        "input_policy": "clip_tokenize_description_truncate_77",
        "batch_size": args.batch_size, "dtype": "float32",
        "artist_names_masked": args.mask_artist_names,
        "mask_placeholder": PLACEHOLDER if args.mask_artist_names else None,
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("\n".join(lines))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
