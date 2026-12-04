"""Test-set evaluation for our H2/H3 runs.

This is the last step after training. For each split, we score frozen CLIP on the
test set as a baseline, then load each run's best checkpoint (the epoch picked by
validation MRR) and score it on the same test set.

Official-split runs only get tested on the official test set, and artist-disjoint
runs only on the artist-disjoint test set. We don't cross them over because the two
splits are just different arrangements of the same paintings, so an official-split
model has already trained on a lot of the artist-disjoint test images.

We only run this once, after all our choices are final. Don't change anything and
rerun it based on these numbers.

Example (run from the project folder on PACE):
    python evaluate_test.py --runs artifacts/encoder_* --output results/test_seed42

Uses batch size 32 and float32, same as validation in the training notebooks.
"""
import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import clip
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from encoder_adaptation import configure_model, restore_trainable
from prepare_splits import load_artist_disjoint, load_training_metadata, read_table, sha256

CHECKPOINT = "ViT-B/32"
METRIC_KEYS = ("num_queries", "gallery_size", "recall@1", "recall@5", "recall@10", "mrr")


class SemArtPairs(Dataset):
    """Image + comment pairs, preprocessed the same way as in the training notebook
    (CLIP image preprocessing, comments cut off at 77 tokens)."""

    def __init__(self, rows, images_root, preprocess):
        self.rows = rows
        self.images_root = images_root
        self.preprocess = preprocess

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.images_root / row["IMAGE_FILE"]) as source:
            image = self.preprocess(source.convert("RGB"))
        tokens = clip.tokenize([row["DESCRIPTION"]], truncate=True)[0]
        return image, tokens, row["IMAGE_FILE"]


@torch.inference_mode()
def evaluate_retrieval(model, loader, device):
    """Same ranking as the notebook: every query is ranked against the whole gallery,
    and ties go to whichever painting comes first."""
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
    # Fresh pretrained CLIP each time, so one run's weights never leak into the next.
    model, preprocess = clip.load(CHECKPOINT, device=device, download_root=str(cache_dir), jit=False)
    return model.float(), preprocess


def load_split(semart_root, protocol, split_dir):
    """Load the train/val rows (to check against each run) and the test rows for a split.
    Also makes sure no test painting (or test artist, for artist-disjoint) shows up
    in training or validation."""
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
    """Skip anything we shouldn't report: smoke tests, unfinished runs, or runs that
    aren't H2/H3 encoder runs. Checked up front so we don't waste GPU time."""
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
    parser.add_argument("--batch-size", type=int, default=32)  # matches validation in the notebooks
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    # Test results only get computed once, so never overwrite an existing results folder.
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; choose a new folder (test results are run once).")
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
    # Go split by split: frozen baseline first, then every run trained on that split.
    protocols = sorted({summary["config"]["split_protocol"] for _, summary, _ in runs})
    for protocol in protocols:
        train_rows, val_rows, identity, test_rows, test_identity = load_split(semart_root, protocol, split_dir)
        missing = [r["IMAGE_FILE"] for r in test_rows if not (images_root / r["IMAGE_FILE"]).is_file()]
        assert not missing, f"Missing test images: {missing[:5]}"
        splits_done[protocol] = {"test_pairs": len(test_rows), **test_identity}

        base_model, preprocess = load_base_model(device, cache_dir)
        loader = DataLoader(SemArtPairs(test_rows, images_root, preprocess), batch_size=args.batch_size,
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
            # Make sure this run trained on exactly the same train/val data we just loaded.
            assert manifest["train_ids"] == [r["IMAGE_FILE"] for r in train_rows], f"{run_dir}: train IDs differ"
            assert manifest["val_ids"] == [r["IMAGE_FILE"] for r in val_rows], f"{run_dir}: val IDs differ"
            for key, value in identity.items():
                assert manifest.get(key) == value, f"{run_dir}: split identity differs ({key})"

            # Unfreeze the same blocks the run trained, then load its saved weights into them.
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
    # Star the model we would pick for each split based on validation MRR (not test scores).
    table["validation_selected"] = False
    for protocol in protocols:
        adapted = table[(table["split"] == protocol) & (table["method"] != "frozen")]
        if len(adapted):
            table.loc[adapted["val_mrr"].idxmax(), "validation_selected"] = True
    table.to_csv(args.output / "test_metrics.csv", index=False)

    lines = ["# Held-out test results (seed 42)", "",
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
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("\n".join(lines))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
