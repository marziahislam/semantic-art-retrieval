"""Qualitative test examples: frozen CLIP vs. our best model per split (no GPU needed).

Picks the median example in each category (improved, worsened, visual failure,
contextual failure) so nothing is hand-picked, and compares scores for our most
visual vs. most contextual comments.

    python qualitative_examples.py --output results/qualitative_test
"""
import argparse
import json
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from audit_artist_mentions import artist_names, plain
from prepare_splits import read_table

VISUAL_WORDS = set("""
red blue green yellow gold golden white black brown grey gray pink purple orange silver
colour colours color colors light lit shadow shadows dark bright foreground background
sky clouds cloud tree trees river sea water landscape mountain mountains hill hills field
figure figures face faces hand hands head eyes hair body naked nude dress dressed robe
cloak wearing wears holding holds seated sitting standing kneeling lying left right
centre center middle corner composition horse horses dog dogs table window room interior
flowers fruit still-life boat boats ship ships building buildings street bridge city town
crowd child children woman women man men girl boy angel angels landscape portrait
""".split())
CONTEXT_WORDS = set("""
commissioned commission century centuries born died death pupil pupils apprentice workshop
studio patron patrons influence influenced period career attributed attribution signed
dated documented inventory chapel church cathedral monastery king queen pope duke duchess
prince cardinal emperor court collection collector museum exhibited exhibition salon
letter letters wrote writer contemporary contemporaries biography trained training
academy guild married father son brother family sold bought purchased acquired
restored restoration version versions copy copies original tradition reformation
revolution war years later early late
""".split())


def content_score(text):
    """Rough score: positive = mostly visual, negative = mostly history/context."""
    words = re.findall(r"[a-z-]+", plain(text))
    if not words:
        return 0.0
    visual = sum(w in VISUAL_WORDS for w in words)
    context = sum(w in CONTEXT_WORDS for w in words)
    return (visual - context) / len(words)


def names_artist(text, author):
    names = artist_names(author)
    if not names:
        return False
    pattern = re.compile(r"(?<![a-z])(" + "|".join(re.escape(n) for n in names) + r")(?![a-z])")
    return bool(pattern.search(plain(text)))


def load_test_rows(root, split, split_dir):
    if split == "official":
        _, rows = read_table(root / "SemArt" / "semart_test.csv", "cp1252")
    else:
        _, rows = read_table(root / "splits" / split_dir / "test.tsv", "utf-8")
    return pd.DataFrame(rows).set_index("IMAGE_FILE")


def recall_summary(ranks):
    return {"recall@1": (ranks <= 1).mean(), "recall@10": (ranks <= 10).mean(), "mrr": (1 / ranks).mean()}


def median_pick(frame, sort_cols):
    if frame.empty:
        return None
    ordered = frame.sort_values(sort_cols + ["query_id"])
    return ordered.iloc[len(ordered) // 2]


def draw_example(row, meta, images_root, method, split, category, out_path):
    fig = plt.figure(figsize=(12, 7.5))
    grid = fig.add_gridspec(2, 4, left=.07, right=.99, bottom=.10, top=.70, wspace=.12, hspace=.5)
    fig.suptitle(f"{split} test set: frozen CLIP vs. {method} ({category.replace('_', ' ')})", y=.99, fontsize=14)
    excerpt = textwrap.shorten(" ".join(str(meta.loc[row.query_id, "DESCRIPTION"]).split()), width=370, placeholder=" …")
    fig.text(.07, .93, "Query comment (excerpt):\n" + textwrap.fill(excerpt, width=125), va="top", fontsize=10, linespacing=1.4)

    def show(ax, filename, title, correct):
        with Image.open(images_root / filename) as source:
            ax.imshow(source.convert("RGB"))
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#15803d" if correct else "#cbd5e1")
            spine.set_linewidth(3 if correct else 1)
        ax.set_title(title, fontsize=9, pad=7)

    show(fig.add_subplot(grid[:, 0]), row.query_id,
         "Paired painting\n" + textwrap.fill(str(meta.loc[row.query_id, "TITLE"]), 26), True)
    for i, (label, ids, rank) in enumerate([("Frozen", row.top5_frozen, row.rank_frozen),
                                             ("Adapted", row.top5_adapted, row.rank_adapted)]):
        for j, filename in enumerate(json.loads(ids)[:3]):
            title = textwrap.shorten(str(meta.loc[filename, "TITLE"]), width=48, placeholder="…")
            show(fig.add_subplot(grid[i, j + 1]), filename,
                 f"{label} #{j + 1} | paired rank {int(rank)}\n" + textwrap.fill(title, 25), filename == row.query_id)
    fig.text(.07, .025, f"Query {row.query_id}. Green border = paired painting. Ranks are over the full test gallery; "
             "top 3 shown.\nText is a display excerpt; the model saw the first 77 tokens. "
             "Picked by fixed rule (median of category).", fontsize=8, color="#334155")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-results", type=Path, default=Path("results/test_seed42"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--split-directory", default="artist_disjoint_seed42")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; choose a new folder.")

    root = args.project_root
    metrics = pd.read_csv(args.test_results / "test_metrics.csv")
    figures = args.output / "figures"
    figures.mkdir(parents=True)

    breakdown, selected = [], []
    for split in sorted(metrics["split"].unique()):
        chosen = metrics[(metrics["split"] == split) & metrics["validation_selected"]]
        assert len(chosen) == 1, f"No validation-selected model for {split}"
        method = chosen.iloc[0]["method"]
        frozen = pd.read_csv(args.test_results / "rankings" / f"{split}_frozen.csv")
        adapted = pd.read_csv(args.test_results / "rankings" / f"{split}_{method}.csv")
        paired = frozen.merge(adapted, on="query_id", suffixes=("_frozen", "_adapted"))
        assert len(paired) == len(frozen) == len(adapted), "Rankings cover different queries."
        paired = paired.rename(columns={"correct_rank_frozen": "rank_frozen", "correct_rank_adapted": "rank_adapted",
                                        "top5_image_ids_frozen": "top5_frozen", "top5_image_ids_adapted": "top5_adapted"})
        meta = load_test_rows(root, split, args.split_directory)
        assert set(paired["query_id"]) <= set(meta.index), "Rankings and test metadata don't match."
        paired["content_score"] = [content_score(meta.loc[q, "DESCRIPTION"]) for q in paired["query_id"]]
        paired["names_artist"] = [names_artist(meta.loc[q, "DESCRIPTION"], meta.loc[q, "AUTHOR"]) for q in paired["query_id"]]
        paired["rank_gain"] = paired["rank_frozen"] - paired["rank_adapted"]

        # Most visual vs. most contextual 25% of comments.
        low, high = paired["content_score"].quantile([.25, .75])
        for group, frame in [("most visual 25%", paired[paired["content_score"] >= high]),
                             ("most contextual 25%", paired[paired["content_score"] <= low]),
                             ("all", paired)]:
            for model, col in [("frozen", "rank_frozen"), (method, "rank_adapted")]:
                breakdown.append({"split": split, "comments": group, "model": model, "n": len(frame),
                                  **recall_summary(frame[col])})

        both_miss = paired[(paired["rank_frozen"] > 10) & (paired["rank_adapted"] > 10)]
        groups = {
            "improved": (paired[(paired["rank_frozen"] > 1) & (paired["rank_adapted"] == 1)], ["rank_gain"]),
            "worsened": (paired[paired["rank_adapted"] > paired["rank_frozen"]], ["rank_gain"]),
            "visual_failure": (both_miss[both_miss["content_score"] >= high], ["rank_adapted"]),
            "contextual_failure": (both_miss[both_miss["content_score"] <= low], ["rank_adapted"]),
        }
        for category, (frame, sort_cols) in groups.items():
            row = median_pick(frame, sort_cols)
            if row is None:
                continue
            name = f"{split}_{category}.png"
            draw_example(row, meta, root / "SemArt" / "Images", method, split, category, figures / name)
            selected.append({"split": split, "category": category, "query_id": row.query_id, "model": method,
                             "rank_frozen": int(row.rank_frozen), "rank_adapted": int(row.rank_adapted),
                             "content_score": round(float(row.content_score), 3),
                             "names_artist": bool(row.names_artist), "category_size": len(frame),
                             "figure": f"figures/{name}",
                             "excerpt": textwrap.shorten(" ".join(str(meta.loc[row.query_id, "DESCRIPTION"]).split()),
                                                         width=220, placeholder=" …")})

    table = pd.DataFrame(breakdown)
    table.to_csv(args.output / "content_breakdown.csv", index=False)
    (args.output / "selected_examples.json").write_text(json.dumps(
        {"rule": "Median case in each category (ties by query ID); test rankings of frozen CLIP vs. the "
                 "validation-selected model per split.", "examples": selected}, indent=2) + "\n")

    lines = ["# Qualitative test examples", "",
             "Frozen CLIP vs. each split's validation-selected model, on the test sets.",
             "Examples are the median case in each category, not hand-picked.", "",
             "## Visual vs. contextual comments", "",
             "Comments are scored by a rough word list (visible things like colors, figures, objects vs.",
             "history like commissions, dates, patrons). Recall in percent.", "",
             "| Split | Comments | Model | n | R@1 | R@10 | MRR |", "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in table.to_dict("records"):
        lines.append(f"| {r['split']} | {r['comments']} | {r['model']} | {r['n']} | {100 * r['recall@1']:.2f} | "
                     f"{100 * r['recall@10']:.2f} | {r['mrr']:.4f} |")
    lines += ["", "## Selected examples", ""]
    for s in selected:
        lines += [f"### {s['split']}: {s['category'].replace('_', ' ')}", "",
                  f"![{s['category']}]({s['figure']})", "",
                  f"Query `{s['query_id']}`: frozen rank {s['rank_frozen']}, {s['model']} rank {s['rank_adapted']}. "
                  f"Names its artist: {'yes' if s['names_artist'] else 'no'}. "
                  f"Picked from {s['category_size']} queries in this category.", "",
                  f"> {s['excerpt']}", ""]
    (args.output / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12 + len(table)]))
    print(f"\n{len(selected)} example figures saved to {figures}")


if __name__ == "__main__":
    main()
