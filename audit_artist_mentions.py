"""Count how often a painting's comment mentions its own artist's name (CPU only).

We promised this in the milestone (Section 5.3): if comments name the artist, the
model could match on the name instead of what the painting looks like. This script
just measures how often that happens. It doesn't change any data or splits.

How matching works: SemArt's AUTHOR field puts the main name in capitals
(e.g. "GOGH, Vincent van", "LEONARDO da Vinci", "VAN DYCK, Anthony"), so we take that
capitalized part (and each word of it, minus particles like "van"/"de") and look for
it as a whole word in the comment, ignoring case and accents. Unknown/anonymous artists and generic labels like "MASTER of ..." are skipped.

This is a lower bound: English versions of names ("Raphael" for RAFFAELLO Sanzio,
"Titian" for TIZIANO Vecellio) aren't caught, and neither are first-name-only mentions.

If the clip package is installed, we also check whether the name falls inside the
first 77 tokens, since anything after that gets cut off and the model never sees it.

Example (run from the project folder; no GPU needed):
    python audit_artist_mentions.py --output results/artist_mentions
"""
import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

from prepare_splits import load_artist_disjoint, read_sources, unknown_artist

# Capitalized names that are labels, not a specific person.
GENERIC_NAMES = {"MASTER", "UNKNOWN", "ANONYMOUS", "ANON", "UNIDENTIFIED", "WORKSHOP", "FRENCH",
                 "ITALIAN", "GERMAN", "FLEMISH", "DUTCH", "SPANISH", "ENGLISH", "NETHERLANDISH"}
MIN_NAME_LENGTH = 4  # skip very short names, which mostly cause false matches


def plain(text):
    """Lowercase and strip accents so 'Dürer' matches 'DURER'."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


PARTICLES = {"van", "von", "de", "di", "da", "del", "della", "der", "den", "la", "le", "ter", "y", "du", "dos"}


def artist_names(author):
    """Names to look for, from the capitalized part of AUTHOR.

    'GOGH, Vincent van' -> ['gogh'];  'GOYA Y LUCIENTES, Francisco' -> ['goya y lucientes', 'goya', 'lucientes'];
    'VAN DYCK, Anthony' -> ['van dyck', 'dyck'];  'MASTER of Flemalle' -> [] (generic label).
    """
    words = []
    for token in (author or "").split(",")[0].split():
        letters = re.sub(r"[^A-Za-zÀ-ÿ]", "", token)
        if letters and letters.upper() == letters:
            words.append(plain(token).strip(" ."))
        else:
            break
    if not words or words[0].upper() in GENERIC_NAMES:
        return []
    names = [" ".join(words)] if len(words) > 1 else []
    names += [w for w in words if w not in PARTICLES and len(w) >= MIN_NAME_LENGTH]
    return [n for n in dict.fromkeys(names) if len(n.replace(" ", "")) >= MIN_NAME_LENGTH]


def load_truncator():
    """Return a function giving the text CLIP actually sees (first 77 tokens), if clip is installed."""
    try:
        from clip.simple_tokenizer import SimpleTokenizer
    except ImportError:
        return None
    tokenizer = SimpleTokenizer()
    # 77 tokens includes the start and end tokens, so 75 are left for the comment.
    return lambda text: tokenizer.decode(tokenizer.encode(text)[:75])


def audit(rows, truncate):
    counts = {"comments": 0, "checkable": 0, "mentions_artist": 0, "mention_within_77_tokens": 0}
    examples = []
    for row in rows:
        counts["comments"] += 1
        names = artist_names(row["AUTHOR"])
        if not names or unknown_artist(row["ARTIST_GROUP"]):
            continue
        counts["checkable"] += 1
        pattern = re.compile(r"(?<![a-z])(" + "|".join(re.escape(n) for n in names) + r")(?![a-z])")
        comment = plain(row["DESCRIPTION"])
        match = pattern.search(comment)
        if not match:
            continue
        counts["mentions_artist"] += 1
        visible = None
        if truncate is not None:
            visible = bool(pattern.search(plain(truncate(row["DESCRIPTION"]))))
            counts["mention_within_77_tokens"] += visible
        start = max(match.start() - 60, 0)
        examples.append({"IMAGE_FILE": row["IMAGE_FILE"], "AUTHOR": row["AUTHOR"], "matched_name": match.group(1),
                         "within_77_tokens": visible, "snippet": comment[start:match.end() + 60]})
    if truncate is None:
        counts.pop("mention_within_77_tokens")
    return counts, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--split-directory", default="artist_disjoint_seed42")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; choose a new folder.")

    semart_root = args.project_root / "SemArt"
    _, sources, _ = read_sources(semart_root)
    partitions, _ = load_artist_disjoint(semart_root, args.project_root / "splits" / args.split_directory)
    splits = {f"official_{s}": [r for r in sources if r["ORIGINAL_SPLIT"] == s] for s in ("train", "val", "test")}
    splits.update({f"artist_disjoint_{s}": rows for s, rows in partitions.items()})

    truncate = load_truncator()
    summary, all_examples = {}, []
    for split, rows in splits.items():
        counts, examples = audit(rows, truncate)
        counts["fraction_of_checkable"] = counts["mentions_artist"] / counts["checkable"] if counts["checkable"] else 0.0
        summary[split] = counts
        all_examples += [{"split": split, **example} for example in examples]

    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(
        {"name_rule": "capitalized AUTHOR name, whole word, case/accent-insensitive",
         "min_name_length": MIN_NAME_LENGTH, "generic_names_skipped": sorted(GENERIC_NAMES),
         "checked_77_token_window": truncate is not None, "splits": summary}, indent=2) + "\n")
    with (args.output / "examples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "IMAGE_FILE", "AUTHOR", "matched_name",
                                                    "within_77_tokens", "snippet"])
        writer.writeheader()
        writer.writerows(all_examples)

    lines = ["# Artist names in comments", "",
             "How many comments mention their own artist's capitalized AUTHOR name (whole word,",
             "ignoring case and accents). This is a lower bound; see audit_artist_mentions.py.", "",
             "| Split | Comments | Checkable | Mention artist | % of checkable | Within 77 tokens |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for split, c in summary.items():
        within = c.get("mention_within_77_tokens", "n/a")
        lines.append(f"| {split} | {c['comments']} | {c['checkable']} | {c['mentions_artist']} | "
                     f"{100 * c['fraction_of_checkable']:.1f}% | {within} |")
    (args.output / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved to {args.output}  (spot-check matches in examples.csv)")


if __name__ == "__main__":
    main()
