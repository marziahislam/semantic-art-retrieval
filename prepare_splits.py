"""Create and verify a reusable, artist-disjoint SemArt partition (CPU only)."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import unicodedata

SPLITS = ('train', 'val', 'test')
UNKNOWN_POLICY = 'exclude empty, unknown, anonymous, and their qualified labels'


def artist_key(value):
    """Conservative normalization; do not merge named artists by fuzzy matching."""
    return ' '.join(unicodedata.normalize('NFKC', value or '').casefold().split())


def unknown_artist(key):
    return not key or bool(re.match(r'^(unknown|anonymous|anon|unidentified)\b', key)) or key in {'n/a', 'na', 'none', '-'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_table(path, encoding):
    with Path(path).open(encoding=encoding, newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        fields = reader.fieldnames
        if not fields or not {'IMAGE_FILE', 'AUTHOR', 'DESCRIPTION'} <= set(fields):
            raise ValueError(f'Missing required metadata columns: {path}')
        rows = list(reader)
    for row in rows:
        name = row['IMAGE_FILE']
        if not name or Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError(f'Invalid image filename: {name!r}')
        if not (row['DESCRIPTION'] or '').strip():
            raise ValueError(f'Empty description: {name}')
    return fields, rows


def read_sources(root):
    fields, all_rows, hashes, seen = None, [], {}, set()
    for split in SPLITS:
        path = Path(root) / f'semart_{split}.csv'
        columns, rows = read_table(path, 'cp1252')
        if fields is not None and fields != columns:
            raise ValueError('Official metadata schemas differ.')
        fields = columns
        hashes[split] = sha256(path)
        for row in rows:
            name = row['IMAGE_FILE']
            if name in seen:
                raise ValueError(f'Duplicate artwork ID across official splits: {name}')
            seen.add(name)
            all_rows.append({**row, 'ORIGINAL_SPLIT': split, 'ARTIST_GROUP': artist_key(row['AUTHOR'])})
    return fields, all_rows, hashes


def validate_partitions(partitions, eligible, images_root):
    ids, artists = set(), set()
    for split in SPLITS:
        rows = partitions[split]
        if not rows:
            raise ValueError(f'Empty partition: {split}; need at least three known artist groups.')
        split_ids = {r['IMAGE_FILE'] for r in rows}
        groups = {r['ARTIST_GROUP'] for r in rows}
        if len(split_ids) != len(rows) or ids & split_ids or artists & groups:
            raise ValueError('Artwork IDs or artist groups overlap between partitions.')
        for row in rows:
            if unknown_artist(row['ARTIST_GROUP']) or row['ARTIST_GROUP'] != artist_key(row['AUTHOR']):
                raise ValueError('Invalid artist grouping.')
            if not (Path(images_root) / row['IMAGE_FILE']).is_file():
                raise ValueError(f'Missing image: {row["IMAGE_FILE"]}')
        ids.update(split_ids)
        artists.update(groups)
    if ids != {r['IMAGE_FILE'] for r in eligible}:
        raise ValueError('Partitions do not cover every eligible artwork exactly once.')


def prepare(root, output, seed=42, fractions=(.8, .1, .1)):
    root, output = Path(root), Path(output)
    if len(fractions) != 3 or any(not math.isfinite(x) or x <= 0 for x in fractions) or not math.isclose(sum(fractions), 1):
        raise ValueError('Three positive fractions must sum to one.')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite saved partition: {output}')
    fields, rows, hashes = read_sources(root)
    if {'ORIGINAL_SPLIT', 'ARTIST_GROUP'} & set(fields):
        raise ValueError('Source metadata uses reserved output columns.')
    eligible = [r for r in rows if not unknown_artist(r['ARTIST_GROUP'])]
    excluded = [r for r in rows if unknown_artist(r['ARTIST_GROUP'])]
    groups = {}
    for row in eligible:
        groups.setdefault(row['ARTIST_GROUP'], []).append(row)
    if len(groups) < 3:
        raise ValueError('Need at least three known artist groups.')
    # Largest groups first; seeded ordering resolves equal-size ties. Minimize
    # the change in squared row-count error weighted by target partition size.
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda key: -len(groups[key]))
    targets = dict(zip(SPLITS, (len(eligible) * x for x in fractions)))
    partitions = {s: [] for s in SPLITS}
    for index, key in enumerate(ordered):
        empty = [s for s in SPLITS if not partitions[s]]
        choices = empty if len(ordered) - index == len(empty) else SPLITS
        size = len(groups[key])
        def cost(s):
            error = len(partitions[s]) - targets[s]
            return ((error + size)**2 - error**2) / targets[s]
        selected = min(choices, key=cost)
        partitions[selected].extend(groups[key])
    for records in partitions.values():
        records.sort(key=lambda r: r['IMAGE_FILE'])
    validate_partitions(partitions, eligible, root / 'Images')
    manifest = {
        'schema_version': 1, 'protocol': 'artist_disjoint', 'seed': seed,
        'target_fractions': dict(zip(SPLITS, fractions)),
        'algorithm': 'largest groups first; seeded size ties; minimize target-weighted squared row-count error',
        'artist_normalization': 'Unicode NFKC, casefold, collapse whitespace; no fuzzy alias matching',
        'unknown_artist_policy': UNKNOWN_POLICY,
        'source_metadata_sha256': hashes,
        'source_pairs': len(rows), 'eligible_pairs': len(eligible),
        'excluded_records': [{'image_id': r['IMAGE_FILE'], 'author': r['AUTHOR'], 'original_split': r['ORIGINAL_SPLIT']} for r in excluded],
        'splits': {s: {'ids': [r['IMAGE_FILE'] for r in records],
                       'artist_groups': sorted({r['ARTIST_GROUP'] for r in records}),
                       'pairs': len(records), 'artists': len({r['ARTIST_GROUP'] for r in records}),
                       'fraction': len(records) / len(eligible)} for s, records in partitions.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    for split, records in partitions.items():
        with (output / f'{split}.tsv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields + ['ORIGINAL_SPLIT', 'ARTIST_GROUP'], delimiter='\t')
            writer.writeheader()
            writer.writerows(records)
    manifest['partition_sha256'] = {s: sha256(output / f'{s}.tsv') for s in SPLITS}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def load_artist_disjoint(root, directory):
    """Verify immutable split files against original metadata before training."""
    root, directory = Path(root), Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['schema_version'] != 1 or manifest['protocol'] != 'artist_disjoint':
        raise ValueError('Unsupported split manifest.')
    _, sources, hashes = read_sources(root)
    if hashes != manifest['source_metadata_sha256']:
        raise ValueError('Original SemArt metadata changed since split creation.')
    eligible = [r for r in sources if not unknown_artist(r['ARTIST_GROUP'])]
    by_id = {r['IMAGE_FILE']: r for r in eligible}
    partitions = {}
    for split in SPLITS:
        path = directory / f'{split}.tsv'
        if sha256(path) != manifest['partition_sha256'][split]:
            raise ValueError(f'Saved partition changed: {split}')
        _, records = read_table(path, 'utf-8')
        info = manifest['splits'][split]
        if [r['IMAGE_FILE'] for r in records] != info['ids'] or sorted({r['ARTIST_GROUP'] for r in records}) != info['artist_groups']:
            raise ValueError(f'Manifest membership mismatch: {split}')
        if info['pairs'] != len(records) or info['artists'] != len(info['artist_groups']):
            raise ValueError(f'Manifest counts mismatch: {split}')
        if any(r != by_id.get(r['IMAGE_FILE']) for r in records):
            raise ValueError(f'Partition rows differ from source metadata: {split}')
        partitions[split] = records
    validate_partitions(partitions, eligible, root / 'Images')
    return partitions, manifest


def load_training_metadata(root, protocol='official', split_dir=None):
    """Return train/val records and run identity; never evaluate the test set."""
    root = Path(root)
    if protocol == 'official':
        tables, hashes = {}, {}
        for split in ('train', 'val'):
            path = root / f'semart_{split}.csv'
            _, tables[split] = read_table(path, 'cp1252')
            hashes[split] = sha256(path)
        return tables['train'], tables['val'], {'metadata_sha256': hashes}
    if protocol != 'artist_disjoint' or split_dir is None:
        raise ValueError('Choose official or artist_disjoint with a saved split directory.')
    tables, manifest = load_artist_disjoint(root, split_dir)
    identity = {'metadata_sha256': manifest['source_metadata_sha256'],
                'protocol': protocol, 'partition_manifest_sha256': sha256(Path(split_dir) / 'manifest.json'),
                'partition_sha256': manifest['partition_sha256']}
    return tables['train'], tables['val'], identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semart-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fractions', type=float, nargs=3, default=(.8, .1, .1), metavar=('TRAIN', 'VAL', 'TEST'))
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        _, manifest = load_artist_disjoint(args.semart_root, args.output_dir)
    else:
        manifest = prepare(args.semart_root, args.output_dir, args.seed, args.fractions)
    print('Partition       Paintings  Artist groups  Fraction')
    for split, info in manifest['splits'].items():
        print(f'{split:<15} {info["pairs"]:>9} {info["artists"]:>14} {info["fraction"]:>8.2%}')
    print(f'Excluded unknown/anonymous records: {len(manifest["excluded_records"])}')
    print(f'Saved partition: {args.output_dir}')


if __name__ == '__main__':
    main()
