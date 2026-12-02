"""CPU-only partition integration tests using synthetic SemArt metadata."""
import csv
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_splits import artist_key, load_artist_disjoint, load_training_metadata, prepare, sha256


class ArtistSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'SemArt'
        self.root.mkdir()
        (self.root / 'Images').mkdir()
        self.output = self.root.parent / 'partition'
        # The same artists span official partitions; normalization must unite aliases.
        authors = ['  Artist A ', 'ARTIST A', 'Artist B', 'artist b', 'Artist C',
                   'Artist D', 'Artist E', 'Artist F', 'Artist G', 'Artist H',
                   'Anonymous, Italian', 'UNKNOWN', '']
        self.sources = {}
        for j, split in enumerate(('train', 'val', 'test')):
            rows = []
            for i, author in enumerate(authors):
                name = f'{j}_{i}.jpg'
                rows.append({'IMAGE_FILE': name, 'AUTHOR': author, 'DESCRIPTION': f'Painting {name}', 'TITLE': 'Café'})
                (self.root / 'Images' / name).touch()
            self.sources[split] = rows
            self.write_source(split)

    def write_source(self, split):
        rows = self.sources[split]
        with (self.root / f'semart_{split}.csv').open('w', encoding='cp1252', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
            writer.writeheader()
            writer.writerows(rows)

    def test_partition_coverage_disjointness_and_original_splits(self):
        manifest = prepare(self.root, self.output)
        tables, loaded = load_artist_disjoint(self.root, self.output)
        self.assertEqual(manifest, loaded)
        self.assertEqual(len(manifest['excluded_records']), 9)
        self.assertEqual(sum(len(t) for t in tables.values()), 30)
        groups, ids = set(), set()
        for rows in tables.values():
            artists = {r['ARTIST_GROUP'] for r in rows}
            self.assertFalse(groups & artists)
            self.assertFalse(ids & {r['IMAGE_FILE'] for r in rows})
            groups.update(artists)
            ids.update(r['IMAGE_FILE'] for r in rows)
            self.assertTrue(all(r['ORIGINAL_SPLIT'] in self.sources for r in rows))
        train, val, identity = load_training_metadata(self.root, 'artist_disjoint', self.output)
        self.assertEqual(train, tables['train'])
        self.assertEqual(val, tables['val'])
        self.assertEqual(identity['partition_manifest_sha256'], sha256(self.output / 'manifest.json'))

    def test_reproducible_even_if_global_rng_changes(self):
        prepare(self.root, self.output)
        other = self.root.parent / 'other'
        prepare(self.root, other)
        for path in self.output.iterdir():
            self.assertEqual(path.read_bytes(), (other / path.name).read_bytes())
        with self.assertRaises(FileExistsError):
            prepare(self.root, self.output)

    def test_modified_partition_is_rejected(self):
        prepare(self.root, self.output)
        with (self.output / 'val.tsv').open('a') as f:
            f.write('tampered')
        with self.assertRaisesRegex(ValueError, 'Saved partition changed'):
            load_artist_disjoint(self.root, self.output)

    def test_modified_source_is_rejected(self):
        prepare(self.root, self.output)
        self.sources['test'][0]['TITLE'] = 'Changed'
        self.write_source('test')
        with self.assertRaisesRegex(ValueError, 'metadata changed'):
            load_artist_disjoint(self.root, self.output)

    def test_duplicate_ids_and_missing_images_are_rejected(self):
        self.sources['test'][0]['IMAGE_FILE'] = '0_0.jpg'
        self.write_source('test')
        with self.assertRaisesRegex(ValueError, 'Duplicate artwork ID'):
            prepare(self.root, self.output)
        self.sources['test'][0]['IMAGE_FILE'] = '2_0.jpg'
        self.write_source('test')
        (self.root / 'Images' / '2_0.jpg').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing image'):
            prepare(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_changed_rows_rejected_even_with_updated_checksum(self):
        prepare(self.root, self.output)
        path = self.output / 'train.tsv'
        # Even updating the partition checksum cannot silently change source text.
        text = path.read_text().replace('Café', 'different title', 1)
        path.write_text(text)
        manifest = json.loads((self.output / 'manifest.json').read_text())
        manifest['partition_sha256']['train'] = sha256(path)
        (self.output / 'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'differ from source'):
            load_artist_disjoint(self.root, self.output)

    def test_official_mode_does_not_read_test_or_require_prepared_partition(self):
        (self.root / 'semart_test.csv').unlink()
        train, val, identity = load_training_metadata(self.root)
        self.assertEqual(train, self.sources['train'])
        self.assertEqual(val, self.sources['val'])
        self.assertEqual(set(identity), {'metadata_sha256'})
        self.assertEqual(set(identity['metadata_sha256']), {'train', 'val'})

    def test_cli_creation_and_verification(self):
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'prepare_splits.py'),
                   '--semart-root', str(self.root), '--output-dir', str(self.output)]
        created = subprocess.run(command, capture_output=True, text=True, check=True)
        verified = subprocess.run(command + ['--verify-only'], capture_output=True, text=True, check=True)
        self.assertEqual(created.stdout, verified.stdout)
        self.assertIn('Excluded unknown/anonymous records: 9', created.stdout)

    def test_invalid_fractions_and_normalization(self):
        self.assertEqual(artist_key('  ÉCOLE   A  '), 'école a')
        for fractions in [(0, .5, .5), (.8, .2, .2), (float('nan'), .1, .9)]:
            with self.assertRaises(ValueError):
                prepare(self.root, self.output, fractions=fractions)


if __name__ == '__main__':
    unittest.main()
