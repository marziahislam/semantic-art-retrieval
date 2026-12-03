"""Check controlled token construction without a GPU or CLIP installation."""
import copy
import contextlib
import csv
import io
import tempfile
from unittest.mock import patch
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h1_text import (FIELDS, build_input, calibrate, calibration_rows, clean_value, digest,
                     main, tokenize_rows, validate_policy, verify_calibration)


class TinyTokenizer:
    """Fixed character vocabulary exercises budgets and EOS without external deps."""
    encoder = {**{chr(i): i+1 for i in range(128)}, '<|startoftext|>': 1000, '<|endoftext|>': 1001}
    bpe_ranks = {}

    def encode(self, text):
        return [self.encoder[c] for c in text.lower() if not c.isspace()]


def record(description='a painting of a person ' * 50):
    return {'IMAGE_FILE': 'painting.jpg', 'DESCRIPTION': description,
            'TECHNIQUE': 'oil on canvas', 'TYPE': 'portrait', 'DATE': '1650', 'SCHOOL': 'Dutch'}


class TextPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TinyTokenizer()
        self.row = record()
        self.policy = calibrate([self.row], self.tokenizer, {'population': 'test training fixture'})

    def test_both_conditions_have_identical_comment_tokens_and_valid_eos(self):
        validate_policy(self.policy, self.tokenizer)
        control, a = build_input(self.row, self.tokenizer, self.policy, 'comment_only')
        treated, b = build_input(self.row, self.tokenizer, self.policy, 'comment_metadata')
        size = a['comment_tokens_used']
        self.assertEqual(control[1:1+size], treated[1:1+size])
        self.assertEqual(len(control), 77)
        self.assertEqual(len(treated), 77)
        self.assertEqual(control[1+size], 1001)
        self.assertEqual(treated[1+b['content_tokens']], 1001)
        self.assertTrue(all(x == 0 for x in treated[2+b['content_tokens']:]))
        self.assertTrue(a['comment_truncated'])
        self.assertEqual(a['metadata_tokens'], 0)
        self.assertGreater(b['metadata_tokens'], 0)
        self.assertTrue(all(v['tokens_used'] >= 1 for v in b['fields'].values()))

    def test_short_comment_does_not_expand_control_budget(self):
        ids, audit = build_input(record('hello'), self.tokenizer, self.policy, 'comment_metadata')
        self.assertEqual(audit['comment_tokens_used'], 5)
        self.assertFalse(audit['comment_truncated'])
        self.assertLess(audit['content_tokens'], 75)
        self.assertEqual(ids[1+audit['content_tokens']], 1001)

    def test_missing_values_and_all_field_slots_survive(self):
        row = record()
        for key, _ in FIELDS:
            row[key] = '-'
        _, audit = build_input(row, self.tokenizer, self.policy, 'comment_metadata')
        self.assertTrue(all(v['missing'] and v['tokens_used'] >= 1 for v in audit['fields'].values()))
        self.assertEqual(clean_value(float('nan')), ('missing', True))
        self.assertEqual(clean_value('  Oil  on canvas '), ('Oil on canvas', False))

    def test_audit_proves_comment_prefix_equality(self):
        rows = [self.row, record('short')]
        _, control = tokenize_rows(rows, self.tokenizer, self.policy, 'comment_only')
        _, treated = tokenize_rows(rows, self.tokenizer, self.policy, 'comment_metadata')
        self.assertEqual(control['comment_prefixes_sha256'], treated['comment_prefixes_sha256'])
        self.assertNotEqual(control['input_ids_sha256'], treated['input_ids_sha256'])
        self.assertEqual(control['comment_truncated_rows'], 1)
        self.assertEqual(treated['metadata_fields']['SCHOOL']['included_rows'], 2)
        self.assertEqual(control['metadata_fields']['SCHOOL']['included_rows'], 0)

    def test_empty_data_bad_policy_and_missing_columns_rejected(self):
        with self.assertRaises(ValueError):
            calibrate([], self.tokenizer, {})
        with self.assertRaises(ValueError):
            calibrate([self.row], self.tokenizer, {}, metadata_limit=10)
        with self.assertRaises(ValueError):
            tokenize_rows([], self.tokenizer, self.policy, 'comment_only')
        policy = copy.deepcopy(self.policy)
        policy['comment_budget'] += 1
        with self.assertRaises(ValueError):
            validate_policy(policy, self.tokenizer)
        policy = copy.deepcopy(self.policy)
        policy['tokenizer_sha256'] = 'changed'
        with self.assertRaises(ValueError):
            validate_policy(policy, self.tokenizer)
        row = record()
        del row['DATE']
        with self.assertRaises(ValueError):
            build_input(row, self.tokenizer, self.policy, 'comment_metadata')
        with self.assertRaises(ValueError):
            build_input(record(''), self.tokenizer, self.policy, 'comment_only')

    def test_calibration_uses_training_intersection_only(self):
        official = [dict(record(), IMAGE_FILE='shared'), dict(record(), IMAGE_FILE='official-only')]
        disjoint = [dict(record(), IMAGE_FILE='shared'), dict(record(), IMAGE_FILE='disjoint-only')]
        selected = calibration_rows(official, disjoint)
        self.assertEqual([r['IMAGE_FILE'] for r in selected], ['shared'])
        disjoint[0]['SCHOOL'] = 'different'
        with self.assertRaisesRegex(ValueError, 'source content differs'):
            calibration_rows(official, disjoint)
        with self.assertRaisesRegex(ValueError, 'no shared rows'):
            calibration_rows(official[:1], disjoint[1:])

    def test_policy_cli_freezes_training_intersection_and_source_hashes(self):
        from prepare_splits import load_artist_disjoint, prepare, read_table
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'SemArt'
            root.mkdir()
            (root/'Images').mkdir()
            for split in ['train', 'val', 'test']:
                rows = []
                for i in range(9):
                    row = dict(record(), IMAGE_FILE=f'{split}_{i}.jpg', AUTHOR=f'artist {i}')
                    rows.append(row)
                    (root/'Images'/row['IMAGE_FILE']).touch()
                with (root/f'semart_{split}.csv').open('w', encoding='cp1252', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
                    writer.writeheader()
                    writer.writerows(rows)
            split_dir = Path(tmp)/'split'
            prepare(root, split_dir)
            output = Path(tmp)/'policy.json'
            argv = ['h1_text.py', '--semart-root', str(root), '--split-dir', str(split_dir), '--output', str(output)]
            with patch('sys.argv', argv), patch('h1_text.clip_tokenizer', return_value=self.tokenizer), contextlib.redirect_stdout(io.StringIO()):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            policy = json.loads(output.read_text())
            verify_calibration(policy, root, split_dir)
            official = read_table(root/'semart_train.csv', 'cp1252')[1]
            disjoint = load_artist_disjoint(root, split_dir)[0]['train']
            selected = calibration_rows(official, disjoint)
            self.assertEqual(policy['calibration']['pairs'], len(selected))
            self.assertEqual(policy['calibration']['ids_sha256'], digest(sorted(r['IMAGE_FILE'] for r in selected)))
            with (root/'semart_train.csv').open('a') as f:
                f.write('changed')
            with self.assertRaisesRegex(ValueError, 'differs from policy'):
                verify_calibration(policy, root, split_dir)

    def test_calibration_and_serialization_are_deterministic(self):
        again = calibrate([self.row], self.tokenizer, {'population': 'test training fixture'})
        self.assertEqual(self.policy, again)
        self.assertEqual(json.loads(json.dumps(self.policy)), self.policy)
        self.assertEqual(self.policy['comment_budget'] + self.policy['metadata_budget'], 75)
        self.assertEqual(self.policy['calibration']['ids_sha256'], digest(['painting.jpg']))


if __name__ == '__main__':
    unittest.main()
