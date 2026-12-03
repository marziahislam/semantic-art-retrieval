"""Integration tests for four-run H1 comparisons using saved synthetic evidence."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_h1 import compare, export
from h1_text import calibrate
from prepare_splits import sha256
from test_h1_text import TinyTokenizer, record


def metrics(ranks):
    return {'num_queries': len(ranks), 'gallery_size': len(ranks),
            **{f'recall@{k}': sum(r<=k for r in ranks)/len(ranks) for k in [1,5,10]},
            'mrr': sum(1/r for r in ranks)/len(ranks)}


class H1ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = []
        policy = calibrate([record()], TinyTokenizer(), {'artist_disjoint_manifest_sha256': 'split-hash'})
        for split in ['official', 'artist_disjoint']:
            for mode in ['comment_only', 'comment_metadata']:
                root = self.root / f'{split}_{mode}'
                root.mkdir()
                self.paths.append(root)
                self.write(root, 'text_policy.json', policy)
                config = {'experiment': 'h1_metadata', 'text_mode': mode, 'split_protocol': split,
                          'smoke_test': False, 'adaptation': 'projection_only', 'epochs': 1, 'seed': 42,
                          'text_policy': policy, 'text_policy_sha256': sha256(root/'text_policy.json'),
                          'query_fields': ['DESCRIPTION'] if mode=='comment_only' else ['DESCRIPTION','TECHNIQUE','TYPE','DATE','SCHOOL']}
                baseline_ranks = [2,2]
                adapted_ranks = [1,2] if split=='official' and mode=='comment_metadata' else [2,2]
                baseline, adapted = metrics(baseline_ranks), metrics(adapted_ranks)
                selected_epoch = 1 if adapted['mrr'] > baseline['mrr'] else 0
                self.write(root, 'config.json', config)
                self.write(root, 'summary.json', {'config': config, 'checkpoint_reproduced': True,
                                                'baseline_metrics': baseline, 'best_metrics': adapted,
                                                'best_epoch': selected_epoch})
                self.write(root, 'history.json', [{'epoch':0, **baseline}, {'epoch':1, **adapted}])
                self.write(root, 'split_manifest.json', {'train_ids':['t1','t2'], 'val_ids':['v1','v2'],
                                                       'partition_manifest_sha256':'split-hash'})
                self.write(root, 'text_audit.json', {partition: {'pairs':2, 'text_mode':mode,
                           'comment_prefixes_sha256':'same-comments'} for partition in ['train','val']})
                self.write(root, 'provenance.json', {'packages':{'torch':'fixture'}, 'clip_direct_url':{'commit':'fixture'},
                           'image_preprocess':'RGB resize normalize', 'hardware':{'gpu':'fixture'}})
                for name, ranks in [('baseline_rankings.csv',baseline_ranks),('best_rankings.csv',adapted_ranks)]:
                    with (root/name).open('w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=['query_id','correct_rank'])
                        w.writeheader()
                        w.writerows({'query_id':f'v{i+1}', 'correct_rank':rank} for i,rank in enumerate(ranks))

    def write(self, root, name, value):
        (root/name).write_text(json.dumps(value, indent=2))

    def change(self, index, name, mutate):
        root = self.paths[index]
        value = json.loads((root/name).read_text())
        mutate(value)
        self.write(root, name, value)

    def test_effects_and_exports(self):
        rows, effects, conclusion = compare(self.paths)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(effects), 4)
        self.assertAlmostEqual(conclusion['adapted_metadata_relative_gain_difference_percentage_points'],50)
        self.assertIn('matches H1', conclusion['single_seed_direction'])
        output = self.root/'comparison'
        export(self.paths, output)
        self.assertTrue((output/'metrics.csv').is_file())
        self.assertTrue((output/'metadata_effects.csv').is_file())
        self.assertIn('single-seed', (output/'README.md').read_text())
        with self.assertRaises(FileExistsError):
            export(self.paths, output)

    def test_mismatched_comment_prefix_is_rejected(self):
        self.change(1,'text_audit.json',lambda d:d['train'].update(comment_prefixes_sha256='different'))
        with self.assertRaisesRegex(ValueError,'Comment tokens differ'):
            compare(self.paths)

    def test_duplicate_or_missing_conditions_rejected(self):
        with self.assertRaisesRegex(ValueError,'exactly one'):
            compare(self.paths[:3])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            compare(self.paths+[self.paths[0]])

    def test_corrupt_rank_rejected(self):
        p=self.paths[0]/'best_rankings.csv'
        p.write_text('query_id,correct_rank\nv1,0\nv2,2\n')
        with self.assertRaisesRegex(ValueError,'Invalid retrieval rank'):
            compare(self.paths)

    def test_changed_training_settings_rejected(self):
        self.change(1,'config.json',lambda d:d.update(seed=99))
        self.change(1,'summary.json',lambda d:d['config'].update(seed=99))
        with self.assertRaisesRegex(ValueError,'configurations/policies differ'):
            compare(self.paths)

    def test_old_full_comment_control_rejected(self):
        self.change(0,'config.json',lambda d:d.update(experiment='old'))
        self.change(0,'summary.json',lambda d:d['config'].update(experiment='old'))
        with self.assertRaisesRegex(ValueError,'complete H1'):
            compare(self.paths)

    def test_different_libraries_rejected(self):
        self.change(0,'provenance.json',lambda d:d['packages'].update(torch='different'))
        with self.assertRaisesRegex(ValueError,'libraries'):
            compare(self.paths)


if __name__ == '__main__':
    unittest.main()
