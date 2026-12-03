"""Controlled H2/H3 comparison checks using small saved-evidence fixtures."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare_encoder_ablations import compare,export


def metrics(ranks):
    return {'num_queries':len(ranks),'gallery_size':len(ranks),
            **{f'recall@{k}':sum(r<=k for r in ranks)/len(ranks) for k in (1,5,10)},
            'mrr':sum(1/r for r in ranks)/len(ranks)}


class EncoderComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.runs={}
        for split,mode,depth in [('official','both',2),('official','both',4),
                                 ('artist_disjoint','both',2),('artist_disjoint','both',4),
                                 ('artist_disjoint','image_only',2)]:
            root=self.root/f'{split}_{mode}_{depth}'
            root.mkdir()
            self.runs[(split,mode,depth)]=root
            config={'experiment':'encoder_ablations','checkpoint_schema':2,'smoke_test':False,
                    'adaptation':'partial_encoder','checkpoint':'ViT-B/32','encoder_mode':mode,
                    'unfreeze_blocks':depth,'split_protocol':split,'query_fields':['DESCRIPTION'],
                    'text_mode':'legacy_comment','input_policy':'clip_tokenize_description_truncate_77',
                    'truncate':True,'epochs':1,'seed':42,'batch_size':32,'learning_rate':1e-5}
            shapes={'visual.proj':[4,4]}
            for i in range(12-depth,12):shapes[f'visual.transformer.resblocks.{i}.weight']=[1]
            if mode=='both':
                shapes['text_projection']=[4,4]
                for i in range(12-depth,12):shapes[f'transformer.resblocks.{i}.weight']=[1]
            spec={'mode':mode,'blocks':depth,'visual_block_indices':list(range(12-depth,12)),
                  'text_block_indices':list(range(12-depth,12)) if mode=='both' else [],
                  'trainable_names':sorted(shapes),'trainable_shapes':shapes,
                  'trainable_parameters':sum(16 if len(shape)==2 else 1 for shape in shapes.values()),
                  'logit_scale_frozen':True,'outside_block_layer_norms_frozen':True,
                  'embeddings_and_visual_stem_frozen':True}
            groups=set(n.rsplit('.',1)[0] if '.resblocks.' in n else n for n in shapes)
            audit={'all_frozen_parameters_unchanged':True,'group_max_abs_changes':{g:.001 for g in groups}}
            baseline=metrics([12]*12)
            if split=='official':ranks=([2,6,11,12] if depth==2 else [1,5,10,11])*3
            elif mode=='image_only':ranks=[1,1,5,10]*3
            else:ranks=([1,5,10,11] if depth==2 else [2,6,11,12])*3
            adapted=metrics(ranks)
            self.write(root,'config.json',config)
            self.write(root,'adaptation_spec.json',spec)
            self.write(root,'update_checks.json',audit)
            self.write(root,'summary.json',{'config':config,'adaptation_spec':spec,'checkpoint_reproduced':True,
                                          'best_epoch':1,'baseline_metrics':baseline,'best_metrics':adapted,
                                          'update_checks':audit})
            self.write(root,'history.json',[{'epoch':0,**baseline},{'epoch':1,'training_seconds':60,
                                           'validation_seconds':5,'peak_gpu_allocated_bytes':1000,**adapted}])
            self.write(root,'split_manifest.json',{'train_ids':['t1','t2'],'val_ids':[f'v{i}' for i in range(12)],
                                                   'partition_manifest_sha256':f'{split}-hash'})
            self.write(root,'provenance.json',{'packages':{'torch':'fixture'},'clip_direct_url':{'commit':'fixture'},
                                              'image_preprocess':'RGB resize normalization','hardware':{'gpu':'fixture'}})
            for name,values in [('baseline_rankings.csv',[12]*12),('best_rankings.csv',ranks)]:
                with (root/name).open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=['query_id','correct_rank'])
                    writer.writeheader()
                    writer.writerows({'query_id':f'v{i}','correct_rank':r} for i,r in enumerate(values))

    def write(self,root,name,value):
        (root/name).write_text(json.dumps(value,indent=2))

    def h2(self):return [p for (split,mode,depth),p in self.runs.items() if mode=='both']
    def h3(self):return [self.runs[('artist_disjoint',mode,2)] for mode in ('both','image_only')]

    def mutate(self,key,name,operation):
        root=self.runs[key]
        value=json.loads((root/name).read_text());operation(value);self.write(root,name,value)

    def test_h2_predicted_standard_and_disjoint_directions(self):
        rows,effects,conclusion=compare(self.h2(),'h2')
        self.assertEqual(len(rows),8)
        self.assertEqual(conclusion['single_seed_direction'],'all predicted recall directions observed')
        changes=[e for e in effects if 'reference' in e]
        self.assertGreater(changes[0]['recall@1_difference_percentage_points'],0)
        self.assertLess(changes[1]['recall@1_difference_percentage_points'],0)

    def test_h3_reuses_both_two_block_run_and_exports(self):
        rows,effects,conclusion=compare(self.h3(),'h3')
        self.assertEqual(len(rows),4)
        self.assertEqual(conclusion['single_seed_direction'],'all predicted recall directions observed')
        out=self.root/'h3'
        export(self.h3(),'h3',out)
        self.assertTrue((out/'metrics.csv').is_file())
        self.assertTrue((out/'comparisons.json').is_file())
        with self.assertRaises(FileExistsError):export(self.h3(),'h3',out)

    def test_wrong_conditions_and_duplicates_rejected(self):
        with self.assertRaisesRegex(ValueError,'requires exactly'):compare(self.h3(),'h2')
        with self.assertRaisesRegex(ValueError,'Duplicate'):compare(self.h2()+self.h2()[:1],'h2')

    def test_changed_optimization_setting_rejected(self):
        key=('official','both',4)
        self.mutate(key,'config.json',lambda d:d.update(batch_size=16))
        self.mutate(key,'summary.json',lambda d:d['config'].update(batch_size=16))
        with self.assertRaisesRegex(ValueError,'Optimization settings'):compare(self.h2(),'h2')

    def test_changed_split_membership_rejected(self):
        self.mutate(('artist_disjoint','image_only',2),'split_manifest.json',lambda d:d.update(train_ids=['other']))
        with self.assertRaisesRegex(ValueError,'membership or metadata hashes'):compare(self.h3(),'h3')

    def test_frozen_text_parameter_in_image_only_spec_rejected(self):
        key=('artist_disjoint','image_only',2)
        def change(spec):
            spec['trainable_names'].append('text_projection')
            spec['trainable_shapes']['text_projection']=[4,4]
            spec['trainable_parameters']+=16
        self.mutate(key,'adaptation_spec.json',change)
        self.mutate(key,'summary.json',lambda d:change(d['adaptation_spec']))
        with self.assertRaisesRegex(ValueError,'Unexpected or missing trainable'):compare(self.h3(),'h3')

    def test_library_changes_and_failed_update_audits_rejected(self):
        key=('official','both',2)
        self.mutate(key,'provenance.json',lambda d:d['packages'].update(torch='different'))
        with self.assertRaisesRegex(ValueError,'Libraries'):compare(self.h2(),'h2')
        self.mutate(key,'provenance.json',lambda d:d['packages'].update(torch='fixture'))
        self.mutate(key,'summary.json',lambda d:d['update_checks'].update(all_frozen_parameters_unchanged=False))
        with self.assertRaisesRegex(ValueError,'update audit'):compare(self.h2(),'h2')


if __name__=='__main__':
    unittest.main()
