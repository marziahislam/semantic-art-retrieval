"""Execute the real notebook's train/save/restore/resume cells on a CPU fixture."""
import contextlib
import copy
import importlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    import torch
    import torch.nn.functional as F
    import pandas as pd
except ImportError:
    torch=None

from encoder_adaptation import (configure_model,snapshot_trainable,restore_trainable,
                                audit_gradients,audit_first_update)
if torch is not None:
    from test_encoder_adaptation import TinyCLIP


@unittest.skipIf(torch is None,'PyTorch and pandas are required for CPU notebook integration.')
class EncoderNotebookTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        random.seed(42)
        self.base=TinyCLIP().eval()
        self.images=torch.randn(4,4)
        self.tokens=torch.randint(0,16,(4,5))
        notebook=json.loads((Path(__file__).resolve().parents[1]/'semart_encoder_ablation.ipynb').read_text())
        self.cells=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def namespace(self,folder,epochs,mode='both',resume=None):
        model=copy.deepcopy(self.base)
        parameters,names,spec=configure_model(model,mode,2)
        optimizer=torch.optim.AdamW([p for p in parameters.values() if p.requires_grad],lr=1e-3)
        root=Path(self.tmp.name)/folder
        root.mkdir(exist_ok=True)
        batch=(self.images,self.tokens,['a','b','c','d'])
        return {'torch':torch,'F':F,'pd':pd,'json':json,'random':random,'sys':sys,
                'time':time,'importlib':importlib,'uuid4':uuid4,'Path':Path,
                'tqdm':lambda iterable,**kwargs:iterable,'device':torch.device('cpu'),
                'config':{'epochs':epochs,'checkpoint':'ViT-B/32','encoder_mode':mode,'unfreeze_blocks':2,'gradient_clip_norm':1.,'learning_rate':1e-3},
                'run_dir':root,'RESUME_FROM':resume,'finetune_model':model,'finetune_preprocess':'fixture',
                'parameters_by_name':parameters,'trainable_names':names,'adaptation_spec':spec,
                'trainable_parameters':[p for p in parameters.values() if p.requires_grad],
                'optimizer':optimizer,'train_generator':torch.Generator().manual_seed(42),
                'train_loader':[batch],'val_loader':[batch],
                'split_manifest':{'train_ids':['t1','t2','t3','t4'],'val_ids':['a','b','c','d']},
                'dataset_audit':{'fixture':True},'snapshot_trainable':snapshot_trainable,
                'restore_trainable':restore_trainable,'audit_gradients':audit_gradients,
                'audit_first_update':audit_first_update}

    def execute(self,namespace):
        class Progress:
            def __init__(self,iterable):self.iterable=iterable
            def __iter__(self):return iter(self.iterable)
            def set_postfix(self,**kwargs):pass
        namespace['tqdm']=lambda iterable,**kwargs:Progress(iterable)
        with patch.object(torch.cuda,'get_device_name',return_value='CPU test fixture'), \
             patch.object(torch.cuda,'synchronize'),patch.object(torch.cuda,'reset_peak_memory_stats'), \
             patch.object(torch.cuda,'max_memory_allocated',return_value=0),contextlib.redirect_stdout(io.StringIO()):
            for index in (3,4,5,6):
                exec(compile(self.cells[index],f'encoder_notebook_cell_{index+1}','exec'),namespace)
        return json.loads((namespace['run_dir']/'summary.json').read_text())

    def test_all_notebook_cells_save_restore_and_resume_match_uninterrupted_training(self):
        first=self.namespace('resumed',1)
        self.execute(first)
        last=first['run_dir']/'last_training.pt'
        state=torch.load(last,weights_only=True)
        self.assertEqual(state['epoch'],1)
        self.assertIn('best_checkpoint',state)
        self.assertEqual(set(state['trainable_weights']),first['trainable_names'])
        self.assertTrue(any(n.startswith('transformer.resblocks.') for n in state['trainable_weights']))
        continued=self.namespace('resumed',2,resume=last)
        result=self.execute(continued)
        self.assertTrue(result['checkpoint_reproduced'])
        resumed_weights=torch.load(last,weights_only=True)['trainable_weights']
        uninterrupted=self.namespace('uninterrupted',2)
        self.execute(uninterrupted)
        direct=torch.load(uninterrupted['run_dir']/'last_training.pt',weights_only=True)['trainable_weights']
        self.assertTrue(all(torch.equal(resumed_weights[n],direct[n]) for n in direct))
        spec=json.loads((first['run_dir']/'adaptation_spec.json').read_text())
        self.assertEqual(spec['trainable_parameters'],result['adaptation_spec']['trainable_parameters'])

    def test_image_only_notebook_keeps_text_side_frozen_and_verifies_checkpoint(self):
        namespace=self.namespace('image-only',1,mode='image_only')
        result=self.execute(namespace)
        self.assertTrue(result['checkpoint_reproduced'])
        for name,p in namespace['finetune_model'].named_parameters():
            if not name.startswith('visual.'):
                self.assertTrue(torch.equal(p,dict(self.base.named_parameters())[name]))


if __name__=='__main__':
    unittest.main()
