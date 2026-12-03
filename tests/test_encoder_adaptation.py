"""Real CPU autograd/checkpoint tests on a small CLIP-shaped model."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = None

from encoder_adaptation import (audit_first_update, audit_gradients, configure_model,
                                restore_trainable, select_trainable_names, snapshot_trainable)

if torch is not None:
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln_1 = nn.LayerNorm(4)
            self.mlp = nn.Linear(4, 4)

        def forward(self, x):
            return x + .1*self.mlp(self.ln_1(x)).tanh()

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.resblocks = nn.Sequential(*[Residual() for _ in range(12)])

    class Visual(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Linear(4,4)
            self.transformer = Transformer()
            self.ln_post = nn.LayerNorm(4)
            self.proj = nn.Parameter(torch.randn(4,4)*.2)

    class TinyCLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = Visual()
            self.transformer = Transformer()
            self.token_embedding = nn.Embedding(16,4)
            self.positional_embedding = nn.Parameter(torch.randn(5,4)*.1)
            self.ln_final = nn.LayerNorm(4)
            self.text_projection = nn.Parameter(torch.randn(4,4)*.2)
            self.logit_scale = nn.Parameter(torch.tensor(1.))

        def encode_image(self, images):
            v = self.visual
            return v.ln_post(v.transformer.resblocks(v.conv1(images))) @ v.proj

        def encode_text(self, tokens):
            x = (self.token_embedding(tokens)+self.positional_embedding).mean(1)
            return self.ln_final(self.transformer.resblocks(x)) @ self.text_projection


@unittest.skipIf(torch is None, 'PyTorch is required for CPU encoder/autograd checks.')
class EncoderAdaptationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.model = TinyCLIP().eval()
        self.images = torch.randn(4,4)
        self.tokens = torch.randint(0,16,(4,5))

    def step(self, model, mode, blocks):
        parameters, names, spec = configure_model(model,mode,blocks)
        before = {name:p.detach().clone() for name,p in parameters.items()}
        text_before = model.encode_text(self.tokens).detach().clone()
        optimizer = torch.optim.AdamW([p for p in parameters.values() if p.requires_grad],lr=1e-3)
        logits = model.logit_scale.exp()*F.normalize(model.encode_image(self.images),dim=-1) @ F.normalize(model.encode_text(self.tokens),dim=-1).T
        targets=torch.arange(4)
        loss=(F.cross_entropy(logits,targets)+F.cross_entropy(logits.T,targets))/2
        loss.backward()
        audit_gradients(parameters,names)
        optimizer.step()
        result=audit_first_update(parameters,names,before)
        return parameters,names,spec,result,text_before

    def test_two_and_four_blocks_select_exact_tail_and_freeze_other_parameters(self):
        for blocks in (2,4):
            with self.subTest(blocks=blocks):
                model=copy.deepcopy(self.model)
                parameters,names,spec,result,_=self.step(model,'both',blocks)
                self.assertEqual(spec['visual_block_indices'],list(range(12-blocks,12)))
                self.assertEqual(spec['text_block_indices'],list(range(12-blocks,12)))
                self.assertIn('text_projection',names)
                self.assertIn('visual.proj',names)
                self.assertFalse(parameters['logit_scale'].requires_grad)
                self.assertFalse(parameters['ln_final.weight'].requires_grad)
                self.assertFalse(parameters['visual.ln_post.weight'].requires_grad)
                self.assertFalse(parameters['token_embedding.weight'].requires_grad)
                self.assertTrue(result['all_frozen_parameters_unchanged'])
                self.assertEqual(len(result['group_max_abs_changes']),2*blocks+2)

    def test_image_only_preserves_every_text_parameter_and_text_outputs(self):
        parameters,names,spec,result,before=self.step(self.model,'image_only',2)
        self.assertEqual(spec['text_block_indices'],[])
        self.assertTrue(all(n.startswith('visual.') for n in names))
        self.assertFalse(parameters['text_projection'].requires_grad)
        self.assertTrue(torch.equal(before,self.model.encode_text(self.tokens)))
        self.assertEqual(len(result['group_max_abs_changes']),3)

    def test_checkpoint_roundtrip_restores_encoder_and_projection_outputs(self):
        fresh=copy.deepcopy(self.model)
        parameters,names,spec,_,_=self.step(self.model,'both',4)
        expected=self.model.encode_image(self.images).detach().clone()
        text_expected=self.model.encode_text(self.tokens).detach().clone()
        weights=snapshot_trainable(parameters,names)
        self.assertTrue(any(n.startswith('transformer.resblocks.') for n in weights))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'adapter.pt'
            torch.save({'trainable_weights':weights,'adaptation_spec':spec},path)
            saved=torch.load(path,weights_only=True)
        new_parameters,new_names,new_spec=configure_model(fresh,'both',4)
        self.assertEqual(spec,new_spec)
        restore_trainable(new_parameters,new_names,saved['trainable_weights'])
        self.assertTrue(torch.equal(expected,fresh.encode_image(self.images)))
        self.assertTrue(torch.equal(text_expected,fresh.encode_text(self.tokens)))
        # CPU snapshots must not alias live parameters.
        with torch.no_grad():parameters['visual.proj'].add_(1)
        self.assertFalse(torch.equal(weights['visual.proj'],parameters['visual.proj']))

    def test_restore_rejects_missing_weights_and_nonfinite_before_mutating(self):
        parameters,names,_=configure_model(self.model,'both',2)
        weights=snapshot_trainable(parameters,names)
        broken=dict(weights)
        broken.pop('visual.proj')
        with self.assertRaisesRegex(ValueError,'names differ'):
            restore_trainable(parameters,names,broken)
        broken={n:v.clone() for n,v in weights.items()}
        broken['visual.proj'][0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'Invalid checkpoint'):
            restore_trainable(parameters,names,broken)
        self.assertTrue(all(torch.equal(parameters[n],weights[n]) for n in names))

    def test_selection_rejects_bad_mode_depth_and_non_clip_models(self):
        names=dict(self.model.named_parameters())
        for mode,blocks in [('both',0),('both',3),('all',2),('both',True)]:
            with self.assertRaises(ValueError):select_trainable_names(names,mode,blocks)
        with self.assertRaises(ValueError):select_trainable_names({'weight'},'both',2)

    def test_audit_detects_frozen_mutation_and_missing_gradients(self):
        parameters,names,_=configure_model(self.model,'image_only',2)
        with self.assertRaisesRegex(RuntimeError,'Missing/non-finite'):
            audit_gradients(parameters,names)
        before={n:p.detach().clone() for n,p in parameters.items()}
        with torch.no_grad():parameters['text_projection'].add_(1)
        with self.assertRaisesRegex(RuntimeError,'Frozen parameter changed'):
            audit_first_update(parameters,names,before)


if __name__=='__main__':
    unittest.main()
