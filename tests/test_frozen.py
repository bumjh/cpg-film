import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.nn import functional as F
import data
from models import RGBBaseline, GraphFiLMRefineModel
from frozen_clinical_model import FrozenClinicalRGModel
from test_frozen_pipeline import TinyBackbone


class FrozenTest(unittest.TestCase):
    def test_final_gradient_and_fixed_weights(self):
        torch.set_num_threads(2)
        args=SimpleNamespace(pretrained=False,fusion_dim=32,graph_dim=16,dropout=.2,
            refine_initial_scale=.05,refine_threshold=.2,refine_gate_sharpness=25.,detach_refine_gate=True)
        with patch('models.timm.create_model',side_effect=lambda *a,**k:TinyBackbone()):
            base=RGBBaseline(args).eval()
            model=FrozenClinicalRGModel(args,len(data.AUX_COLUMNS),data.AUX_COLUMNS)
            inference=GraphFiLMRefineModel(args,len(data.AUX_COLUMNS),data.AUX_COLUMNS).eval()
        model.initialize_from_baseline(base.state_dict())
        before={k:v.clone() for k,v in model.rg_classifier.state_dict().items()}
        model.train()
        self.assertFalse(model.rgb_model.training)
        self.assertFalse(model.rg_classifier.training)
        self.assertTrue(model.clinical_rg_head.training)
        images=torch.randn(4,3,64,64)
        outputs=model(images)
        target=torch.tensor([0.,1.,0.,1.])
        F.binary_cross_entropy_with_logits(outputs['final_logits'],target).backward()
        for module in [model.graph_gate.context_pool,model.graph_gate.context_film_head]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
        self.assertIsNotNone(model.graph_gate.gate_scale_logit.grad)
        self.assertTrue(all(p.grad is None for p in model.rg_classifier.parameters()))
        self.assertTrue(all(p.grad is None for p in model.rgb_model.parameters()))
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
        optimizer.step()
        for key,value in model.rg_classifier.state_dict().items():
            torch.testing.assert_close(value,before[key],rtol=0,atol=0)
            torch.testing.assert_close(value,base.final_head.state_dict()[key],rtol=0,atol=0)
        model.eval()
        inference.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith('clinical_rg_head.')},strict=True)
        torch.testing.assert_close(model(images)['final_logits'],inference(images)['final_logits'],rtol=0,atol=0)
        with torch.no_grad(): model.graph_gate.gate_scale_logit.fill_(-float('inf'))
        torch.testing.assert_close(model(images)['final_logits'],base(images)['final_logits'],rtol=0,atol=0)
