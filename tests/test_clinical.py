import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
import data
from models import GraphFiLMRefineModel
from clinical_model import ClinicalRGModel, compute_loss
from test_frozen_pipeline import TinyBackbone


class ClinicalTest(unittest.TestCase):
    def test_direct_gradient_and_inference(self):
        torch.set_num_threads(2)
        args=SimpleNamespace(pretrained=False,fusion_dim=32,graph_dim=16,dropout=0.,
                             refine_initial_scale=.05,refine_threshold=.2,refine_gate_sharpness=25.,detach_refine_gate=True)
        with patch('models.timm.create_model',side_effect=lambda *a,**k:TinyBackbone()):
            model=ClinicalRGModel(args,len(data.AUX_COLUMNS),data.AUX_COLUMNS)
            original=GraphFiLMRefineModel(args,len(data.AUX_COLUMNS),data.AUX_COLUMNS)
        original.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith('clinical_rg_head.')},strict=True)
        images=torch.randn(4,3,64,64)
        model.eval(); original.eval()
        torch.testing.assert_close(model(images)['final_logits'],original(images)['final_logits'],rtol=0,atol=0)
        self.assertNotIn('clinical_rg_logits',model(images))
        model.train()
        for p in model.rgb_model.parameters(): p.requires_grad=False
        output=model(images)
        batch={'final':torch.tensor([0.,1.,0.,1.]),'aux':torch.zeros(4,len(data.AUX_COLUMNS)),
               'aux_mask':torch.zeros(4,len(data.AUX_COLUMNS))}
        weight=torch.tensor(2.)
        losses=compute_loss(output,batch,weight,None,.5)
        losses['loss_clinical'].backward()
        for module in [model.graph_gate.gcn_transform,model.graph_gate.context_pool,model.clinical_rg_head]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
        self.assertIsNone(model.graph_gate.gate_scale_logit.grad)
        self.assertTrue(all(p.grad is None for p in model.rg_classifier.parameters()))
        self.assertTrue(all(p.grad is None for p in model.rgb_model.parameters()))
        model.zero_grad(set_to_none=True)
        output=model(images)
        zero=compute_loss(output,batch,weight,None,0.)
        expected=data.compute_loss(output,batch,weight,None)
        torch.testing.assert_close(zero['loss'],expected['loss'],rtol=0,atol=0)
