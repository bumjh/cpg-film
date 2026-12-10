"""Training-only linear RG supervision on the post-GCN global context."""
import torch
from torch import nn
from torch.nn import functional as F
import data
from models import GraphFiLMRefineModel


class ClinicalRGModel(GraphFiLMRefineModel):
    def __init__(self,args,aux_tasks,aux_task_names):
        super().__init__(args,aux_tasks,aux_task_names)
        # Preserve the original model/sampler RNG sequence for lambda=0 controls.
        with torch.random.fork_rng(devices=[]):
            self.clinical_rg_head = nn.Linear(args.graph_dim,1)

    def forward(self,images,clinical=False):
        outputs = super().forward(images)
        if self.training or clinical:
            outputs['clinical_rg_logits'] = self.clinical_rg_head(outputs['graph_context']).squeeze(1)
        return outputs


def compute_loss(outputs,batch,final_weight,aux_weight,clinical_weight):
    losses = data.compute_loss(outputs,batch,final_weight,aux_weight)
    # All RG/NRG samples; no auxiliary mask, gate, scale, or detach here.
    if 'clinical_rg_logits' in outputs and clinical_weight > 0:
        clinical = F.binary_cross_entropy_with_logits(outputs['clinical_rg_logits'],batch['final'],pos_weight=final_weight)
    else:
        clinical = losses['loss'].new_zeros(())
    losses['loss_clinical'] = clinical
    losses['loss'] = losses['loss'] + clinical_weight * clinical
    return losses
