"""Clinical supervision with a baseline-initialized, frozen final RG head."""
from clinical_model import ClinicalRGModel, compute_loss


class FrozenClinicalRGModel(ClinicalRGModel):
    def __init__(self, args, aux_tasks, aux_task_names):
        super().__init__(args, aux_tasks, aux_task_names)
        self.rgb_model.requires_grad_(False)
        self.rg_classifier.requires_grad_(False)
        self.rgb_model.eval()
        self.rg_classifier.eval()

    def initialize_from_baseline(self, state_dict):
        self.rgb_model.load_state_dict(state_dict, strict=True)
        self.rg_classifier.load_state_dict(self.rgb_model.final_head.state_dict(), strict=True)

    def train(self, mode=True):
        super().train(mode)
        # Fixed baseline representation and decision function, including dropout.
        # No no_grad/detach: final loss must still backpropagate through this head.
        self.rgb_model.eval()
        self.rg_classifier.eval()
        return self
