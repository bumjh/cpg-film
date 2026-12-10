from types import SimpleNamespace
from PIL import Image
import torch

from data import AUX_COLUMNS, RGBTransform
from models import GraphFiLMRefineModel

# 1. Load checkpoint
checkpoint = torch.load(
    "checkpoints/inference.pt",
    map_location="cpu",
    weights_only=False
)

# 2. Build model
model = GraphFiLMRefineModel(
    SimpleNamespace(**checkpoint["model_config"]),
    len(AUX_COLUMNS),
    AUX_COLUMNS
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)
model.eval()

# 3. Load and preprocess image
image = Image.open("images/fundus.jpg").convert("RGB")

transform = RGBTransform(train=False)
images = transform(image).unsqueeze(0)

# 4. Inference
with torch.inference_mode():
    outputs = model(images)

    baseline_prob = outputs["preliminary_prob"].item()
    final_prob = outputs["final_logits"].sigmoid().item()

# 5. Print results
print(f"Baseline RG score: {baseline_prob:.4f}")
print(f"CPG-FiLM RG score:  {final_prob:.4f}")
