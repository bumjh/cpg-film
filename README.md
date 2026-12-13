# CPG-FiLM

Patient-level glaucoma classification with clinical graph-conditioned FiLM and direct clinical RG supervision. The default method copies the Stage 1 RG classifier into Stage 2 and freezes it, with clinical loss weight **lambda = 0.25**.

## Method

Stage 1 trains a ConvNeXt-Tiny multi-task baseline for referable glaucoma (RG/NRG) and ten auxiliary findings. Stage 2 freezes the entire baseline and a copy of its final RG classifier. Trainable auxiliary adapters, clinical graph, FiLM parameters, modulation scale, auxiliary heads, and clinical RG head learn the refinement.

The Stage 2 objective is:

`L = L_final_RG + 0.5 * L_aux + 0.25 * L_clinical_RG`

RG losses are positive-weighted binary cross entropy over all RG and NRG examples. Auxiliary supervision uses valid finding masks. In this implementation, auxiliary heads supervise adapter features **before graph propagation**; the additional clinical RG head supervises the pooled graph context directly. No ranking loss is used.

The final classifier is frozen and stays in evaluation mode, but differentiation through it remains enabled, allowing final RG loss to update Graph-FiLM. The clinical RG head is used for training and diagnostic evaluation; it is absent from the exported inference checkpoint.

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Batch size | 32 | 16 |
| Best checkpoint | Validation RG AUROC | Validation RG AUROC |
| Maximum epochs / patience | 15 / 5 | 15 / 5 |
| Encoder learning rate | 1e-5 | Frozen |
| Trainable head learning rate | 3e-4 | 3e-4 |
| Final RG classifier | Trainable | Baseline copy, frozen |

Stage 2 uses `k=25`, `tau=0.20`, and a learnable scale initialized to `s=0.05`. The gate is `sigmoid(k * (p_baseline - tau))`. Default seeds: `123, 42, 7, 1004, 99, 15, 27, 2024, 2025, 2026`. Both stages use AdamW and cosine scheduling. Stage 2 uses weighted replacement sampling. CUDA nondeterminism can affect exact reproducibility.

## Setup and private data

Use Python 3.10 or newer, with a PyTorch/torchvision installation compatible with your hardware, then:

```bash
pip install -r requirements.txt
```

Copy `paths.example.json` to `paths.local.json` and supply your own paths. Relative paths are resolved from the working directory; run commands from this repository. Data, patient identifiers, training checkpoints, and experimental results are not distributed. The seed-42 inference checkpoint is available in the [v1.0 release](https://github.com/bumjh/cpg-film/releases/tag/v1.0).

Required inputs:

- Processed CSV: `Image`, binary `Final` (1=RG, 0=NRG), findings `ANRS, ANRI, RNFLDS, RNFLDI, BCLVS, BCLVI, NVT, DH, LD, LC`, and their validity masks `<finding>_m`.
- Image cache: `images.npy` and matching `paths.npy` in the cache directory. Images are RGB arrays; paths identify the corresponding image IDs. Use your existing preprocessing pipeline to prepare this cache. The loader resizes to 224x224 and applies ImageNet normalization.
- Patient split manifests named `split_manifest_seed<seed>_rgfixed_auxstrat_70_10_20.csv`, with `Image`, `split` (`train`, `val`, `test`), and `patient_group`. Preserve the same manifests across methods. Do not replace patient IDs with individual eye IDs.

To generate manifests from a processed CSV and original semicolon-delimited labels containing `Eye ID`, `Fellow Eye ID`, and `Final Label`:

```bash
python build_manifests.py --csv data/labels.csv --raw-labels data/raw_labels.csv --output-dir data/split_manifests
```

The builder keeps fellow-eye connected components together and uses integer optimization for approximately 70/10/20 splits with exact image/RG quotas and auxiliary balancing. It refuses to overwrite existing manifests. Existing verified manifests should be reused for comparison with earlier experiments.

## Train and evaluate

Train Stage 1 for all ten seeds, then Stage 2 for the same seeds:

```bash
python run.py baseline
python run.py
```

For a single seed:

```bash
python run.py baseline --seeds 1004
python run.py --seeds 1004
```

Stage 2 reuses Stage 1 checkpoints from the configured output root. To reuse compatible existing baselines elsewhere, add `baseline_outputs` to `paths.local.json`. Checkpoints must match the seed, CSV hash, manifest hash, baseline architecture, and AUROC selection criterion. Existing checkpoints are protected against overwriting.

```bash
python run.py --dry-run
python run.py --metrics-only
python export_summary.py --input-root outputs/graph_film_clinical_rg_frozen_classifier_w0.25
python export_summary.py --input-root outputs/baseline_mtl_imagenet
```

`--clinical-weight` permits ablations, with separate Stage 2 output directories. `--batch-size` overrides the default for the selected stage. Use `--workers 0` when debugging multiprocessing issues.

Results are written under `outputs/<method>/<method>_seed<seed>/`: best/last checkpoints, metric history (including validation AUPRC), test predictions, and an Excel report. Stage 2 also writes `clinical_rg_metrics.csv` (clinical-head and final RG AUROC/AUPRC) and `inference.pt`. Reports use patient-cluster bootstrap CIs (2,000 replicates by default); paired eyes are resampled together, while metrics remain image-level. Summary export aggregates existing reports without rerunning training.

## Inference checkpoint

```python
from types import SimpleNamespace
import torch
from data import AUX_COLUMNS
from models import GraphFiLMRefineModel

checkpoint = torch.load("path/to/inference.pt", map_location="cpu", weights_only=False)
model = GraphFiLMRefineModel(
    SimpleNamespace(**checkpoint["model_config"]), len(AUX_COLUMNS), AUX_COLUMNS
)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()
# images: normalized RGB tensor [batch, 3, 224, 224]
with torch.inference_mode():
    probabilities = model(images)["final_logits"].sigmoid()
```

### Operating Thresholds

The released [v1.0 inference checkpoint](https://github.com/bumjh/cpg-film/releases/tag/v1.0) corresponds to the CPG-FiLM model trained with seed 42 and selected based on validation RG AUROC.

The following operating thresholds were determined exclusively on the internal validation set:

| Operating point | Threshold |
| --- | ---: |
| Targeting 95% specificity | 0.004520416259765625 |
| Maximizing F1-score | 0.990234375 |

An image is classified as RG when its predicted RG probability is **greater than or equal to** the selected threshold. These validation-derived thresholds were applied unchanged to the internal test set.

```python
threshold = 0.004520416259765625  # Targeting 95% validation specificity
predicted_rg = probabilities >= threshold
```

AUROC and AUPRC are computed directly from continuous prediction probabilities and do not require a fixed classification threshold. AUPRC is calculated using average precision.

These thresholds correspond specifically to the released seed-42 checkpoint; independently trained checkpoints require their own validation-derived thresholds.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic inputs and a tiny mocked backbone, without downloading pretrained weights. They check clinical gradients, frozen weights, inference-head removal, baseline-to-Stage-2 evaluation, and mismatched split rejection. They do not establish performance on clinical data.
