from __future__ import annotations
import os, re, math, random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import functional as TF, InterpolationMode
PATIENT_GROUP_CANDIDATE_COLUMNS = [
    "patient_id",
    "PatientID",
    "patient",
    "Patient",
    "subject_id",
    "SubjectID",
    "case_id",
    "CaseID",
    "study_id",
    "StudyID",
]

ALL_AUX_COLUMNS = [
    "ANRS",
    "ANRI",
    "RNFLDS",
    "RNFLDI",
    "BCLVS",
    "BCLVI",
    "NVT",
    "DH",
    "LD",
    "LC",
]

AUX_COLUMNS = ALL_AUX_COLUMNS
MASK_COLUMNS = ALL_MASK_COLUMNS = [f"{x}_m" for x in AUX_COLUMNS]
IMAGE_COL = "Image"
FINAL_COL = "Final"

class RGBTransform:
    def __init__(self, train=False):
        self.train = train

    def __call__(self, image):
        image = TF.resize(image, [224, 224], interpolation=InterpolationMode.BICUBIC)
        if self.train:
            if torch.rand(()) < .5:
                image = TF.hflip(image)
            image = TF.rotate(image, float(torch.empty(1).uniform_(-10, 10).item()), interpolation=InterpolationMode.BILINEAR)
            image = TF.adjust_brightness(image, float(torch.empty(1).uniform_(.90, 1.10).item()))
            image = TF.adjust_contrast(image, float(torch.empty(1).uniform_(.90, 1.10).item()))
            image = TF.adjust_saturation(image, float(torch.empty(1).uniform_(.92, 1.08).item()))
        return TF.normalize(TF.to_tensor(image), [.485, .456, .406], [.229, .224, .225])


class RGBDataset(Dataset):
    def __init__(self, frame, cache, train=False):
        self.df = frame.reset_index(drop=True)
        self.cache = cache
        self.transform = RGBTransform(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        array = np.asarray(self.cache.get(row.Image))
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
            array = array.transpose(1, 2, 0)
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        if np.issubdtype(array.dtype, np.floating):
            array = np.nan_to_num(array * (255 if np.nanmax(array) <= 1 else 1), nan=0, posinf=255, neginf=0)
        image = Image.fromarray(np.clip(array[..., :3], 0, 255).astype(np.uint8))
        labels, masks = [], []
        for label_col, mask_col in zip(AUX_COLUMNS, MASK_COLUMNS):
            label = parse_binary_value(row[label_col])
            valid = not math.isnan(label)
            labels.append(label if valid else 0.)
            masks.append(parse_mask_value(row[mask_col], fallback=valid) if valid else 0.)
        return {'image': self.transform(image), 'image_id': str(row.Image),
                'patient_group': str(row.patient_group), 'final': torch.tensor(float(row.Final)),
                'aux': torch.tensor(labels, dtype=torch.float32), 'aux_mask': torch.tensor(masks, dtype=torch.float32)}


def read_splits(csv, manifest_path):
    frame = pd.read_csv(csv)
    validate_columns(frame)
    frame['Final'] = _require_binary_labels(frame)
    manifest = pd.read_csv(manifest_path)
    if frame.Image.duplicated().any() or manifest.Image.duplicated().any():
        raise ValueError('Duplicate image IDs')
    if set(frame.Image) != set(manifest.Image) or set(manifest.split) != {'train', 'val', 'test'}:
        raise ValueError('Manifest must cover exactly the dataset with train/val/test splits')
    if 'patient_group' in manifest:
        if manifest.patient_group.isna().any() or manifest.patient_group.astype(str).str.strip().eq('').any():
            raise ValueError('Missing patient groups in manifest')
        frame['patient_group'] = frame.Image.map(manifest.set_index('Image').patient_group).astype(str)
    else:
        frame['patient_group'] = _patient_groups(frame, verbose=False).to_numpy()
    frame['split'] = frame.Image.map(manifest.set_index('Image').split)
    if frame.groupby('patient_group').split.nunique().max() != 1:
        raise ValueError('Patient group overlap across splits')
    return {split: frame.loc[frame.split == split].copy() for split in ['train', 'val', 'test']}
def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def parse_binary_value(value) -> float:
    if pd.isna(value):
        return math.nan

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "nan", "none", "null"}:
            return math.nan
        if normalized in {"0", "false", "no", "n", "nrg", "normal"}:
            return 0.0
        if normalized in {"1", "true", "yes", "y", "rg", "glaucoma"}:
            return 1.0

    return float(value)

def parse_mask_value(value, fallback: bool) -> float:
    if pd.isna(value):
        return float(fallback)

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "nan", "none", "null"}:
            return float(fallback)
        if normalized in {"0", "false", "no", "n"}:
            return 0.0
        if normalized in {"1", "true", "yes", "y"}:
            return 1.0

    return float(float(value) > 0)

def validate_columns(df: pd.DataFrame, require_targets: bool = True) -> None:
    required = [IMAGE_COL]
    if require_targets:
        required += [FINAL_COL, *AUX_COLUMNS, *MASK_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")

class NpyImageCache:
    def __init__(
        self,
        cache_dir: Path,
        images_name: str = "images.npy",
        paths_name: str = "paths.npy",
        mmap: bool = True,
        index_fallback: bool = True,
        lookup: str = "path",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.images_path = self.cache_dir / images_name
        self.paths_path = self.cache_dir / paths_name
        self.index_fallback = index_fallback
        self.mmap = mmap
        self.lookup = lookup

        if not self.images_path.exists():
            raise FileNotFoundError(f"Missing image cache file: {self.images_path}")
        if not self.paths_path.exists():
            raise FileNotFoundError(f"Missing path cache file: {self.paths_path}")

        self.images = self._open_images()
        self.paths = np.load(self.paths_path, allow_pickle=True)
        self.num_images = len(self.images)
        self.path_examples = [self._to_string(path) for path in self.paths[:5]]

        if self.num_images != len(self.paths):
            raise ValueError(
                f"images.npy and paths.npy length mismatch: {self.num_images} != {len(self.paths)}"
            )

        self.path_to_index = {} if lookup == "index" else self._build_path_index(self.paths)

    def _open_images(self) -> np.ndarray:
        mmap_mode = "r" if self.mmap else None
        return np.load(self.images_path, mmap_mode=mmap_mode)

    def _ensure_images(self) -> np.ndarray:
        if self.images is None:
            self.images = self._open_images()
        return self.images

    def __getstate__(self) -> Dict:
        state = self.__dict__.copy()
        state["images"] = None
        state["paths"] = None
        return state

    def __setstate__(self, state: Dict) -> None:
        self.__dict__.update(state)

    @staticmethod
    def _to_string(value) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="ignore")
        return str(value)

    @classmethod
    def _key_variants(cls, value) -> List[str]:
        raw = cls._to_string(value).strip()
        if not raw:
            return []

        normalized_path = os.path.normcase(os.path.normpath(raw))
        normalized_slash = normalized_path.replace("/", "\\")
        path_obj = Path(raw)

        candidates = [
            raw,
            raw.replace("/", "\\"),
            normalized_path,
            normalized_slash,
            path_obj.name,
            path_obj.stem,
            Path(normalized_slash).name,
            Path(normalized_slash).stem,
        ]

        deduped: List[str] = []
        seen = set()
        for candidate in candidates:
            key = str(candidate).strip().lower()
            if key and key not in seen:
                seen.add(key)
                deduped.append(key)
        return deduped

    @classmethod
    def _build_path_index(cls, paths: np.ndarray) -> Dict[str, Optional[int]]:
        path_to_index: Dict[str, Optional[int]] = {}
        for index, path_value in enumerate(paths):
            for key in cls._key_variants(path_value):
                if key in path_to_index:
                    path_to_index[key] = None
                else:
                    path_to_index[key] = index
        return path_to_index

    def get(self, image_value, source_index: Optional[int] = None) -> np.ndarray:
        images = self._ensure_images()

        if self.lookup == "index":
            if source_index is None:
                raise KeyError("cache lookup is set to 'index', but source_index is missing.")
            if 0 <= int(source_index) < self.num_images:
                return images[int(source_index)]
            raise IndexError(f"source_index {source_index} is outside images.npy length {self.num_images}")

        for key in self._key_variants(image_value):
            cache_index = self.path_to_index.get(key)
            if cache_index is not None:
                return images[int(cache_index)]

        if self.index_fallback and source_index is not None and 0 <= int(source_index) < self.num_images:
            return images[int(source_index)]

        raise KeyError(
            f"Could not match CSV Image value '{image_value}' to paths.npy. "
            f"First cached paths: {self.path_examples}"
        )

def _require_binary_labels(df: pd.DataFrame) -> pd.Series:
    labels = df[FINAL_COL].apply(parse_binary_value)
    if labels.isna().any():
        bad_count = int(labels.isna().sum())
        raise ValueError(f"{bad_count} rows have missing or invalid final labels.")
    return labels.astype(int)

def _derive_patient_group_from_image_id(image_id: object) -> str:
    stem = Path(str(image_id)).stem
    # Common fundus naming patterns use a patient/study id plus eye/view suffix.
    for pattern in [
        r"(?i)(?:[_\-. ](?:left|right|os|od|ou|le|re|l|r))$",
        r"(?i)(?:[_\-. ]eye(?:[_\-. ]?[lr]))$",
        r"(?i)(?:[_\-. ](?:fundus|disc|macula)\d*)$",
    ]:
        stem = re.sub(pattern, "", stem)
    return stem or str(image_id)

def _patient_groups(dataframe: pd.DataFrame, verbose: bool = True) -> pd.Series:
    for column in PATIENT_GROUP_CANDIDATE_COLUMNS:
        if column in dataframe.columns:
            groups = dataframe[column].fillna(dataframe[IMAGE_COL]).astype(str)
            if verbose:
                print(f"Patient-level split group column -> {column}")
            return groups

    groups = dataframe[IMAGE_COL].map(_derive_patient_group_from_image_id).astype(str)
    unique_groups = int(groups.nunique())
    if verbose:
        if unique_groups == len(dataframe):
            print(
                "Patient-level split requested by default, but no patient column or repeated derived Image groups were found. "
                "Using one Image per patient group."
            )
        else:
            print(f"Patient-level split groups derived from Image -> groups={unique_groups}, images={len(dataframe)}")
    return groups

def _split_strata(dataframe: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Build RG and auxiliary valid/missing strata without imputing missing labels."""
    strata = pd.DataFrame(index=dataframe.index)
    strata["rg_pos"] = labels.astype(int).to_numpy()
    strata["rg_neg"] = (labels.astype(int) == 0).astype(int).to_numpy()
    for label_col, mask_col in zip(ALL_AUX_COLUMNS, ALL_MASK_COLUMNS):
        values = dataframe[label_col].apply(parse_binary_value)
        masks = dataframe[mask_col].apply(lambda value: parse_mask_value(value, fallback=not pd.isna(value)))
        valid = values.notna() & (masks > 0)
        strata[f"{label_col}_pos"] = (valid & (values == 1)).astype(int).to_numpy()
        strata[f"{label_col}_neg"] = (valid & (values == 0)).astype(int).to_numpy()
        strata[f"{label_col}_missing"] = (~valid).astype(int).to_numpy()
    return strata

def compute_aux_pos_weights(train_df: pd.DataFrame, max_weight: float = 10.0, power: float = 0.5) -> torch.Tensor:
    if not AUX_COLUMNS:
        print("Auxiliary pos_weight skipped -> no active auxiliary tasks.")
        return torch.empty(0, dtype=torch.float32)

    weights: List[float] = []
    summaries: List[str] = []

    for label_col, mask_col in zip(AUX_COLUMNS, MASK_COLUMNS):
        labels = train_df[label_col].apply(parse_binary_value)
        valid_label = ~labels.isna()
        masks = pd.Series(0.0, index=train_df.index, dtype=float)
        masks.loc[valid_label] = train_df.loc[valid_label, mask_col].apply(
            lambda value: parse_mask_value(value, fallback=True)
        )
        valid = valid_label & (masks > 0)

        positives = int((labels[valid] == 1).sum())
        negatives = int((labels[valid] == 0).sum())

        if positives <= 0:
            weight = 1.0
        else:
            weight = (negatives / max(positives, 1)) ** power
            weight = min(float(weight), float(max_weight))

        weights.append(float(weight))
        summaries.append(f"{label_col}: pos={positives}, neg={negatives}, pos_weight={weight:.2f}")

    print("Auxiliary pos_weight from train split -> " + " | ".join(summaries))
    return torch.tensor(weights, dtype=torch.float32)

def compute_final_pos_weight(train_df: pd.DataFrame, max_weight: float = 10.0, power: float = 0.5) -> torch.Tensor:
    labels = _require_binary_labels(train_df)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())

    if positives <= 0:
        weight = 1.0
    else:
        weight = min(float((negatives / max(positives, 1)) ** power), float(max_weight))

    print(f"Final pos_weight from train split -> pos={positives}, neg={negatives}, pos_weight={weight:.2f}")
    return torch.tensor(weight, dtype=torch.float32)

def _safe_logit(probability: float) -> float:
    probability = min(max(float(probability), 1e-4), 1.0 - 1e-4)
    return math.log(probability / (1.0 - probability))

def compute_train_label_priors(train_df: pd.DataFrame) -> Tuple[float, torch.Tensor]:
    final_labels = _require_binary_labels(train_df)
    final_prior = float(final_labels.mean())

    if not AUX_COLUMNS:
        print(f"Label priors from train split -> Final={final_prior:.4f} | no active auxiliary tasks")
        return final_prior, torch.empty(0, dtype=torch.float32)

    aux_priors: List[float] = []
    for label_col, mask_col in zip(AUX_COLUMNS, MASK_COLUMNS):
        labels = train_df[label_col].apply(parse_binary_value)
        valid_label = ~labels.isna()
        masks = pd.Series(0.0, index=train_df.index, dtype=float)
        masks.loc[valid_label] = train_df.loc[valid_label, mask_col].apply(
            lambda value: parse_mask_value(value, fallback=True)
        )
        valid = valid_label & (masks > 0)
        aux_priors.append(float(labels[valid].mean()) if valid.any() else 0.5)

    print(
        f"Label priors from train split -> Final={final_prior:.4f} | "
        + " | ".join(f"{name}={prior:.4f}" for name, prior in zip(AUX_COLUMNS, aux_priors))
    )
    return final_prior, torch.tensor(aux_priors, dtype=torch.float32)

def initialize_output_biases(
    model: nn.Module,
    final_prior: float,
    aux_priors: torch.Tensor,
) -> None:
    final_linear = model.final_head[-1]
    aux_linear = model.aux_head[-1]
    if not isinstance(final_linear, nn.Linear) or not isinstance(aux_linear, nn.Linear):
        raise TypeError("Expected final_head and aux_head to end with nn.Linear.")

    with torch.no_grad():
        final_linear.bias.fill_(_safe_logit(final_prior))
        if aux_linear.bias.numel() > 0:
            aux_bias = torch.tensor([_safe_logit(float(prior)) for prior in aux_priors], dtype=aux_linear.bias.dtype)
            aux_linear.bias.copy_(aux_bias.to(aux_linear.bias.device))

def masked_auxiliary_loss(
    aux_logits: torch.Tensor,
    aux_targets: torch.Tensor,
    aux_masks: torch.Tensor,
    aux_pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if aux_logits.numel() == 0 or aux_targets.numel() == 0 or aux_masks.numel() == 0:
        return aux_logits.new_zeros(())

    raw_loss = F.binary_cross_entropy_with_logits(
        aux_logits,
        aux_targets,
        reduction="none",
        pos_weight=aux_pos_weight,
    )
    masked_loss = raw_loss * aux_masks
    denominator = aux_masks.sum().clamp_min(1.0)
    return masked_loss.sum() / denominator

def compute_loss(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    final_pos_weight: Optional[torch.Tensor] = None,
    aux_pos_weight: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    final_loss = F.binary_cross_entropy_with_logits(
        outputs["final_logits"],
        batch["final"],
        pos_weight=final_pos_weight,
    )
    aux_loss = masked_auxiliary_loss(
        outputs["aux_logits"],
        batch["aux"],
        batch["aux_mask"],
        aux_pos_weight=aux_pos_weight,
    )
    total_loss = final_loss + 0.5 * aux_loss

    return {
        "loss": total_loss,
        "loss_final": final_loss,
        "loss_aux": aux_loss,
    }

def build_multitask_sample_weights(
    dataframe: pd.DataFrame,
    include_final: bool = True,
    aux_task_names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    weights = np.ones(len(dataframe), dtype=np.float64)
    components = np.zeros(len(dataframe), dtype=np.float64)
    component_count = 0
    selected_aux = set(str(name) for name in aux_task_names) if aux_task_names is not None else None

    if include_final:
        final_labels = _require_binary_labels(dataframe)
        counts = final_labels.value_counts().to_dict()
        class_weights = {label: len(final_labels) / (2.0 * max(count, 1)) for label, count in counts.items()}
        components += final_labels.map(class_weights).astype(float).to_numpy()
        component_count += 1

    for label_col, mask_col in zip(AUX_COLUMNS, MASK_COLUMNS):
        if selected_aux is not None and label_col not in selected_aux:
            continue
        labels = dataframe[label_col].apply(parse_binary_value)
        valid_label = ~labels.isna()
        masks = pd.Series(0.0, index=dataframe.index, dtype=float)
        masks.loc[valid_label] = dataframe.loc[valid_label, mask_col].apply(
            lambda value: parse_mask_value(value, fallback=True)
        )
        valid = valid_label & (masks > 0)
        positives = int((labels[valid] == 1).sum())
        negatives = int((labels[valid] == 0).sum())
        if positives + negatives <= 0:
            continue

        task_component = np.zeros(len(dataframe), dtype=np.float64)
        valid_indices = np.where(valid.to_numpy())[0]
        valid_labels = labels[valid].astype(int)
        class_counts = {0: max(negatives, 1), 1: max(positives, 1)}
        valid_weights = valid_labels.map(
            lambda label: (positives + negatives) / (2.0 * class_counts[int(label)])
        ).astype(float).to_numpy()
        task_component[valid_indices] = valid_weights
        components += task_component
        component_count += 1

    if component_count > 0:
        weights = components / float(component_count)
    weights = np.clip(weights, 1e-3, np.percentile(weights, 99.5))
    weights = weights / max(float(weights.mean()), 1e-8)
    return weights
