from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from tqdm import tqdm
import data as base
def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    idx = int(np.argmax(tpr - fpr))
    threshold = float(thresholds[idx])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(1.0, 0.0))
    return threshold

def specificity_threshold(y_true: np.ndarray, y_prob: np.ndarray, target_specificity: float) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1.0 - fpr
    valid = np.where(specificity >= target_specificity)[0]
    if len(valid) == 0:
        idx = int(np.argmax(specificity))
    else:
        best_tpr = np.max(tpr[valid])
        tied = valid[np.where(tpr[valid] == best_tpr)[0]]
        finite = tied[np.isfinite(thresholds[tied])]
        idx = int(finite[-1] if len(finite) else tied[-1])
    threshold = float(thresholds[idx])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(1.0, 0.0))
    return threshold

def sensitivity_threshold(y_true: np.ndarray, y_prob: np.ndarray, target_sensitivity: float) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1.0 - fpr
    valid = np.where(tpr >= target_sensitivity)[0]
    if len(valid) == 0:
        idx = int(np.argmax(tpr))
    else:
        best_specificity = np.max(specificity[valid])
        tied = valid[np.where(specificity[valid] == best_specificity)[0]]
        finite = tied[np.isfinite(thresholds[tied])]
        idx = int(finite[0] if len(finite) else tied[0])
    threshold = float(thresholds[idx])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(1.0, 0.0))
    return threshold

def f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    order = np.argsort(-y_prob, kind="mergesort")
    sorted_prob = y_prob[order]
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true == 1)
    fp = np.cumsum(sorted_true == 0)
    total_positive = max(1, int(np.sum(sorted_true == 1)))
    distinct_end = np.r_[sorted_prob[:-1] != sorted_prob[1:], True]
    precision = tp / np.maximum(tp + fp, 1)
    sensitivity = tp / total_positive
    f1 = 2.0 * precision * sensitivity / np.maximum(precision + sensitivity, 1e-12)
    candidate_indices = np.flatnonzero(distinct_end)
    best_index = candidate_indices[int(np.argmax(f1[candidate_indices]))]
    return float(sorted_prob[best_index])

def summarize_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    label: str,
    auroc: float | None = None,
    auprc: float | None = None,
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    precision = tp / max(1, tp + fp)
    f1 = 2.0 * precision * sensitivity / max(1e-12, precision + sensitivity)
    return {
        "mode": label,
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "f1_score": float(f1),
        "accuracy": float((tp + tn) / max(1, len(y_true))),
        "specificity": float(specificity),
        "sensitivity": float(sensitivity),
        "auroc": float(roc_auc_score(y_true, y_prob) if auroc is None else auroc),
        "auprc": float(average_precision_score(y_true, y_prob) if auprc is None else auprc),
        "pred_pos_rate": float(np.mean(y_pred)),
    }

def evaluate_threshold_modes(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_specificity: float,
    target_sensitivity: float,
) -> pd.DataFrame:
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    specificity = 1.0 - fpr

    youden_index = int(np.argmax(tpr - fpr))
    youden = float(roc_thresholds[youden_index])

    spec_valid = np.where(specificity >= target_specificity)[0]
    spec_candidates = spec_valid[np.where(tpr[spec_valid] == np.max(tpr[spec_valid]))[0]]
    spec_finite = spec_candidates[np.isfinite(roc_thresholds[spec_candidates])]
    spec_index = int(spec_finite[-1] if len(spec_finite) else spec_candidates[-1])
    spec_threshold = float(roc_thresholds[spec_index])

    sens_valid = np.where(tpr >= target_sensitivity)[0]
    sens_candidates = sens_valid[
        np.where(specificity[sens_valid] == np.max(specificity[sens_valid]))[0]
    ]
    sens_finite = sens_candidates[np.isfinite(roc_thresholds[sens_candidates])]
    sens_index = int(sens_finite[0] if len(sens_finite) else sens_candidates[0])
    sens_threshold = float(roc_thresholds[sens_index])

    thresholds = [
        ("youden", youden),
        (
            f"specificity_{target_specificity:.2f}",
            spec_threshold,
        ),
        (
            f"sensitivity_{target_sensitivity:.2f}",
            sens_threshold,
        ),
        ("f1_optimal", f1_threshold(y_true, y_prob)),
    ]
    return pd.DataFrame([
        summarize_at_threshold(y_true, y_prob, threshold, label, auroc=auroc, auprc=auprc)
        for label, threshold in thresholds
    ])

def evaluate_fixed_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Dict[str, float],
) -> pd.DataFrame:
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    return pd.DataFrame([
        summarize_at_threshold(
            y_true,
            y_prob,
            threshold=float(threshold),
            label=label,
            auroc=auroc,
            auprc=auprc,
        )
        for label, threshold in thresholds.items()
    ])

def auxiliary_f1_thresholds(predictions: pd.DataFrame) -> Dict[str, float]:
    thresholds: Dict[str, float] = {}
    rg_predictions = predictions[predictions["final_target"].astype(float) >= 0.5]
    for task in base.AUX_COLUMNS:
        target_column = f"{task}_target"
        probability_column = f"{task}_prob"
        mask_column = f"{task}_mask"
        if not {target_column, probability_column, mask_column}.issubset(rg_predictions.columns):
            continue
        valid = (
            rg_predictions[target_column].notna()
            & rg_predictions[probability_column].notna()
            & (rg_predictions[mask_column].astype(float) > 0)
        )
        task_frame = rg_predictions.loc[valid]
        if task_frame.empty:
            thresholds[task] = 0.5
            continue
        y_true = task_frame[target_column].astype(int).to_numpy()
        y_prob = task_frame[probability_column].astype(float).to_numpy()
        thresholds[task] = f1_threshold(y_true, y_prob) if np.unique(y_true).size == 2 else 0.5
    return thresholds

def evaluate_auxiliary_features(
    predictions: pd.DataFrame,
    thresholds: Dict[str, float],
    threshold_source: str,
) -> pd.DataFrame:
    rows = []
    rg_predictions = predictions[predictions["final_target"].astype(float) >= 0.5]
    for task in base.AUX_COLUMNS:
        target_column = f"{task}_target"
        probability_column = f"{task}_prob"
        mask_column = f"{task}_mask"
        if not {target_column, probability_column, mask_column}.issubset(rg_predictions.columns):
            continue
        valid = (
            rg_predictions[target_column].notna()
            & rg_predictions[probability_column].notna()
            & (rg_predictions[mask_column].astype(float) > 0)
        )
        task_frame = rg_predictions.loc[valid]
        if task_frame.empty:
            continue

        y_true = task_frame[target_column].astype(int).to_numpy()
        y_prob = task_frame[probability_column].astype(float).to_numpy()
        threshold = float(thresholds.get(task, 0.5))
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        rows.append({
            "task": task,
            "scope": "ground_truth_RG_and_valid_agreement_mask",
            "threshold_source": threshold_source,
            "threshold": threshold,
            "valid_n": int(len(y_true)),
            "positive_n": int(np.sum(y_true == 1)),
            "negative_n": int(np.sum(y_true == 0)),
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "accuracy": float((tp + tn) / max(1, len(y_true))),
            "specificity": float(tn / max(1, tn + fp)),
            "auroc": (
                float(roc_auc_score(y_true, y_prob))
                if np.unique(y_true).size == 2
                else float("nan")
            ),
            "auprc": (
                float(average_precision_score(y_true, y_prob))
                if np.sum(y_true == 1) > 0
                else float("nan")
            ),
            "pred_pos_rate": float(np.mean(y_pred)),
        })
    return pd.DataFrame(rows)

def auxiliary_patient_cluster_bootstrap(
    eval_df: pd.DataFrame,
    threshold_sets: Dict[str, Dict[str, float]],
    replicates: int,
    confidence_level: float,
    seed: int,
    show_progress: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Resample patients, preserving paired eyes and fixed auxiliary thresholds."""
    if replicates <= 0:
        return pd.DataFrame(), pd.DataFrame()
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("--confidence-level must be between 0 and 1.")
    if "patient_group" not in eval_df or eval_df["patient_group"].isna().any():
        raise ValueError("Non-missing patient_group is required for auxiliary bootstrap.")
    # Positional indices are needed for iloc, including non-contiguous input indices.
    frame = eval_df.reset_index(drop=True)
    group_indices = [group.index.to_numpy() for _, group in frame.groupby("patient_group", sort=False)]
    if not group_indices:
        return pd.DataFrame(), pd.DataFrame()
    rng = np.random.default_rng(seed)
    records = []
    for replicate in tqdm(range(replicates), desc="Auxiliary patient bootstrap CI", disable=not show_progress):
        sampled_groups = rng.integers(0, len(group_indices), size=len(group_indices))
        sample = frame.iloc[np.concatenate([group_indices[index] for index in sampled_groups])]
        for source, thresholds in threshold_sets.items():
            result = evaluate_auxiliary_features(sample, thresholds, source)
            if result.empty:
                continue
            # Undefined metrics must not become artificial zero-valued CI samples.
            result.loc[result["positive_n"] == 0, ["recall", "auprc"]] = np.nan
            result.loc[result["negative_n"] == 0, "specificity"] = np.nan
            result.loc[result["tp"] + result["fp"] == 0, "precision"] = np.nan
            result.loc[2 * result["tp"] + result["fp"] + result["fn"] == 0, "f1_score"] = np.nan
            result.insert(0, "replicate", replicate)
            records.append(result)
    if not records:
        return pd.DataFrame(), pd.DataFrame()
    distribution = pd.concat(records, ignore_index=True)
    alpha = 1.0 - confidence_level
    metrics = ["precision", "recall", "f1_score", "accuracy", "specificity", "auroc", "auprc", "pred_pos_rate"]
    rows = []
    for (task, source), group in distribution.groupby(["task", "threshold_source"], sort=False):
        row = {
            "task": task,
            "threshold_source": source,
            "confidence_level": confidence_level,
            "valid_replicates": int(group["replicate"].nunique()),
        }
        for metric in metrics:
            values = group[metric].replace([np.inf, -np.inf], np.nan).dropna()
            row[f"{metric}_valid_replicates"] = len(values)
            row[f"{metric}_ci_lower"] = float(values.quantile(alpha / 2)) if len(values) else np.nan
            row[f"{metric}_ci_upper"] = float(values.quantile(1 - alpha / 2)) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows), distribution

def patient_cluster_bootstrap(
    eval_df: pd.DataFrame,
    target_specificity: float,
    target_sensitivity: float,
    replicates: int,
    confidence_level: float,
    seed: int,
    show_progress: bool,
    fixed_thresholds: Dict[str, float] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if replicates <= 0:
        return pd.DataFrame(), pd.DataFrame()
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("--confidence-level must be between 0 and 1.")
    if "patient_group" not in eval_df:
        raise ValueError("patient_group is required for patient-cluster bootstrap.")

    group_indices = [
        group.index.to_numpy(dtype=np.int64)
        for _, group in eval_df.groupby("patient_group", sort=False)
    ]
    rng = np.random.default_rng(seed)
    records = []
    iterator = range(replicates)
    iterator = tqdm(iterator, desc="Patient bootstrap CI", disable=not show_progress)
    for replicate in iterator:
        sampled_groups = rng.integers(0, len(group_indices), size=len(group_indices))
        sampled_indices = np.concatenate([group_indices[index] for index in sampled_groups])
        sample = eval_df.iloc[sampled_indices]
        y_true = sample["final_target"].astype(int).to_numpy()
        if np.unique(y_true).size < 2:
            continue
        y_prob = sample["final_prob"].astype(float).to_numpy()
        if fixed_thresholds is None:
            replicate_summary = evaluate_threshold_modes(
                y_true,
                y_prob,
                target_specificity=target_specificity,
                target_sensitivity=target_sensitivity,
            )
        else:
            replicate_summary = evaluate_fixed_thresholds(y_true, y_prob, fixed_thresholds)
        replicate_summary.insert(0, "replicate", replicate)
        records.append(replicate_summary)

    if not records:
        raise RuntimeError("No valid bootstrap replicates contained both outcome classes.")
    distribution = pd.concat(records, ignore_index=True)
    alpha = 1.0 - confidence_level
    metric_columns = [
        "threshold",
        "f1_score",
        "accuracy",
        "specificity",
        "sensitivity",
        "auroc",
        "auprc",
        "pred_pos_rate",
    ]
    ci_rows = []
    for mode, group in distribution.groupby("mode", sort=False):
        row: Dict[str, float] = {
            "mode": mode,
            "confidence_level": confidence_level,
            "valid_replicates": int(group["replicate"].nunique()),
        }
        for metric in metric_columns:
            if group[metric].nunique(dropna=False) == 1:
                row[f"{metric}_ci_lower"] = float(group[metric].iloc[0])
                row[f"{metric}_ci_upper"] = float(group[metric].iloc[0])
                continue
            row[f"{metric}_ci_lower"] = float(group[metric].quantile(alpha / 2.0))
            row[f"{metric}_ci_upper"] = float(group[metric].quantile(1.0 - alpha / 2.0))
        ci_rows.append(row)
    return pd.DataFrame(ci_rows), distribution

def export_report(eval_df, val_predictions, checkpoint_path, output_xlsx, head_type, replicates=2000, seed=42, provenance=None):
    eval_df = eval_df.reset_index(drop=True).copy()
    checkpoint_path, output_xlsx = Path(checkpoint_path), Path(output_xlsx)
    cli_args = SimpleNamespace(threshold_source='validation', target_specificity=.95, target_sensitivity=.95, bootstrap_replicates=replicates, confidence_level=.95, bootstrap_seed=seed, show_progress=True)
    y_true = eval_df.final_target.astype(int).to_numpy()
    y_prob = eval_df.final_prob.astype(float).to_numpy()
    metrics = {'val_auroc_final': roc_auc_score(y_true, y_prob)}
    fixed_thresholds = None
    validation_threshold_summary = pd.DataFrame()
    if cli_args.threshold_source == "validation":
        if val_predictions is None or "final_target" not in val_predictions:
            raise RuntimeError("Validation predictions are required for validation-fixed thresholds.")
        val_eval_df = val_predictions.dropna(subset=["final_target", "final_prob"]).copy()
        val_true = val_eval_df["final_target"].astype(int).to_numpy()
        val_prob = val_eval_df["final_prob"].astype(float).to_numpy()
        validation_threshold_summary = evaluate_threshold_modes(
            val_true,
            val_prob,
            target_specificity=cli_args.target_specificity,
            target_sensitivity=cli_args.target_sensitivity,
        )
        fixed_thresholds = {
            str(row.mode): float(row.threshold)
            for row in validation_threshold_summary.itertuples(index=False)
        }
        summary = evaluate_fixed_thresholds(y_true, y_prob, fixed_thresholds)
    else:
        summary = evaluate_threshold_modes(
            y_true,
            y_prob,
            target_specificity=cli_args.target_specificity,
            target_sensitivity=cli_args.target_sensitivity,
        )
    summary.insert(1, "threshold_source", cli_args.threshold_source)
    ci_summary, bootstrap_distribution = patient_cluster_bootstrap(
        eval_df,
        target_specificity=cli_args.target_specificity,
        target_sensitivity=cli_args.target_sensitivity,
        replicates=cli_args.bootstrap_replicates,
        confidence_level=cli_args.confidence_level,
        seed=cli_args.bootstrap_seed,
        show_progress=cli_args.show_progress,
        fixed_thresholds=fixed_thresholds,
    )
    if not ci_summary.empty:
        summary = summary.merge(ci_summary, on="mode", how="left", validate="one_to_one")
    for row in summary.itertuples(index=False):
        eval_df[f"pred_{row.mode}"] = (y_prob >= float(row.threshold)).astype(int)

    auxiliary_threshold_rows = []
    auxiliary_threshold_sets = {"fixed_0.5": {task: 0.5 for task in base.AUX_COLUMNS}}
    auxiliary_metrics_frames = [
        evaluate_auxiliary_features(
            eval_df,
            thresholds={task: 0.5 for task in base.AUX_COLUMNS},
            threshold_source="fixed_0.5",
        )
    ]
    if val_predictions is not None and "final_target" in val_predictions:
        validation_aux_thresholds = auxiliary_f1_thresholds(val_predictions)
        auxiliary_threshold_sets["validation_f1"] = validation_aux_thresholds
        auxiliary_threshold_rows = [
            {
                "task": task,
                "threshold_source": "validation_f1",
                "threshold": threshold,
            }
            for task, threshold in validation_aux_thresholds.items()
        ]
        auxiliary_metrics_frames.append(
            evaluate_auxiliary_features(
                eval_df,
                thresholds=validation_aux_thresholds,
                threshold_source="validation_f1",
            )
        )
    auxiliary_metrics = pd.concat(auxiliary_metrics_frames, ignore_index=True)
    auxiliary_threshold_summary = pd.DataFrame(auxiliary_threshold_rows)
    auxiliary_ci, auxiliary_bootstrap_samples = auxiliary_patient_cluster_bootstrap(
        eval_df,
        threshold_sets=auxiliary_threshold_sets,
        replicates=cli_args.bootstrap_replicates,
        confidence_level=cli_args.confidence_level,
        seed=cli_args.bootstrap_seed,
        show_progress=cli_args.show_progress,
    )
    if not auxiliary_ci.empty:
        auxiliary_metrics = auxiliary_metrics.merge(
            auxiliary_ci, on=["task", "threshold_source"], how="left", validate="one_to_one"
        )

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing threshold metrics workbook -> {output_xlsx.resolve()}")
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        validation_threshold_summary.to_excel(writer, sheet_name="validation_thresholds", index=False)
        auxiliary_metrics.to_excel(writer, sheet_name="auxiliary_metrics", index=False)
        auxiliary_threshold_summary.to_excel(writer, sheet_name="auxiliary_thresholds", index=False)
        auxiliary_ci.to_excel(writer, sheet_name="auxiliary_bootstrap_ci", index=False)
        auxiliary_bootstrap_samples.to_excel(writer, sheet_name="auxiliary_bootstrap_samples", index=False)
        eval_df.to_excel(writer, sheet_name="test_predictions", index=False)
        ci_summary.to_excel(writer, sheet_name="bootstrap_ci", index=False)
        bootstrap_distribution.to_excel(writer, sheet_name="bootstrap_samples", index=False)
        pd.DataFrame([{
            **(provenance or {}),
            "checkpoint": str(checkpoint_path),
            "stage": "stage3",
            "head_type": head_type,
            "test_auroc_from_validate": metrics.get("val_auroc_final"),
            "threshold_source": cli_args.threshold_source,
            "bootstrap_method": (
                "patient-cluster percentile bootstrap; validation threshold fixed"
                if fixed_thresholds is not None
                else "patient-cluster percentile bootstrap; test threshold re-estimated per replicate"
            ),
            "bootstrap_replicates_requested": cli_args.bootstrap_replicates,
            "auxiliary_bootstrap_method": "patient-cluster percentile bootstrap; fixed thresholds; ground-truth RG with valid task mask",
            "bootstrap_seed": cli_args.bootstrap_seed,
            "confidence_level": cli_args.confidence_level,
            "patient_groups": int(eval_df["patient_group"].nunique()),
        }]).to_excel(writer, sheet_name="run_info", index=False)

    print(f"Saved Excel: {output_xlsx.resolve()}")
    print(summary.to_string(index=False))
    print("Auxiliary feature metrics:")
    print(auxiliary_metrics.to_string(index=False))
