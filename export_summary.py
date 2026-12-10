"""Collect seed workbooks, including specificity and auxiliary bootstrap CIs.

Example:
    python export_summary.py --input-root outputs/baseline_mtl_imagenet
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

def row_by_mode(summary, mode):
    matched = summary.loc[summary['mode'].astype(str) == mode]
    if len(matched) != 1:
        raise ValueError(f'Expected one row for {mode}')
    return matched.iloc[0]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-xlsx', type=Path)
    parser.add_argument('--method', default=None, help='Default: infer from each seed folder name.')
    parser.add_argument('--aux-threshold-source', default='validation_f1')
    return parser.parse_args()


def select_aux(frame, preferred):
    if frame.empty:
        return frame.copy()
    if 'threshold_source' not in frame:
        frame = frame.copy()
        frame['threshold_source'] = 'unknown'
        return frame
    for source in (preferred, 'fixed_0.5'):
        selected = frame.loc[frame.threshold_source == source]
        if not selected.empty:
            return selected.copy()
    raise ValueError(f'No auxiliary threshold source matching {preferred!r} or fixed_0.5.')


def build_rows(sheets, path, method=None, preferred='validation_f1'):
    match = re.fullmatch(r'(.+)_seed(\d+)', path.parent.name)
    if not match:
        raise ValueError(f'Expected a METHOD_seedNUMBER folder: {path.parent}')
    identity = {'Method': method or match[1], 'seed': int(match[2])}
    summary = sheets['summary']
    spec = row_by_mode(summary, 'specificity_0.95')
    f1 = row_by_mode(summary, 'f1_optimal')
    aux = select_aux(sheets.get('auxiliary_metrics', pd.DataFrame()), preferred)
    aux_ci = sheets.get('auxiliary_bootstrap_ci', pd.DataFrame())
    if not aux.empty and not aux_ci.empty:
        keys = ['task', 'threshold_source']
        missing = [column for column in aux_ci if column not in aux and column not in keys]
        if missing:
            aux = aux.merge(aux_ci[keys + missing], on=keys, how='left', validate='one_to_one')

    row = dict(identity)
    metric_sources = [
        ('AUROC↑', 'auroc', spec),
        ('AUPRC↑', 'auprc', spec),
        ('Sensitivity @95% Spe↑', 'sensitivity', spec),
        ('Specificity @95% Spe↑', 'specificity', spec),
        ('F1 (opitmal_threshold) ↑', 'f1_score', f1),
    ]
    for label, metric, source in metric_sources:
        row[label] = float(source[metric])
    for label, metric, source in metric_sources:
        for bound in ('lower', 'upper'):
            row[f'{label} CI {bound}'] = source.get(f'{metric}_ci_{bound}', np.nan)
    row['threshold_source'] = spec.get('threshold_source', 'unknown')
    row['specificity_threshold'] = spec.get('threshold', np.nan)
    row['f1_threshold'] = f1.get('threshold', np.nan)
    row['confidence_level'] = spec.get('confidence_level', np.nan)
    row['AUX mean auc'] = pd.to_numeric(aux['auroc'], errors='coerce').mean() if not aux.empty else np.nan
    row['AUX mean auc CI lower'] = np.nan
    row['AUX mean auc CI upper'] = np.nan
    row['AUX mean auc valid_replicates'] = 0
    row['AUX CI status'] = 'missing; rerun export_test_threshold_metrics.py'
    row['aux_threshold_source'] = aux.threshold_source.iloc[0] if not aux.empty else None
    row['metrics_xlsx'] = str(path)

    # Macro-AUC CI comes from paired replicate means, never averaged CI endpoints.
    samples = sheets.get('auxiliary_bootstrap_samples', pd.DataFrame())
    if not aux.empty:
        if aux.task.duplicated().any():
            raise ValueError(f'Duplicate auxiliary tasks: {path}')
        tasks = aux.loc[pd.to_numeric(aux.auroc, errors='coerce').notna(), 'task'].tolist()
        if 'auroc_ci_lower' in aux and aux.auroc_ci_lower.notna().any():
            row['AUX CI status'] = 'task CIs available; macro CI unavailable'
        levels = pd.to_numeric(aux.get('confidence_level', pd.Series(dtype=float)), errors='coerce').dropna().unique()
        if not samples.empty and tasks and len(levels) == 1:
            level = float(levels[0])
            if not 0 < level < 1:
                raise ValueError(f'Invalid auxiliary confidence level: {level}')
            selected = samples.loc[(samples.threshold_source == row['aux_threshold_source']) & samples.task.isin(tasks)]
            pivot = selected.pivot(index='replicate', columns='task', values='auroc').reindex(columns=tasks)
            # Keep exactly the same task set in every macro-average replicate.
            means = pivot.replace([np.inf, -np.inf], np.nan).dropna().mean(axis=1)
            if len(means):
                alpha = 1 - level
                row['AUX mean auc CI lower'] = means.quantile(alpha / 2)
                row['AUX mean auc CI upper'] = means.quantile(1 - alpha / 2)
                row['AUX mean auc valid_replicates'] = len(means)
                row['AUX mean auc confidence_level'] = level
                row['AUX CI status'] = 'macro CI from complete paired task replicates; see auxiliary_tasks for task CIs'
        for key, value in reversed(list(identity.items())):
            aux.insert(0, key, value)
        aux['metrics_xlsx'] = str(path)
    return row, aux


def main():
    args = parse_args()
    paths = sorted(args.input_root.rglob('test_threshold_metrics.xlsx'))
    if not paths:
        raise FileNotFoundError(f'No test_threshold_metrics.xlsx under {args.input_root}')
    output = args.output_xlsx or args.input_root / 'experiment_summary_with_ci.xlsx'
    if output.resolve() in {path.resolve() for path in paths}:
        raise ValueError('Output must not overwrite a source metrics workbook.')
    rows, auxiliary = [], []
    wanted = {'summary', 'auxiliary_metrics', 'auxiliary_bootstrap_ci', 'auxiliary_bootstrap_samples'}
    for path in paths:
        with pd.ExcelFile(path) as workbook:
            sheets = {name: pd.read_excel(workbook, sheet_name=name) for name in wanted & set(workbook.sheet_names)}
        row, aux = build_rows(sheets, path.resolve(), args.method, args.aux_threshold_source)
        rows.append(row)
        if not aux.empty:
            auxiliary.append(aux)
        print(f"{row['Method']} seed={row['seed']}: {row['AUX CI status']}")
    table = pd.DataFrame(rows).sort_values(['Method', 'seed'])
    if table.duplicated(['Method', 'seed']).any():
        raise ValueError('Multiple source workbooks for the same Method/seed; narrow --input-root.')
    details = pd.concat(auxiliary, ignore_index=True) if auxiliary else pd.DataFrame()
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        table.to_excel(writer, sheet_name='summary', index=False)
        details.to_excel(writer, sheet_name='auxiliary_tasks', index=False)
        for sheet in writer.sheets.values():
            sheet.freeze_panes = 'C2'
            sheet.auto_filter.ref = sheet.dimensions
    print(f'Saved {len(table)} runs -> {output.resolve()}')


if __name__ == '__main__':
    main()
