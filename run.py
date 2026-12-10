"""Direct clinical RG supervision with a baseline-initialized frozen final classifier.
Default: all 10 seeds, clinical lambda=0.25, frozen patient-split baseline.
python run.py --seeds 42 --clinical-weight 0.25
Comparison: --clinical-weight 0 / 0.1 / 1.0 (separate output directories).
Frozen baseline and final classifier stay in eval mode during training.
Final prediction does not use the diagnostic clinical head.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

import data
from metrics import export_report
from models import RGBBaseline, GraphFiLMRefineModel
from frozen_clinical_model import FrozenClinicalRGModel as ClinicalRGModel, compute_loss

ROOT = Path(__file__).resolve().parent
SEEDS = [123, 42, 7, 1004, 99, 15, 27, 2024, 2025, 2026]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_model(method, config):
    args = SimpleNamespace(**config)
    if method == 'baseline':
        return RGBBaseline(args)
    return ClinicalRGModel(args, len(data.AUX_COLUMNS), data.AUX_COLUMNS)


def evaluate(model, loader, device, amp):
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc='Evaluate', leave=False):
            with torch.autocast(device_type=device.type, enabled=amp):
                images = batch['image'].to(device, non_blocking=True)
                outputs = model(images, clinical=True) if isinstance(model, ClinicalRGModel) else model(images)
            final = outputs['final_logits'].sigmoid().float().cpu().numpy()
            aux = outputs['aux_logits'].sigmoid().float().cpu().numpy()
            for i, image in enumerate(batch['image_id']):
                row = dict(Image=image, patient_group=batch['patient_group'][i], final_target=float(batch['final'][i]), final_prob=float(final[i]))
                if 'clinical_rg_logits' in outputs:
                    row['clinical_rg_prob'] = float(outputs['clinical_rg_logits'][i].sigmoid().float().cpu())
                for j, task in enumerate(data.AUX_COLUMNS):
                    row.update({f'{task}_target': float(batch['aux'][i,j]), f'{task}_mask': float(batch['aux_mask'][i,j]), f'{task}_prob': float(aux[i,j])})
                rows.append(row)
    return pd.DataFrame(rows)


def run_seed(cli, paths, seed):
    data.seed_everything(seed)
    manifest = Path(paths['manifests']) / f'split_manifest_seed{seed}_rgfixed_auxstrat_70_10_20.csv'
    method_name = 'baseline_mtl_imagenet' if cli.method == 'baseline' else f'graph_film_clinical_rg_frozen_classifier_w{cli.clinical_weight:g}'
    output = Path(paths['outputs']) / method_name / f'{method_name}_seed{seed}'
    baseline = Path(paths.get('baseline_outputs', paths['outputs'])) / 'baseline_mtl_imagenet' / f'baseline_mtl_imagenet_seed{seed}' / 'best.pt'
    checkpoint = output / 'best.pt'
    for path in [Path(paths['csv']), manifest, Path(paths['cache'])/'images.npy', Path(paths['cache'])/'paths.npy']:
        if not path.is_file():
            raise FileNotFoundError(path)
    print(f'{cli.method} seed={seed}\n  manifest={manifest}\n  output={output}', flush=True)
    print(f'  k=25; tau=0.20; initial s=0.05 learnable; checkpoint=AUROC; clinical lambda={cli.clinical_weight:g}', flush=True)
    if cli.dry_run:
        if cli.method == 'proposed':
            print(f'  RGB checkpoint={baseline} (exists={baseline.is_file()})')
        return
    source_hash = digest(manifest)
    csv_hash = digest(paths['csv'])
    if cli.method == 'proposed' and not cli.metrics_only:
        if not baseline.is_file():
            raise FileNotFoundError(f'Train the matching new baseline first: {baseline}')
        warm = torch.load(baseline, map_location='cpu', weights_only=False)
        if warm.get('method') != 'baseline' or warm.get('seed') != seed or warm.get('manifest_sha256') != source_hash or warm.get('csv_sha256') != csv_hash:
            raise ValueError('Baseline checkpoint seed/data/split does not match this proposed run')
    if cli.method == 'proposed' and not cli.metrics_only and warm.get('selection_metric', 'val_auroc_final') != 'val_auroc_final':
        raise ValueError('This experiment requires an original AUROC-selected baseline')
    if cli.metrics_only and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not cli.metrics_only and checkpoint.exists():
        raise FileExistsError(f'Existing checkpoint: {checkpoint}. Use --metrics-only or another outputs directory.')
    frames = data.read_splits(paths['csv'], manifest)
    cache = data.NpyImageCache(Path(paths['cache']), index_fallback=False)
    batch_size = cli.batch_size or (32 if cli.method == 'baseline' else 16)
    loaders = {}
    for split, frame in frames.items():
        train = split == 'train'
        sampler = None
        if train and cli.method == 'proposed':
            weights = data.build_multitask_sample_weights(frame)
            sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(frame), replacement=True)
        loaders[split] = DataLoader(data.RGBDataset(frame, cache, train), batch_size=batch_size,
                                   shuffle=train and sampler is None, sampler=sampler,
                                   num_workers=cli.workers, pin_memory=True,
                                   **({'persistent_workers': True, 'prefetch_factor': 2} if cli.workers else {}))
    device = torch.device(cli.device)
    amp = device.type == 'cuda' and not cli.no_amp
    config = dict(pretrained=cli.method=='baseline' and not cli.metrics_only, fusion_dim=512, dropout=.2,
                  graph_dim=128, refine_initial_scale=.05, refine_threshold=.20,
                  refine_gate_sharpness=25., detach_refine_gate=True)
    if cli.metrics_only:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['manifest_sha256'] != source_hash or saved['csv_sha256'] != csv_hash or saved['method'] != cli.method or saved['seed'] != seed:
            raise ValueError('Saved checkpoint does not match requested data/split/method/seed')
        if cli.method == 'proposed' and saved.get('classifier_policy') != 'baseline_copy_frozen_eval':
            raise ValueError('Expected a frozen-classifier checkpoint')
        if saved.get('clinical_weight') != cli.clinical_weight:
            raise ValueError('Saved clinical loss weight does not match requested experiment')
        config = {**saved['model_config'], 'pretrained': False}
    model = make_model(cli.method, config).to(device)
    output.mkdir(parents=True, exist_ok=True)
    if not cli.metrics_only:
        final_prior, aux_priors = data.compute_train_label_priors(frames['train'])
        if cli.method == 'baseline':
            data.initialize_output_biases(model, final_prior, aux_priors)
        else:
            model.initialize_from_baseline(warm['model_state_dict'])
            for parameter in model.rgb_model.parameters():
                parameter.requires_grad = False
            del warm
        image_params = list(model.image_encoder.parameters()) if cli.method=='baseline' else []
        image_ids = {id(p) for p in image_params}
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in image_ids]
        groups = [{'params': head_params, 'lr': 3e-4}]
        if image_params:
            groups.insert(0, {'params': image_params, 'lr': 1e-5})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cli.epochs)
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
        final_weight = data.compute_final_pos_weight(frames['train']).to(device)
        aux_weight = data.compute_aux_pos_weights(frames['train']).to(device)
        best, patience, history = -np.inf, 0, []
        for epoch in range(1, cli.epochs+1):
            model.train()
            total, seen = 0., 0
            loss_totals = dict(loss_final=0., loss_aux=0., loss_clinical=0.)
            for batch in tqdm(loaders['train'], desc=f'{cli.method} seed={seed} epoch={epoch}'):
                batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    losses = compute_loss(model(batch['image']), batch, final_weight, aux_weight, cli.clinical_weight)
                    loss = losses['loss']
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                total += float(loss.detach()) * len(batch['image'])
                seen += len(batch['image'])
                for key in loss_totals:
                    loss_totals[key] += float(losses[key].detach()) * len(batch['image'])
            validation = evaluate(model, loaders['val'], device, amp)
            auc = roc_auc_score(validation.final_target, validation.final_prob)
            ap = average_precision_score(validation.final_target, validation.final_prob)
            history.append(dict(epoch=epoch, train_loss=total/seen, val_auroc_final=auc, val_auprc_final=ap,
                                clinical_weight=cli.clinical_weight, **{k:v/seen for k,v in loss_totals.items()}))
            if cli.method == 'proposed':
                history[-1].update(val_auprc_clinical=average_precision_score(validation.final_target, validation.clinical_rg_prob),
                                   val_auroc_clinical=roc_auc_score(validation.final_target, validation.clinical_rg_prob),
                                   modulation_scale=float(model.graph_gate.gate_scale.detach()))
            pd.DataFrame(history).to_csv(output/'metrics_history.csv', index=False)
            improved = auc > best + (1e-4 if cli.method=='baseline' else 0.)
            if improved:
                best, patience = auc, 0
            else:
                patience += 1
            saved = dict(model_state_dict=model.state_dict(), model_config=config, method=cli.method,
                         clinical_weight=cli.clinical_weight, selection_metric='val_auroc_final',
                         classifier_policy='baseline_copy_frozen_eval' if cli.method == 'proposed' else None,
                         loss_config=dict(rg_weight=1.,aux_weight=.5,rank_weight=0.,clinical_weight=cli.clinical_weight),
                         seed=seed, epoch=epoch, best_val_auroc=best, manifest_sha256=source_hash,
                         csv_sha256=csv_hash, split_manifest=str(manifest.resolve()),
                         rgb_checkpoint=str(baseline) if cli.method=='proposed' else None,
                         optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict())
            if improved:
                torch.save(saved, checkpoint)
            torch.save(saved, output/'last.pt')
            scheduler.step()
            print(f'epoch={epoch} validation AUROC={auc:.6f} AUPRC={ap:.6f} best AUROC={best:.6f}', flush=True)
            if patience >= 5:
                break
        del optimizer, scheduler, scaler, saved
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    print(f'Evaluating {checkpoint} | epoch={saved["epoch"]} | method={saved["method"]}', flush=True)
    validation = evaluate(model, loaders['val'], device, amp)
    test = evaluate(model, loaders['test'], device, amp)
    test.to_csv(output/'test_predictions.csv', index=False)
    if cli.method == 'proposed':
        diagnostic = []
        for split, frame in [('val',validation),('test',test)]:
            diagnostic.append(dict(split=split, n=len(frame), clinical_weight=cli.clinical_weight,
                clinical_auroc=roc_auc_score(frame.final_target,frame.clinical_rg_prob),
                clinical_auprc=average_precision_score(frame.final_target,frame.clinical_rg_prob),
                final_auroc=roc_auc_score(frame.final_target,frame.final_prob),
                final_auprc=average_precision_score(frame.final_target,frame.final_prob)))
        pd.DataFrame(diagnostic).to_csv(output/'clinical_rg_metrics.csv',index=False)
        torch.save(dict(model_state_dict={k:v for k,v in saved['model_state_dict'].items() if not k.startswith('clinical_rg_head.')},
                        model_config={**saved['model_config'],'pretrained':False}, seed=seed, epoch=saved['epoch'],
                        inference_model='GraphFiLMRefineModel', source_checkpoint=str(checkpoint)),output/'inference.pt')
    export_report(test, validation, checkpoint, output/'test_threshold_metrics.xlsx',
                  'simple' if cli.method=='baseline' else 'graph_film_refine', cli.bootstrap, seed,
                  provenance=dict(epoch=saved['epoch'], seed=seed, method=cli.method, clinical_weight=cli.clinical_weight,
                                  classifier_policy=saved.get('classifier_policy'),
                                  manifest_sha256=source_hash, csv_sha256=csv_hash,
                                  checkpoint_sha256=digest(checkpoint)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', nargs='?', choices=['baseline', 'proposed'], default='proposed')
    parser.add_argument('--clinical-weight', type=float, default=.25)
    parser.add_argument('--config', type=Path, default=ROOT/'paths.local.json')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--metrics-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    cli = parser.parse_args(argv)
    if not np.isfinite(cli.clinical_weight) or cli.clinical_weight < 0:
        parser.error('--clinical-weight must be finite and nonnegative')
    if cli.epochs < 1 or cli.bootstrap < 0 or cli.workers < 0 or (cli.batch_size is not None and cli.batch_size < 1):
        parser.error('Invalid epoch/bootstrap/worker/batch settings')
    if len(set(cli.seeds)) != len(cli.seeds):
        parser.error('Duplicate seeds')
    paths = json.loads(cli.config.read_text(encoding='utf-8-sig'))
    for seed in cli.seeds:
        run_seed(cli, paths, seed)


if __name__ == '__main__':
    main()
