"""CPU smoke checks using synthetic images and a tiny test backbone."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import data
import run


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_features = 4
        self.stem = nn.Conv2d(3, 4, 3, stride=32)
        self.stages = nn.ModuleList([nn.Identity()])

    def forward_head(self, x, pre_logits=True):
        return x.mean((2, 3))


class PipelineTest(unittest.TestCase):
    def test_baseline_then_proposed_and_ci(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(24):
                row = dict(Image=f'I{i}', Final=i % 2)
                for task in data.AUX_COLUMNS:
                    row[task] = (i // 2) % 2
                    row[f'{task}_m'] = 1
                rows.append(row)
            frame = pd.DataFrame(rows)
            csv = root/'labels.csv'
            frame.to_csv(csv, index=False)
            cache = root/'cache'; cache.mkdir()
            np.save(cache/'images.npy', np.zeros((24, 32, 32, 3), dtype=np.uint8))
            np.save(cache/'paths.npy', frame.Image.to_numpy())
            manifests = root/'manifests'; manifests.mkdir()
            manifest = manifests/'split_manifest_seed7_rgfixed_auxstrat_70_10_20.csv'
            pd.DataFrame({'Image':frame.Image, 'patient_group':[f'P{i//2}' for i in range(24)], 'split':['train']*16+['val']*4+['test']*4}).to_csv(manifest,index=False)
            paths = dict(csv=str(csv), cache=str(cache), manifests=str(manifests), outputs=str(root/'outputs'))
            cli = SimpleNamespace(method='baseline', dry_run=False, metrics_only=False, batch_size=8,
                                  workers=0, device='cpu', no_amp=True, epochs=1, bootstrap=4, clinical_weight=.25)
            with patch('models.timm.create_model', side_effect=lambda *a, **k:TinyBackbone()), contextlib.redirect_stdout(io.StringIO()):
                run.run_seed(cli, paths, 7)
                cli.method = 'proposed'
                run.run_seed(cli, paths, 7)
                cli.metrics_only = True
                run.run_seed(cli, paths, 7)
                # A stale/mismatched split must be rejected before training.
                manifest.write_text(manifest.read_text()+'\n')
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    run.run_seed(cli, paths, 7)
            output = root/'outputs'/'graph_film_clinical_rg_frozen_classifier_w0.25'/'graph_film_clinical_rg_frozen_classifier_w0.25_seed7'
            with pd.ExcelFile(output/'test_threshold_metrics.xlsx') as workbook:
                self.assertIn('auxiliary_bootstrap_ci', workbook.sheet_names)
                self.assertEqual(pd.read_excel(workbook,'run_info').head_type.iloc[0], 'graph_film_refine')
            baseline = torch.load(root/'outputs'/'baseline_mtl_imagenet'/'baseline_mtl_imagenet_seed7'/'best.pt', weights_only=False)
            proposed = torch.load(output/'best.pt', weights_only=False)
            self.assertTrue((output/'clinical_rg_metrics.csv').is_file())
            inference=torch.load(output/'inference.pt',weights_only=False)
            self.assertFalse(any(k.startswith('clinical_rg_head.') for k in inference['model_state_dict']))
            self.assertEqual(proposed['clinical_weight'],.25)
            for key, value in baseline['model_state_dict'].items():
                torch.testing.assert_close(value, proposed['model_state_dict']['rgb_model.'+key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
