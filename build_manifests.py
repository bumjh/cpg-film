"""Build patient-level 70/10/20 manifests from raw Fellow Eye ID links.

Whole patient groups are allocated by integer optimization. Seeds shuffle groups
within identical profiles; they never search for favorable model performance.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, kron, vstack

TASKS = ['ANRS','ANRI','RNFLDS','RNFLDI','BCLVS','BCLVI','NVT','DH','LD','LC']


def patient_groups(data, raw):
    if raw['Eye ID'].isna().any() or raw['Eye ID'].duplicated().any():
        raise ValueError('Missing or duplicate raw eye IDs')
    raw = raw.set_index('Eye ID')
    if not set(data.Image).issubset(raw.index):
        raise ValueError('Processed eyes missing from raw labels')
    expected = data.Image.map(raw['Final Label']).map({'RG': 1, 'NRG': 0})
    if not np.array_equal(expected.to_numpy(), data.Final.to_numpy()):
        raise ValueError('Raw/processed final labels differ')
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        if parent[a] != a:
            parent[a] = find(parent[a])
        return parent[a]
    links = []
    for eye, fellow in raw['Fellow Eye ID'].items():
        find(eye)
        if pd.notna(fellow) and str(fellow).strip():
            fellow = str(fellow).strip()
            a, b = find(eye), find(fellow)
            parent[max(a,b)] = min(a,b)
            links.append((eye,fellow))
    groups = data.Image.map(lambda x: 'patient_' + find(x))
    sizes = groups.value_counts()
    audit = dict(raw_rows=len(raw), missing_fellow=int(raw['Fellow Eye ID'].isna().sum()),
                 groups=int(len(sizes)), group_size_counts={str(k):int(v) for k,v in sizes.value_counts().items()},
                 external_fellow_ids=len(set(b for a,b in links)-set(raw.index)),
                 self_links=sum(a==b for a,b in links),
                 nonreciprocal_links=sum(b not in raw.index or raw.at[b,'Fellow Eye ID'] != a for a,b in links))
    if sizes.max() > 2 or audit['self_links']:
        raise ValueError(f'Unexpected fellow-eye components: {audit}')
    return groups, audit, links


def strata(data):
    result = {}
    for task in TASKS:
        valid = data[task].isin([0,1]) & (data[task+'_m'].fillna(1) > 0)
        result[task+'_pos'] = (valid & data[task].eq(1)).astype(int)
        result[task+'_neg'] = (valid & data[task].eq(0)).astype(int)
        result[task+'_missing'] = (~valid).astype(int)
    return pd.DataFrame(result)


SEEDS = [123, 42, 7, 1004, 99, 15, 27, 2024, 2025, 2026]
SPLITS = ['train', 'val', 'test']


def quotas(n):
    test = round(n * .2)
    val = round((n - test) * .125)
    return np.array([n - test - val, val, test], dtype=int)


def allocate(profiles, counts, sizes, positives, targets, time_limit, missing_columns):
    """Integer profile counts per split, minimizing normalized aux deviations."""
    p, f = profiles.shape
    nx, ne = 3 * p, 3 * f
    count_constraint = hstack([kron(np.ones((1, 3)), eye(p)), csr_matrix((p, ne))])
    totals = np.vstack([sizes, positives, (sizes == 2).astype(int)])
    quota_constraint = hstack([kron(eye(3), csr_matrix(totals)), csr_matrix((9, ne))])
    features = kron(eye(3), csr_matrix(profiles.T))
    target = targets.reshape(-1)
    deviations = vstack([hstack([features, -eye(ne)]), hstack([-features, -eye(ne)])])
    matrix = vstack([count_constraint, quota_constraint, deviations]).tocsr()
    expected = np.column_stack([quotas(int(sizes @ counts)), quotas(int(positives @ counts)), quotas(int((sizes == 2) @ counts))]).reshape(-1)
    lower = np.r_[counts, expected, np.full(2 * ne, -np.inf)]
    upper = np.r_[counts, expected, target, -target]
    weights = 1 / np.maximum(target, 1)
    missing = np.tile(missing_columns, 3)
    objective = np.r_[np.zeros(nx), weights * missing]
    result = milp(
        objective, integrality=np.r_[np.ones(nx), np.zeros(ne)],
        bounds=Bounds(np.zeros(nx + ne), np.r_[np.tile(counts, 3), np.full(ne, np.inf)]),
        constraints=LinearConstraint(matrix, lower, upper),
        options={'time_limit': time_limit, 'mip_rel_gap': .001},
    )
    if result.x is None:
        raise RuntimeError(f'No feasible allocation satisfying exact sizes/RG quotas: {result.message}')
    first = dict(status=int(result.status), message=result.message, objective=float(result.fun), gap=float(result.mip_gap))
    allocation = np.rint(result.x[:nx]).astype(int).reshape(3, p)
    # Swap whole groups only between profiles with identical size, RG count,
    # and missing counts. This preserves all higher-priority constraints exactly.
    keys = np.column_stack([sizes, positives, profiles[:, missing_columns]])
    _, classes = np.unique(keys, axis=0, return_inverse=True)
    buckets = [np.flatnonzero(classes == k) for k in np.unique(classes)]
    buckets = [b for b in buckets if len(b) > 1]
    rng = np.random.default_rng(0)
    secondary_weights = (1 / np.maximum(targets, 1)) * (~missing_columns)
    actual = allocation @ profiles
    before = float((abs(actual-targets)*secondary_weights).sum())
    accepted = 0
    for _ in range(100000 if buckets else 0):
        bucket = buckets[int(rng.integers(len(buckets)))]
        i, j = rng.choice(bucket, 2, replace=False)
        a, b = rng.choice(3, 2, replace=False)
        if allocation[a,i] == 0 or allocation[b,j] == 0:
            continue
        delta = profiles[j] - profiles[i]
        old = (abs(actual[a]-targets[a])*secondary_weights[a]).sum() + (abs(actual[b]-targets[b])*secondary_weights[b]).sum()
        new = (abs(actual[a]+delta-targets[a])*secondary_weights[a]).sum() + (abs(actual[b]-delta-targets[b])*secondary_weights[b]).sum()
        if new < old - 1e-12:
            allocation[a,i] -= 1; allocation[b,j] -= 1
            allocation[a,j] += 1; allocation[b,i] += 1
            actual[a] += delta; actual[b] -= delta
            accepted += 1
    after = float((abs(actual-targets)*secondary_weights).sum())
    assert np.array_equal(actual[:,missing_columns], (np.rint(result.x[:nx]).reshape(3,p) @ profiles)[:,missing_columns])
    if not np.array_equal(allocation.sum(axis=0), counts):
        raise RuntimeError('Profile counts changed')
    if not np.array_equal(allocation @ sizes, quotas(int(sizes @ counts))):
        raise RuntimeError('Image quotas violated')
    if not np.array_equal(allocation @ positives, quotas(int(positives @ counts))):
        raise RuntimeError('RG quotas violated')
    if not np.array_equal(allocation @ (sizes == 2), quotas(int((sizes == 2) @ counts))):
        raise RuntimeError('Paired-group quotas violated')
    return allocation, {'missing_stage': first,
                        'secondary_method':'deterministic whole-group swaps preserving size/RG/missing counts',
                        'secondary_objective_before':before, 'secondary_objective_after':after,
                        'accepted_swaps':accepted}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=Path(__file__).parent / 'JustRAIGS_processed.csv')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'split_manifests' / 'patient_rg_aux_v4')
    parser.add_argument('--raw-labels', type=Path, required=True)
    parser.add_argument('--time-limit', type=float, default=120)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing manifests: {args.output_dir}')
    data = pd.read_csv(args.csv)
    raw = pd.read_csv(args.raw_labels, sep=';')
    if data.Image.astype(str).duplicated().any():
        raise ValueError('Duplicate image IDs')
    if not data.Final.isin([0,1]).all():
        raise ValueError('Invalid final labels')
    y = data.Final.to_numpy(dtype=int)
    groups, group_audit, links = patient_groups(data, raw)
    print(f'Fellow-eye audit: {group_audit}', flush=True)
    original = strata(data)
    # Preserve aux positive/negative/missing counts within RG and NRG separately.
    features = pd.concat([
        original.mul(y == label, axis=0).add_prefix(prefix)
        for label, prefix in [(1, 'RG_'), (0, 'NRG_')]
    ], axis=1)
    grouped = features.assign(_n=1, _rg=y, _group=groups).groupby('_group', sort=False).sum()
    signatures, inverse, counts = np.unique(grouped.to_numpy(dtype=int), axis=0, return_inverse=True, return_counts=True)
    profiles, sizes, positives = signatures[:, :-2], signatures[:, -2], signatures[:, -1]
    totals = features.sum().to_numpy()
    ratios = np.column_stack([
        quotas(int(y.sum())) / y.sum() if name.startswith('RG_') else quotas(int((1-y).sum())) / (1-y).sum()
        for name in features.columns
    ])
    targets = ratios * totals
    print(f'Images={len(data)}, RG={y.sum()}, groups={len(grouped)}, profiles={len(signatures)}', flush=True)
    print(f'Image quotas={quotas(len(data)).tolist()}, RG quotas={quotas(int(y.sum())).tolist()}', flush=True)
    allocation, solver = allocate(profiles, counts, sizes, positives, targets, args.time_limit, np.array([c.endswith('_missing') for c in features.columns]))
    print(f'Allocation: {solver}', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary, detail, manifest_hashes = [], [], {}
    names = grouped.index.to_numpy()
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        assigned = {}
        for profile in range(len(signatures)):
            members = names[inverse == profile].copy()
            rng.shuffle(members)
            start = 0
            for split_idx, split in enumerate(SPLITS):
                end = start + allocation[split_idx, profile]
                assigned.update(dict.fromkeys(members[start:end], split))
                start = end
        split_values = groups.map(assigned)
        if split_values.isna().any():
            raise RuntimeError('Unassigned groups')
        manifest = pd.DataFrame({'Image': data.Image.astype(str), 'split': split_values, 'patient_group': groups})
        if manifest.groupby('patient_group')['split'].nunique().max() != 1:
            raise RuntimeError('Patient group overlap')
        assignments = manifest.set_index('Image')['split'].to_dict()
        assert all(assignments[a] == assignments[b] for a,b in links if a in assignments and b in assignments)
        for idx, split in enumerate(SPLITS):
            mask = split_values == split
            n, rg = int(mask.sum()), int(y[mask].sum())
            assert n == quotas(len(data))[idx] and rg == quotas(int(y.sum()))[idx]
            summary.append(dict(seed=seed, split=split, n=n, rg=rg, nrg=n-rg, rg_ratio=rg/n, patients=int(groups[mask].nunique()), singleton_groups=int((groups[mask].value_counts()==1).sum()), paired_groups=int((groups[mask].value_counts()==2).sum()), patient_overlap=0, fellow_eye_cross_split=0))
            actual = features.loc[mask].sum().to_numpy()
            for j, feature in enumerate(features.columns):
                detail.append(dict(seed=seed, split=split, stratum=feature, total=int(totals[j]),
                                   target=float(targets[idx,j]), actual=int(actual[j]),
                                   deviation=float(actual[j]-targets[idx,j])))
        path = args.output_dir / f'split_manifest_seed{seed}_rgfixed_auxstrat_70_10_20.csv'
        manifest.to_csv(path, index=False)
        manifest_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f'Validated seed={seed}', flush=True)
    pd.DataFrame(summary).to_csv(args.output_dir / 'split_summary.csv', index=False)
    pd.DataFrame(detail).to_csv(args.output_dir / 'aux_balance.csv', index=False)
    metadata = dict(method='whole fellow-eye groups; exact image/RG/paired-group quotas; missing-first then positive/negative optimization',
                    seeds=SEEDS, csv=str(args.csv.resolve()), csv_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
                    grouping='connected components of Eye ID and Fellow Eye ID; unlinked eyes are singleton groups',
                    group_audit=group_audit, raw_labels=str(args.raw_labels.resolve()),
                    raw_labels_sha256=hashlib.sha256(args.raw_labels.read_bytes()).hexdigest(),
                    solver=solver, hashes=manifest_hashes,
                    note='Missing counts prioritized within RG/NRG; positive/negative balance improved by constrained swaps. Valid=positive+negative. No label imputation. Seeds randomize identical-profile groups.')
    (args.output_dir / 'generation_info.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Saved and validated all 10 seeds: {args.output_dir.resolve()}', flush=True)


if __name__ == '__main__':
    main()
