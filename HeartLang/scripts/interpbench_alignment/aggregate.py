"""Recompute Table S1 profiles from complete frozen cell bootstraps."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from common import ARTIFACTS, EXISTING, OFFICIAL, OUT, identity, save, sha256, verify_official


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, bootstrap_root):
    sys.path.insert(0, str(OFFICIAL))
    from scripts.summarize_multiscale_sae_patient_bootstrap import log_auc, interval
    expected = {(layer, expansion, seed) for layer in [0, 3, 6, 8, 11]
                for expansion in [1, 4, 8, 16, 32] for seed in [4311, 4312, 4313]}
    concepts = [row['concept_id'] for row in read_csv(OFFICIAL / 'configs/concepts.csv') if row['main'] == 'yes']
    cells, signatures, inputs = {}, set(), {}
    for row in rows:
        key = (int(row['layer']), int(row['expansion_E']), int(row['seed']))
        if key in cells:
            raise ValueError('Duplicate cell')
        folder = Path(bootstrap_root) / f"task_{int(row['task_index']):06d}"
        metadata_path = folder / 'test_patient_bootstrap.json'
        archive_path = folder / 'test_patient_bootstrap.npz'
        metadata = json.loads(metadata_path.read_text())
        if metadata['status'] != 'complete' or metadata['config_hash'] != row['config_hash']:
            raise ValueError('Cell identity mismatch')
        signature = tuple(metadata[name] for name in ['patient_id_hash', 'patient_cluster_hash',
            'bootstrap_design_hash', 'patient_bootstrap_protocol', 'n_patients', 'bootstrap_samples', 'bootstrap_seed'])
        signatures.add(signature)
        if signature[3:] != ('patient_cluster_v2', 2862, 2000, 20260714):
            raise ValueError('Patient-bootstrap protocol mismatch')
        with np.load(archive_path, allow_pickle=False) as values:
            point = float(values['observed_semantic_alignment'])
            distribution = np.asarray(values['semantic_alignment'], dtype=np.float64)
            if distribution.shape != (2000,) or not np.isfinite(distribution).all():
                raise ValueError('Invalid bootstrap distribution')
            if values['concept_names'].tolist() != concepts or len(concepts) != 49:
                raise ValueError('Concept support mismatch')
            if not np.isclose(np.abs(values['observed_concept_correlation']).mean(), point, atol=1e-8, rtol=0):
                raise ValueError('Concept mean and stored semantic score disagree')
        cells[key] = (point, distribution)
        inputs[str(metadata_path)] = sha256(metadata_path)
        inputs[str(archive_path)] = sha256(archive_path)
    if set(cells) != expected or len(signatures) != 1:
        raise ValueError('Incomplete common grid or unpaired patient resamples')
    scale_points, scale_draws = [], []
    for expansion in [1, 4, 8, 16, 32]:
        group = [value for key, value in cells.items() if key[1] == expansion]
        scale_points.append(np.mean([item[0] for item in group]))
        scale_draws.append(np.mean([item[1] for item in group], axis=0))
    point = float(log_auc(np.asarray(scale_points)))
    draws = log_auc(np.stack(scale_draws))
    per_depth_seed = [log_auc(np.asarray([cells[(layer, expansion, seed)][0] for expansion in [1, 4, 8, 16, 32]]))
                      for layer in [0, 3, 6, 8, 11] for seed in [4311, 4312, 4313]]
    if not np.isclose(point, np.mean(per_depth_seed), atol=1e-12, rtol=0):
        raise ValueError('Averaging-order equivalence failed')
    low, high = interval(draws)
    return {'aligned_auc': point, 'ci_low': low, 'ci_high': high, 'cells': len(cells),
            'max_aggregation_order_error': float(abs(point-np.mean(per_depth_seed)))}, inputs, list(next(iter(signatures)))


def heartlang():
    verify_official()
    rows = read_csv(EXISTING / 'results/multiscale_sae/training_manifest_amendment1.csv')
    old = {row['model']: row for row in read_csv(EXISTING / 'report/published/model_auc.csv')
           if row['metric'] == 'semantic_alignment' and row['family'] == 'ALL'}
    result, inputs, signatures = [], {}, []
    for model in ['heartlang_a0', 'heartlang_random_a0', 'heartlang_v2own', 'heartlang_random_v2own']:
        value, used, signature = aggregate([row for row in rows if row['model'] == model],
                                           EXISTING / 'results/multiscale_sae/patient_bootstrap')
        value.update(model=model, previous_auc=float(old[model]['auc']),
                     change=value['aligned_auc']-float(old[model]['auc']))
        if abs(value['change']) > 1e-12:
            raise ValueError('Existing and aligned profiles disagree; do not silently replace')
        result.append(value)
        inputs.update(used)
        signatures.append(signature)
    if any(signature != signatures[0] for signature in signatures):
        raise ValueError('HeartLang models do not share patient resamples')
    write_csv(ARTIFACTS / 'heartlang_alignment.csv', result)
    concepts = [row for row in read_csv(OFFICIAL / 'configs/concepts.csv') if row['main'] == 'yes']
    write_csv(ARTIFACTS / 'concepts.csv', concepts)
    facts = json.loads((OFFICIAL / 'paper/generated/paper_facts.json').read_text())
    reference = [{'model': model, 'paper_auc': value['observed'], 'paper_ci_low': value['ci_low'],
                  'paper_ci_high': value['ci_high']} for model, value in facts['metrics']['semantic_alignment']['models'].items()]
    write_csv(ARTIFACTS / 'official_table_s1.csv', reference)
    save(OUT / 'heartlang_reaggregation.json', {**identity(), 'inputs_sha256': inputs,
                                              'patient_signature': signatures[0], 'results': result})
    print('HeartLang 네 백본75셀씩 재집계 완료: 기존 값과 같은 정의·같은 수치', flush=True)


if __name__ == '__main__':
    heartlang()
