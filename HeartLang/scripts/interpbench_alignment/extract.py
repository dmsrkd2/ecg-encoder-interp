"""Call unchanged ST-MEM adapters and probe-feature scripts on the frozen cohort."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.io import savemat
import torch
import wfdb

from aggregate import read_csv, write_csv
from common import EXISTING, OFFICIAL, OUT, SOURCE_PROJECT, identity, save, sha256, verify_official

LAYERS = [0, 3, 6, 8, 11]


def run(batch_size=16):
    verify_official()
    if (OUT / 'features/complete.json').exists():
        return
    if (OUT / 'features').exists():
        raise FileExistsError('Preserving incomplete extraction')
    if shutil.disk_usage(OUT).free < 23 * 1024**3:
        raise RuntimeError('Insufficient reserve for the complete Table S1 grid')
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    os.environ['PTBXL_ROOT'] = str(OUT / 'bridge')
    os.environ['ECG_INTERPBENCH_WORKSPACE'] = str(SOURCE_PROJECT / 'data')
    for path in [OFFICIAL, SOURCE_PROJECT / 'outputs/interventional-accessibility/vendor/python']:
        sys.path.insert(0, str(path))
    from benchmark_v1.adapters import st_mem
    from scripts import build_probe_features
    from benchmark_v1.multiscale_sae import LayerSpec, build_manifest_rows_from_specs

    assets = json.loads((SOURCE_PROJECT / 'outputs/echonext-eval/official-primary-v1/assets/inventory.json').read_text())
    checkpoint = Path(assets['st_mem']['path'])
    if sha256(checkpoint) != assets['st_mem']['sha256']:
        raise ValueError('ST-MEM differs from the EchoNext public encoder')
    st_mem.ST_MEM_ROOT = SOURCE_PROJECT / 'data/ST-MEM'
    st_mem.ST_MEM_CHECKPOINT = checkpoint
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20260714)
    rows = read_csv(EXISTING / 'results/manifest/split.csv')
    raw = SOURCE_PROJECT / 'data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'
    metadata = pd.read_csv(raw / 'ptbxl_database.csv', index_col='ecg_id', usecols=['ecg_id', 'filename_hr'])
    folder = OUT / 'features'
    folder.mkdir(parents=True)
    bridge = OUT / 'bridge/g000'
    bridge.mkdir(parents=True)
    matrices = {layer: np.lib.format.open_memmap(folder / f'layer_{layer:02d}_mean.npy', 'w+',
                dtype=np.float32, shape=(len(rows), 768)) for layer in LAYERS}
    inputs = {str(checkpoint): assets['st_mem']['sha256'], str(EXISTING / 'results/manifest/split.csv'):
              sha256(EXISTING / 'results/manifest/split.csv')}
    save(folder / 'config.json', {**identity(), 'checkpoint': str(checkpoint), 'checkpoint_sha256': assets['st_mem']['sha256'],
         'input_sha256': inputs, 'waveform_source': 'PTB-XL 500 Hz original digital samples exported to val MAT',
         'adapter': 'benchmark_v1.adapters.st_mem.prepare_inputs/extract_activations',
         'pooling': 'unchanged scripts.build_probe_features.main', 'batch_size': batch_size,
         'layers': LAYERS, 'temporary_tokens': 'Only one batch persists at a time; removed after official pooling'})
    inventory, worst_pool_error = [], 0.
    started = time.monotonic()
    build_probe_features.ROOT = OUT
    for first in range(0, len(rows), batch_size):
        batch = rows[first:first+batch_size]
        temporary_inputs = []
        for row in batch:
            ecg_id = int(row['ecg_id'])
            source = raw / metadata.loc[ecg_id, 'filename_hr']
            record = wfdb.rdrecord(str(source), physical=False)
            if record.d_signal.shape != (5000, 12):
                raise ValueError('Unexpected PTB-XL input shape')
            name = f'HR{ecg_id:05d}'
            header = bridge / f'{name}.hea'
            mat = bridge / f'{name}.mat'
            canonical = {lead.casefold(): lead for lead in st_mem.ST_MEM_LEADS}
            source_leads = [canonical[lead.casefold()] for lead in record.sig_name]
            if len(set(source_leads)) != 12:
                raise ValueError('Duplicate or missing source lead')
            header.write_text(f'{name} 12 500 5000\n' + ''.join(
                f'{name}.dat 16 1/mV 16 0 0 0 {lead}\n' for lead in source_leads))
            savemat(mat, {'val': record.d_signal.T})
            temporary_inputs.extend([header, mat])
            inventory.extend({'path': str(source.with_suffix(ext)), 'sha256': sha256(source.with_suffix(ext))}
                             for ext in ['.hea', '.dat'])
        native, _ = st_mem.prepare_inputs([row['ecg_id'] for row in batch])
        with contextlib.redirect_stdout(io.StringIO()):
            values = st_mem.extract_activations(native, LAYERS, device='cuda:0')
        with tempfile.TemporaryDirectory(dir=OUT, prefix='pooling_') as temporary:
            temporary = Path(temporary)
            for layer, array in values['layers'].items():
                np.save(temporary / f'layer_{layer:02d}.npy', array)
            write_csv(temporary / 'shards.csv', [{'shard_name': 'batch', 'layers': '|'.join(map(str, LAYERS))}])
            records = [dict(row, model='ST-MEM', shard_name='batch', row_in_shard=i,
                       shard_dir=str(temporary.relative_to(OUT)), layer_file_template='layer_{layer:02d}.npy')
                       for i, row in enumerate(batch)]
            write_csv(temporary / 'records.csv', records)
            sys.argv = ['build_probe_features.py', '--index-dir', str(temporary), '--out-dir', str(temporary / 'means'),
                        '--layers', ','.join(map(str, LAYERS))]
            with contextlib.redirect_stdout(io.StringIO()):
                build_probe_features.main()
            for layer in LAYERS:
                pooled = np.load(temporary / f'means/layer_{layer:02d}_mean.npy')
                direct = values['layers'][layer].mean(axis=1, dtype=np.float32)
                worst_pool_error = max(worst_pool_error, float(np.max(np.abs(pooled-direct))))
                matrices[layer][first:first+len(batch)] = pooled
        for path in temporary_inputs:
            path.unlink()
        if first % (batch_size*40) == 0 or first+len(batch) == len(rows):
            print(f'ST-MEM 공식 표현 추출: {first+len(batch):,}/{len(rows):,}건, {time.monotonic()-started:.1f}초', flush=True)
    for array in matrices.values():
        array.flush()
    if worst_pool_error != 0:
        raise ValueError('Official pooling parity failed')
    write_csv(folder / 'records.csv', [dict(row, model='ST-MEM', shard_name='st_mem', row_in_shard=i) for i, row in enumerate(rows)])
    write_csv(folder / 'source_inventory.csv', inventory)
    features = [{'feature': f'layer_{layer:02d}', 'file': str(folder / f'layer_{layer:02d}_mean.npy'),
                 'shape': json.dumps([len(rows), 768]), 'aggregation': 'token_mean'} for layer in LAYERS]
    write_csv(folder / 'features.csv', features)
    specs = [LayerSpec('ST-MEM', 'st_mem_alignment', layer, target, layer/11, 12, 768,
                       folder / f'layer_{layer:02d}_mean.npy', folder / 'records.csv')
             for layer, target in zip(LAYERS, [0., .25, .5, .75, 1.])]
    manifest = build_manifest_rows_from_specs(specs, OUT / 'sae')
    write_csv(OUT / 'sae/training_manifest.csv', manifest)
    save(folder / 'complete.json', {**identity(), 'seconds': time.monotonic()-started, 'records': len(rows),
         'pooling_max_absolute_error': worst_pool_error,
         'input_inventory_sha256': sha256(folder / 'source_inventory.csv'),
         'feature_sha256': {str(folder / f'layer_{layer:02d}_mean.npy'): sha256(folder / f'layer_{layer:02d}_mean.npy') for layer in LAYERS}})
    print('ST-MEM 다섯 층 추출 및 공식75셀 manifest 준비 완료', flush=True)


if __name__ == '__main__':
    run()
