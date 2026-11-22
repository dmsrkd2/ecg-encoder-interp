"""Run the prespecified public-model grid in independent GPU workers."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from aggregate import read_csv
from common import EXISTING, OFFICIAL, OUT, identity, save, sha256, verify_official


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z'
    except FileNotFoundError:
        return False


def call(script, arguments, log, env):
    command = [sys.executable, str(OFFICIAL / 'scripts' / script), *map(str, arguments)]
    with log.open('ab', buffering=0) as stream:
        started = time.monotonic()
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        while process.poll() is None:
            if time.monotonic()-started > 6*3600:
                process.terminate()
                process.wait(timeout=120)
                raise RuntimeError('Single official job exceeded six hours')
            time.sleep(2)
    if process.returncode:
        raise RuntimeError(f'Official {script} failed with exit {process.returncode}; see {log}')
    return time.monotonic()-started


def worker(gpu, rows):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    for row in rows:
        verify_official()
        memory = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used',
                                         '--format=csv,noheader,nounits'], text=True)
        if int(memory.strip()) > 1024:
            raise RuntimeError(f'GPU {gpu} is occupied before cell launch')
        cell = Path(row['checkpoint']).parent
        cell.mkdir(parents=True, exist_ok=True)
        config = cell / 'wrapper_config.json'
        if not config.exists():
            save(config, {**identity(), 'manifest_row': row, 'gpu': gpu,
                          'manifest_sha256': sha256(OUT / 'sae/training_manifest.csv'),
                          'concept_sha256': sha256(EXISTING / 'results/manifest/concepts_matrix.csv')})
        if not Path(row['metrics']).exists():
            print(f"ST-MEM SAE 시작: GPU{gpu}, 층{row['layer']}, E={row['expansion_E']}, seed={row['seed']}", flush=True)
            seconds = call('run_multiscale_sae_task.py', ['--manifest', OUT / 'sae/training_manifest.csv',
                           '--task-index', row['task_index'], '--device', 'cuda:0', '--concepts',
                           EXISTING / 'results/manifest/concepts_matrix.csv'], cell / 'official_training.log', env)
            save(cell / 'training_complete.json', {**identity(), 'seconds': seconds,
                                                   'checkpoint_sha256': sha256(row['checkpoint']),
                                                   'metrics_sha256': sha256(row['metrics'])})
        bootstrap = OUT / 'sae/patient_bootstrap' / f"task_{int(row['task_index']):06d}"
        bootstrap.mkdir(parents=True, exist_ok=True)
        if not (bootstrap / 'test_patient_bootstrap.json').exists():
            call('run_multiscale_sae_patient_bootstrap.py', ['--manifest', OUT / 'sae/training_manifest.csv',
                 '--task-index', row['task_index'], '--device', 'cuda:0', '--concepts', EXISTING / 'results/manifest/concepts_matrix.csv',
                 '--patient-manifest', EXISTING / 'results/manifest/split.csv', '--output-root', OUT / 'sae/patient_bootstrap',
                 '--bootstrap-samples', '2000', '--bootstrap-seed', '20260714'], bootstrap / 'official_bootstrap.log', env)
        completed = len(list((OUT / 'sae/patient_bootstrap').glob('task_*/test_patient_bootstrap.json')))
        save(OUT / f'progress_gpu{gpu}.json', {'gpu': gpu, 'last_completed_task': int(row['task_index']), 'complete_cells': completed})
        print(f'ST-MEM 학습·공식 환자 bootstrap 완료: {completed}/75셀', flush=True)


def run():
    save(OUT / 'supervisor_config.json', identity())
    while not (OUT / 'features/complete.json').exists():
        pid = json.loads((OUT / 'extraction_pid.json').read_text())['pid']
        if not alive(pid):
            raise RuntimeError('ST-MEM extraction stopped before completion')
        time.sleep(10)
    pid = json.loads((OUT / 'extraction_pid.json').read_text())['pid']
    while alive(pid):
        time.sleep(2)
    rows = read_csv(OUT / 'sae/training_manifest.csv')
    if len(rows) != 75:
        raise ValueError('The full Table S1 grid is required')
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = [executor.submit(worker, gpu, rows[gpu::2]) for gpu in range(2)]
        for future in pending:
            future.result()
    from finish import finish
    finish()
    save(OUT / 'complete.json', {**identity(), 'status': '완료', 'trained_st_mem_cells': 75, 'heartlang_sae_retrained': False})


if __name__ == '__main__':
    try:
        run()
    except Exception as error:
        save(OUT / 'failed.json', {**identity(), 'error_type': type(error).__name__, 'message': str(error)})
        print(f'실행 중단: {error}', flush=True)
        raise
