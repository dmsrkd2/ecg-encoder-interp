"""Record the resource estimate and verified public encoder before execution."""
import json
from pathlib import Path
import statistics
from importlib.metadata import version

from aggregate import read_csv
from common import EXISTING, OFFICIAL, OUT, PROJECT, SOURCE_PROJECT, identity, save, sha256, verify_official


def run():
    verify_official()
    rows = read_csv(EXISTING / 'results/multiscale_sae/training_manifest_amendment1.csv')
    times = {}
    for row in rows:
        complete = Path(row['checkpoint']).parent / 'complete.json'
        if complete.exists():
            elapsed = json.loads(complete.read_text()).get('seconds')
            if elapsed is not None:
                times.setdefault(int(row['expansion_E']), []).append(elapsed)
    median = {expansion: statistics.median(values) for expansion, values in times.items()}
    total = sum(median[expansion] * 15 for expansion in [1, 4, 8, 16, 32])
    assets = json.loads((SOURCE_PROJECT / 'outputs/echonext-eval/official-primary-v1/assets/inventory.json').read_text())
    checkpoint = Path(assets['st_mem']['path'])
    actual = sha256(checkpoint)
    if actual != assets['st_mem']['sha256']:
        raise ValueError('ST-MEM public encoder does not match EchoNext receipt')
    search = json.loads((OUT / 'official_release_search.json').read_text())
    paths = [item['path'] for item in search['tree']['tree']]
    missing_recomputable = not any(path.startswith('results/') and path.endswith(('.csv', '.npz')) for path in paths)
    if not missing_recomputable or search['releases']:
        raise RuntimeError('Revisit released result assets before scheduling any training')
    value = {**identity(), 'official_commit': 'de4e19d9ee8786eadef9d6530a01d585f933e8fc',
             'checkpoint': str(checkpoint), 'checkpoint_sha256': actual, 'matches_echonext': True,
             'median_cell_seconds_by_E': median, 'estimated_sae_gpu_hours': total/3600,
             'estimated_two_gpu_training_hours': total/7200, 'estimated_disk_growth_gib': 7,
             'public_source_results': '원 셀/폭 CSV·NPZ 없음; release0개. 최종 paper_facts는 참조값으로만 사용',
             'planned_st_mem_cells': 75, 'planned_ecg_jepa_cells': 0,
             'optional_jepa_note': 'ST-MEM 전체 검증을 우선하며 약4 GPU시간에 더해지는 선택적75셀은 이번 실행에서 보류',
             'protocol_sha256': sha256(Path(__file__).with_name('protocol.json')),
             'official_evidence_sha256': {path: sha256(OFFICIAL / path) for path in [
                 'paper/sections/benchmark_design_multiscale.tex', 'paper/sections/appendix_multiscale.tex',
                 'paper/generated/paper_table_multiscale_patient.tex', 'paper/generated/paper_facts.json',
                 'configs/concepts.csv', 'scripts/summarize_multiscale_sae_patient_bootstrap.py']},
             'packages': {name: version(name) for name in ['torch', 'numpy', 'scipy', 'pandas', 'wfdb']}}
    save(OUT / 'execution_plan.json', value)
    print(f'ST-MEM75셀 예상: {total/3600:.2f} GPU시간, 두 GPU 학습 경과 약{total/7200:.2f}시간. 특징·bootstrap 별도', flush=True)


if __name__ == '__main__':
    run()
