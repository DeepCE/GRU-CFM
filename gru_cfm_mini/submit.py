"""
submit.py — Lancia training e sampling GRU-CFM Mini su Ray (3 GPU parallele)
=============================================================================
Fase 1: training  (1 GPU per mercato, ~5-10 min)
Fase 2: sampling  (1 GPU per mercato, ~2-3 min)

Uso:
  py -3.11 code/gru_cfm_mini/submit.py [train|sample|all]
  default: all
"""

import base64, json, urllib.request, time, os, sys

RAY_URL = os.environ.get('RAY_URL', 'http://localhost:8265')
MARKETS = ['PJM', 'HH', 'WTI']
HERE    = os.path.dirname(os.path.abspath(__file__))


def encode(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()


def submit_job(market, b64, job_name, n_gpus=1):
    payload = json.dumps({
        'entrypoint': (f'python -c "import base64,os; os.environ[\'MARKET\']=\'{market}\'; '
                       f'exec(base64.b64decode(\'{b64}\').decode())"'),
        'runtime_env': {'pip': ['minio', 'scipy']},
        'entrypoint_num_gpus': n_gpus,
        'entrypoint_num_cpus': 8,
        'metadata': {'job_name': job_name},
    }).encode()
    req = urllib.request.Request(
        f'{RAY_URL}/api/jobs/', data=payload,
        headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())['job_id']


def job_status(jid):
    with urllib.request.urlopen(f'{RAY_URL}/api/jobs/{jid}') as r:
        return json.loads(r.read())['status']


def wait_all(job_ids, label):
    print(f'\nAttendo {label}...')
    done = set()
    while len(done) < len(MARKETS):
        time.sleep(30)
        line = []
        for market, jid in job_ids.items():
            if market in done:
                line.append(f'[{market}] DONE')
                continue
            s = job_status(jid)
            line.append(f'[{market}] {s}')
            if s in ('SUCCEEDED', 'FAILED', 'STOPPED'):
                done.add(market)
        print('  ' + '  '.join(line))
    failed = [m for m, jid in job_ids.items()
              if job_status(jid) != 'SUCCEEDED']
    if failed:
        print(f'  ATTENZIONE: job falliti: {failed}')
    else:
        print(f'  Tutti completati con successo.')
    return len(failed) == 0


def run_phase(script_path, label, n_gpus=1):
    b64 = encode(script_path)
    job_ids = {}
    for market in MARKETS:
        jname = f'mini_{label}_{market}'
        jid   = submit_job(market, b64, jname, n_gpus)
        job_ids[market] = jid
        print(f'  [{market}] {jid}')
    return wait_all(job_ids, label)


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else 'all'

    if phase in ('train', 'all'):
        print('=== FASE 1: Training ===')
        ok = run_phase(os.path.join(HERE, 'train_ray.py'), 'train', n_gpus=1)
        if not ok and phase == 'all':
            print('Training fallito — interrompo.')
            return

    if phase in ('sample', 'all'):
        print('\n=== FASE 2: Sampling ===')
        run_phase(os.path.join(HERE, 'sampler.py'), 'sample', n_gpus=1)

    print('\nProssimo: py -3.11 code/validation/validate_model.py')


if __name__ == '__main__':
    main()
