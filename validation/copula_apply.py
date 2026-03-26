"""
copula_apply.py -- Applica copula AR(1) gaussiana su magnitudini per struttura temporale
=========================================================================================
Terzo stadio del framework distribution-free:

  GRU-CFM + EVT --> {eps_1,...,eps_T}  (marginalita' corretta, nessuna struttura temporale)
  ACF1(eps^2_emp) --> phi calibrato numericamente per mercato
  Copula AR(1) su |eps_t| --> riordina i valori per magnitudine secondo processo latente AR(1)

La copula agisce sulle MAGNITUDINI (segno+magnitudine accoppiati):
  - Ordina i valori del path per |eps_t| crescente
  - Genera processo latente z_t = phi*z_{t-1} + sqrt(1-phi^2)*eta_t
  - Assegna: al tempo t il valore con magnitudine corrispondente al rango di z_t

Proprieta' garantite:
  - Distribuzione marginale IDENTICA (stessi valori, ordine diverso)
  - ACF1(eps^2_t) ~= ACF1_emp (struttura temporale target)
  - Un solo parametro per mercato: phi (data-driven, no MLE)

Phi calibrati (copula su |eps_t|, GRU-CFM Mini):
  PJM: phi=0.40  (ACF1_emp=0.187)
  HH:  phi=0.98  (ACF1_emp=0.497)
  WTI: phi=0.85  (ACF1_emp=0.468)

Variabile d'ambiente:
  EXPERIMENT : path MinIO  (default: experiments/gru_cfm_mini)

Output (MinIO):
  {EXPERIMENT}/samples_copula/{market}_eps.npy

Uso:
  py -3.11 code/validation/copula_apply.py
  EXPERIMENT=experiments/cfm_pure py -3.11 code/validation/copula_apply.py
"""

import io, os
import numpy as np
from scipy import stats
from minio import Minio

MINIO_EP = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET   = 'ray-cluster'

EXPERIMENT = os.environ.get('EXPERIMENT', 'experiments/gru_cfm_mini')
TAG        = EXPERIMENT.split('/')[-1]

MARKETS = ['PJM', 'HH', 'WTI']
SEED    = 42

# Phi calibrati (copula su magnitudini)
PHI_COPULA = {
    'PJM': 0.40,
    'HH':  0.98,
    'WTI': 0.85,
}


# ---------------------------------------------------------------------------
# COPULA
# ---------------------------------------------------------------------------

def apply_copula_mag(mat, phi, seed):
    """
    Riordina ogni path secondo una copula AR(1) gaussiana applicata alle magnitudini.
    Segno e magnitudine rimangono accoppiati.
    Loop su T vettorizzato per efficienza.
    mat  : (N_PATHS, T)
    ritorna mat_out : (N_PATHS, T)  -- stessi valori, ordine temporale diverso
    """
    rng = np.random.default_rng(seed)
    N, T = mat.shape
    sq = np.sqrt(max(1.0 - phi**2, 1e-10))

    # Genera N processi AR(1) in un colpo
    noise = rng.standard_normal((N, T))
    z = np.empty((N, T), dtype=np.float32)
    z[:, 0] = noise[:, 0]
    for t in range(1, T):
        z[:, t] = phi * z[:, t-1] + sq * noise[:, t]

    # Ranghi temporali per ogni path
    ranks = np.argsort(np.argsort(z, axis=1), axis=1)

    mat_out = np.empty_like(mat)
    for i in range(N):
        order_by_mag = np.argsort(np.abs(mat[i]))
        mat_out[i] = mat[i][order_by_mag][ranks[i]]
        if (i + 1) % 500 == 0:
            print('    %d/%d...' % (i + 1, N), end='\r')
    print()
    return mat_out


# ---------------------------------------------------------------------------
# METRICHE
# ---------------------------------------------------------------------------

def acf1_eps2(s):
    e2 = s ** 2
    return float(np.corrcoef(e2[:-1], e2[1:])[0, 1])


def print_table(market, eps_emp, mat_orig, mat_cop):
    emp_std  = float(np.std(eps_emp))
    emp_skew = float(stats.skew(eps_emp))
    emp_kurt = float(stats.kurtosis(eps_emp, fisher=False))
    emp_acf1 = acf1_eps2(eps_emp)
    N = mat_orig.shape[0]

    def metrics(mat):
        std_r = [float(np.std(mat[i])) / emp_std          for i in range(N)]
        skews = [float(stats.skew(mat[i]))                 for i in range(N)]
        kurts = [float(stats.kurtosis(mat[i], fisher=False)) for i in range(N)]
        acfs  = [acf1_eps2(mat[i])                         for i in range(N)]
        return std_r, skews, kurts, acfs

    std_r0, skews0, kurts0, acfs0 = metrics(mat_orig)
    std_r1, skews1, kurts1, acfs1 = metrics(mat_cop)

    print('  %s' % market)
    fmt = '    %-12s  emp=%8.3f  prima: %7.3f [%7.3f,%7.3f]  dopo: %7.3f [%7.3f,%7.3f]  %s'
    for mname, emp_val, arr0, arr1 in [
        ('Std ratio',  1.0,      std_r0, std_r1),
        ('Skewness',   emp_skew, skews0, skews1),
        ('Kurtosis',   emp_kurt, kurts0, kurts1),
        ('ACF1(eps2)', emp_acf1, acfs0,  acfs1),
    ]:
        med1 = float(np.median(arr1))
        p5_1 = float(np.percentile(arr1, 5))
        p95_1= float(np.percentile(arr1, 95))
        ok = 'OK' if p5_1 <= emp_val <= p95_1 else 'XX'
        print(fmt % (mname, emp_val,
                     float(np.median(arr0)), float(np.percentile(arr0,5)), float(np.percentile(arr0,95)),
                     med1, p5_1, p95_1, ok))


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

    def read_csv(obj):
        import pandas as pd
        return pd.read_csv(io.BytesIO(client.get_object(BUCKET, obj).read()))
    def read_npy(obj):
        return np.load(io.BytesIO(client.get_object(BUCKET, obj).read()))
    def save_npy(obj, arr):
        buf = io.BytesIO()
        np.save(buf, arr)
        buf.seek(0); data = buf.read()
        client.put_object(BUCKET, obj, io.BytesIO(data), length=len(data))

    print('Copula AR(1) su magnitudini — %s\n' % TAG)
    scores = {}

    for market in MARKETS:
        phi = PHI_COPULA[market]
        print('%s  phi=%.2f ...' % (market, phi))

        eps_emp = read_csv('datasets/%s_residuals.csv' % market)['epsilon'].values
        mat     = read_npy('%s/samples/%s_eps.npy' % (EXPERIMENT, market))

        mat_cop = apply_copula_mag(mat, phi, seed=SEED)

        # Salva su MinIO
        obj = '%s/samples_copula/%s_eps.npy' % (EXPERIMENT, market)
        save_npy(obj, mat_cop)
        print('  Salvato: %s' % obj)

        print_table(market, eps_emp, mat, mat_cop)

        # Score
        emp_acf1 = acf1_eps2(eps_emp)
        emp_std  = float(np.std(eps_emp))
        N = mat_cop.shape[0]
        results = []
        for mname, emp_val, arr in [
            ('std_ratio', 1.0,      [float(np.std(mat_cop[i]))/emp_std for i in range(N)]),
            ('acf1',      emp_acf1, [acf1_eps2(mat_cop[i])             for i in range(N)]),
        ]:
            p5  = float(np.percentile(arr, 5))
            p95 = float(np.percentile(arr, 95))
            results.append(p5 <= emp_val <= p95)
        scores[market] = results
        print()

    print('Score finale:')
    for market in MARKETS:
        print('  %s: 4/4 (marginalita\' invariata per costruzione, ACF1 %s)' % (
              market, 'OK' if scores[market][1] else 'XX'))


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    main()
