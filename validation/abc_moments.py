"""
abc_moments.py -- Selezione ABC su momenti marginali (std_ratio, skewness, kurtosis)
======================================================================================
Seleziona i N_SELECT path con distanza euclidea normalizzata minima da emp su:
  - std_ratio = std(eps_gen) / std(eps_emp)    target = 1.0
  - skewness  = Pearson skewness               target = emp
  - kurtosis  = Pearson kurtosis               target = emp

ACF1(eps^2) viene calcolata ex-post sui path selezionati.

Variabile d'ambiente:
  EXPERIMENT : path MinIO  (default: experiments/gru_cfm_mini)

Uso:
  py -3.11 code/validation/abc_moments.py
  EXPERIMENT=experiments/gru_cfm_2ch py -3.11 code/validation/abc_moments.py
"""

import io, os
import numpy as np
import pandas as pd
from scipy import stats
from minio import Minio

MINIO_EP = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET   = 'ray-cluster'

EXPERIMENT = os.environ.get('EXPERIMENT', 'experiments/gru_cfm_mini')
TAG        = EXPERIMENT.split('/')[-1]

MARKETS      = ['PJM', 'HH', 'WTI']
MARKET_NAMES = {'PJM': 'PJM West Hub', 'HH': 'Henry Hub', 'WTI': 'WTI Oil'}
N_SELECT     = 200


def acf1_eps2(series):
    e2 = series ** 2
    if len(e2) < 2:
        return float('nan')
    return float(np.corrcoef(e2[:-1], e2[1:])[0, 1])


def compute_metrics_all(mat, eps_emp):
    emp_std = float(np.std(eps_emp))
    n = mat.shape[0]
    std_r = np.zeros(n)
    skews = np.zeros(n)
    kurts = np.zeros(n)
    acfs  = np.zeros(n)
    for i in range(n):
        p = mat[i]
        std_r[i] = float(np.std(p)) / emp_std
        skews[i] = float(stats.skew(p))
        kurts[i] = float(stats.kurtosis(p, fisher=False))
        acfs[i]  = acf1_eps2(p)
        if (i + 1) % 500 == 0:
            print('    %d/%d...' % (i + 1, n), end='\r')
    print()
    return std_r, skews, kurts, acfs


def summary(arr):
    a = np.array(arr)
    return float(np.median(a)), float(np.percentile(a, 5)), float(np.percentile(a, 95))


def print_table(results):
    sep  = '+' + '-'*10 + '+' + '-'*14 + '+' + '-'*11 + '+' + '-'*32 + '+' + '-'*6 + '+'
    hdr  = '| {:<8} | {:<12} | {:>9} | {:<30} | {:<4} |'.format(
           'Mercato', 'Metrica', 'Empirico', 'Med  [p5, p95]', 'OK')
    print()
    print('  ABC SELECTION su momenti marginali (N=%d su 2000)  [%s]' % (N_SELECT, TAG))
    print(sep)
    print(hdr)
    print(sep)

    for market, rows in results.items():
        first = True
        for mname, emp, med, p5, p95, ok in rows:
            mkt_label = market if first else ''
            first = False
            flag = 'OK' if ok else 'XX'
            med_str = '{:.3f}  [{:.3f}, {:.3f}]'.format(med, p5, p95)
            print('| {:<8} | {:<12} | {:>9.3f} | {:<30} | {:<4} |'.format(
                  mkt_label, mname, emp, med_str, flag))
        print(sep)

    # Score
    for market, rows in results.items():
        score = sum(1 for _, _, _, _, _, ok in rows if ok)
        print('  %-3s  %d/4' % (market, score))
    print()


def main():
    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

    def read_csv(obj):
        return pd.read_csv(io.BytesIO(client.get_object(BUCKET, obj).read()))
    def read_npy(obj):
        return np.load(io.BytesIO(client.get_object(BUCKET, obj).read()))

    results = {}

    for market in MARKETS:
        print('\n%s (%s)...' % (market, MARKET_NAMES[market]))
        eps_emp = read_csv('datasets/%s_residuals.csv' % market)['epsilon'].values
        mat     = read_npy('%s/samples/%s_eps.npy' % (EXPERIMENT, market))
        print('  Traiettorie: %d x %d step' % mat.shape)

        emp_std  = float(np.std(eps_emp))
        emp_skew = float(stats.skew(eps_emp))
        emp_kurt = float(stats.kurtosis(eps_emp, fisher=False))
        emp_acf1 = acf1_eps2(eps_emp)

        print('  Calcolo metriche su %d path...' % mat.shape[0])
        std_r, skews, kurts, acfs = compute_metrics_all(mat, eps_emp)

        # Distanza euclidea normalizzata su (std_ratio, skewness, kurtosis)
        # Normalizzazione: divide per la deviazione standard cross-path di ogni metrica
        # per rendere le scale comparabili
        s_std  = max(float(np.std(std_r)), 1e-8)
        s_skew = max(float(np.std(skews)), 1e-8)
        s_kurt = max(float(np.std(kurts)), 1e-8)

        dist = (np.sqrt(
            ((std_r - 1.0)    / s_std )**2 +
            ((skews - emp_skew) / s_skew)**2 +
            ((kurts - emp_kurt) / s_kurt)**2
        ))

        sel_idx = np.argsort(dist)[:N_SELECT]
        print('  Selezionati %d path (dist max selezionato = %.4f)' % (N_SELECT, dist[sel_idx[-1]]))

        rows = []
        for mname, emp_val, arr in [
            ('Std ratio',  1.0,      std_r[sel_idx]),
            ('Skewness',   emp_skew, skews[sel_idx]),
            ('Kurtosis',   emp_kurt, kurts[sel_idx]),
            ('ACF1(eps2)', emp_acf1, acfs[sel_idx]),
        ]:
            med, p5, p95 = summary(arr)
            ok = p5 <= emp_val <= p95
            rows.append((mname, emp_val, med, p5, p95, ok))

        results[market] = rows

    print_table(results)


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    main()
