"""
check_correlation.py -- Verifica non-correlazione delle innovazioni
===================================================================
Due verifiche:

  1. PRE-COPULA: ACF(eps_t) sui residui empirici
     Verifica che le innovazioni siano non correlate (condizione per
     la spectral invariance e la validita' della stima di alpha).

  2. POST-COPULA: ACF(eps_t*) cross-sezionale sui path generati
     Per ogni lag k e ogni coppia di tempi (t, t+k), calcola la
     correlazione tra le N_PATHS realizzazioni di eps_t e quelle di
     eps_{t+k}. La media su tutti i t stima E[eps_t * eps_{t+k}].
     T-test per verificare se la correlazione e' significativamente
     diversa da zero.

Output: stampa a schermo. Nessun file scritto.

Uso:
  py -3.11 code/validation/check_correlation.py
"""

import io
import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

MINIO_EP   = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK   = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK   = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET     = 'ray-cluster'
EXPERIMENT = os.environ.get('EXPERIMENT', 'experiments/gru_cfm_mini')

MARKETS = ['PJM', 'HH', 'WTI']
LAGS    = [1, 2, 5, 10]
N_PATHS = 200


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def acf_lag(s, lag):
    """ACF a lag k su una singola serie."""
    return float(np.corrcoef(s[:-lag], s[lag:])[0, 1])


def ljung_box_pval(s, lags):
    """p-value Ljung-Box per i lag specificati."""
    res = acorr_ljungbox(s, lags=lags, return_df=True)
    return res['lb_pvalue'].values


def cross_section_acf(mat, lag, transform=None):
    """
    Stima cross-sezionale dell'ACF teorica al lag k.
    mat: (N_paths, T)

    Per ogni t=1,...,T-lag calcola la correlazione tra le N_paths
    realizzazioni di eps_t e quelle di eps_{t+lag}.
    La media su tutti i t stima rho(k) = E[eps_t * eps_{t+lag}] / Var(eps).

    Restituisce (rho_media, p_value) dove p_value e' il t-test H0: rho=0.
    """
    if transform == 'sq':
        mat = mat ** 2
    T = mat.shape[1]
    corrs = []
    for t in range(T - lag):
        c = np.corrcoef(mat[:, t], mat[:, t + lag])[0, 1]
        if np.isfinite(c):
            corrs.append(c)
    corrs = np.array(corrs)
    rho = float(np.mean(corrs))
    _, pval = stats.ttest_1samp(corrs, 0.0)
    return rho, float(pval)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))

    try:
        from minio import Minio
        client = Minio(MINIO_EP, access_key=MINIO_AK,
                       secret_key=MINIO_SK, secure=False)
        def read_npy(obj):
            return np.load(io.BytesIO(client.get_object(BUCKET, obj).read()))
        minio_ok = True
    except Exception as e:
        print(f'[WARN] MinIO non disponibile: {e}')
        print('       Verifica post-copula saltata.\n')
        minio_ok = False

    sep = '=' * 70

    # -----------------------------------------------------------------------
    # 1. PRE-COPULA: residui empirici
    # -----------------------------------------------------------------------
    print(sep)
    print('1. VERIFICA PRE-COPULA -- ACF(eps_t) sui residui empirici')
    print(sep)
    print(f'  {"Mercato":<6}  {"Skew":>7}  {"Kurt":>7}  '
          + '  '.join(f'ACF(lag={k})' for k in LAGS))
    print('  ' + '-' * 65)

    emp_stats = {}
    for market in MARKETS:
        eps = pd.read_csv(f'dati/{market}_residuals.csv')['epsilon'].values
        skew = float(stats.skew(eps))
        kurt = float(stats.kurtosis(eps, fisher=False))
        acfs = [acf_lag(eps, k) for k in LAGS]

        emp_stats[market] = {
            'eps':     eps,
            'skew':    skew,
            'kurt':    kurt,
            'acf_lev': acfs,
            'acf_sq':  [acf_lag(eps**2, k) for k in LAGS],
        }

        acf_str = '  '.join(f'{a:+.4f}' for a in acfs)
        print(f'  {market:<6}  {skew:+7.3f}  {kurt:7.2f}  {acf_str}')

    print()
    print('  Ljung-Box p-values (H0: non correlazione):')
    print(f'  {"Mercato":<6}  ' + '  '.join(f'p(lag={k})' for k in LAGS))
    print('  ' + '-' * 55)
    for market in MARKETS:
        eps  = emp_stats[market]['eps']
        lb_p = ljung_box_pval(eps, LAGS)
        p_str = '  '.join(f'{p:.4f}' for p in lb_p)
        print(f'  {market:<6}  {p_str}')

    print()
    print('  ACF(eps_t^2) empirica (clustering):')
    print(f'  {"Mercato":<6}  ' + '  '.join(f'lag={k}' for k in LAGS))
    print('  ' + '-' * 55)
    for market in MARKETS:
        sq_str = '  '.join(f'{a:+.4f}' for a in emp_stats[market]['acf_sq'])
        print(f'  {market:<6}  {sq_str}')

    if not minio_ok:
        return

    # -----------------------------------------------------------------------
    # 2. POST-COPULA: stima cross-sezionale
    # -----------------------------------------------------------------------
    print()
    print(sep)
    print('2. VERIFICA POST-COPULA -- ACF cross-sezionale sui path generati')
    print(f'   Esperimento: {EXPERIMENT}  |  N_PATHS={N_PATHS}')
    print(sep)

    for market in MARKETS:
        eps_emp = emp_stats[market]['eps']

        obj = f'{EXPERIMENT}/samples_copula/{market}_eps.npy'
        try:
            mat = read_npy(obj)[:N_PATHS]
        except Exception as e:
            print(f'  {market}: impossibile leggere {obj}: {e}')
            continue

        print(f'\n  {market}  (skew={emp_stats[market]["skew"]:+.3f},'
              f'  kurt={emp_stats[market]["kurt"]:.1f},'
              f'  N={mat.shape[0]}, T={mat.shape[1]})')
        print(f'  {"Metrica":<18}  {"Emp":>8}  {"Cross-ACF":>10}'
              f'  {"p-val":>8}  {"Sig.(p<0.05)":>14}')
        print('  ' + '-' * 68)

        for lag in LAGS:
            rho, pval = cross_section_acf(mat, lag, transform=None)
            emp_val   = acf_lag(eps_emp, lag)
            sig = 'SI (rho!=0)' if pval < 0.05 else 'no'
            print(f'  {"ACF_lev lag="+str(lag):<18}  {emp_val:+8.4f}'
                  f'  {rho:+10.4f}  {pval:8.4f}  {sig:>14}')

        print()
        for lag in LAGS:
            rho, pval = cross_section_acf(mat, lag, transform='sq')
            emp_val   = acf_lag(eps_emp**2, lag)
            sig = 'SI (rho!=0)' if pval < 0.05 else 'no'
            print(f'  {"ACF_sq  lag="+str(lag):<18}  {emp_val:+8.4f}'
                  f'  {rho:+10.4f}  {pval:8.4f}  {sig:>14}')


if __name__ == '__main__':
    main()
