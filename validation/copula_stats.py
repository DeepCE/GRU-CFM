"""
copula_stats.py -- Calcola [p5,p95] per tutti i momenti sui 2000 path con copula
Legge da MinIO: experiments/gru_cfm_mini/samples_copula/{market}_eps.npy
Salva: figures/copula_validation.csv
"""
import io, os, tempfile
import numpy as np
import pandas as pd
from scipy import stats
from minio import Minio

MINIO_EP = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET   = 'ray-cluster'
EXPERIMENT = 'experiments/gru_cfm_mini'
MARKETS  = ['PJM', 'HH', 'WTI']
DATI     = os.path.join(os.path.dirname(__file__), '..', '..', 'dati')
FIGURES  = os.path.join(os.path.dirname(__file__), '..', '..', 'figures')

def acf1_eps2(s):
    e2 = s ** 2
    return float(np.corrcoef(e2[:-1], e2[1:])[0, 1])

def main():
    from urllib3 import PoolManager, Timeout
    http = PoolManager(timeout=Timeout(connect=10, read=600), retries=False)
    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK,
                   secure=False, http_client=http)

    rows = []
    for market in MARKETS:
        eps_emp = pd.read_csv(os.path.join(DATI, f'{market}_residuals.csv'))['epsilon'].values
        emp_std  = float(np.std(eps_emp))
        emp_skew = float(stats.skew(eps_emp))
        emp_kurt = float(stats.kurtosis(eps_emp, fisher=False))
        emp_acf1 = acf1_eps2(eps_emp)

        obj = f'{EXPERIMENT}/samples_copula/{market}_eps.npy'
        tmp = os.path.join(tempfile.gettempdir(), f'copula_{market}.npy')
        client.fget_object(BUCKET, obj, tmp)
        mat = np.load(tmp)
        N = mat.shape[0]
        print(f'{market}: {N} paths, T={mat.shape[1]}')

        std_r = [float(np.std(mat[i])) / emp_std              for i in range(N)]
        skews = [float(stats.skew(mat[i]))                    for i in range(N)]
        kurts = [float(stats.kurtosis(mat[i], fisher=False))  for i in range(N)]
        acfs  = [acf1_eps2(mat[i])                            for i in range(N)]

        for mname, emp_val, arr in [
            ('Std ratio',   1.0,      std_r),
            ('Skewness',    emp_skew, skews),
            ('Kurtosis',    emp_kurt, kurts),
            ('ACF1(eps2)',  emp_acf1, acfs),
        ]:
            med = float(np.median(arr))
            p5  = float(np.percentile(arr, 5))
            p95 = float(np.percentile(arr, 95))
            ok  = 'OK' if p5 <= emp_val <= p95 else 'XX'
            print(f'  {mname:12s}  emp={emp_val:8.3f}  med={med:8.3f}  [{p5:.3f}, {p95:.3f}]  {ok}')
            rows.append({'market': market, 'metric': mname,
                         'emp': emp_val, 'med': med, 'p5': p5, 'p95': p95, 'ok': ok})
        print()

    df = pd.DataFrame(rows)
    out = os.path.join(FIGURES, 'copula_validation.csv')
    df.to_csv(out, index=False)
    print(f'Salvato: {out}')

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    main()
