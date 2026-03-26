"""
copula_stats_ray.py -- Calcola [p5,p95] per tutti i momenti sui campioni copula
Eseguito sul cluster Ray (MinIO locale, no timeout di rete)
Salva risultati su MinIO: experiments/gru_cfm_mini/copula_validation.csv
"""
import io, os
import numpy as np
import pandas as pd
from scipy import stats
from minio import Minio

MINIO_EP   = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK   = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK   = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET     = 'ray-cluster'
EXPERIMENT = 'experiments/gru_cfm_mini'
MARKETS    = ['PJM', 'HH', 'WTI']


def acf1_eps2(s):
    e2 = s ** 2
    return float(np.corrcoef(e2[:-1], e2[1:])[0, 1])


def main():
    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

    def read_csv(obj):
        return pd.read_csv(io.BytesIO(client.get_object(BUCKET, obj).read()))

    def read_npy(obj):
        return np.load(io.BytesIO(client.get_object(BUCKET, obj).read()))

    rows = []
    for market in MARKETS:
        print(f'{market}...', flush=True)
        eps_emp = read_csv(f'datasets/{market}_residuals.csv')['epsilon'].values
        emp_std  = float(np.std(eps_emp))
        emp_skew = float(stats.skew(eps_emp))
        emp_kurt = float(stats.kurtosis(eps_emp, fisher=False))
        emp_acf1 = acf1_eps2(eps_emp)

        mat = read_npy(f'{EXPERIMENT}/samples_copula/{market}_eps.npy')
        N = mat.shape[0]
        print(f'  {N} paths, T={mat.shape[1]}', flush=True)

        std_r = [float(np.std(mat[i])) / emp_std              for i in range(N)]
        skews = [float(stats.skew(mat[i]))                    for i in range(N)]
        kurts = [float(stats.kurtosis(mat[i], fisher=False))  for i in range(N)]
        acfs  = [acf1_eps2(mat[i])                            for i in range(N)]

        for mname, emp_val, arr in [
            ('Std ratio',  1.0,      std_r),
            ('Skewness',   emp_skew, skews),
            ('Kurtosis',   emp_kurt, kurts),
            ('ACF1(eps2)', emp_acf1, acfs),
        ]:
            med = float(np.median(arr))
            p5  = float(np.percentile(arr, 5))
            p95 = float(np.percentile(arr, 95))
            ok  = 'OK' if p5 <= emp_val <= p95 else 'XX'
            print(f'  {mname:12s}  emp={emp_val:8.3f}  med={med:8.3f}  [{p5:.3f}, {p95:.3f}]  {ok}', flush=True)
            rows.append({'market': market, 'metric': mname,
                         'emp': emp_val, 'med': med, 'p5': p5, 'p95': p95, 'ok': ok})

    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode()
    client.put_object(BUCKET, f'{EXPERIMENT}/copula_validation.csv',
                      io.BytesIO(csv_bytes), length=len(csv_bytes))
    print(f'\nSalvato su MinIO: {EXPERIMENT}/copula_validation.csv')
    print(df.to_string())


if __name__ == '__main__':
    main()
