"""
validate_model.py -- Validazione distribution-free: GRU-CFM + GPD
==================================================================
Scarica samples da MinIO e applica le 4 metriche distribution-free.

Metriche:
  std_ratio : std(eps_gen) / std(eps_emp)    target = 1.000
  skewness  : Pearson skewness               target = emp
  kurtosis  : Pearson kurtosis               target = emp
  acf1_eps2 : ACF lag-1 di eps^2_t           target = emp

Variabile d'ambiente:
  EXPERIMENT : path MinIO del modello da validare
               default: experiments/gru_cfm_mini
               esempi : experiments/gru_cfm_lag5
                        experiments/gru_cfm_lag10

Output:
  figures/validate_{tag}.png
  figures/validate_{tag}.csv

Uso:
  py -3.11 code/validation/validate_model.py
  EXPERIMENT=experiments/gru_cfm_lag5 py -3.11 code/validation/validate_model.py
"""

import io, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats
from minio import Minio

MINIO_EP = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET   = 'ray-cluster'

EXPERIMENT   = os.environ.get('EXPERIMENT', 'experiments/gru_cfm_mini')
TAG          = EXPERIMENT.split('/')[-1]   # es. 'gru_cfm_mini', 'gru_cfm_lag5'

MARKETS      = ['PJM', 'HH', 'WTI']
MARKET_NAMES = {'PJM': 'PJM West Hub', 'HH': 'Henry Hub', 'WTI': 'WTI Oil'}
N_PATHS      = 200

METRICS = [
    ('std_ratio', 'Std ratio',  '{:.3f}'),
    ('skew',      'Skewness',   '{:.3f}'),
    ('kurt',      'Kurtosis',   '{:.2f}'),
    ('acf1',      'ACF1(eps2)', '{:.3f}'),
]


# ---------------------------------------------------------------------------
# METRICHE
# ---------------------------------------------------------------------------

def acf1_eps2(series):
    """ACF lag-1 di eps^2_t (correlazione di Pearson tra eps^2_t e eps^2_{t-1})."""
    e2 = series ** 2
    if len(e2) < 2:
        return float('nan')
    return float(np.corrcoef(e2[:-1], e2[1:])[0, 1])


def compute_all(mat, eps_emp):
    emp_std  = float(np.std(eps_emp))
    emp_skew = float(stats.skew(eps_emp))
    emp_kurt = float(stats.kurtosis(eps_emp, fisher=False))
    emp_acf1 = acf1_eps2(eps_emp)

    std_r, skews, kurts, acfs = [], [], [], []
    for i in range(N_PATHS):
        p = mat[i]
        std_r.append(float(np.std(p)) / emp_std)
        skews.append(float(stats.skew(p)))
        kurts.append(float(stats.kurtosis(p, fisher=False)))
        acfs.append(acf1_eps2(p))

    def s(arr):
        a = np.array(arr)
        return {'median': float(np.median(a)),
                'p5':     float(np.percentile(a, 5)),
                'p95':    float(np.percentile(a, 95))}

    return {
        'emp':       {'std_ratio': 1.0, 'skew': emp_skew,
                      'kurt': emp_kurt, 'acf1': emp_acf1},
        'std_ratio': s(std_r),
        'skew':      s(skews),
        'kurt':      s(kurts),
        'acf1':      s(acfs),
    }


# ---------------------------------------------------------------------------
# FIGURA
# ---------------------------------------------------------------------------

def make_figure(all_m, save_path):
    fig, axes = plt.subplots(1, len(MARKETS),
                             figsize=(4.5 * len(MARKETS),
                                      0.55 * (len(METRICS) + 2)))
    fig.suptitle('GRU-CFM Mini + GPD -- Validazione distribution-free\n'
                 '200 traiettorie x 2500 step  |  metriche: mediana [p5, p95]',
                 fontsize=11, y=1.02)

    for col, market in enumerate(MARKETS):
        ax = axes[col]
        ax.axis('off')
        m  = all_m[market]

        cell_texts  = []
        cell_colors = []

        for mkey, _, fmt in METRICS:
            ev  = m['emp'][mkey]
            med = m[mkey]['median']
            p5  = m[mkey]['p5']
            p95 = m[mkey]['p95']
            ok  = p5 <= ev <= p95

            cell_texts.append([fmt.format(ev),
                                f'{fmt.format(med)}  [{fmt.format(p5)}, {fmt.format(p95)}]'])
            cell_colors.append(['#dceeff', '#d4edda' if ok else '#f8d7da'])

        tbl = ax.table(
            cellText=cell_texts,
            rowLabels=[lbl for _, lbl, _ in METRICS],
            colLabels=['Empirico', 'GRU-CFM Mini  med [p5, p95]'],
            cellColours=cell_colors,
            loc='center', cellLoc='center',
            bbox=[0, 0, 1, 1],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        for (r, c), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_text_props(fontweight='bold', fontsize=7.5)
            if c == -1:
                cell.set_text_props(fontweight='bold')
            cell.set_edgecolor('#aaaaaa')

        ax.set_title(MARKET_NAMES[market], fontsize=10, fontweight='bold', pad=4)

    legend_elements = [
        Patch(facecolor='#dceeff', label='Empirico'),
        Patch(facecolor='#d4edda', label='Emp nel range [p5, p95]'),
        Patch(facecolor='#f8d7da', label='Emp fuori range'),
    ]
    fig.legend(handles=legend_elements, loc='lower center',
               bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('  Salvato: %s' % save_path)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

    def read_csv(obj):
        return pd.read_csv(io.BytesIO(client.get_object(BUCKET, obj).read()))
    def read_npy(obj):
        return np.load(io.BytesIO(client.get_object(BUCKET, obj).read()))

    all_m    = {}
    csv_rows = []

    for market in MARKETS:
        print('%s...' % market)
        eps_emp = read_csv('datasets/%s_residuals.csv' % market)['epsilon'].values
        mat     = read_npy('%s/samples/%s_eps.npy' % (EXPERIMENT, market))
        print('  samples: %s' % str(mat.shape))

        m = compute_all(mat, eps_emp)
        all_m[market] = m

        for mkey, label, fmt in METRICS:
            ev  = m['emp'][mkey]
            med = m[mkey]['median']
            p5  = m[mkey]['p5']
            p95 = m[mkey]['p95']
            ok  = 'OK' if p5 <= ev <= p95 else 'XX'
            print('  %s %-12s emp=%8.4f  med=%8.4f  [%.4f, %.4f]'
                  % (ok, label, ev, med, p5, p95))
            csv_rows.append({'market': market, 'metric': label,
                             'emp': ev, 'med': med, 'p5': p5, 'p95': p95, 'ok': ok})
        print()

    os.makedirs('figures', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    make_figure(all_m, f'figures/validate_{TAG}.png')
    pd.DataFrame(csv_rows).to_csv(f'figures/validate_{TAG}.csv', index=False)
    print(f'  Salvato: figures/validate_{TAG}.csv')


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    main()
