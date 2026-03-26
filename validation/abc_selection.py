"""
abc_selection.py -- Selezione ABC su 2000 traiettorie: target = ACF1(eps^2) empirico
=====================================================================================
Per ogni mercato:
  1. Calcola ACF1(eps^2) per ognuna delle 2000 traiettorie
  2. Mostra la distribuzione di acf1_gen vs acf1_emp
  3. Seleziona le N_SELECT traiettorie con |acf1_gen - acf1_emp| minimo
  4. Verifica le altre metriche (std_ratio, skewness, kurtosis) sui path selezionati

Output:
  figures/abc_acf1_dist.png    -- distribuzione ACF1 per mercato (istogramma)
  figures/abc_selected.png     -- metriche sui path selezionati
  figures/abc_results.csv

Variabile d'ambiente:
  EXPERIMENT : path MinIO  (default: experiments/gru_cfm_mini)

Uso:
  py -3.11 code/validation/abc_selection.py
  EXPERIMENT=experiments/gru_cfm_lag5 py -3.11 code/validation/abc_selection.py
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
TAG          = EXPERIMENT.split('/')[-1]

MARKETS      = ['PJM', 'HH', 'WTI']
MARKET_NAMES = {'PJM': 'PJM West Hub', 'HH': 'Henry Hub', 'WTI': 'WTI Oil'}

N_SELECT = 200   # path selezionati per mercato dopo ABC


# ---------------------------------------------------------------------------
# METRICA: ACF lag-1 di eps^2_t
# ---------------------------------------------------------------------------

def acf1_eps2(series):
    """Correlazione di Pearson tra eps^2_t e eps^2_{t-1}."""
    e2 = series ** 2
    if len(e2) < 2:
        return float('nan')
    return float(np.corrcoef(e2[:-1], e2[1:])[0, 1])


# ---------------------------------------------------------------------------
# METRICHE SU TUTTI I PATH
# ---------------------------------------------------------------------------

def compute_metrics_all(mat, eps_emp):
    """Calcola 4 metriche per ogni path. Restituisce arrays (N_PATHS,)."""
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
        if (i + 1) % 200 == 0:
            print('    %d/%d...' % (i+1, n), end='\r')
    print()
    return std_r, skews, kurts, acfs


# ---------------------------------------------------------------------------
# FIGURE
# ---------------------------------------------------------------------------

def plot_acf1_distribution(all_acfs, acf1_emp, save_path):
    fig, axes = plt.subplots(1, len(MARKETS), figsize=(5 * len(MARKETS), 4))
    fig.suptitle('Distribuzione di ACF1(eps^2) su 2000 traiettorie generate\n'
                 'vs valore empirico -- GRU-CFM Mini + GPD',
                 fontsize=11, y=1.02)

    for col, market in enumerate(MARKETS):
        ax   = axes[col]
        acfs = all_acfs[market]
        emp  = acf1_emp[market]

        ax.hist(acfs, bins=50, density=True, alpha=0.7,
                color='#3498db', label='Gen (n=%d)' % len(acfs))
        ax.axvline(emp, color='#e74c3c', linewidth=2.5,
                   label='Emp = %.3f' % emp)
        ax.axvline(float(np.median(acfs)), color='#3498db',
                   linewidth=1.5, linestyle='--',
                   label='Med = %.3f' % np.median(acfs))

        pct_below = float(np.mean(acfs <= emp)) * 100
        ax.set_title('%s\nP(acf1_gen <= acf1_emp) = %.1f%%' % (MARKET_NAMES[market], pct_below),
                     fontsize=10)
        ax.set_xlabel('ACF1(eps^2)', fontsize=9)
        if col == 0:
            ax.set_ylabel("Densita'", fontsize=9)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('  Salvato: %s' % save_path)


def plot_abc_metrics(all_metrics, emp_stats, save_path):
    """Metriche sui N_SELECT path selezionati vs empirico."""
    METRICS = [
        ('std_ratio', 'Std ratio',  '{:.3f}'),
        ('skew',      'Skewness',   '{:.3f}'),
        ('kurt',      'Kurtosis',   '{:.2f}'),
        ('acf1',      'ACF1(eps2)', '{:.3f}'),
    ]

    fig, axes = plt.subplots(1, len(MARKETS),
                             figsize=(4.5 * len(MARKETS),
                                      0.6 * (len(METRICS) + 3)))
    fig.suptitle('GRU-CFM Mini -- path selezionati (ABC, N=%d)\n'
                 'Selezione per |acf1_gen - acf1_emp| minimo' % N_SELECT,
                 fontsize=11, y=1.02)

    for col, market in enumerate(MARKETS):
        ax = axes[col]
        ax.axis('off')
        m  = all_metrics[market]
        e  = emp_stats[market]

        cell_texts  = []
        cell_colors = []

        for mkey, _, fmt in METRICS:
            ev  = e[mkey]
            arr = m[mkey]
            med = float(np.median(arr))
            p5  = float(np.percentile(arr, 5))
            p95 = float(np.percentile(arr, 95))
            ok  = p5 <= ev <= p95

            cell_texts.append([fmt.format(ev),
                                '%s  [%s, %s]' % (fmt.format(med), fmt.format(p5), fmt.format(p95))])
            cell_colors.append(['#dceeff', '#d4edda' if ok else '#f8d7da'])

        tbl = ax.table(
            cellText=cell_texts,
            rowLabels=[lbl for _, lbl, _ in METRICS],
            colLabels=['Empirico', 'ABC sel. %d  med [p5, p95]' % N_SELECT],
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

    all_acfs    = {}
    all_metrics = {}
    emp_stats   = {}
    acf1_emp    = {}
    csv_rows    = []

    for market in MARKETS:
        print('\n%s (%s)...' % (market, MARKET_NAMES[market]))
        eps_emp = read_csv('datasets/%s_residuals.csv' % market)['epsilon'].values
        mat     = read_npy('%s/samples/%s_eps.npy' % (EXPERIMENT, market))
        n_paths = mat.shape[0]
        print('  Traiettorie: %d x %d step' % (n_paths, mat.shape[1]))

        # Statistiche empiriche
        emp_std  = float(np.std(eps_emp))
        emp_acf1 = acf1_eps2(eps_emp)
        emp_skew = float(stats.skew(eps_emp))
        emp_kurt = float(stats.kurtosis(eps_emp, fisher=False))
        acf1_emp[market]  = emp_acf1
        emp_stats[market] = {'std_ratio': 1.0, 'skew': emp_skew,
                             'kurt': emp_kurt, 'acf1': emp_acf1}

        # Calcola metriche per tutti i path
        print('  Calcolo metriche su %d path...' % n_paths)
        std_r, skews, kurts, acfs = compute_metrics_all(mat, eps_emp)
        all_acfs[market] = acfs

        pct_below = float(np.mean(acfs <= emp_acf1)) * 100
        print('  ACF1(eps2) emp=%.4f  med=%.4f  [p5=%.4f, p95=%.4f]' % (
              emp_acf1, np.median(acfs), np.percentile(acfs,5), np.percentile(acfs,95)))
        print('  P(acf1_gen <= acf1_emp) = %.1f%%  (%d/%d path)' % (
              pct_below, int(pct_below/100*n_paths), n_paths))

        # Selezione ABC: N_SELECT path con |acf1_gen - acf1_emp| minimo
        dist    = np.abs(acfs - emp_acf1)
        sel_idx = np.argsort(dist)[:N_SELECT]
        print('  ACF1 selezionati: [%.4f, %.4f]' % (acfs[sel_idx].min(), acfs[sel_idx].max()))

        all_metrics[market] = {
            'std_ratio': std_r[sel_idx],
            'skew':      skews[sel_idx],
            'kurt':      kurts[sel_idx],
            'acf1':      acfs[sel_idx],
        }

        for mkey, label in [('std_ratio','Std ratio'),('skew','Skewness'),
                             ('kurt','Kurtosis'),('acf1','ACF1(eps2)')]:
            arr = all_metrics[market][mkey]
            ev  = emp_stats[market][mkey]
            med = float(np.median(arr))
            p5  = float(np.percentile(arr, 5))
            p95 = float(np.percentile(arr, 95))
            ok  = 'OK' if p5 <= ev <= p95 else 'XX'
            print('  %s %-12s emp=%8.4f  med=%8.4f  [%.4f, %.4f]' % (
                  ok, label, ev, med, p5, p95))
            csv_rows.append({'market': market, 'metric': label, 'selection': 'ABC',
                             'emp': ev, 'med': med, 'p5': p5, 'p95': p95, 'ok': ok,
                             'pct_below': pct_below})

    os.makedirs('figures', exist_ok=True)
    plot_acf1_distribution(all_acfs, acf1_emp, f'figures/abc_acf1_{TAG}.png')
    plot_abc_metrics(all_metrics, emp_stats, f'figures/abc_selected_{TAG}.png')
    pd.DataFrame(csv_rows).to_csv(f'figures/abc_results_{TAG}.csv', index=False)
    print(f'  Salvato: figures/abc_results_{TAG}.csv')


if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    main()
