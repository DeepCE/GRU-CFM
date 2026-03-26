"""
evt_analysis.py
===============
Phase 1 -- Extreme Value Theory: Peak Over Threshold (POT) sui residui eps_t.

Calibrazione della soglia u:
  La soglia u e' determinata dal kurtosis-trimming: si trova il k* (numero di
  osservazioni per coda) che corrisponde al "gomito" della curva di kurtosi,
  cioe' il punto in cui la riduzione di kurtosi rallenta significativamente.
  u = valore di |eps_t| alla (k*+1)-esima osservazione piu' estrema.
  Questo lega la soglia agli eventi strutturali identificati (Uri, COVID, ecc.)
  in modo data-driven, senza soglie arbitrarie.

Passi:
  1. Kurtosis-trimming curve per ogni mercato
  2. Knee detection (distanza dalla diagonale) -> k* -> soglia u
  3. Fit GPD(xi, sigma) a eccedenze coda superiore e inferiore
  4. QQ plot di validazione
  5. Figura riassuntiva: kurtosis curve + soglia adottata

Output:
  figures/evt_kurtosis_threshold.png   (kurtosis trimming + soglia k*)
  figures/evt_gpd_qqplot.png           (QQ plot coda sup/inf per mercato)
  dati/evt_gpd_params.csv              (parametri GPD per Hybrid Sampler)

Uso:
  py -3.11 code/evt_analysis.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import genpareto, kurtosis as pearson_kurt

_HERE   = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
ROOT    = os.path.dirname(_HERE)
DATI    = os.path.join(ROOT, 'dati')
FIG_DIR = os.path.join(ROOT, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

MARKETS = ['PJM', 'HH', 'WTI']
COLORS  = {'PJM': '#1565C0', 'HH': '#2E7D32', 'WTI': '#B71C1C'}

K_MAX = 25   # numero massimo di osservazioni per coda da esplorare
K_MIN = 20   # minimo eccedenze per coda per fit GPD affidabile (teoria EVT)


# ---------------------------------------------------------------------------

def kurtosis_trimming_curve(eps, k_max):
    """
    Kurtosi di Pearson dopo aver rimosso k osservazioni per coda (simmetrico),
    per k = 0, 1, ..., k_max.
    """
    eps_desc = np.sort(eps)[::-1]   # decrescente: positive extremes first
    eps_asc  = np.sort(eps)          # crescente:   negative extremes first
    kurt_vals = []
    for k in range(k_max + 1):
        if k == 0:
            trimmed = eps
        else:
            pos_thresh = eps_desc[k - 1]   # k-esimo piu' grande (positivo)
            neg_thresh = eps_asc[k - 1]    # k-esimo piu' piccolo (negativo)
            trimmed = eps[(eps <= pos_thresh) & (eps >= neg_thresh)]
        kurt_vals.append(pearson_kurt(trimmed, fisher=False))
    return np.array(kurt_vals)


def find_knee(kurt_values):
    """
    Knee della curva kurtosis(k): punto di massima distanza dalla diagonale
    che congiunge (k=0, kurt_max) con (k=K_MAX, kurt_min).
    Restituisce l'indice k* (= numero ottimale di osservazioni per coda).
    """
    k  = np.arange(len(kurt_values), dtype=float)
    kv = np.array(kurt_values, dtype=float)
    # Normalizza entrambi gli assi in [0, 1]
    k_norm  = k  / (k.max()  + 1e-10)
    kv_norm = (kv - kv.min()) / (kv.max() - kv.min() + 1e-10)
    # Distanza dal segmento (0,1) -> (1,0): retta x + y = 1
    distances = np.abs(kv_norm + k_norm - 1) / np.sqrt(2)
    return int(np.argmax(distances))


def threshold_from_k(eps, k):
    """
    Soglia u tale che esattamente k osservazioni siano > u (coda superiore)
    e k osservazioni siano < -u (coda inferiore).
    Restituisce (u_upper, u_lower) come valori positivi.
    """
    eps_desc = np.sort(eps)[::-1]
    eps_asc  = np.sort(eps)
    # Se k == 0 uso il massimo assoluto come soglia (coda vuota)
    if k == 0 or k >= len(eps_desc):
        return float(np.abs(eps).max()), float(np.abs(eps).max())
    u_upper = float(eps_desc[k - 1])    # k-esimo piu' grande (positivo)
    u_lower = float(-eps_asc[k - 1])    # k-esimo piu' piccolo in valore assoluto
    # Garantisce che u > 0
    u_upper = max(u_upper, 1e-10)
    u_lower = max(u_lower, 1e-10)
    return u_upper, u_lower


def fit_gpd(x, u):
    """Fit GPD alle eccedenze di x sopra u. Restituisce (shape, scale, n)."""
    exc = x[x > u] - u
    if len(exc) < 5:
        return np.nan, np.nan, 0
    shape, _loc, scale = genpareto.fit(exc, floc=0)
    return float(shape), float(scale), int(len(exc))


def gpd_qqplot(ax, exceedances, shape, scale, color, title):
    """QQ plot empirico vs GPD teorico."""
    n      = len(exceedances)
    emp_q  = np.sort(exceedances)
    probs  = (np.arange(1, n + 1) - 0.5) / n
    theo_q = genpareto.ppf(probs, c=shape, scale=scale)
    lim    = max(float(theo_q.max()), float(emp_q.max())) * 1.05
    ax.plot(theo_q, emp_q, '.', color=color, ms=3, alpha=0.6)
    ax.plot([0, lim], [0, lim], 'k--', lw=1.2)
    ax.set_title(title, fontweight='bold', fontsize=9)
    ax.set_xlabel('Quantili GPD teorici')
    ax.set_ylabel('Quantili empirici')
    ax.grid(True, alpha=0.3)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print('=' * 70)
    print('  EVT Analysis -- Kurtosis-calibrated Peak Over Threshold')
    print('=' * 70)

    results = {}
    k_range = np.arange(K_MAX + 1)

    for market in MARKETS:
        df  = pd.read_csv(os.path.join(DATI, f'{market}_residuals.csv'))
        eps = df['epsilon'].values
        N   = len(eps)

        print(f'\n{"-" * 60}')
        print(f'  {market}  (N={N},  kurt_full={pearson_kurt(eps, fisher=False):.1f})')
        print(f'{"-" * 60}')

        # 1. Kurtosis trimming curve
        kurt_curve = kurtosis_trimming_curve(eps, K_MAX)

        # 2. Knee -> k* (identifica gli eventi strutturali)
        k_star = find_knee(kurt_curve)
        kurt_at_knee = kurt_curve[k_star]

        # 3. k_eff: rispetta k_min per affidabilita' GPD
        #    k* motiva la scelta (eventi strutturali); k_eff garantisce n >= K_MIN
        k_eff = max(k_star, K_MIN)
        if k_eff != k_star:
            print(f'  [nota] k*={k_star} < K_MIN={K_MIN}: uso k_eff={k_eff} per fit GPD')

        u_upper, u_lower = threshold_from_k(eps, k_eff)

        print(f'  k* = {k_star}  (knee della curva kurtosis, '
              f'kurt={kurt_at_knee:.2f})')
        print(f'  k_eff = {k_eff}  (usato per soglia GPD, '
              f'kurt={kurt_curve[k_eff]:.2f})')
        print(f'  Kurt: {kurt_curve[0]:.1f} -> {kurt_curve[K_MAX]:.1f}  '
              f'[range esplorato k=0..{K_MAX}]')
        print(f'  u_upper = {u_upper:.5f}  '
              f'({int((eps > u_upper).sum())} obs = {(eps > u_upper).mean()*100:.1f}%)')
        print(f'  u_lower = {u_lower:.5f}  '
              f'({int((eps < -u_lower).sum())} obs = {(eps < -u_lower).mean()*100:.1f}%)')

        # 4. Fit GPD
        shape_up, scale_up, n_up = fit_gpd(eps,  u_upper)
        shape_lo, scale_lo, n_lo = fit_gpd(-eps, u_lower)

        p_upper = float((eps >  u_upper).mean())
        p_lower = float((eps < -u_lower).mean())
        p_tail  = p_upper + p_lower

        print(f'  GPD sup:  xi={shape_up:.4f}  sigma={scale_up:.5f}  n={n_up}')
        print(f'  GPD inf:  xi={shape_lo:.4f}  sigma={scale_lo:.5f}  n={n_lo}')
        print(f'  p_tail = {p_tail*100:.1f}%')

        tail_label = 'Pareto (illimitata)' if shape_up > 0 else \
                     'Esponenziale' if abs(shape_up) < 0.02 else 'Coda finita'
        print(f'  Tipo coda sup.: {tail_label}  [xi={shape_up:.3f}]')

        results[market] = {
            'eps': eps, 'N': N,
            'kurt_curve': kurt_curve,
            'k_star': k_star, 'k_eff': k_eff,
            'kurt_at_knee': kurt_at_knee,
            'kurt_at_keff': float(kurt_curve[k_eff]),
            'u_upper': u_upper, 'u_lower': u_lower,
            'shape_up': shape_up, 'scale_up': scale_up, 'n_up': n_up,
            'shape_lo': shape_lo, 'scale_lo': scale_lo, 'n_lo': n_lo,
            'p_upper': p_upper, 'p_lower': p_lower, 'p_tail': p_tail,
        }

    # -- FIGURA 1: Kurtosis trimming + soglia k* ----------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        'Kurtosis Trimming -- Calibrazione soglia u\n'
        'k* = knee della curva (max distanza dalla diagonale) -> soglia GPD',
        fontsize=11, fontweight='bold'
    )

    for col, market in enumerate(MARKETS):
        r     = results[market]
        color = COLORS[market]
        ax    = axes[col]

        ax.plot(k_range, r['kurt_curve'], '-o', color=color,
                lw=1.8, ms=5, label='kurtosi Pearson')
        ax.axvline(r['k_star'], color='orange', ls=':', lw=1.5,
                   label=f'k*={r["k_star"]} knee (kurt={r["kurt_at_knee"]:.1f})')
        ax.axvline(r['k_eff'], color='red', ls='--', lw=1.5,
                   label=f'k_eff={r["k_eff"]} GPD (kurt={r["kurt_at_keff"]:.1f})')
        ax.axhline(3.0, color='gray', ls=':', lw=1.0, label='Gaussiana (3)')

        ax.set_title(f'{market}', fontweight='bold')
        ax.set_xlabel('k (obs rimosse per coda)')
        ax.set_ylabel('Kurtosi Pearson')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Annotazione soglia
        ax.text(0.97, 0.97,
                f'u_up={r["u_upper"]:.4f}\nu_lo={r["u_lower"]:.4f}\n'
                f'p_tail={r["p_tail"]*100:.1f}%',
                transform=ax.transAxes, ha='right', va='top', fontsize=8,
                bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    plt.tight_layout()
    p1 = os.path.join(FIG_DIR, 'evt_kurtosis_threshold.png')
    plt.savefig(p1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n[OK] {p1}')

    # -- FIGURA 2: QQ Plot GPD ---------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle('QQ Plot -- Empirico vs GPD (soglia calibrata da kurtosis-trimming)',
                 fontsize=12, fontweight='bold')

    for col, market in enumerate(MARKETS):
        r     = results[market]
        eps   = r['eps']
        color = COLORS[market]

        exc_upper = eps[eps > r['u_upper']] - r['u_upper']
        exc_lower = (-eps)[(-eps) > r['u_lower']] - r['u_lower']

        for row_i, (exc, shape, scale, label) in enumerate([
            (exc_upper, r['shape_up'], r['scale_up'],
             f'Coda sup.  xi={r["shape_up"]:.3f}  sigma={r["scale_up"]:.4f}'
             f'  n={r["n_up"]}'),
            (exc_lower, r['shape_lo'], r['scale_lo'],
             f'Coda inf.  xi={r["shape_lo"]:.3f}  sigma={r["scale_lo"]:.4f}'
             f'  n={r["n_lo"]}'),
        ]):
            ax = axes[row_i][col]
            if len(exc) >= 5 and not np.isnan(shape):
                gpd_qqplot(ax, exc, shape, scale, color,
                           f'{market} -- {label}')
            else:
                ax.text(0.5, 0.5, 'Eccedenze insufficienti',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{market} -- {label}',
                             fontweight='bold', fontsize=9)

    plt.tight_layout()
    p2 = os.path.join(FIG_DIR, 'evt_gpd_qqplot.png')
    plt.savefig(p2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[OK] {p2}')

    # -- Salva parametri GPD -----------------------------------------------
    rows = []
    for market in MARKETS:
        r = results[market]
        rows.append({
            'market':       market,
            'k_star':       r['k_star'],
            'k_eff':        r['k_eff'],
            'kurt_at_knee': round(r['kurt_at_knee'], 2),
            'kurt_at_keff': round(r['kurt_at_keff'], 2),
            'u_upper':      r['u_upper'],
            'u_lower':      r['u_lower'],
            'p_upper':      r['p_upper'],
            'p_lower':      r['p_lower'],
            'p_tail':       r['p_tail'],
            'shape_upper':  r['shape_up'],
            'scale_upper':  r['scale_up'],
            'n_upper':      r['n_up'],
            'shape_lower':  r['shape_lo'],
            'scale_lower':  r['scale_lo'],
            'n_lower':      r['n_lo'],
        })
    df_out = pd.DataFrame(rows)
    p3 = os.path.join(DATI, 'evt_gpd_params.csv')
    df_out.to_csv(p3, index=False)
    print(f'[OK] {p3}')

    # -- Riepilogo ---------------------------------------------------------
    print('\n' + '=' * 70)
    print('  RIEPILOGO EVT (soglia calibrata da kurtosis-trimming)')
    print('=' * 70)
    print(f'  {"Mkt":<4}  {"k*":>4}  {"k_eff":>5}  {"kurt@k_eff":>10}  '
          f'{"u_up":>8}  {"u_lo":>8}  {"p_tail":>7}  {"xi_up":>7}  {"xi_lo":>7}')
    for market in MARKETS:
        r = results[market]
        print(f'  {market:<4}  {r["k_star"]:>4}  {r["k_eff"]:>5}  '
              f'{r["kurt_at_keff"]:>10.2f}  '
              f'{r["u_upper"]:>8.5f}  {r["u_lower"]:>8.5f}  '
              f'{r["p_tail"]*100:>6.1f}%  '
              f'{r["shape_up"]:>7.4f}  {r["shape_lo"]:>7.4f}')
    print('=' * 70)
    print('\n  xi > 0 -> Pareto (code pesanti illimitate)  [atteso per energia]')
    print('  Parametri salvati in dati/evt_gpd_params.csv')
    print('  -> Pronti per Fase 2: Conditional DDPM (bulk) + GPD (tail)')
    print('=' * 70)


if __name__ == '__main__':
    main()
